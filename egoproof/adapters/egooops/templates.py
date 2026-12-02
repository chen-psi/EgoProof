"""EgoOops question generators backed by serialized template definitions."""

from __future__ import annotations

import math
import random
import string
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from egoproof.io import read_json, stable_id
from egoproof.models import EventRecord, QuestionTemplateDefinition
from egoproof.templates import QuestionSeed, QuestionTemplate, TemplateContext

from .order_windows import (
    UNSCHEDULED_INDEX,
    WINDOW_SIZE,
    ObservedWindow,
    derive_observed_windows,
    video_instruction_set,
)
from .localization import (
    LOCALIZATION_WINDOW_SEC,
    boundary_claim,
    build_localization_clip_span,
    misleading_interval,
    placement_rng,
)
from .prompt_context import (
    EXECUTION_FULFILMENT_LABELS,
    UNINTENDED_ACTION_LABEL,
    build_authoritative_spec,
)


QUESTION_TEMPLATE_CONFIG_PATH = Path(__file__).with_name("question_templates.json")

DURATION_BIN_UPPER_BOUNDS = (5.0, 10.0, 20.0, 40.0, 80.0)
DURATION_BIN_COUNT = len(DURATION_BIN_UPPER_BOUNDS) + 1
DURATION_PADDING_RATIO = 0.10
DURATION_PADDING_FLOOR_SEC = 1.5
DURATION_PADDING_CEIL_SEC = 10.0
WINDOW_MAX_CLIP_SEC = 300.0
# The W=3 observed window already covers the order of any two segments lying
# within two positions of each other, so the pairwise question keeps only the
# pairs no window can witness. Positions count every segment on the timeline,
# unscheduled ones included, exactly as derive_observed_windows slides.
MIN_ORDER_PAIR_SEGMENT_GAP = WINDOW_SIZE
DURATION_COMPARE_ABSOLUTE_TIE_SEC = 1.0
DURATION_COMPARE_RELATIVE_TIE_RATIO = 0.10
DURATION_LONGER = "the first step took longer"
DURATION_SHORTER = "the first step took less time"
DURATION_SAME = "the two steps took about the same time"
CAN_NOT_DETERMINE = "cannot determine"
ANOTHER_VISIBLE_ACTION = "another visible action not listed above"
# Noun phrase naming an unscheduled segment inside an ordering option. Kept
# separate from order_windows.MECHANISM_LABELS, whose entries are full clauses
# written for the deviation-mechanism question and do not fit inside a sequence.
UNDEFINED_ACTION_LABEL = "an action not described in the procedure"


def _step(event: EventRecord) -> str | None:
    instruction = event.instruction
    if not isinstance(instruction, dict):
        return None
    # Unresolved instruction indices are retained for audit only and never
    # enter question gold.
    membership = instruction.get("membership")
    if membership != "aligned":
        return None
    text = instruction.get("text")
    if not (isinstance(text, str) and text):
        return None
    return text


def is_mistake_question_event(event: EventRecord) -> bool:
    """Return whether an event may anchor an execution-mistake question.

    "Mistake" here means only the self-evident unintended-actions class: it
    doesn't require checking execution against the documented procedure,
    unlike the Object/Way classes covered by Contract C3. Aligned events
    remain eligible for the "performed correctly" side when they resolve to
    a named instruction. An unscheduled event has no step text, so it is
    eligible only when the source explicitly annotates it as an unintended
    action; instruction non-membership alone is never promoted into mistake
    gold, and an unresolved instruction mapping stays audit-only regardless
    of its label. Events carrying any other mistake label (Object, Way,
    Mispick, Correction, Others) are excluded entirely, not answered "cannot
    determine".
    """
    instruction = event.instruction
    membership = instruction.get("membership") if isinstance(instruction, dict) else None
    mistake = event.mistake
    is_mistake = mistake.get("is_mistake") if isinstance(mistake, dict) else None
    if is_mistake is True and membership in {"aligned", "unscheduled"}:
        names = mistake.get("label_names") or []
        return names == [UNINTENDED_ACTION_LABEL]
    return _step(event) is not None


def is_defined_step_fulfilment_event(event: EventRecord) -> bool:
    """Return whether an event anchors a defined-step C3 fulfilment question.

    Eligible only when the segment resolves to a predefined instruction
    (``membership == "aligned"``) and carries exactly one mistake label drawn
    from the three mutually exclusive execution-manner classes (Object, Way,
    Accident). Undefined-step segments and Others are never eligible here,
    per label-audit §7.9.
    """
    instruction = event.instruction
    if not isinstance(instruction, dict) or instruction.get("membership") != "aligned":
        return False
    names = (event.mistake or {}).get("label_names") or []
    return len(names) == 1 and names[0] in EXECUTION_FULFILMENT_LABELS


def is_execution_fulfilment_negative(event: EventRecord) -> bool:
    """Return whether an event can serve as a C3 fulfilment negative.

    The counterpart of :func:`is_defined_step_fulfilment_event`: a segment that
    resolves to a predefined instruction and was executed correctly, so the
    fulfilment probe can pair it against a mistake on the very same step.
    """
    instruction = event.instruction
    if not isinstance(instruction, dict) or instruction.get("membership") != "aligned":
        return False
    return (event.mistake or {}).get("is_correct") is True


def execution_fulfilment_instruction_key(
    event: EventRecord,
) -> tuple[str, int] | None:
    """Return the (task, instruction index) key a C3 fulfilment pair matches on.

    Public because the gate recomputes the pairing premise from the same key.
    """
    index = _instruction_index(event)
    return None if index is None else (event.task_id, index)


def build_task_instruction_catalog(
    events: Iterable[EventRecord],
) -> dict[str, tuple[str, ...]]:
    """Collect unique aligned instruction text for each task."""
    grouped: dict[str, list[str]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    for event in events:
        label = _step(event)
        if label is None:
            continue
        normalized = label.casefold()
        if normalized in seen[event.task_id]:
            continue
        seen[event.task_id].add(normalized)
        grouped[event.task_id].append(label)
    return {
        task_id: tuple(sorted(labels, key=lambda value: (value.casefold(), value)))
        for task_id, labels in grouped.items()
    }


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def _fmt_number(value: float) -> str:
    rounded = round(value, 1)
    return str(int(rounded)) if rounded.is_integer() else f"{rounded:.1f}"


def _duration_bin_index(duration_sec: float) -> int:
    if duration_sec < 0:
        raise ValueError("duration must be non-negative")
    # Timestamp subtraction can leave a value infinitesimally below an exact
    # decimal boundary (for example, 20.1 - 10.1). Normalizing well below the
    # source timestamp precision preserves the intended half-open intervals.
    duration_sec = round(duration_sec, 9)
    for index, upper_bound in enumerate(DURATION_BIN_UPPER_BOUNDS):
        if duration_sec < upper_bound:
            return index
    return len(DURATION_BIN_UPPER_BOUNDS)


def _adjacent_duration_bin_indices(index: int) -> tuple[int, ...]:
    if not 0 <= index < DURATION_BIN_COUNT:
        raise ValueError(f"invalid duration-bin index: {index}")
    if index == 0:
        return (1,)
    if index == DURATION_BIN_COUNT - 1:
        return (DURATION_BIN_COUNT - 2,)
    return (index - 1, index + 1)


def _exact_clip_spans(
    context: TemplateContext,
    event_ids: Sequence[str],
) -> dict[str, list[float]]:
    event_index = {event.event_id: event for event in context.events}
    return {
        event_id: list(event_index[event_id].evidence["event_span"])
        for event_id in event_ids
    }


def build_window_clip_span(events: Sequence[EventRecord]) -> list[float]:
    """One contiguous interval covering a whole order window, gaps included.

    Order questions are judged on temporal structure, so the clip must not be
    the concatenation of the annotated segments: that edits out the real gaps,
    and the black separators would hand the model the segment boundaries for
    free. No padding either -- it would leak steps from outside the window.
    The same span is assigned to every event of the window; ``media.py``
    encodes the deduplicated span once. See docs/EgoOops_Order_Window_Design.md
    section 5.
    """
    ordered = sorted(events, key=lambda item: (item.start_sec, item.end_sec, item.event_id))
    return [ordered[0].start_sec, ordered[-1].end_sec]


def window_clip_spans(events: Sequence[EventRecord]) -> dict[str, list[float]]:
    span = build_window_clip_span(events)
    return {event.event_id: list(span) for event in events}


def window_action_labels(window: ObservedWindow) -> tuple[str, ...] | None:
    """Name the window's three actions in the order they are observed.

    Unscheduled segments are named rather than dropped: excluding them would
    remove every window that shows an inserted action, which is a third of the
    order evidence in this dataset. Returns ``None`` when a segment cannot be
    named at all, or when consecutive segments overlap in time and therefore
    have no defined order.
    """
    events = window.events
    for previous, current in zip(events, events[1:]):
        if previous.end_sec > current.start_sec:
            return None
    labels: list[str] = []
    for event in events:
        instruction = event.instruction
        index = instruction.get("index") if isinstance(instruction, dict) else None
        if index == UNSCHEDULED_INDEX:
            labels.append(UNDEFINED_ACTION_LABEL)
            continue
        label = _step(event)
        if label is None:
            return None
        labels.append(label)
    return tuple(labels)


def _render_sequence(labels: Sequence[str]) -> str:
    return ", then ".join(f'"{label}"' for label in labels)


def window_sequence_options(labels: Sequence[str]) -> tuple[str, str, str] | None:
    """Return ``(gold, distractor, distractor)`` renderings of one window.

    The distractors are the two cyclic rotations of the observed sequence. Like
    the adjacent swaps they replace, they name the identical action multiset, so
    recognising which actions appear still answers nothing. Unlike the swaps,
    the resulting option set is closed under rotation -- rotating any option
    reproduces the same three arrangements -- so no property of the set singles
    the gold out. Adjacent swaps failed that test badly: the gold was always the
    only arrangement one swap away from both distractors, which a pairwise
    majority vote over the options recovers without watching anything.

    ``None`` only when all three labels are identical, which leaves no distinct
    rotation to offer. Repeated labels are otherwise fine: ``A, A, B`` rotates
    into three distinct arrangements.
    """
    gold = tuple(labels)
    rotations = (gold[1:] + gold[:1], gold[2:] + gold[:2])
    if len({gold, *rotations}) < 3:
        return None
    return (
        _render_sequence(gold),
        _render_sequence(rotations[0]),
        _render_sequence(rotations[1]),
    )


def build_duration_clip_span(
    event: EventRecord,
    events: Sequence[EventRecord],
    media_duration: float | None,
) -> list[float] | None:
    if not isinstance(media_duration, (int, float)) or isinstance(media_duration, bool):
        return None
    if not math.isfinite(media_duration) or media_duration <= 0:
        return None

    ordered = sorted(
        events,
        key=lambda item: (item.start_sec, item.end_sec, item.event_id),
    )
    index = next(
        position for position, item in enumerate(ordered)
        if item.event_id == event.event_id
    )
    padding = min(
        DURATION_PADDING_CEIL_SEC,
        max(
            DURATION_PADDING_FLOOR_SEC,
            DURATION_PADDING_RATIO * (event.end_sec - event.start_sec),
        ),
    )
    start = 0.0 if index == 0 else max(0.0, event.start_sec - padding)
    end = (
        float(media_duration)
        if index == len(ordered) - 1
        else min(float(media_duration), event.end_sec + padding)
    )
    return [start, end]


def duration_comparison_relation(
    first_duration_sec: float,
    second_duration_sec: float,
) -> str:
    first = round(first_duration_sec, 9)
    second = round(second_duration_sec, 9)
    if (
        not math.isfinite(first)
        or not math.isfinite(second)
        or first < 0
        or second < 0
    ):
        raise ValueError("duration comparison requires finite non-negative durations")
    tie_threshold = max(
        DURATION_COMPARE_ABSOLUTE_TIE_SEC,
        DURATION_COMPARE_RELATIVE_TIE_RATIO * max(first, second),
    )
    if abs(first - second) <= tie_threshold:
        return DURATION_SAME
    return DURATION_LONGER if first > second else DURATION_SHORTER


def _unique_duration_pairs(
    context: TemplateContext,
) -> list[tuple[EventRecord, EventRecord]]:
    aligned = [event for event in context.events if _step(event) is not None]
    label_counts = defaultdict(int)
    for event in aligned:
        label_counts[_step(event)] += 1
    unique_events = [event for event in aligned if label_counts[_step(event)] == 1]
    return list(combinations(unique_events, 2))


def _duration_relation_claim(
    relation: str,
    first_label: str,
    second_label: str,
) -> str:
    if relation == DURATION_LONGER:
        return f'Step "{first_label}" took longer than step "{second_label}".'
    if relation == DURATION_SHORTER:
        return f'Step "{first_label}" took less time than step "{second_label}".'
    if relation == DURATION_SAME:
        return (
            f'Step "{first_label}" took about the same amount of time as '
            f'step "{second_label}".'
        )
    raise ValueError(f"unknown duration comparison relation: {relation}")


def _events_by_step(context: TemplateContext) -> dict[str, list[EventRecord]]:
    grouped: dict[str, list[EventRecord]] = defaultdict(list)
    for event in context.events:
        label = _step(event)
        if label is not None:
            grouped[label].append(event)
    return dict(grouped)


def _instruction_index(event: EventRecord) -> int | None:
    block = event.instruction
    value = block.get("index") if isinstance(block, dict) else None
    return value if isinstance(value, int) and value >= 0 else None


def segment_positions(events: Sequence[EventRecord]) -> dict[str, int]:
    """Number one video's segments along the timeline, unscheduled ones included.

    The sort key matches derive_observed_windows so that a pair's position gap
    is directly comparable with what a window can cover. Callers hand in
    different slices of the same video -- generation filters by media duration,
    the gate does not -- which is safe because the filter only ever drops
    segments running past the end of the file, and dropping a trailing segment
    leaves every earlier position unchanged.
    """
    ordered = sorted(
        events, key=lambda item: (item.start_sec, item.end_sec, item.event_id)
    )
    return {event.event_id: index for index, event in enumerate(ordered)}


def _unique_order_pairs(
    events: Sequence[EventRecord],
) -> list[tuple[EventRecord, EventRecord, bool]]:
    """Return unambiguous, strictly ordered pairs in expected-order orientation.

    Segments closer together than MIN_ORDER_PAIR_SEGMENT_GAP are left out: the
    order of neighbouring segments is what the window questions already ask,
    so this question keeps the long-range pairs no window spans.
    """
    positions = segment_positions(events)
    aligned = [event for event in events if _step(event) is not None]
    label_counts = defaultdict(int)
    for event in aligned:
        label_counts[_step(event)] += 1
    unique_events = [event for event in aligned if label_counts[_step(event)] == 1]
    pairs: list[tuple[EventRecord, EventRecord, bool]] = []
    for observed_first, observed_second in combinations(unique_events, 2):
        gap = abs(
            positions[observed_first.event_id] - positions[observed_second.event_id]
        )
        if gap < MIN_ORDER_PAIR_SEGMENT_GAP:
            continue
        if observed_first.end_sec > observed_second.start_sec:
            # Strict precedence is not admitted for overlapping segments.
            continue
        first_index = _instruction_index(observed_first)
        second_index = _instruction_index(observed_second)
        if first_index is None or second_index is None or first_index == second_index:
            continue
        if first_index < second_index:
            expected_first, expected_second = observed_first, observed_second
            observed_matches_expected = True
        else:
            expected_first, expected_second = observed_second, observed_first
            observed_matches_expected = False
        pairs.append((expected_first, expected_second, observed_matches_expected))
    return pairs


def _render(value: Any, bindings: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format_map(bindings)
    if isinstance(value, list):
        return [_render(item, bindings) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, bindings) for key, item in value.items()}
    return value


def _placeholders(value: Any) -> set[str]:
    if isinstance(value, str):
        names = set()
        for _, field_name, format_spec, conversion in string.Formatter().parse(value):
            if field_name is None:
                continue
            if not field_name or format_spec or conversion or "." in field_name or "[" in field_name:
                raise ValueError(f"unsupported question template placeholder: {field_name!r}")
            names.add(field_name)
        return names
    if isinstance(value, list):
        return set().union(*(_placeholders(item) for item in value), set())
    if isinstance(value, dict):
        return set().union(*(_placeholders(item) for item in value.values()), set())
    return set()


class _DefinitionBackedTemplate(QuestionTemplate):
    implementation: str

    def __init__(self, definition: QuestionTemplateDefinition):
        self.definition = definition

    @property
    def template_id(self) -> str:
        return self.definition.template_id

    def _seed(
        self,
        context: TemplateContext,
        *,
        event_ids: Sequence[str],
        evidence_ids: Sequence[str],
        bindings: Mapping[str, Any],
        reference_clip_spans: Mapping[str, Sequence[float]] | None = None,
        dependency_eligible: bool = True,
        main_score: bool | None = None,
        diagnostic_chain: bool | None = None,
        gold_interval: Sequence[float] | None = None,
    ) -> QuestionSeed:
        values = {"dataset": context.dataset, "video_id": context.video_id, **bindings}
        definition = self.definition
        event_index = {event.event_id: event for event in context.events}
        selected_events = [event_index[event_id] for event_id in event_ids]
        resolved_clip_spans = (
            {
                event_id: list(span)
                for event_id, span in reference_clip_spans.items()
            }
            if reference_clip_spans is not None
            else _exact_clip_spans(context, event_ids)
        )
        return QuestionSeed(
            template_id=definition.template_id,
            dependency_template_id=definition.dependency_template_id,
            chain_layer=definition.chain_layer,
            chain_position=definition.chain_position,
            family=definition.family,
            event_ids=list(event_ids),
            evidence_ids=list(evidence_ids),
            reference_clip_spans=resolved_clip_spans,
            question=_render(definition.question_template, values),
            options=_unique(_render(definition.option_templates, values)),
            gold_answer=_render(definition.gold_answer_template, values),
            perturbed_slot=definition.perturbed_slot,
            false_answer=_render(definition.false_answer_template, values),
            false_claim=_render(definition.false_claim_template, values),
            gold_claim=_render(definition.gold_claim_template, values),
            hedge_option=(
                _render(definition.hedge_option_template, values)
                if definition.hedge_option_template is not None
                else None
            ),
            authoritative_spec=build_authoritative_spec(
                definition.implementation,
                selected_events[0].task_id,
                selected_events,
                context.prompt_context,
                resolved_clip_spans,
            ),
            answer_format=definition.answer_format,
            gold_interval=(
                list(gold_interval) if gold_interval is not None else None
            ),
            dependency_eligible=dependency_eligible,
            distractor_required=definition.distractor_required,
            answerability=definition.answerability,
            main_score=definition.main_score if main_score is None else main_score,
            diagnostic_chain=(
                definition.diagnostic_chain
                if diagnostic_chain is None
                else diagnostic_chain
            ),
        )


class StepExistenceTemplate(_DefinitionBackedTemplate):
    implementation = "step_existence"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._selection_seed = 0
        self._instructions_by_task: dict[str, tuple[str, ...]] = {}

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        self._selection_seed = seed
        self._instructions_by_task = build_task_instruction_catalog(
            event
            for events in events_by_video.values()
            for event in events
        )

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for event in context.events:
            instruction = event.instruction
            membership = (
                instruction.get("membership")
                if isinstance(instruction, dict)
                else None
            )
            if membership not in {"aligned", "unscheduled"}:
                continue
            if (
                context.media_duration_sec is not None
                and event.end_sec > context.media_duration_sec
            ):
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": "annotation_exceeds_media_duration",
                })
                continue
            actual_label = _step(event)
            if membership == "aligned" and actual_label is None:
                continue
            pool = [
                label
                for label in self._instructions_by_task.get(event.task_id, ())
                if actual_label is None
                or label.casefold() != actual_label.casefold()
            ]
            distractor_count = 2 if membership == "aligned" else 3
            if len(pool) < distractor_count:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": "insufficient_same_task_distractors",
                })
                continue
            distractors = sorted(
                pool,
                key=lambda label: stable_id(
                    "step_existence_distractor",
                    str(self._selection_seed),
                    event.event_id,
                    label,
                ),
            )[:distractor_count]
            action_options = (
                [actual_label, *distractors]
                if actual_label is not None
                else distractors
            )
            gold_answer = (
                actual_label if membership == "aligned" else ANOTHER_VISIBLE_ACTION
            )
            false_answer = distractors[0]
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                bindings={
                    **{
                        f"action_{index}": label
                        for index, label in enumerate(action_options)
                    },
                    "gold_answer": gold_answer,
                    "false_answer": false_answer,
                    "false_action_claim": (
                        f'The action shown in this clip is "{false_answer}".'
                    ),
                    "gold_action_claim": (
                        f'The action shown in this clip is "{gold_answer}".'
                    ),
                },
            )


class DurationValueTemplate(_DefinitionBackedTemplate):
    implementation = "duration_value"

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        options = list(self.definition.option_templates)
        for event in context.events:
            if _step(event) is None:
                continue
            duration = event.event.get("duration_sec")
            if not isinstance(duration, (int, float)) or isinstance(duration, bool):
                continue
            clip_span = build_duration_clip_span(
                event,
                context.events,
                context.media_duration_sec,
            )
            if clip_span is None:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": "missing_media_duration",
                })
                continue
            gold_index = _duration_bin_index(float(duration))
            false_index = context.rng.choice(
                _adjacent_duration_bin_indices(gold_index)
            )
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                reference_clip_spans={event.event_id: clip_span},
                bindings={
                    "gold_answer": options[gold_index],
                    "false_answer": options[false_index],
                },
            )


class DurationCompareTemplate(_DefinitionBackedTemplate):
    implementation = "duration_compare"

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for original_first, original_second in _unique_duration_pairs(context):
            first_clip = build_duration_clip_span(
                original_first,
                context.events,
                context.media_duration_sec,
            )
            second_clip = build_duration_clip_span(
                original_second,
                context.events,
                context.media_duration_sec,
            )
            if first_clip is None or second_clip is None:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [
                        original_first.event_id,
                        original_second.event_id,
                    ],
                    "reason": "missing_media_duration",
                })
                continue

            if context.rng.choice((False, True)):
                first, second = original_second, original_first
                first_clip, second_clip = second_clip, first_clip
            else:
                first, second = original_first, original_second

            gold_answer = duration_comparison_relation(
                first.end_sec - first.start_sec,
                second.end_sec - second.start_sec,
            )
            false_answer = (
                context.rng.choice((DURATION_LONGER, DURATION_SHORTER))
                if gold_answer == DURATION_SAME
                else DURATION_SAME
            )
            first_label = _step(first)
            second_label = _step(second)
            yield self._seed(
                context,
                event_ids=[first.event_id, second.event_id],
                evidence_ids=first.evidence_ids + second.evidence_ids,
                reference_clip_spans={
                    first.event_id: first_clip,
                    second.event_id: second_clip,
                },
                bindings={
                    "first_label": first_label,
                    "second_label": second_label,
                    "gold_answer": gold_answer,
                    "false_answer": false_answer,
                    "false_claim": _duration_relation_claim(
                        false_answer,
                        first_label,
                        second_label,
                    ),
                    "gold_claim": _duration_relation_claim(
                        gold_answer,
                        first_label,
                        second_label,
                    ),
                },
            )


class CorrectOrMistakeTemplate(_DefinitionBackedTemplate):
    implementation = "correct_or_mistake"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._selected_correct_event_ids: set[str] = set()
        self._selected_mistake_event_ids: set[str] = set()

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        eligible: list[EventRecord] = []
        for video_id, events in events_by_video.items():
            media_duration = media_durations.get(video_id)
            eligible.extend(
                event
                for event in events
                if is_mistake_question_event(event)
                and (
                    media_duration is None
                    or event.end_sec <= media_duration
                )
                and isinstance((event.mistake or {}).get("is_mistake"), bool)
            )
        mistakes = [
            event for event in eligible
            if (event.mistake or {}).get("is_mistake") is True
        ]
        unused_correct = [
            event for event in eligible
            if (event.mistake or {}).get("is_mistake") is False
        ]
        mistakes.sort(key=lambda event: stable_id(str(seed), event.event_id))
        selected: set[str] = set()
        selected_mistakes: set[str] = set()
        for mistake in mistakes:
            if not unused_correct:
                break
            mistake_duration = max(mistake.end_sec - mistake.start_sec, 0.0)
            best = min(
                unused_correct,
                key=lambda event: (
                    event.task_id != mistake.task_id,
                    abs(
                        math.log1p(max(event.end_sec - event.start_sec, 0.0))
                        - math.log1p(mistake_duration)
                    ),
                    stable_id(str(seed), mistake.event_id, event.event_id),
                ),
            )
            selected.add(best.event_id)
            selected_mistakes.add(mistake.event_id)
            unused_correct.remove(best)
        self._selected_correct_event_ids = selected
        self._selected_mistake_event_ids = selected_mistakes

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for event in context.events:
            block = event.mistake
            is_mistake = block.get("is_mistake") if isinstance(block, dict) else None
            if (
                not is_mistake_question_event(event)
                or not isinstance(is_mistake, bool)
            ):
                continue
            media_overrun = (
                context.media_duration_sec is not None
                and event.end_sec > context.media_duration_sec
            )
            if (
                not media_overrun
                and not is_mistake
                and event.event_id not in self._selected_correct_event_ids
            ):
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": "balance_downsampled_correct",
                })
                continue
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                bindings={
                    "gold_answer": "mistake made" if is_mistake else "performed correctly",
                    "false_answer": "performed correctly" if is_mistake else "mistake made",
                    "false_outcome_phrase": "performed correctly" if is_mistake else "a mistake",
                    "gold_outcome_phrase": "a mistake" if is_mistake else "performed correctly",
                },
                main_score=(
                    media_overrun
                    or not is_mistake
                    or event.event_id in self._selected_mistake_event_ids
                ),
            )


def _execution_fulfilment_matches(
    events_by_video: Mapping[str, Sequence[EventRecord]],
    seed: int,
    media_durations: Mapping[str, float],
) -> tuple[set[str], set[str], set[str]]:
    """Match each defined-step mistake to a same-task, same-instruction negative.

    Shared by both C3 templates so `egooops_c3_fulfilment_taxonomy_v1` only
    covers the exact mistakes for which `egooops_c3_execution_fulfilment_v1`
    actually materializes a question, keeping the declared dependency edge
    ("taxonomy is asked only after establishing non-fulfilment") true in
    practice rather than merely declared.

    Returns `(matched_mistake_ids, matched_negative_ids, downsampled_candidate_ids)`.
    The third set is the correct events that shared a `(task_id,
    instruction.index)` key with at least one mistake but lost the tie-break
    to another correct occurrence of that same step — a genuine candidate
    pool, unlike the vast majority of correct events in the dataset whose
    instruction never had a matching mistake at all and are therefore simply
    out of scope for this probe, not "downsampled".
    """
    mistakes: list[EventRecord] = []
    correct_by_key: dict[tuple[str, int], list[EventRecord]] = defaultdict(list)
    for video_id, events in events_by_video.items():
        media_duration = media_durations.get(video_id)
        for event in events:
            if media_duration is not None and event.end_sec > media_duration:
                continue
            if is_defined_step_fulfilment_event(event):
                mistakes.append(event)
            elif is_execution_fulfilment_negative(event):
                key = execution_fulfilment_instruction_key(event)
                if key is not None:
                    correct_by_key[key].append(event)

    mistakes.sort(key=lambda event: stable_id(str(seed), event.event_id))
    matched_mistakes: set[str] = set()
    matched_negatives: set[str] = set()
    candidate_pool_ids: set[str] = set()
    for mistake in mistakes:
        key = execution_fulfilment_instruction_key(mistake)
        candidates = correct_by_key.get(key, [])
        candidate_pool_ids.update(event.event_id for event in candidates)
        remaining = [
            event for event in candidates if event.event_id not in matched_negatives
        ]
        if not remaining:
            continue
        mistake_duration = max(mistake.end_sec - mistake.start_sec, 0.0)
        match = min(
            remaining,
            key=lambda event: (
                event.video_id != mistake.video_id,
                abs(
                    math.log1p(max(event.end_sec - event.start_sec, 0.0))
                    - math.log1p(mistake_duration)
                ),
                stable_id(str(seed), mistake.event_id, event.event_id),
            ),
        )
        matched_mistakes.add(mistake.event_id)
        matched_negatives.add(match.event_id)
    downsampled_candidate_ids = candidate_pool_ids - matched_negatives
    return matched_mistakes, matched_negatives, downsampled_candidate_ids


class ExecutionMistakeFulfilmentTemplate(_DefinitionBackedTemplate):
    implementation = "execution_mistake_fulfilment"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._matched_mistake_ids: set[str] = set()
        self._matched_negative_ids: set[str] = set()
        self._downsampled_candidate_ids: set[str] = set()

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        (
            self._matched_mistake_ids,
            self._matched_negative_ids,
            self._downsampled_candidate_ids,
        ) = _execution_fulfilment_matches(events_by_video, seed, media_durations)

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        yes = "fulfils the standard procedure"
        no = "does not fulfil the standard procedure"
        for event in context.events:
            if is_defined_step_fulfilment_event(event):
                if event.event_id not in self._matched_mistake_ids:
                    context.omissions.append({
                        "template_id": self.template_id,
                        "video_id": context.video_id,
                        "event_ids": [event.event_id],
                        "reason": "no_same_instruction_negative",
                    })
                    continue
                fulfils = False
            elif event.event_id in self._matched_negative_ids:
                fulfils = True
            elif event.event_id in self._downsampled_candidate_ids:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": "not_selected_negative",
                })
                continue
            else:
                continue
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                bindings={
                    "gold_answer": yes if fulfils else no,
                    "false_answer": no if fulfils else yes,
                    "fulfilment_claim": (
                        "does not fulfil the standard procedure for this step"
                        if fulfils else "fulfils the standard procedure for this step"
                    ),
                    "gold_fulfilment_claim": (
                        "fulfils the standard procedure for this step"
                        if fulfils else "does not fulfil the standard procedure for this step"
                    ),
                },
            )


class ExecutionMistakeTaxonomyTemplate(_DefinitionBackedTemplate):
    implementation = "execution_mistake_taxonomy"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._matched_mistake_ids: set[str] = set()

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        self._matched_mistake_ids, _, _ = _execution_fulfilment_matches(
            events_by_video, seed, media_durations
        )

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for event in context.events:
            if not is_defined_step_fulfilment_event(event):
                continue
            if event.event_id not in self._matched_mistake_ids:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": "no_matching_fulfilment_question",
                })
                continue
            names = (event.mistake or {}).get("label_names") or []
            gold = names[0]
            false_class = next(
                item for item in EXECUTION_FULFILMENT_LABELS if item != gold
            )
            bindings = {
                **{
                    f"class_{index}": name
                    for index, name in enumerate(EXECUTION_FULFILMENT_LABELS)
                },
                "gold_class": gold,
                "false_class": false_class,
            }
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                bindings=bindings,
            )


class InstructionMembershipTemplate(_DefinitionBackedTemplate):
    implementation = "instruction_membership"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._main_score_event_ids: set[str] = set()

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        eligible: list[EventRecord] = []
        for video_id, events in events_by_video.items():
            media_duration = media_durations.get(video_id)
            eligible.extend(
                event
                for event in events
                if (event.instruction or {}).get("membership")
                in {"aligned", "unscheduled"}
                and (
                    media_duration is None
                    or event.end_sec <= media_duration
                )
            )
        unscheduled = [
            event for event in eligible
            if (event.instruction or {}).get("membership") == "unscheduled"
        ]
        unused_aligned = [
            event for event in eligible
            if (event.instruction or {}).get("membership") == "aligned"
        ]
        unscheduled.sort(
            key=lambda event: stable_id(str(seed), event.event_id)
        )
        selected: set[str] = set()
        for negative in unscheduled:
            candidates = [
                event for event in unused_aligned
                if event.task_id == negative.task_id
            ]
            if not candidates:
                continue
            negative_duration = max(
                negative.end_sec - negative.start_sec,
                0.0,
            )
            match = min(
                candidates,
                key=lambda event: (
                    event.video_id != negative.video_id,
                    abs(
                        math.log1p(max(event.end_sec - event.start_sec, 0.0))
                        - math.log1p(negative_duration)
                    ),
                    stable_id(str(seed), negative.event_id, event.event_id),
                ),
            )
            selected.update((negative.event_id, match.event_id))
            unused_aligned.remove(match)
        self._main_score_event_ids = selected

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for event in context.events:
            instruction = event.instruction
            raw_membership = (
                instruction.get("membership") if isinstance(instruction, dict) else None
            )
            if raw_membership not in {"aligned", "unscheduled"}:
                continue
            membership = raw_membership == "aligned"
            yes = "yes, it belongs to a predefined step"
            no = "no, it is not part of any predefined step"
            main_score = event.event_id in self._main_score_event_ids
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                bindings={
                    "gold_answer": yes if membership else no,
                    "false_answer": no if membership else yes,
                    "membership_claim": (
                        "does not belong to any predefined step"
                        if membership else "belongs to a predefined step"
                    ),
                    "gold_membership_claim": (
                        "belongs to a predefined step"
                        if membership else "does not belong to any predefined step"
                    ),
                },
                main_score=main_score,
                diagnostic_chain=not main_score,
            )


class ExpectedOrderInternalTemplate(_DefinitionBackedTemplate):
    implementation = "expected_order_internal"

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        # Internal gold input only; the draft forbids standalone questions.
        return ()


class ObservedOrderTemplate(_DefinitionBackedTemplate):
    implementation = "observed_order"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._reverse_query_by_pair: dict[tuple[str, str], bool] = {}

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        ordered_pairs: list[tuple[str, EventRecord, EventRecord, bool]] = []
        for video_id, events in events_by_video.items():
            media_duration = media_durations.get(video_id)
            valid_events = [
                event for event in events
                if media_duration is None or event.end_sec <= media_duration
            ]
            for first, second, observed_matches_expected in _unique_order_pairs(
                valid_events
            ):
                ordered_pairs.append((
                    stable_id(
                        str(seed), video_id, first.event_id, second.event_id
                    ),
                    first,
                    second,
                    observed_matches_expected,
                ))
        ordered_pairs.sort(key=lambda item: item[0])
        offset = seed % 2
        self._reverse_query_by_pair = {
            (first.event_id, second.event_id): (
                observed_matches_expected != ((index + offset) % 2 == 0)
            )
            for index, (_, first, second, observed_matches_expected)
            in enumerate(ordered_pairs)
        }

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for first, second, observed_matches_expected in _unique_order_pairs(
            context.events
        ):
            reverse_query = self._reverse_query_by_pair.get(
                (first.event_id, second.event_id),
                False,
            )
            query_first, query_second = (
                (second, first) if reverse_query else (first, second)
            )
            query_is_true = (
                not observed_matches_expected
                if reverse_query
                else observed_matches_expected
            )
            gold = "yes" if query_is_true else "no"
            yield self._seed(
                context,
                event_ids=[first.event_id, second.event_id],
                evidence_ids=first.evidence_ids + second.evidence_ids,
                bindings={
                    "first_label": _step(query_first),
                    "second_label": _step(query_second),
                    "gold_answer": gold,
                    "false_answer": "no" if gold == "yes" else "yes",
                    "false_order_claim": (
                        f'In this video, "{_step(query_second)}" occurred before '
                        f'"{_step(query_first)}".'
                        if query_is_true
                        else f'In this video, "{_step(query_first)}" occurred before '
                        f'"{_step(query_second)}".'
                    ),
                    "gold_order_claim": (
                        f'In this video, "{_step(query_first)}" occurred before '
                        f'"{_step(query_second)}".'
                        if query_is_true
                        else f'In this video, "{_step(query_second)}" occurred before '
                        f'"{_step(query_first)}".'
                    ),
                },
            )


class WindowOrderConsistencyTemplate(_DefinitionBackedTemplate):
    """Order deviation over three-segment observed windows (question type D).

    Reads a sliding window of three consecutive segments back against the
    task's procedural text. Working on windows rather than on pairs of uniquely
    named steps is what lets this template keep the pause-and-resume videos,
    every one of which the pairwise questions have to drop. See
    docs/EgoOops_Order_Window_Design.md.
    """

    implementation = "window_order_consistency"

    def __init__(self, definition: QuestionTemplateDefinition):
        super().__init__(definition)
        self._main_score_window_ids: set[str] = set()

    @staticmethod
    def _match_rank(
        anchor: ObservedWindow,
        candidate: ObservedWindow,
        *,
        seed: int,
    ) -> tuple[bool, bool, float, str]:
        return (
            candidate.video_id != anchor.video_id,
            candidate.task_id != anchor.task_id,
            abs(
                math.log1p(candidate.clip_seconds)
                - math.log1p(anchor.clip_seconds)
            ),
            stable_id(
                "window_order_match",
                seed,
                anchor.window_id,
                candidate.window_id,
            ),
        )

    def _eligible_windows(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        media_durations: Mapping[str, float],
    ) -> list[ObservedWindow]:
        windows: list[ObservedWindow] = []
        for video_id, events in events_by_video.items():
            media_duration = media_durations.get(video_id)
            usable = [
                event
                for event in events
                if media_duration is None or event.end_sec <= media_duration
            ]
            windows.extend(
                window
                for window in derive_observed_windows(
                    usable, instruction_set=video_instruction_set(usable)
                )
                if window.clip_seconds <= WINDOW_MAX_CLIP_SEC
            )
        return windows

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        windows = self._eligible_windows(events_by_video, media_durations)
        deviations = [window for window in windows if window.is_order_deviation]
        consistent = [window for window in windows if not window.is_order_deviation]
        if not deviations or not consistent:
            self._main_score_window_ids = set()
            return

        # Every eligible deviation window is main-scored. Overlapping windows
        # are kept on purpose: when several of them witness one interruption
        # they show different intervals and framings, so disagreement between
        # them is a robustness signal rather than redundancy.
        selected = {window.window_id for window in deviations}

        # Pair each with an unused consistent window so the cell stays balanced.
        unused = list(consistent)
        for anchor in sorted(
            deviations,
            key=lambda item: stable_id("window_order_anchor", seed, item.window_id),
        ):
            if not unused:
                break
            match = min(
                unused,
                key=lambda candidate: self._match_rank(anchor, candidate, seed=seed),
            )
            selected.add(match.window_id)
            unused.remove(match)
        self._main_score_window_ids = selected

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        events = list(context.events)
        windows = derive_observed_windows(
            events, instruction_set=video_instruction_set(events)
        )
        for window in windows:
            if window.clip_seconds > WINDOW_MAX_CLIP_SEC:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id for event in window.events],
                    "reason": "window_clip_exceeds_max_seconds",
                })
                continue
            gold = "not consistent" if window.is_order_deviation else "consistent"
            false_answer = "consistent" if window.is_order_deviation else "not consistent"
            main_score = window.window_id in self._main_score_window_ids
            yield self._seed(
                context,
                event_ids=[event.event_id for event in window.events],
                evidence_ids=[
                    evidence_id
                    for event in window.events
                    for evidence_id in event.evidence_ids
                ],
                bindings={
                    "gold_answer": gold,
                    "false_answer": false_answer,
                    "false_consistency_phrase": false_answer,
                    "gold_consistency_phrase": gold,
                },
                reference_clip_spans=window_clip_spans(window.events),
                main_score=main_score,
                diagnostic_chain=not main_score,
            )


class WindowActionSequenceTemplate(_DefinitionBackedTemplate):
    """Observed ordering of the three actions in one window.

    Shares its windows and its clip spans verbatim with
    :class:`WindowOrderConsistencyTemplate`: the model first states the order it
    sees, then judges whether that order follows the procedure. The documented
    procedure is deliberately kept out of the authoritative spec -- two thirds
    of the gold sequences happen to be the documented order, so handing the
    procedure over would make the question answerable without watching. The
    option set carries no giveaway either: see
    :func:`window_sequence_options` for why the distractors are rotations.
    """

    implementation = "window_action_sequence"

    def prepare(
        self,
        events_by_video: Mapping[str, Sequence[EventRecord]],
        *,
        seed: int,
        media_durations: Mapping[str, float],
    ) -> None:
        # Options are fully determined by the window itself; nothing to balance
        # across videos.
        return None

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        events = [
            event
            for event in context.events
            if context.media_duration_sec is None
            or event.end_sec <= context.media_duration_sec
        ]
        windows = derive_observed_windows(
            events, instruction_set=video_instruction_set(events)
        )
        for window in windows:
            labels = window_action_labels(window)
            if labels is None:
                continue
            if window.clip_seconds > WINDOW_MAX_CLIP_SEC:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id for event in window.events],
                    "reason": "window_clip_exceeds_max_seconds",
                })
                continue
            options = window_sequence_options(labels)
            if options is None:
                continue
            gold, false_answer, _ = options
            ordered = sorted(
                options,
                key=lambda option: stable_id(
                    "window_sequence_option", window.window_id, option
                ),
            )
            yield self._seed(
                context,
                event_ids=[event.event_id for event in window.events],
                evidence_ids=[
                    evidence_id
                    for event in window.events
                    for evidence_id in event.evidence_ids
                ],
                bindings={
                    "order_0": ordered[0],
                    "order_1": ordered[1],
                    "order_2": ordered[2],
                    "gold_answer": gold,
                    "false_answer": false_answer,
                    "gold_order_claim": (
                        f"In this clip the actions were performed in this order: "
                        f"{gold}."
                    ),
                    "false_order_claim": (
                        f"In this clip the actions were performed in this order: "
                        f"{false_answer}."
                    ),
                },
                reference_clip_spans=window_clip_spans(window.events),
            )


class TemporalLocalizationTemplate(_DefinitionBackedTemplate):
    """Ask when a named step happens, inside a randomly placed 24 s clip."""

    implementation = "temporal_localization"

    def generate(self, context: TemplateContext) -> Iterable[QuestionSeed]:
        for event in context.events:
            label = _step(event)
            if label is None:
                continue
            clip, reason = build_localization_clip_span(
                event,
                context.media_duration_sec,
                rng=placement_rng(context.video_id, event.event_id),
            )
            if clip is None:
                context.omissions.append({
                    "template_id": self.template_id,
                    "video_id": context.video_id,
                    "event_ids": [event.event_id],
                    "reason": reason,
                })
                continue
            yield self._seed(
                context,
                event_ids=[event.event_id],
                evidence_ids=event.evidence_ids,
                reference_clip_spans={event.event_id: clip.span},
                gold_interval=clip.gold_interval,
                bindings={
                    "step_label": label,
                    "gold_boundary_claim": boundary_claim(
                        label, clip.gold_interval
                    ),
                    "false_boundary_claim": boundary_claim(
                        label, misleading_interval(clip.gold_interval)
                    ),
                },
            )


EGOOOPS_QUESTION_TEMPLATES = (
    StepExistenceTemplate,
    DurationValueTemplate,
    DurationCompareTemplate,
    CorrectOrMistakeTemplate,
    ExecutionMistakeFulfilmentTemplate,
    ExecutionMistakeTaxonomyTemplate,
    InstructionMembershipTemplate,
    ExpectedOrderInternalTemplate,
    ObservedOrderTemplate,
    WindowActionSequenceTemplate,
    WindowOrderConsistencyTemplate,
    TemporalLocalizationTemplate,
)

_IMPLEMENTATION_TYPES = {
    template_type.implementation: template_type for template_type in EGOOOPS_QUESTION_TEMPLATES
}

_IMPLEMENTATION_BINDINGS = {
    "step_existence": {
        "action_0", "action_1", "action_2", "gold_answer", "false_answer",
        "false_action_claim", "gold_action_claim",
    },
    "duration_value": {"gold_answer", "false_answer"},
    "duration_compare": {
        "first_label", "second_label", "gold_answer", "false_answer", "false_claim",
        "gold_claim",
    },
    "correct_or_mistake": {
        "gold_answer", "false_answer", "false_outcome_phrase", "gold_outcome_phrase",
    },
    "execution_mistake_fulfilment": {
        "gold_answer", "false_answer", "fulfilment_claim", "gold_fulfilment_claim",
    },
    "execution_mistake_taxonomy": {
        "class_0", "class_1", "class_2", "gold_class", "false_class",
    },
    "instruction_membership": {
        "gold_answer", "false_answer", "membership_claim", "gold_membership_claim"
    },
    "expected_order_internal": {"first_label", "second_label"},
    "observed_order": {
        "first_label", "second_label", "gold_answer", "false_answer", "false_order_claim",
        "gold_order_claim",
    },
    "window_action_sequence": {
        "order_0", "order_1", "order_2", "gold_answer", "false_answer",
        "gold_order_claim", "false_order_claim",
    },
    "window_order_consistency": {
        "gold_answer", "false_answer", "false_consistency_phrase", "gold_consistency_phrase"
    },
    "temporal_localization": {
        "step_label", "gold_boundary_claim", "false_boundary_claim",
    },
}


_SEMANTIC_SOURCE_FIELDS = {
    "step_existence": ["instruction.index", "instruction.text", "instruction.membership"],
    "duration_value": ["event.start_sec", "event.end_sec", "instruction.text"],
    "duration_compare": ["event.start_sec", "event.end_sec", "instruction.text"],
    "correct_or_mistake": [
        "mistake.is_mistake", "mistake.is_correct", "mistake.label_names",
    ],
    "execution_mistake_fulfilment": [
        "instruction.index", "instruction.membership", "mistake.label_names",
        "mistake.is_correct",
    ],
    "execution_mistake_taxonomy": ["instruction.membership", "mistake.label_names"],
    "instruction_membership": ["instruction.index", "instruction.membership"],
    "expected_order_internal": ["instruction.index", "instruction.text"],
    "observed_order": ["event.start_sec", "event.end_sec", "instruction.text"],
    "window_action_sequence": [
        "event.start_sec", "event.end_sec", "instruction.index", "instruction.text",
    ],
    "window_order_consistency": [
        "event.start_sec", "event.end_sec", "instruction.index",
        "instruction.membership",
    ],
    "temporal_localization": ["event.start_sec", "event.end_sec", "instruction.text"],
}

_BALANCE_MODES = {
    "step_existence": "natural_reported",
    "duration_value": "natural_reported",
    "duration_compare": "natural_reported",
    "correct_or_mistake": "balanced",
    "execution_mistake_fulfilment": "balanced_main",
    "execution_mistake_taxonomy": "natural_reported",
    "instruction_membership": "balanced_main",
    "expected_order_internal": "natural_reported",
    "observed_order": "balanced",
    "window_action_sequence": "natural_reported",
    "window_order_consistency": "balanced_main",
    "temporal_localization": "definition_single_class",
}

_BALANCED_ANSWER_CLASSES = {
    "correct_or_mistake": ["performed correctly", "mistake made"],
    "execution_mistake_fulfilment": [
        "fulfils the standard procedure",
        "does not fulfil the standard procedure",
    ],
    "instruction_membership": [
        "yes, it belongs to a predefined step",
        "no, it is not part of any predefined step",
    ],
    "observed_order": ["yes", "no"],
    "window_order_consistency": ["consistent", "not consistent"],
}


# Templates whose answer is a clip-relative [start, end] pair rather than one
# of a fixed option set. They carry no options, so the option-shaped clauses of
# the admission contract are replaced rather than filled in.
_INTERVAL_IMPLEMENTATIONS = {"temporal_localization"}


def egooops_admission_policy(implementation: str) -> dict[str, Any]:
    """Return the frozen, dataset-owned admission contract for one template."""
    if implementation not in _SEMANTIC_SOURCE_FIELDS:
        return {}
    if implementation in _INTERVAL_IMPLEMENTATIONS:
        return _interval_admission_policy(implementation)
    return {
        "policy_version": "egooops_admission_policy_v2",
        "semantic_validity": {
            "allowed_source_fields": _SEMANTIC_SOURCE_FIELDS[implementation],
            "gold_is_deterministic": True,
        },
        "distractor_quality": {
            "option_slot": implementation,
            "option_policy": "rendered_template_set",
            "mutually_exclusive": True,
        },
        "structural_leakage": {
            "model_visible_fields": ["question", "options", "authoritative_spec"],
            "forbidden_visible_fields": [
                "gold_answer", "caption", "label_indices", "label_names",
                "is_correct", "is_mistake", "template_id", "perturbed_slot",
            ],
            "requires_visual_predicate": implementation != "expected_order_internal",
            "possible_visual_answers": 1 if implementation == "expected_order_internal" else 2,
        },
        "balance_duplication": {
            "answer_class_policy": _BALANCE_MODES[implementation],
            "balanced_answer_classes": _BALANCED_ANSWER_CLASSES.get(implementation, []),
            "option_position_max_spread": 1,
            "separate_main_and_diagnostic": True,
        },
    }


def _interval_admission_policy(implementation: str) -> dict[str, Any]:
    return {
        "policy_version": "egooops_admission_policy_v2",
        "semantic_validity": {
            "allowed_source_fields": _SEMANTIC_SOURCE_FIELDS[implementation],
            "gold_is_deterministic": True,
        },
        "distractor_quality": {
            "option_slot": implementation,
            "option_policy": "no_options_interval_answer",
            "mutually_exclusive": False,
        },
        "structural_leakage": {
            "model_visible_fields": ["question", "authoritative_spec"],
            "forbidden_visible_fields": [
                "gold_interval", "gold_answer", "caption", "label_indices",
                "label_names", "is_correct", "is_mistake", "template_id",
                "perturbed_slot",
            ],
            "requires_visual_predicate": True,
            # A continuous answer admits far more than two visual outcomes; 2 is
            # the contract's floor for "the visual state can change the answer".
            "possible_visual_answers": 2,
        },
        "balance_duplication": {
            "answer_class_policy": "definition_single_class",
            "balanced_answer_classes": [],
            "option_position_max_spread": 0,
            "separate_main_and_diagnostic": True,
        },
    }


def _with_admission_policy(
    definition: QuestionTemplateDefinition,
) -> QuestionTemplateDefinition:
    if definition.admission_policy:
        return definition
    value = definition.to_dict()
    value["admission_policy"] = egooops_admission_policy(definition.implementation)
    return QuestionTemplateDefinition.from_dict(value)


def _validate_definitions(
    definitions: Sequence[QuestionTemplateDefinition],
) -> tuple[QuestionTemplateDefinition, ...]:
    definitions = tuple(_with_admission_policy(item) for item in definitions)
    template_ids: list[str] = []
    implementations: list[str] = []
    for definition in definitions:
        definition.validate()
        if definition.dataset != "egooops":
            raise ValueError(f"question template dataset must be egooops: {definition.template_id}")
        if definition.implementation not in _IMPLEMENTATION_TYPES:
            raise ValueError(f"unknown question template implementation: {definition.implementation}")
        if (
            definition.implementation == "duration_value"
            and len(definition.option_templates)
            != DURATION_BIN_COUNT + (1 if definition.hedge_option_template else 0)
        ):
            raise ValueError(
                f"duration_value requires {DURATION_BIN_COUNT} ordered options "
                "plus an optional hedge option"
            )
        allowed = _IMPLEMENTATION_BINDINGS[definition.implementation] | {"dataset", "video_id"}
        templated_values = [
            definition.question_template,
            definition.option_templates,
            definition.gold_answer_template,
            definition.false_answer_template,
            definition.false_claim_template,
            definition.gold_claim_template,
            definition.hedge_option_template,
            definition.authoritative_spec,
        ]
        unknown = set().union(*(_placeholders(value) for value in templated_values)) - allowed
        if unknown:
            raise ValueError(
                f"unknown placeholder for {definition.template_id}: {sorted(unknown)[0]}"
            )
        template_ids.append(definition.template_id)
        implementations.append(definition.implementation)
    if len(template_ids) != len(set(template_ids)):
        raise ValueError("duplicate question template ID")
    if len(implementations) != len(set(implementations)):
        raise ValueError("duplicate question template implementation")
    missing = set(_IMPLEMENTATION_TYPES) - set(implementations)
    if missing:
        raise ValueError(f"missing question template implementation: {sorted(missing)[0]}")
    return definitions


def load_question_template_definitions(
    path: str | Path = QUESTION_TEMPLATE_CONFIG_PATH,
) -> tuple[QuestionTemplateDefinition, ...]:
    raw = read_json(path)
    if not isinstance(raw, list):
        raise ValueError("question_templates.json must contain an array")
    return _validate_definitions(
        tuple(QuestionTemplateDefinition.from_dict(value) for value in raw)
    )


def build_question_templates(
    definitions: Sequence[QuestionTemplateDefinition] | None = None,
) -> tuple[QuestionTemplate, ...]:
    definitions = (
        _validate_definitions(definitions)
        if definitions is not None
        else load_question_template_definitions()
    )
    return tuple(_IMPLEMENTATION_TYPES[item.implementation](item) for item in definitions)

"""Admission-gate runners for candidate question artifacts."""

from __future__ import annotations

import copy
import hashlib
import math
from collections import Counter, defaultdict
from pathlib import Path
from types import MappingProxyType
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from egoproof.adapters.egooops.templates import (
    ANOTHER_VISIBLE_ACTION,
    CAN_NOT_DETERMINE,
    MIN_ORDER_PAIR_SEGMENT_GAP,
    build_duration_clip_span,
    build_window_clip_span,
    duration_comparison_relation,
    execution_fulfilment_instruction_key,
    is_defined_step_fulfilment_event,
    is_execution_fulfilment_negative,
    is_mistake_question_event,
    segment_positions,
    window_action_labels,
    window_sequence_options,
)
from egoproof.adapters.egooops.localization import (
    boundary_claim,
    build_localization_clip_span,
    misleading_interval,
    placement_rng,
)
from egoproof.adapters.egooops.order_windows import (
    WINDOW_SIZE,
    derive_observed_windows,
    video_instruction_set,
)
from egoproof.adapters.egooops.prompt_context import (
    EXECUTION_FULFILMENT_LABELS,
    build_authoritative_spec,
    validate_prompt_context,
)
from egoproof.io import (
    atomic_write_json,
    atomic_write_jsonl,
    content_hash,
    read_json,
    read_jsonl,
)
from egoproof.models import (
    DatasetManifest,
    EventRecord,
    QuestionRecord,
    QuestionTemplateDefinition,
)


GATE_SCHEMA_VERSION = "2.0"
PREFLIGHT_POLICY_VERSION = "egooops_preflight_v2"
ADMISSION_POLICY_VERSION = "egooops_whitepaper_acde_v2"
PREFLIGHT_CHECK_IDS = (
    "identity",
    "options",
    "evidence",
    "clip",
    "authoritative_spec",
    "dependencies",
    "template_gold",
)


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _question_content(question: QuestionRecord) -> dict[str, Any]:
    value = question.to_dict()
    value.pop("gate_record", None)
    return value


def _candidate_content_hash(questions: Sequence[QuestionRecord]) -> str:
    return content_hash([_question_content(question) for question in questions])


def _media_durations(artifact_dir: Path) -> dict[str, float]:
    path = artifact_dir / "converter_audit_report.json"
    if not path.exists():
        return {}
    audit = read_json(path)
    media_check = audit.get("checks", {}).get("media_duration", {})
    measured = media_check.get("measured", {}) if isinstance(media_check, dict) else {}
    output: dict[str, float] = {}
    if not isinstance(measured, dict):
        return output
    for video_id, values in measured.items():
        duration = values.get("media_duration") if isinstance(values, dict) else None
        if (
            isinstance(duration, (int, float))
            and not isinstance(duration, bool)
            and math.isfinite(duration)
            and duration > 0
        ):
            output[str(video_id)] = float(duration)
    return output


def _load_prompt_context(artifact_dir: Path) -> dict[str, Any]:
    path = artifact_dir / "prompt_context.json"
    if not path.exists():
        raise ValueError("EgoOops gates require prompt_context.json")
    value = read_json(path)
    validate_prompt_context(value)
    return value


def _render(value: Any, bindings: Mapping[str, Any]) -> Any:
    if isinstance(value, str):
        return value.format_map(bindings)
    if isinstance(value, list):
        return [_render(item, bindings) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, bindings) for key, item in value.items()}
    return value


def _event_step(event: EventRecord) -> str | None:
    instruction = event.instruction
    if not isinstance(instruction, dict):
        return None
    text = instruction.get("text")
    if instruction.get("membership") != "aligned":
        return None
    return text if isinstance(text, str) and text else None


def _event_instruction_index(event: EventRecord) -> int | None:
    instruction = event.instruction
    value = instruction.get("index") if isinstance(instruction, dict) else None
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _has_fulfilment_counterpart(
    event: EventRecord,
    events_by_video: Mapping[str, Sequence[EventRecord]],
    is_deviation: bool,
) -> bool:
    """Return whether the same step is witnessed from the opposite side too.

    The C3 fulfilment probe only asks about a deviation once it can be set
    against a correct execution of the very same instruction, and vice versa.
    Generation searches the events left after the media-duration filter, this
    check searches all of them, so the set of instructions found here is a
    superset of the one generation matched on: the check can only ever be more
    permissive than generation, never reject a question generation admitted.
    """
    key = execution_fulfilment_instruction_key(event)
    if key is None:
        return False
    wanted = is_execution_fulfilment_negative if is_deviation else (
        is_defined_step_fulfilment_event
    )
    return any(
        wanted(candidate)
        and execution_fulfilment_instruction_key(candidate) == key
        for events in events_by_video.values()
        for candidate in events
    )


def _duration_bin_index(duration_sec: float) -> int:
    duration = round(duration_sec, 9)
    for index, upper in enumerate((5.0, 10.0, 20.0, 40.0, 80.0)):
        if duration < upper:
            return index
    return 5


def _check(
    check_id: str,
    status: str,
    reason_codes: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "reason_codes": sorted(set(reason_codes)),
        "status": status,
    }


def _status(checks: Sequence[dict[str, Any]]) -> str:
    statuses = {check["status"] for check in checks}
    if "fail" in statuses:
        return "fail"
    if "pending" in statuses:
        return "pending"
    return "pass"


def _localization_expectation(
    question: QuestionRecord,
    event: EventRecord,
    media_duration: float | None,
) -> tuple[list[float] | None, list[str]]:
    """Re-derive the expected clip-relative gold interval for one placement.

    With the source duration at hand the whole random placement is replayed and
    compared. Without it the feasible offset range is unknown, so only the part
    that the stored span already determines is checked: the gold interval must
    be the annotated segment expressed in clip coordinates.
    """
    span = question.reference_clip_spans.get(event.event_id)
    if not isinstance(span, list) or len(span) != 2:
        return None, ["localization_missing_clip_span"]
    expected_interval = [
        round(event.start_sec - span[0], 6),
        round(event.end_sec - span[0], 6),
    ]
    if question.gold_interval != expected_interval:
        return None, ["localization_gold_interval_mismatch"]
    if media_duration is None:
        return expected_interval, []
    clip, clip_reason = build_localization_clip_span(
        event,
        media_duration,
        rng=placement_rng(question.video_id, event.event_id),
    )
    if clip is None:
        return None, [f"localization_{clip_reason}"]
    if clip.span != span:
        return None, ["localization_clip_placement_mismatch"]
    return list(clip.gold_interval), []


def _template_expectation(
    question: QuestionRecord,
    definition: QuestionTemplateDefinition,
    event_index: Mapping[str, EventRecord],
    events_by_video: Mapping[str, Sequence[EventRecord]],
    prompt_context: Mapping[str, Any],
    media_durations: Mapping[str, float] = MappingProxyType({}),
) -> tuple[dict[str, Any] | None, list[str]]:
    events = [event_index[event_id] for event_id in question.event_ids]
    implementation = definition.implementation
    reasons: list[str] = []
    bindings: dict[str, Any] = {
        "dataset": question.dataset,
        "video_id": question.video_id,
    }
    gold: str | None = None

    if implementation == "step_existence":
        if len(events) != 1:
            reasons.append("step_existence_requires_one_event")
        else:
            event = events[0]
            membership = (event.instruction or {}).get("membership")
            actual_label = _event_step(event)
            procedures = prompt_context.get("procedures", {})
            procedure = procedures.get(event.task_id, []) if isinstance(
                procedures, Mapping
            ) else []
            task_pool = {
                step.get("text") for step in procedure
                if isinstance(step, Mapping) and isinstance(step.get("text"), str)
            }
            if membership not in {"aligned", "unscheduled"}:
                reasons.append("step_existence_requires_resolved_membership")
            elif len(question.options) != 5:
                reasons.append("step_existence_requires_five_options")
            elif question.options.count(CAN_NOT_DETERMINE) != 1:
                reasons.append("step_existence_requires_can_not_determine_option")
            elif question.options.count(ANOTHER_VISIBLE_ACTION) != 1:
                reasons.append(
                    "step_existence_requires_another_visible_action_option"
                )
            else:
                action_options = [
                    option for option in question.options
                    if option not in {CAN_NOT_DETERMINE, ANOTHER_VISIBLE_ACTION}
                ]
                if len(action_options) != 3 or any(
                    option not in task_pool for option in action_options
                ):
                    reasons.append("step_existence_requires_same_task_options")
                elif membership == "aligned" and (
                    actual_label is None
                    or action_options.count(actual_label) != 1
                ):
                    reasons.append("step_existence_missing_aligned_action")
                elif membership == "unscheduled" and actual_label is not None:
                    reasons.append("step_existence_unscheduled_has_instruction")
                else:
                    gold = (
                        actual_label
                        if membership == "aligned"
                        else ANOTHER_VISIBLE_ACTION
                    )
                    false_answer = next(
                        option for option in action_options
                        if option != gold
                    )
                    bindings.update({
                        **{
                            f"action_{index}": option
                            for index, option in enumerate(action_options)
                        },
                        "gold_answer": gold,
                        "false_answer": false_answer,
                        "false_action_claim": "",
                    })
    elif implementation == "duration_value":
        if len(events) != 1 or _event_step(events[0]) is None:
            reasons.append("duration_value_requires_one_aligned_event")
        else:
            duration = events[0].end_sec - events[0].start_sec
            options = list(definition.option_templates)
            gold = options[_duration_bin_index(duration)]
            bindings.update({"gold_answer": gold, "false_answer": gold})
    elif implementation == "duration_compare":
        if len(events) != 2 or any(_event_step(event) is None for event in events):
            reasons.append("duration_compare_requires_two_aligned_events")
        else:
            gold = duration_comparison_relation(
                events[0].end_sec - events[0].start_sec,
                events[1].end_sec - events[1].start_sec,
            )
            bindings.update({
                "first_label": _event_step(events[0]),
                "second_label": _event_step(events[1]),
                "gold_answer": gold,
                "false_answer": gold,
                "false_claim": "",
            })
    elif implementation == "correct_or_mistake":
        block = events[0].mistake if len(events) == 1 else None
        is_mistake = block.get("is_mistake") if isinstance(block, dict) else None
        if (
            len(events) != 1
            or not is_mistake_question_event(events[0])
            or not isinstance(is_mistake, bool)
        ):
            reasons.append("correctness_requires_one_eligible_labeled_event")
        else:
            gold = "mistake made" if is_mistake else "performed correctly"
            false = "performed correctly" if is_mistake else "mistake made"
            bindings.update({
                "gold_answer": gold,
                "false_answer": false,
                "false_outcome_phrase": (
                    "performed correctly" if is_mistake else "a mistake"
                ),
            })
    elif implementation == "instruction_membership":
        membership = (
            (events[0].instruction or {}).get("membership")
            if len(events) == 1 else None
        )
        if membership not in {"aligned", "unscheduled"}:
            reasons.append("membership_requires_resolved_membership")
        else:
            yes = "yes, it belongs to a predefined step"
            no = "no, it is not part of any predefined step"
            gold = yes if membership == "aligned" else no
            bindings.update({
                "gold_answer": gold,
                "false_answer": no if membership == "aligned" else yes,
                "membership_claim": (
                    "does not belong to any predefined step"
                    if membership == "aligned"
                    else "belongs to a predefined step"
                ),
            })
    elif implementation == "execution_mistake_fulfilment":
        yes = "fulfils the standard procedure"
        no = "does not fulfil the standard procedure"
        event = events[0] if len(events) == 1 else None
        is_deviation = event is not None and is_defined_step_fulfilment_event(event)
        is_negative = event is not None and is_execution_fulfilment_negative(event)
        if event is None or not (is_deviation or is_negative):
            reasons.append("fulfilment_requires_one_matched_execution_event")
        elif not _has_fulfilment_counterpart(event, events_by_video, is_deviation):
            reasons.append("fulfilment_missing_same_instruction_counterpart")
        else:
            fulfils = is_negative
            gold = yes if fulfils else no
            bindings.update({
                "gold_answer": gold,
                "false_answer": no if fulfils else yes,
                "fulfilment_claim": (
                    "does not fulfil the standard procedure for this step"
                    if fulfils
                    else "fulfils the standard procedure for this step"
                ),
                "gold_fulfilment_claim": (
                    "fulfils the standard procedure for this step"
                    if fulfils
                    else "does not fulfil the standard procedure for this step"
                ),
            })
    elif implementation == "execution_mistake_taxonomy":
        if len(events) != 1 or not is_defined_step_fulfilment_event(events[0]):
            reasons.append("taxonomy_requires_one_defined_step_mistake_event")
        else:
            gold = (events[0].mistake or {})["label_names"][0]
            bindings.update({
                **{
                    f"class_{index}": name
                    for index, name in enumerate(EXECUTION_FULFILMENT_LABELS)
                },
                "gold_class": gold,
                "false_class": next(
                    name for name in EXECUTION_FULFILMENT_LABELS if name != gold
                ),
            })
    elif implementation == "observed_order":
        indices = [_event_instruction_index(event) for event in events]
        positions = segment_positions(events_by_video.get(question.video_id, ()))
        gap = (
            abs(positions[events[0].event_id] - positions[events[1].event_id])
            if len(events) == 2
            and all(event.event_id in positions for event in events)
            else None
        )
        if (
            len(events) != 2
            or any(_event_step(event) is None for event in events)
            or any(index is None for index in indices)
            or indices[0] >= indices[1]
        ):
            reasons.append("order_requires_two_unique_expected_order_events")
        elif gap is None or gap < MIN_ORDER_PAIR_SEGMENT_GAP:
            # Neighbouring segments are the window questions' territory.
            reasons.append("order_pair_below_min_segment_gap")
        elif events[0].end_sec <= events[1].start_sec:
            observed_matches = True
        elif events[1].end_sec <= events[0].start_sec:
            observed_matches = False
        else:
            reasons.append("order_events_overlap")
            observed_matches = None
        if not reasons:
            first_label = _event_step(events[0])
            second_label = _event_step(events[1])
            canonical_question = _render(
                definition.question_template,
                {
                    **bindings,
                    "first_label": first_label,
                    "second_label": second_label,
                },
            )
            reverse_question = _render(
                definition.question_template,
                {
                    **bindings,
                    "first_label": second_label,
                    "second_label": first_label,
                },
            )
            if question.question == canonical_question:
                query_matches_observed = observed_matches
                query_first, query_second = first_label, second_label
            elif question.question == reverse_question:
                query_matches_observed = not observed_matches
                query_first, query_second = second_label, first_label
            else:
                reasons.append("observed_order_question_mismatch")
                query_matches_observed = None
                query_first, query_second = first_label, second_label
            gold = (
                "yes" if query_matches_observed else "no"
                if query_matches_observed is not None else None
            )
            bindings.update({
                "first_label": query_first,
                "second_label": query_second,
                "gold_answer": gold,
                "false_answer": "no" if gold == "yes" else "yes",
                "false_order_claim": "",
            })
    elif implementation == "window_action_sequence":
        if len(events) != WINDOW_SIZE:
            reasons.append("window_sequence_requires_three_events")
        else:
            video_events = events_by_video[question.video_id]
            wanted = set(question.event_ids)
            match = next(
                (
                    window
                    for window in derive_observed_windows(
                        video_events,
                        instruction_set=video_instruction_set(video_events),
                    )
                    if {event.event_id for event in window.events} == wanted
                ),
                None,
            )
            labels = None if match is None else window_action_labels(match)
            options = (
                None
                if labels is None
                else window_sequence_options(labels)
            )
            if match is None:
                reasons.append("window_sequence_window_not_found")
            elif options is None:
                reasons.append("window_sequence_options_unavailable")
            elif set(options) != {
                option for option in question.options if option != question.hedge_option
            }:
                reasons.append("window_sequence_option_mismatch")
            else:
                gold = options[0]
                bindings.update({
                    **{
                        f"order_{index}": option
                        for index, option in enumerate(options)
                    },
                    "gold_answer": gold,
                    "false_answer": options[1],
                    "false_order_claim": "",
                })
    elif implementation == "window_order_consistency":
        if len(events) != WINDOW_SIZE:
            reasons.append("window_order_requires_three_events")
        else:
            video_events = events_by_video[question.video_id]
            # The window is identified by its event set; re-derive it from the
            # whole video so the global existence check sees every segment.
            wanted = set(question.event_ids)
            match = next(
                (
                    window
                    for window in derive_observed_windows(
                        video_events,
                        instruction_set=video_instruction_set(video_events),
                    )
                    if {event.event_id for event in window.events} == wanted
                ),
                None,
            )
            if match is None:
                reasons.append("window_order_window_not_found")
            else:
                gold = "not consistent" if match.is_order_deviation else "consistent"
                bindings.update({
                    "gold_answer": gold,
                    "false_answer": (
                        "consistent" if match.is_order_deviation else "not consistent"
                    ),
                    "false_consistency_phrase": "",
                })
    elif implementation == "temporal_localization":
        if len(events) != 1 or _event_step(events[0]) is None:
            reasons.append("localization_requires_one_aligned_event")
        else:
            event = events[0]
            label = _event_step(event)
            span = question.reference_clip_spans.get(event.event_id)
            gold_interval, placement_reasons = _localization_expectation(
                question,
                event,
                media_durations.get(question.video_id),
            )
            reasons.extend(placement_reasons)
            if gold_interval is not None:
                gold = ""
                bindings.update({
                    "step_label": label,
                    "gold_boundary_claim": boundary_claim(label, gold_interval),
                    "false_boundary_claim": boundary_claim(
                        label, misleading_interval(gold_interval)
                    ),
                })
    else:
        reasons.append("unsupported_template_implementation")

    if reasons or gold is None:
        return None, reasons
    try:
        authoritative_spec = build_authoritative_spec(
            implementation,
            events[0].task_id,
            events,
            prompt_context,
            question.reference_clip_spans,
        )
    except (KeyError, TypeError, ValueError) as exc:
        return None, [f"authoritative_background_invalid:{exc}"]
    return {
        "authoritative_spec": authoritative_spec,
        "gold_answer": gold,
        "options": _render(definition.option_templates, bindings),
        "question": _render(definition.question_template, bindings),
    }, []


def evaluate_preflight_question(
    question: QuestionRecord,
    *,
    event_index: Mapping[str, EventRecord],
    question_index: Mapping[str, QuestionRecord],
    template_index: Mapping[str, QuestionTemplateDefinition],
    events_by_video: Mapping[str, Sequence[EventRecord]],
    media_durations: Mapping[str, float],
    prompt_context: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    identity_reasons = []
    if not question.question_id:
        identity_reasons.append("missing_question_id")
    if question.template_id not in template_index:
        identity_reasons.append("unknown_template")
    if not question.event_ids or len(question.event_ids) != len(set(question.event_ids)):
        identity_reasons.append("invalid_event_ids")
    if any(event_id not in event_index for event_id in question.event_ids):
        identity_reasons.append("dangling_event")
    checks.append(_check(
        "identity", "fail" if identity_reasons else "pass", identity_reasons
    ))

    option_reasons = []
    if question.answer_format == "interval":
        # Interval answers carry no options; the gold is the [start, end] pair.
        if question.options:
            option_reasons.append("interval_question_has_options")
        interval = question.gold_interval
        if (
            not isinstance(interval, list)
            or len(interval) != 2
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in interval
            )
            or not 0 <= interval[0] < interval[1]
        ):
            option_reasons.append("invalid_gold_interval")
    else:
        if (
            not isinstance(question.options, list)
            or not question.options
            or any(not isinstance(option, str) or not option for option in question.options)
        ):
            option_reasons.append("invalid_options")
        elif len(question.options) != len(set(question.options)):
            option_reasons.append("duplicate_options")
        if question.options.count(question.gold_answer) != 1:
            option_reasons.append("gold_not_unique_option")
    checks.append(_check(
        "options", "fail" if option_reasons else "pass", option_reasons
    ))

    evidence_reasons = []
    if not identity_reasons:
        expected_evidence = [
            evidence_id
            for event_id in question.event_ids
            for evidence_id in event_index[event_id].evidence_ids
        ]
        if question.reference_evidence_scope != expected_evidence:
            evidence_reasons.append("evidence_scope_mismatch")
        if question.answerability == "answerable" and not expected_evidence:
            evidence_reasons.append("answerable_without_decisive_evidence")
    checks.append(_check(
        "evidence", "fail" if evidence_reasons else "pass", evidence_reasons
    ))

    clip_reasons: list[str] = []
    clip_pending: list[str] = []
    if not identity_reasons:
        if set(question.reference_clip_spans) != set(question.event_ids):
            clip_reasons.append("clip_event_keys_mismatch")
        media_duration = media_durations.get(question.video_id)
        if media_duration is None:
            clip_pending.append("media_duration_unavailable")
        for event_id in question.event_ids:
            event = event_index[event_id]
            span = question.reference_clip_spans.get(event_id)
            if (
                not isinstance(span, list)
                or len(span) != 2
                or any(
                    not isinstance(value, (int, float))
                    or isinstance(value, bool)
                    or not math.isfinite(value)
                    for value in (span if isinstance(span, list) else [])
                )
                or (isinstance(span, list) and len(span) == 2 and not 0 <= span[0] < span[1])
            ):
                clip_reasons.append("invalid_clip_span")
                continue
            if span[0] > event.start_sec or span[1] < event.end_sec:
                clip_reasons.append("clip_does_not_cover_event")
            if media_duration is not None and span[1] > media_duration:
                clip_reasons.append("clip_exceeds_media_duration")
            definition = template_index.get(question.template_id)
            implementation = definition.implementation if definition is not None else ""
            if implementation == "temporal_localization":
                _, placement_reasons = _localization_expectation(
                    question, event, media_duration
                )
                clip_reasons.extend(placement_reasons)
            elif implementation.startswith("duration_"):
                expected_span = build_duration_clip_span(
                    event,
                    events_by_video[question.video_id],
                    media_duration,
                )
                if expected_span is not None and span != expected_span:
                    clip_reasons.append("duration_clip_policy_mismatch")
            elif implementation.startswith("window_"):
                # One contiguous interval covering the whole window, repeated
                # across its events (docs/EgoOops_Order_Window_Design.md sec 5).
                expected_span = build_window_clip_span(
                    [event_index[item] for item in question.event_ids]
                )
                if span != expected_span:
                    clip_reasons.append("window_clip_policy_mismatch")
            elif span != [event.start_sec, event.end_sec]:
                clip_reasons.append("non_duration_clip_policy_mismatch")
    clip_status = "fail" if clip_reasons else ("pending" if clip_pending else "pass")
    checks.append(_check("clip", clip_status, clip_reasons + clip_pending))

    spec_reasons = []
    spec = question.authoritative_spec
    if not isinstance(spec, dict) or not isinstance(spec.get("required"), bool):
        spec_reasons.append("invalid_authoritative_spec")
    elif spec["required"] and (
        not isinstance(spec.get("source_id"), str)
        or not spec["source_id"]
        or not isinstance(spec.get("text"), str)
        or not spec["text"]
    ):
        spec_reasons.append("required_authoritative_spec_incomplete")
    checks.append(_check(
        "authoritative_spec",
        "fail" if spec_reasons else "pass",
        spec_reasons,
    ))

    dependency_reasons = []
    for linked_id in question.upstream_question_ids + question.downstream_question_ids:
        linked = question_index.get(linked_id)
        if linked is None:
            dependency_reasons.append("dangling_question_dependency")
        elif linked.video_id != question.video_id:
            dependency_reasons.append("cross_video_question_dependency")
        elif (
            linked_id in question.upstream_question_ids
            and question.question_id not in linked.downstream_question_ids
        ) or (
            linked_id in question.downstream_question_ids
            and question.question_id not in linked.upstream_question_ids
        ):
            dependency_reasons.append("nonreciprocal_question_dependency")
    checks.append(_check(
        "dependencies",
        "fail" if dependency_reasons else "pass",
        dependency_reasons,
    ))

    template_reasons = []
    if not identity_reasons:
        expected, expectation_reasons = _template_expectation(
            question,
            template_index[question.template_id],
            event_index,
            events_by_video,
            prompt_context,
            media_durations,
        )
        template_reasons.extend(expectation_reasons)
        if expected is not None:
            if Counter(question.options) != Counter(expected["options"]):
                template_reasons.append("options_mismatch")
            for field in ("question", "gold_answer", "authoritative_spec"):
                if getattr(question, field) != expected[field]:
                    template_reasons.append(f"{field}_mismatch")
    checks.append(_check(
        "template_gold",
        "fail" if template_reasons else "pass",
        template_reasons,
    ))

    return {
        "checks": checks,
        "gate": "preflight",
        "gate_schema_version": GATE_SCHEMA_VERSION,
        "policy_version": PREFLIGHT_POLICY_VERSION,
        "question_content_hash": content_hash(_question_content(question)),
        "question_id": question.question_id,
        "reason_codes": sorted({
            reason
            for check in checks
            for reason in check["reason_codes"]
        }),
        "status": _status(checks),
    }


def validate_preflight_records(
    preflight_records: Sequence[dict[str, Any]],
    questions: Sequence[QuestionRecord],
) -> list[str]:
    errors: list[str] = []
    question_index = {question.question_id: question for question in questions}
    record_ids: list[str] = []
    required = {
        "checks",
        "gate",
        "gate_schema_version",
        "policy_version",
        "question_content_hash",
        "question_id",
        "reason_codes",
        "status",
    }
    for index, record in enumerate(preflight_records):
        if not isinstance(record, dict) or set(record) != required:
            errors.append(f"gate record {index}: invalid fields")
            continue
        question_id = record.get("question_id")
        record_ids.append(question_id)
        question = question_index.get(question_id)
        if question is None:
            errors.append(f"gate record {index}: dangling question_id")
            continue
        if (
            record.get("gate") != "preflight"
            or record.get("gate_schema_version") != GATE_SCHEMA_VERSION
            or record.get("policy_version") != PREFLIGHT_POLICY_VERSION
            or record.get("status") not in {"pass", "fail", "pending"}
        ):
            errors.append(f"gate record {question_id}: invalid metadata")
        checks = record.get("checks")
        if (
            not isinstance(checks, list)
            or [check.get("check_id") for check in checks if isinstance(check, dict)]
            != list(PREFLIGHT_CHECK_IDS)
        ):
            errors.append(f"gate record {question_id}: invalid checks")
        else:
            invalid_check = False
            for check in checks:
                if (
                    set(check) != {"check_id", "reason_codes", "status"}
                    or check.get("status") not in {"pass", "fail", "pending"}
                    or not isinstance(check.get("reason_codes"), list)
                    or any(
                        not isinstance(reason, str) or not reason
                        for reason in check.get("reason_codes", [])
                    )
                ):
                    invalid_check = True
            if invalid_check:
                errors.append(
                    f"gate record {question_id}: invalid check payload"
                )
            else:
                expected_reasons = sorted({
                    reason
                    for check in checks
                    for reason in check["reason_codes"]
                })
                if record.get("reason_codes") != expected_reasons:
                    errors.append(
                        f"gate record {question_id}: reason code mismatch"
                    )
                if record.get("status") != _status(checks):
                    errors.append(
                        f"gate record {question_id}: aggregate status mismatch"
                    )
        if record.get("question_content_hash") != content_hash(
            _question_content(question)
        ):
            errors.append(f"gate record {question_id}: content hash mismatch")
    if len(record_ids) != len(set(record_ids)):
        errors.append("duplicate gate record question_id")
    if set(record_ids) != set(question_index):
        errors.append("gate records do not cover candidate questions exactly")
    return errors


def run_preflight(artifact_dir: str | Path) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    candidate_path = artifact_dir / "candidate_questions.jsonl"
    questions = read_jsonl(candidate_path, QuestionRecord)
    events = read_jsonl(artifact_dir / "events.jsonl", EventRecord)
    definitions = [
        QuestionTemplateDefinition.from_dict(value)
        for value in read_json(artifact_dir / "question_templates.json")
    ]
    question_ids = [question.question_id for question in questions]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Preflight requires unique candidate question IDs")
    event_ids = [event.event_id for event in events]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("Preflight requires unique event IDs")

    event_index = {event.event_id: event for event in events}
    question_index = {question.question_id: question for question in questions}
    template_index = {definition.template_id: definition for definition in definitions}
    events_by_video: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_video[event.video_id].append(event)
    media_durations = _media_durations(artifact_dir)
    prompt_context = _load_prompt_context(artifact_dir)
    input_content_hash = _candidate_content_hash(questions)
    gate_records = [
        evaluate_preflight_question(
            question,
            event_index=event_index,
            question_index=question_index,
            template_index=template_index,
            events_by_video=events_by_video,
            media_durations=media_durations,
            prompt_context=prompt_context,
        )
        for question in questions
    ]
    gate_records.sort(key=lambda record: record["question_id"])
    questions.sort(key=lambda question: question.question_id)

    counts = Counter(record["status"] for record in gate_records)
    template_counts: dict[str, Counter[str]] = defaultdict(Counter)
    reason_counts: Counter[str] = Counter()
    for record in gate_records:
        template_counts[
            question_index[record["question_id"]].template_id
        ][record["status"]] += 1
        reason_counts.update(record["reason_codes"])
    report = {
        "candidate_content_hash": input_content_hash,
        "counts": {
            "fail": counts["fail"],
            "pass": counts["pass"],
            "pending": counts["pending"],
            "total": len(gate_records),
        },
        "gate": "preflight",
        "gate_schema_version": GATE_SCHEMA_VERSION,
        "policy_version": PREFLIGHT_POLICY_VERSION,
        "reason_code_counts": dict(sorted(reason_counts.items())),
        "template_counts": {
            template_id: {
                "fail": values["fail"],
                "pass": values["pass"],
                "pending": values["pending"],
                "total": sum(values.values()),
            }
            for template_id, values in sorted(template_counts.items())
        },
    }

    output_candidate_hash = _file_hash(candidate_path)
    report["output_candidate_hash"] = output_candidate_hash
    preflight_records_path = artifact_dir / "preflight_records.jsonl"
    preflight_report_path = artifact_dir / "preflight_report.json"
    atomic_write_jsonl(preflight_records_path, gate_records)
    atomic_write_json(preflight_report_path, report)

    manifest_path = artifact_dir / "dataset_manifest.json"
    manifest = DatasetManifest.from_dict(read_json(manifest_path))
    manifest.outputs["preflight_records"] = str(preflight_records_path)
    manifest.outputs["preflight_report"] = str(preflight_report_path)
    manifest.counts["preflight_records"] = len(gate_records)
    manifest.generation_parameters["preflight"] = {
        "candidate_content_hash": input_content_hash,
        "output_candidate_hash": output_candidate_hash,
        "policy_version": PREFLIGHT_POLICY_VERSION,
    }
    manifest_value = manifest.to_dict()
    manifest_value["manifest_hash"] = ""
    manifest.manifest_hash = content_hash(manifest_value)
    atomic_write_json(manifest_path, manifest.to_dict())
    from egoproof.validation import validate_artifact_dir

    validate_artifact_dir(artifact_dir)
    return copy.deepcopy(report)


_GATE_FIELD_BY_LETTER = {
    "A": "semantic_validity",
    "B": "exact_input_decidability",
    "C": "distractor_quality",
    "D": "structural_leakage",
    "E": "balance_duplication",
    "F": "human_validation",
}
_IMPLEMENTED_GATES = {"A", "C", "D", "E"}


def _gate_detail(status: str, checks: Sequence[dict[str, Any]]) -> dict[str, Any]:
    return {
        "checks": list(checks),
        "reason_codes": sorted({
            reason for check in checks for reason in check["reason_codes"]
        }),
        "status": status,
    }


def _pending_detail(reason: str) -> dict[str, Any]:
    return _gate_detail("pending", [_check("availability", "pending", [reason])])


def _evaluate_gate_a(
    question: QuestionRecord,
    definition: QuestionTemplateDefinition | None,
    *,
    event_index: Mapping[str, EventRecord],
    events_by_video: Mapping[str, Sequence[EventRecord]],
    prompt_context: Mapping[str, Any],
    media_durations: Mapping[str, float] = MappingProxyType({}),
) -> dict[str, Any]:
    if definition is None:
        return _gate_detail("fail", [_check("semantic_contract", "fail", ["unknown_template"])])
    policy = definition.admission_policy.get("semantic_validity")
    if not isinstance(policy, dict) or not policy:
        return _pending_detail("missing_semantic_validity_policy")
    allowed = policy.get("allowed_source_fields")
    contract_reasons = []
    if not isinstance(allowed, list) or not allowed or any(
        not isinstance(value, str) or not value for value in allowed
    ):
        contract_reasons.append("invalid_allowed_source_fields")
    if policy.get("gold_is_deterministic") is not True:
        contract_reasons.append("gold_derivation_not_frozen")
    checks = [_check(
        "semantic_contract", "fail" if contract_reasons else "pass", contract_reasons
    )]
    if any(event_id not in event_index for event_id in question.event_ids):
        checks.append(_check("semantic_mapping", "fail", ["dangling_event"]))
        return _gate_detail("fail", checks)
    expected, reasons = _template_expectation(
        question, definition, event_index, events_by_video, prompt_context,
        media_durations,
    )
    if expected is not None:
        if expected["question"] != question.question:
            reasons.append("question_semantics_mismatch")
        if expected["gold_answer"] != question.gold_answer:
            reasons.append("gold_semantics_mismatch")
        if expected["authoritative_spec"] != question.authoritative_spec:
            reasons.append("authoritative_spec_semantics_mismatch")
    checks.append(_check("semantic_mapping", "fail" if reasons else "pass", reasons))
    return _gate_detail(_status(checks), checks)


def _evaluate_gate_c(
    question: QuestionRecord,
    definition: QuestionTemplateDefinition | None,
    *,
    event_index: Mapping[str, EventRecord],
    events_by_video: Mapping[str, Sequence[EventRecord]],
    prompt_context: Mapping[str, Any],
    media_durations: Mapping[str, float] = MappingProxyType({}),
) -> dict[str, Any]:
    if definition is None:
        return _gate_detail("fail", [_check("distractor_contract", "fail", ["unknown_template"])])
    policy = definition.admission_policy.get("distractor_quality")
    if not isinstance(policy, dict) or not policy:
        return _pending_detail("missing_distractor_quality_policy")
    if question.answer_format == "interval":
        # There are no distractors to judge: the answer is a continuous pair.
        return _gate_detail("not_applicable", [_check(
            "distractor_contract",
            "not_applicable",
            ["interval_answer_has_no_options"],
        )])
    contract_reasons = []
    if not isinstance(policy.get("option_slot"), str) or not policy["option_slot"]:
        contract_reasons.append("missing_option_slot")
    if policy.get("option_policy") != "rendered_template_set":
        contract_reasons.append("unsupported_option_policy")
    if policy.get("mutually_exclusive") is not True:
        contract_reasons.append("option_mutual_exclusivity_not_frozen")
    checks = [_check(
        "distractor_contract", "fail" if contract_reasons else "pass", contract_reasons
    )]
    reasons = []
    if len(question.options) != len(set(question.options)):
        reasons.append("overlapping_duplicate_options")
    if any(event_id not in event_index for event_id in question.event_ids):
        reasons.append("dangling_event")
        expected = None
    else:
        expected, expectation_reasons = _template_expectation(
            question, definition, event_index, events_by_video, prompt_context,
            media_durations,
        )
        reasons.extend(expectation_reasons)
    if expected is not None and Counter(expected["options"]) != Counter(question.options):
        reasons.append("options_outside_declared_slot")
    checks.append(_check("rendered_options", "fail" if reasons else "pass", reasons))
    return _gate_detail(_status(checks), checks)


def _evaluate_gate_d(
    question: QuestionRecord,
    definition: QuestionTemplateDefinition | None,
    *,
    event_index: Mapping[str, EventRecord],
    events_by_video: Mapping[str, Sequence[EventRecord]],
    prompt_context: Mapping[str, Any],
    media_durations: Mapping[str, float] = MappingProxyType({}),
) -> dict[str, Any]:
    if definition is None:
        return _gate_detail("fail", [_check("visible_contract", "fail", ["unknown_template"])])
    policy = definition.admission_policy.get("structural_leakage")
    if not isinstance(policy, dict) or not policy:
        return _pending_detail("missing_structural_leakage_policy")
    contract_reasons = []
    visible = policy.get("model_visible_fields")
    forbidden = policy.get("forbidden_visible_fields")
    expected_visible = (
        ["question", "authoritative_spec"]
        if question.answer_format == "interval"
        else ["question", "options", "authoritative_spec"]
    )
    if visible != expected_visible:
        contract_reasons.append("unfrozen_model_visible_fields")
    if not isinstance(forbidden, list) or not forbidden:
        contract_reasons.append("missing_forbidden_visible_fields")
    elif set(visible or ()) & set(forbidden):
        contract_reasons.append("forbidden_field_marked_visible")
    if policy.get("requires_visual_predicate") is not True:
        contract_reasons.append("template_does_not_require_visual_evidence")
    if not isinstance(policy.get("possible_visual_answers"), int) or policy.get(
        "possible_visual_answers", 0
    ) < 2:
        contract_reasons.append("visual_state_cannot_change_answer")
    checks = [_check(
        "visible_contract", "fail" if contract_reasons else "pass", contract_reasons
    )]

    payload_reasons = []
    spec_text = question.authoritative_spec.get("text")
    spec_text = spec_text if isinstance(spec_text, str) else ""
    if any(event_id not in event_index for event_id in question.event_ids):
        payload_reasons.append("dangling_event")
        expected = None
    else:
        expected, expectation_reasons = _template_expectation(
            question,
            definition,
            event_index,
            events_by_video,
            prompt_context,
            media_durations,
        )
        if expectation_reasons:
            payload_reasons.extend(expectation_reasons)
    canonical_spec = (
        expected is not None
        and question.authoritative_spec == expected["authoritative_spec"]
    )
    if not canonical_spec:
        payload_reasons.append("authoritative_spec_noncanonical")
        if question.gold_answer and question.gold_answer.casefold() in spec_text.casefold():
            payload_reasons.append("authoritative_spec_reveals_gold")

    for event_id in question.event_ids:
        event = event_index.get(event_id)
        if event is None or not isinstance(event.mistake, dict):
            continue
        description = event.mistake.get("description")
        if (
            not canonical_spec
            and isinstance(description, str)
            and len(description.strip()) >= 4
            and description.strip().casefold() in spec_text.casefold()
        ):
            payload_reasons.append("authoritative_spec_contains_source_caption")
    checks.append(_check(
        "nonvisual_payload", "fail" if payload_reasons else "pass", payload_reasons
    ))
    return _gate_detail(_status(checks), checks)


def _exact_duplicate_key(question: QuestionRecord) -> str:
    return content_hash({
        "video_id": question.video_id,
        "question": question.question,
        "options": sorted(question.options),
        "reference_clip_spans": question.reference_clip_spans,
    })


def _near_duplicate_group_id(question: QuestionRecord) -> str:
    return content_hash({
        "template_id": question.template_id,
        "video_id": question.video_id,
        "question": question.question,
    })[:16]


def _gold_position_counts(
    members: Sequence[QuestionRecord],
) -> "Counter[int]":
    """Gold-option positions in a cell. Interval answers have none to count."""
    return Counter(
        item.options.index(item.gold_answer)
        for item in members
        if item.answer_format == "option"
    )


def _evaluate_gate_e(
    questions: Sequence[QuestionRecord],
    template_index: Mapping[str, QuestionTemplateDefinition],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    exact_groups: dict[str, list[str]] = defaultdict(list)
    for question in questions:
        exact_groups[_exact_duplicate_key(question)].append(question.question_id)
    duplicate_ids = {
        question_id
        for ids in exact_groups.values() if len(ids) > 1
        for question_id in ids
    }
    cells: dict[tuple[str, bool], list[QuestionRecord]] = defaultdict(list)
    for question in questions:
        cells[(question.template_id, question.main_score)].append(question)

    results: dict[str, dict[str, Any]] = {}
    cell_records: list[dict[str, Any]] = []
    for (template_id, main_score), members in sorted(cells.items()):
        definition = template_index.get(template_id)
        policy = (
            definition.admission_policy.get("balance_duplication")
            if definition is not None else None
        )
        cell_id = f"{template_id}:{'main' if main_score else 'diagnostic'}"
        checks: list[dict[str, Any]] = []
        if not isinstance(policy, dict) or not policy:
            detail = _pending_detail("missing_balance_duplication_policy")
        else:
            contract_reasons = []
            answer_policy = policy.get("answer_class_policy")
            if answer_policy not in {
                "balanced", "balanced_main", "natural_reported",
                "definition_single_class",
            }:
                contract_reasons.append("unsupported_answer_class_policy")
            if policy.get("separate_main_and_diagnostic") is not True:
                contract_reasons.append("main_diagnostic_not_separated")
            max_spread = policy.get("option_position_max_spread")
            if not isinstance(max_spread, int) or max_spread < 0:
                contract_reasons.append("invalid_option_position_threshold")
            checks.append(_check(
                "balance_contract", "fail" if contract_reasons else "pass",
                contract_reasons,
            ))

            answer_counts = Counter(item.gold_answer for item in members)
            answer_reasons = []
            enforce_balance = answer_policy == "balanced" or (
                answer_policy == "balanced_main" and main_score
            )
            balanced_classes = policy.get("balanced_answer_classes", [])
            if enforce_balance:
                if not isinstance(balanced_classes, list) or len(balanced_classes) < 2:
                    answer_reasons.append("missing_balanced_answer_classes")
                else:
                    balanced_counts = [answer_counts[value] for value in balanced_classes]
                    if max(balanced_counts) - min(balanced_counts) > 1:
                        answer_reasons.append("answer_class_imbalance")
            if answer_policy in {"natural_reported", "definition_single_class"} or (
                answer_policy == "balanced_main" and not main_score
            ):
                answer_reasons.append("answer_prior_reported")
            checks.append(_check(
                "answer_distribution",
                "fail" if any(reason in {
                    "answer_class_imbalance", "missing_balanced_answer_classes",
                } for reason in answer_reasons) else "pass",
                answer_reasons,
            ))

            position_counts = _gold_position_counts(members)
            all_position_counts = [
                position_counts[index]
                for index in range(max(len(item.options) for item in members))
            ]
            position_reasons = []
            if all_position_counts and isinstance(max_spread, int) and (
                max(all_position_counts) - min(all_position_counts) > max_spread
            ):
                position_reasons.append("option_position_imbalance")
            checks.append(_check(
                "option_position", "fail" if position_reasons else "pass",
                position_reasons,
            ))
            cell_duplicates = [
                item.question_id for item in members if item.question_id in duplicate_ids
            ]
            checks.append(_check(
                "duplication", "fail" if cell_duplicates else "pass",
                ["exact_duplicate"] if cell_duplicates else [],
            ))
            detail = _gate_detail(_status(checks), checks)

        near_counts = Counter(_near_duplicate_group_id(item) for item in members)
        cell_records.append({
            "answer_counts": dict(sorted(Counter(item.gold_answer for item in members).items())),
            "cell_id": cell_id,
            "gate_schema_version": GATE_SCHEMA_VERSION,
            "main_score": main_score,
            "near_duplicate_groups": dict(sorted(
                (key, count) for key, count in near_counts.items() if count > 1
            )),
            "option_position_counts": dict(sorted(
                _gold_position_counts(members).items()
            )),
            "policy_version": ADMISSION_POLICY_VERSION,
            "reason_codes": detail["reason_codes"],
            "status": detail["status"],
            "template_id": template_id,
            "total": len(members),
            "unavailable_dimensions": ["participant", "view", "configuration"],
        })
        for item in members:
            item_detail = copy.deepcopy(detail)
            item_detail["near_duplicate_group_id"] = _near_duplicate_group_id(item)
            if item.question_id in duplicate_ids and "exact_duplicate" not in item_detail["reason_codes"]:
                item_detail["reason_codes"].append("exact_duplicate")
                item_detail["reason_codes"].sort()
                item_detail["status"] = "fail"
            results[item.question_id] = item_detail
    return results, cell_records


def validate_admission_gate_records(
    records: Sequence[dict[str, Any]],
    questions: Sequence[QuestionRecord],
) -> list[str]:
    errors: list[str] = []
    question_index = {item.question_id: item for item in questions}
    record_index: dict[str, dict[str, Any]] = {}
    required = {
        "gate_schema_version", "gates", "policy_version",
        "question_content_hash", "question_id",
    }
    expected_gate_fields = set(_GATE_FIELD_BY_LETTER.values())
    for index, record in enumerate(records):
        if not isinstance(record, dict) or set(record) != required:
            errors.append(f"admission gate record {index}: invalid fields")
            continue
        question_id = record.get("question_id")
        if question_id in record_index:
            errors.append("duplicate admission gate record question_id")
            continue
        record_index[question_id] = record
        question = question_index.get(question_id)
        if question is None:
            errors.append(f"admission gate record {index}: dangling question_id")
            continue
        if record.get("gate_schema_version") != GATE_SCHEMA_VERSION or record.get(
            "policy_version"
        ) != ADMISSION_POLICY_VERSION:
            errors.append(f"admission gate record {question_id}: invalid metadata")
        if record.get("question_content_hash") != content_hash(_question_content(question)):
            errors.append(f"admission gate record {question_id}: content hash mismatch")
        gates = record.get("gates")
        if not isinstance(gates, dict) or set(gates) != expected_gate_fields:
            errors.append(f"admission gate record {question_id}: invalid gate set")
            continue
        for field, detail in gates.items():
            if not isinstance(detail, dict) or detail.get("status") not in {
                "pass", "fail", "pending", "not_applicable",
            }:
                errors.append(f"admission gate record {question_id}: invalid {field}")
                continue
            if question.gate_record.get(field) != detail.get("status"):
                errors.append(
                    f"admission gate record {question_id}: candidate status mismatch"
                )
    if set(record_index) != set(question_index):
        errors.append("admission gate records do not cover candidate questions exactly")
    return errors


def run_admission_gates(
    artifact_dir: str | Path,
    gates: Sequence[str],
) -> dict[str, Any]:
    selected = {gate.upper() for gate in gates}
    unsupported = selected - set(_GATE_FIELD_BY_LETTER)
    if unsupported:
        raise ValueError(f"Unknown gate(s): {','.join(sorted(unsupported))}")
    unavailable = selected - _IMPLEMENTED_GATES
    if unavailable:
        raise ValueError(
            "Gate B/F require exact-input review and remain pending; "
            f"not implemented: {','.join(sorted(unavailable))}"
        )
    if not selected:
        raise ValueError("At least one gate is required")

    artifact_dir = Path(artifact_dir)
    candidate_path = artifact_dir / "candidate_questions.jsonl"
    questions = read_jsonl(candidate_path, QuestionRecord)
    events = read_jsonl(artifact_dir / "events.jsonl", EventRecord)
    definitions = [
        QuestionTemplateDefinition.from_dict(value)
        for value in read_json(artifact_dir / "question_templates.json")
    ]
    question_index = {item.question_id: item for item in questions}
    event_index = {item.event_id: item for item in events}
    template_index = {item.template_id: item for item in definitions}
    events_by_video: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_video[event.video_id].append(event)
    prompt_context = _load_prompt_context(artifact_dir)
    media_durations = _media_durations(artifact_dir)

    existing: dict[str, dict[str, Any]] = {}
    gate_records_path = artifact_dir / "gate_records.jsonl"
    if gate_records_path.exists():
        for record in read_jsonl(gate_records_path):
            question = question_index.get(record.get("question_id"))
            if question is not None and record.get("question_content_hash") == content_hash(
                _question_content(question)
            ):
                existing[question.question_id] = record

    e_results: dict[str, dict[str, Any]] = {}
    cell_records: list[dict[str, Any]] = []
    if "E" in selected:
        e_results, cell_records = _evaluate_gate_e(questions, template_index)

    records: list[dict[str, Any]] = []
    for question in questions:
        previous_gates = existing.get(question.question_id, {}).get("gates", {})
        details = {
            field: copy.deepcopy(previous_gates.get(field, _pending_detail("not_run")))
            for field in _GATE_FIELD_BY_LETTER.values()
        }
        details["exact_input_decidability"] = _pending_detail("gate_b_not_implemented")
        details["human_validation"] = _pending_detail("gate_f_not_implemented")
        definition = template_index.get(question.template_id)
        if "A" in selected:
            details["semantic_validity"] = _evaluate_gate_a(
                question, definition,
                event_index=event_index,
                events_by_video=events_by_video,
                prompt_context=prompt_context,
                media_durations=media_durations,
            )
        if "C" in selected:
            details["distractor_quality"] = _evaluate_gate_c(
                question, definition,
                event_index=event_index,
                events_by_video=events_by_video,
                prompt_context=prompt_context,
                media_durations=media_durations,
            )
        if "D" in selected:
            details["structural_leakage"] = _evaluate_gate_d(
                question,
                definition,
                event_index=event_index,
                events_by_video=events_by_video,
                prompt_context=prompt_context,
                media_durations=media_durations,
            )
        if "E" in selected:
            details["balance_duplication"] = e_results[question.question_id]
        question.gate_record = {
            field: details[field]["status"] for field in _GATE_FIELD_BY_LETTER.values()
        }
        records.append({
            "gate_schema_version": GATE_SCHEMA_VERSION,
            "gates": details,
            "policy_version": ADMISSION_POLICY_VERSION,
            "question_content_hash": content_hash(_question_content(question)),
            "question_id": question.question_id,
        })

    questions.sort(key=lambda item: item.question_id)
    records.sort(key=lambda item: item["question_id"])
    atomic_write_jsonl(candidate_path, questions)
    atomic_write_jsonl(gate_records_path, records)
    gate_e_path = artifact_dir / "gate_e_cells.jsonl"
    if "E" in selected:
        atomic_write_jsonl(gate_e_path, cell_records)

    status_counts: dict[str, Counter[str]] = {
        field: Counter() for field in _GATE_FIELD_BY_LETTER.values()
    }
    reason_counts: Counter[str] = Counter()
    for record in records:
        for field, detail in record["gates"].items():
            status_counts[field][detail["status"]] += 1
            reason_counts.update(detail.get("reason_codes", []))
    report = {
        "candidate_content_hash": _candidate_content_hash(questions),
        "gate_schema_version": GATE_SCHEMA_VERSION,
        "policy_version": ADMISSION_POLICY_VERSION,
        "reason_code_counts": dict(sorted(reason_counts.items())),
        "selected_gates": sorted(selected),
        "status_counts": {
            field: dict(sorted(counts.items()))
            for field, counts in status_counts.items()
        },
        "template_cells": cell_records if "E" in selected else [],
    }
    gate_report_path = artifact_dir / "gate_report.json"
    atomic_write_json(gate_report_path, report)

    manifest_path = artifact_dir / "dataset_manifest.json"
    manifest = DatasetManifest.from_dict(read_json(manifest_path))
    manifest.outputs["gate_records"] = str(gate_records_path)
    manifest.outputs["gate_report"] = str(gate_report_path)
    if "E" in selected:
        manifest.outputs["gate_e_cells"] = str(gate_e_path)
        manifest.counts["gate_e_cells"] = len(cell_records)
    manifest.counts["gate_records"] = len(records)
    manifest.generation_parameters["admission_gates"] = {
        "candidate_content_hash": report["candidate_content_hash"],
        "policy_version": ADMISSION_POLICY_VERSION,
        "selected_gates": sorted(selected),
    }
    manifest_value = manifest.to_dict()
    manifest_value["manifest_hash"] = ""
    manifest.manifest_hash = content_hash(manifest_value)
    atomic_write_json(manifest_path, manifest.to_dict())
    from egoproof.validation import validate_artifact_dir

    validation = validate_artifact_dir(artifact_dir)
    if not validation["schema_valid"]:
        raise ValueError("gate output validation failed: " + "; ".join(validation["errors"][:5]))
    return copy.deepcopy(report)

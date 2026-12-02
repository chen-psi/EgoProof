"""Order-deviation derivation over three-segment observed windows.

A window is three consecutive annotated segments on the video timeline
(``segments[i:i+3]``, stride 1). Its gold is derived by reading the observed
instruction triple back against the task's procedural text. The full rule
table, the measured distribution, and the rationale for each adjudication rule
live in ``docs/EgoOops_Order_Window_Design.md``.

Windows are deliberately not anchored to any particular triple of documented
steps: the reference is the single global procedural text, identical for every
window of a task.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from egoproof.models import EventRecord


WINDOW_SIZE = 3

MISSING = "Missing"
OUT_OF_ORDER = "Out-of-order"
PAUSE_AND_RESUME = "Pause-and-resume"
UNDEFINED_STEP = "Undefined-step"

# Canonical order, used for option rendering and report columns.
DEVIATION_MECHANISMS: tuple[str, ...] = (
    MISSING,
    OUT_OF_ORDER,
    PAUSE_AND_RESUME,
    UNDEFINED_STEP,
)

# Model-visible phrasing. Neutral wording that names the mechanism without
# presupposing that the reader already accepts a deviation occurred.
MECHANISM_LABELS: dict[str, str] = {
    MISSING: "a documented step was skipped and never performed",
    OUT_OF_ORDER: "the steps were performed in a different order than documented",
    PAUSE_AND_RESUME: "a step was interrupted partway and resumed later",
    UNDEFINED_STEP: "an action not described in the procedure was inserted",
}

UNSCHEDULED_INDEX = -1


@dataclass(frozen=True)
class ObservedWindow:
    """One three-segment window with its derived order verdict."""

    task_id: str
    video_id: str
    start_segment_index: int
    events: tuple[EventRecord, ...]
    observed: tuple[int, ...]
    # Sole mechanism per the rule table; None when the window is consistent or
    # when several mechanisms co-occur (see multi_mechanism).
    mechanism: str | None
    # Question-type D gold. True whenever any rule fires, multi_mechanism
    # windows included.
    is_order_deviation: bool
    # Rule 7: several mechanisms in one window. Excluded from question type E,
    # still a deviation for question type D.
    multi_mechanism: bool
    # Underlying deviations this window can witness, named from the evidence
    # visible inside it. Empty for consistent windows. Overlapping windows that
    # show the same interruption share an id, which is what lets statistics
    # aggregate by deviation rather than by window.
    deviation_events: frozenset[str]

    @property
    def window_id(self) -> str:
        return f"{self.video_id}:window-{self.start_segment_index:04d}"

    @property
    def clip_span(self) -> list[float]:
        """Contiguous interval covering the whole window, gaps included."""
        return [self.events[0].start_sec, self.events[-1].end_sec]

    @property
    def clip_seconds(self) -> float:
        return self.events[-1].end_sec - self.events[0].start_sec


def _instruction_indices(events: Sequence[EventRecord]) -> tuple[int, ...]:
    # Deliberately not templates._instruction_index: that helper maps -1 to
    # None, and the unscheduled sentinel is load-bearing here.
    indices = []
    for event in events:
        instruction = event.instruction
        if not isinstance(instruction, dict):
            raise ValueError(f"event has no instruction block: {event.event_id}")
        indices.append(int(instruction["index"]))
    return tuple(indices)


def _is_unresolved(event: EventRecord) -> bool:
    """Whether the segment's instruction index resolves to no documented step.

    Out-of-range indices are retained for audit but never enter question gold,
    so they must not anchor a window or satisfy the global existence check.
    """
    instruction = event.instruction
    if not isinstance(instruction, dict):
        return True
    return instruction.get("membership") == "unresolved"


def video_instruction_set(events: Sequence[EventRecord]) -> frozenset[int]:
    """Every documented step index the video performs anywhere.

    This is the global side of the jump-gap adjudication (rules 2 and 3): a gap
    in a window means the skipped step is either absent from the whole video
    (Missing) or performed elsewhere (Out-of-order).
    """
    return frozenset(
        int(event.instruction["index"])
        for event in events
        if not _is_unresolved(event)
        and int(event.instruction["index"]) != UNSCHEDULED_INDEX
    )


def window_mechanisms(
    observed: Sequence[int],
    *,
    instruction_set: frozenset[int],
) -> tuple[str, ...]:
    """Mechanisms the defined-step subsequence exhibits (rules 1-4).

    The unscheduled sentinel is not read here; Undefined-step is the
    lowest-priority fallback applied by :func:`classify_window`.
    """
    defined = [index for index in observed if index != UNSCHEDULED_INDEX]
    found: list[str] = []
    # Rule 1: the same step occupies two non-adjacent positions.
    if len(defined) >= 2 and len(set(defined)) < len(defined):
        found.append(PAUSE_AND_RESUME)
    for previous, current in zip(defined, defined[1:]):
        if current > previous + 1:
            skipped = [
                index
                for index in range(previous + 1, current)
                if index not in instruction_set
            ]
            # Rules 2 and 3: a gap is Missing only when the skipped step is
            # absent from the entire video; otherwise it was displaced.
            found.append(MISSING if skipped else OUT_OF_ORDER)
        elif current < previous:
            found.append(OUT_OF_ORDER)
    mechanisms = sorted(set(found))
    # Rule 4: being split into runs is the more specific structural signature.
    if PAUSE_AND_RESUME in mechanisms and OUT_OF_ORDER in mechanisms:
        mechanisms = [item for item in mechanisms if item != OUT_OF_ORDER]
    return tuple(mechanisms)


def window_deviation_events(
    observed: Sequence[int],
    *,
    video_id: str,
    start_segment_index: int,
    instruction_set: frozenset[int],
) -> frozenset[str]:
    """Name the underlying deviations this window can witness.

    Ids are derived from the evidence visible *inside* the window, so two
    overlapping windows showing the same interruption produce the same id --
    ``[9, 10, 9]`` and ``[10, 9, 10]`` are two views of one pause-and-resume.
    That makes the count comparable to the paper's per-instance figures, unlike
    a plain window count. Statistics only; question selection does not filter
    on these.
    """
    events: set[str] = set()
    for offset, index in enumerate(observed):
        if index == UNSCHEDULED_INDEX:
            # Each unscheduled segment is one insertion.
            events.add(
                f"{video_id}:{UNDEFINED_STEP}:seg{start_segment_index + offset}"
            )
    defined = [index for index in observed if index != UNSCHEDULED_INDEX]
    collapsed = []
    for index in defined:
        if not collapsed or collapsed[-1] != index:
            collapsed.append(index)
    for step in set(defined):
        if sum(1 for item in collapsed if item == step) > 1:
            events.add(f"{video_id}:{PAUSE_AND_RESUME}:step{step}")
    # Rule 4 again: when a step is split into runs, the descent back into it is
    # the resume, not a separate displacement, so no Out-of-order event.
    mechanisms = window_mechanisms(observed, instruction_set=instruction_set)
    suppress_out_of_order = PAUSE_AND_RESUME in mechanisms
    for previous, current in zip(defined, defined[1:]):
        if current > previous + 1:
            for step in range(previous + 1, current):
                if step in instruction_set:
                    if not suppress_out_of_order:
                        events.add(f"{video_id}:{OUT_OF_ORDER}:step{step}")
                else:
                    events.add(f"{video_id}:{MISSING}:step{step}")
        elif current < previous and not suppress_out_of_order:
            events.add(f"{video_id}:{OUT_OF_ORDER}:step{current}")
    return frozenset(events)


def classify_window(
    observed: Sequence[int],
    *,
    instruction_set: frozenset[int],
) -> tuple[str | None, bool, bool]:
    """Return ``(mechanism, is_order_deviation, multi_mechanism)``."""
    mechanisms = window_mechanisms(observed, instruction_set=instruction_set)
    has_unscheduled = UNSCHEDULED_INDEX in observed
    # Rule 6: in [x, -1, x] the unscheduled action is what fills the pause, so
    # it is part of the mechanism rather than an independent deviation.
    pause_filler = (
        len(observed) == WINDOW_SIZE
        and observed[0] != UNSCHEDULED_INDEX
        and observed[1] == UNSCHEDULED_INDEX
        and observed[2] == observed[0]
    )
    if len(mechanisms) > 1:
        return None, True, True
    if mechanisms and has_unscheduled and not pause_filler:
        # Rule 7: an insertion co-occurring with a defined-step mechanism.
        return None, True, True
    if mechanisms:
        return mechanisms[0], True, False
    # Rule 5: Undefined-step is the fallback and does not require the sentinel
    # to sit in the middle. Requiring that mislabels 49 windows as consistent
    # (see design doc section 2.2).
    if has_unscheduled:
        return UNDEFINED_STEP, True, False
    return None, False, False


def derive_observed_windows(
    events: Sequence[EventRecord],
    *,
    instruction_set: frozenset[int] | None = None,
) -> tuple[ObservedWindow, ...]:
    """Slide a three-segment window over one video's events, stride 1.

    ``events`` must all belong to one video; they are sorted chronologically
    here, so callers need not pre-sort. ``instruction_set`` defaults to the set
    derived from ``events``; callers that already computed it should pass it to
    avoid a second scan.
    """
    ordered = tuple(
        sorted(events, key=lambda item: (item.start_sec, item.end_sec, item.event_id))
    )
    if len(ordered) < WINDOW_SIZE:
        return ()
    video_ids = {event.video_id for event in ordered}
    if len(video_ids) != 1:
        raise ValueError(f"windows must stay within one video: {sorted(video_ids)}")
    if instruction_set is None:
        instruction_set = video_instruction_set(ordered)
    indices = _instruction_indices(ordered)

    windows: list[ObservedWindow] = []
    for start in range(len(ordered) - WINDOW_SIZE + 1):
        span = ordered[start : start + WINDOW_SIZE]
        # An out-of-range instruction index cannot be placed against the
        # documented order, so the whole window is audit-only.
        if any(_is_unresolved(event) for event in span):
            continue
        observed = indices[start : start + WINDOW_SIZE]
        mechanism, is_deviation, multi = classify_window(
            observed, instruction_set=instruction_set
        )
        windows.append(
            ObservedWindow(
                task_id=span[0].task_id,
                video_id=span[0].video_id,
                start_segment_index=start,
                events=span,
                observed=observed,
                mechanism=mechanism,
                is_order_deviation=is_deviation,
                multi_mechanism=multi,
                deviation_events=window_deviation_events(
                    observed,
                    video_id=span[0].video_id,
                    start_segment_index=start,
                    instruction_set=instruction_set,
                ),
            )
        )
    return tuple(windows)

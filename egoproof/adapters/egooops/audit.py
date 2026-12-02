"""Label-audit section 11 minimum validation checks for the EgoOops module.

The checks run on emitted ``EventRecord`` objects so they behave identically
at convert time and at artifact re-validation time. Media-duration probing
additionally needs ``source_dir`` and ``ffprobe``; when either is missing the
check is recorded as ``not_checked`` with a reason instead of silently
passing.
"""

from __future__ import annotations

import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence

from egoproof.models import EventRecord


# Known annotation overruns beyond decoded media duration (label audit
# section 10.1). Any other measured overrun is an error.
KNOWN_MEDIA_OVERRUNS = {
    "S1720002": 0.905,
    "S1790007": 1.141,
    "S1800001": 0.142,
}
OVERRUN_TOLERANCE = 0.05
OVERRUN_EPSILON = 0.01


def _find_video_file(source_dir: Path, video_id: str) -> Optional[Path]:
    videos_dir = source_dir / "videos"
    if not videos_dir.is_dir():
        return None
    matches = sorted(videos_dir.glob(f"**/{video_id}.*"))
    return matches[0] if matches else None


def _probe_media_duration(video_path: Path) -> Optional[float]:
    result = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(video_path),
        ],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    try:
        return float(result.stdout.strip())
    except ValueError:
        return None


def _check_media_durations(
    events: Sequence[EventRecord],
    source_dir: Optional[Path],
    errors: list[str],
    prober=_probe_media_duration,
) -> dict[str, Any]:
    if source_dir is None:
        return {"status": "not_checked", "reason": "no source directory provided"}
    if prober is _probe_media_duration and shutil.which("ffprobe") is None:
        return {"status": "not_checked", "reason": "ffprobe not available"}
    max_end: dict[str, float] = defaultdict(float)
    for event in events:
        max_end[event.video_id] = max(max_end[event.video_id], event.end_sec)
    measured: dict[str, dict[str, float]] = {}
    missing_media: list[str] = []
    failed = False
    for video_id, annotated_end in sorted(max_end.items()):
        video_path = _find_video_file(source_dir, video_id)
        if video_path is None:
            missing_media.append(video_id)
            continue
        duration = prober(video_path)
        if duration is None:
            missing_media.append(video_id)
            continue
        overrun = annotated_end - duration
        measured[video_id] = {
            "media_duration": duration,
            "max_annotated_end": annotated_end,
            "overrun": round(overrun, 3),
        }
        if overrun <= OVERRUN_EPSILON:
            continue
        expected = KNOWN_MEDIA_OVERRUNS.get(video_id)
        if expected is None or abs(overrun - expected) > OVERRUN_TOLERANCE:
            failed = True
            errors.append(
                f"media duration: unexpected annotation overrun {overrun:.3f}s "
                f"for video {video_id}"
            )
    if not measured and missing_media:
        return {
            "status": "not_checked",
            "reason": "no video files found",
            "unmeasured_videos": missing_media,
        }
    result: dict[str, Any] = {
        "status": "fail" if failed else "pass",
        "measured": measured,
    }
    if missing_media:
        result["unmeasured_videos"] = missing_media
    return result


def _window_order_exposure(events: Sequence[EventRecord]) -> dict[str, int]:
    """Count what a model could get right on window-order without watching.

    ``prior_match`` windows have their gold equal to the documented step order,
    so a procedure-shaped prior answers them; ``repeated_label`` windows admit
    only three arrangements, which fixes the option set and leaves the observed
    gold unevenly spread over it. Neither is removable by distractor design --
    the rotation distractors close the structural channel only -- so both are
    counted here and in the run report's discriminating subset. See
    docs/EgoOops_Order_Window_Design.md section 6.
    """
    from egoproof.adapters.egooops.order_windows import (
        derive_observed_windows,
        video_instruction_set,
    )
    from egoproof.adapters.egooops.templates import (
        UNDEFINED_ACTION_LABEL,
        WINDOW_MAX_CLIP_SEC,
        window_action_labels,
    )

    events_by_video: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        events_by_video[event.video_id].append(event)

    counts = Counter()
    for video_events in events_by_video.values():
        windows = derive_observed_windows(
            video_events, instruction_set=video_instruction_set(video_events)
        )
        for window in windows:
            labels = window_action_labels(window)
            if labels is None or window.clip_seconds > WINDOW_MAX_CLIP_SEC:
                continue
            counts["windows"] += 1
            if len(set(labels)) < 3:
                counts["repeated_label"] += 1
            indices = [event.instruction.get("index") for event in window.events]
            if (
                UNDEFINED_ACTION_LABEL not in labels
                and indices == sorted(set(indices))
            ):
                counts["prior_match"] += 1
    return {
        "prior_free": counts["windows"] - counts["prior_match"],
        "prior_match": counts["prior_match"],
        "repeated_label": counts["repeated_label"],
        "windows": counts["windows"],
    }


def build_audit_report(
    events: Sequence[EventRecord],
    *,
    source_dir: str | Path | None = None,
    media_prober=_probe_media_duration,
) -> dict[str, Any]:
    source_dir = Path(source_dir) if source_dir is not None else None
    errors: list[str] = []
    checks: dict[str, Any] = {}

    def run_check(name: str, before: int) -> None:
        checks[name] = "fail" if len(errors) > before else "pass"

    # 1. Source integrity (audit section 11.1).
    mark = len(errors)
    seen_segments: set[tuple[str, Any]] = set()
    for event in events:
        if not event.task_id:
            errors.append(f"source integrity: missing task_id: {event.event_id}")
        if not event.source_annotation_ids:
            errors.append(
                f"source integrity: missing source_annotation_ids: {event.event_id}"
            )
        segment_key = (event.video_id, event.source_segment_index)
        if segment_key in seen_segments:
            errors.append(
                f"source integrity: duplicate segment {segment_key}: {event.event_id}"
            )
        else:
            seen_segments.add(segment_key)
        # source_annotation_ids carry the annotation-file path before "::"
        # (label audit section 6.1); verify it exists when the source
        # directory is available.
        if source_dir is not None:
            for annotation_id in event.source_annotation_ids:
                annotation_file = annotation_id.split("::", 1)[0]
                if not (source_dir / "EgoOops-annotations" / annotation_file).is_file():
                    errors.append(
                        f"source integrity: annotation file not found: {annotation_file}"
                    )
    run_check("source_integrity", mark)

    # 2. Instruction alignment (audit section 11.2).
    mark = len(errors)
    out_of_range: list[str] = []
    for event in events:
        block = event.instruction
        if not isinstance(block, dict):
            errors.append(
                f"instruction alignment: missing instruction block: {event.event_id}"
            )
            continue
        index = block.get("index")
        if not isinstance(index, int) or index < -1:
            errors.append(
                f"instruction alignment: invalid index {index!r}: {event.event_id}"
            )
            continue
        membership = block.get("membership")
        if (index == -1) != (membership == "unscheduled"):
            errors.append(
                f"instruction alignment: membership/index mismatch: {event.event_id}"
            )
        if membership == "aligned" and not block.get("text"):
            errors.append(
                f"instruction alignment: aligned index without text: {event.event_id}"
            )
        if membership == "unresolved":
            out_of_range.append(event.event_id)
    run_check("instruction_alignment", mark)

    # 3. Temporal integrity (audit section 11.3).
    mark = len(errors)
    by_video: dict[str, list[EventRecord]] = defaultdict(list)
    for event in events:
        if not (0 <= event.start_sec < event.end_sec):
            errors.append(
                f"temporal integrity: invalid segment range "
                f"[{event.start_sec}, {event.end_sec}]: {event.event_id}"
            )
        by_video[event.video_id].append(event)
    for video_id, video_events in sorted(by_video.items()):
        ordered = sorted(video_events, key=lambda item: (item.start_sec, item.end_sec))
        for previous, current in zip(ordered, ordered[1:]):
            if current.start_sec < previous.end_sec:
                errors.append(
                    f"temporal integrity: overlapping segments in {video_id}: "
                    f"{previous.event_id} / {current.event_id}"
                )
    run_check("temporal_integrity", mark)
    checks["media_duration"] = _check_media_durations(
        events, source_dir, errors, prober=media_prober
    )

    # 4. Mistake integrity (audit section 11.4).
    mark = len(errors)
    for event in events:
        block = event.mistake or {}
        indices = block.get("label_indices") or []
        caption = block.get("description")
        if len(indices) > 1:
            errors.append(
                f"mistake integrity: more than one mistake label: {event.event_id}"
            )
        if bool(indices) != bool(caption):
            errors.append(
                f"mistake integrity: labels/caption mismatch: {event.event_id}"
            )
    run_check("mistake_integrity", mark)

    # 5. Audit summary.
    videos_by_task: dict[str, set[str]] = defaultdict(set)
    segments_by_task: Counter = Counter()
    mistake_class_counts: Counter = Counter()
    aligned = unscheduled = unresolved = mistakes = 0
    for event in events:
        task_id = str(event.task_id or "")
        videos_by_task[task_id].add(event.video_id)
        segments_by_task[task_id] += 1
        membership = (
            event.instruction.get("membership")
            if isinstance(event.instruction, dict) else None
        )
        if membership == "aligned":
            aligned += 1
        elif membership == "unresolved":
            unresolved += 1
        else:
            unscheduled += 1
        names = (event.mistake or {}).get("label_names") or []
        if names:
            mistakes += 1
            mistake_class_counts.update(names)

    return {
        "errors": errors,
        "checks": checks,
        "summary": {
            "events": len(events),
            "videos_per_task": {
                task: len(videos) for task, videos in sorted(videos_by_task.items())
            },
            "segments_per_task": dict(sorted(segments_by_task.items())),
            "aligned_segments": aligned,
            "unscheduled_segments": unscheduled,
            "unresolved_segments": unresolved,
            "correct_segments": len(events) - mistakes,
            "mistake_segments": mistakes,
            "mistake_class_counts": dict(sorted(mistake_class_counts.items())),
            "out_of_range_instruction_events": sorted(out_of_range),
            "excluded_from_question_gold": len(out_of_range),
            "window_order_exposure": _window_order_exposure(events),
        },
    }

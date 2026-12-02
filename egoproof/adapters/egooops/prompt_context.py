"""Canonical model-visible background for EgoOops question templates."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from egoproof.io import content_hash
from egoproof.models import EventRecord, ValidationError

from .microqr import GRID_NAMES, MICROQR_SCAN_POLICY_VERSION, load_inventory
from .source import EgoOopsSource, load_official_source


PROMPT_CONTEXT_SCHEMA_VERSION = "1.1"
PROMPT_CONTEXT_POLICY_VERSION = "egooops_prompt_context_v2"
MICROQR_LEGEND_POLICY_VERSION = "egooops_microqr_legend_v1"
MICROQR_LEGEND_FPS = 2.0
MICROQR_ANCHOR_LIMIT = 3

PROMPT_CONTEXT_SOURCES = {
    "mistake_class_definitions": {
        "location": "docs/egooops_label_audit_draft_v0.2.md#4.2",
        "provenance": "audited_interpretation",
    },
    "mistake_classes": {
        "location": "EgoOops-annotations/meta/mistake_classes.json",
        "provenance": "official",
    },
    "procedures": {
        "location": "EgoOops-annotations/meta/metadata.json::instructions",
        "provenance": "official",
    },
}

MICROQR_CONTEXT_SOURCES = {
    "microqr_inventories": {
        "location": "EgoOops-annotations/meta/microqr/*.json",
        "provenance": "official",
    },
    "microqr_sightings": {
        "location": "derived/microqr_sightings/{report.json,<video_id>.jsonl}",
        "provenance": "deterministic_derived",
    },
}

MISTAKE_CLASSES = (
    "working with wrong objects",
    "grasping wrong objects and releasing them without using",
    "correction of mistake actions",
    "unintended actions",
    "working in the wrong way or moving",
    "others",
)

MISTAKE_CLASS_DEFINITIONS = (
    "The step is executed using an object different from the instruction, "
    "including an incorrect number of objects.",
    "A wrong object is picked up but released without executing the step with it.",
    "A previously incorrect execution is recognized and corrected.",
    "An accidental or unintended event occurs.",
    "The relevant object may be correct, but the execution or movement conflicts "
    "with the instruction.",
    "Another visible mistake occurs that is not covered by the preceding categories.",
)

EXECUTION_FULFILMENT_LABELS = (
    MISTAKE_CLASSES[0],
    MISTAKE_CLASSES[4],
    MISTAKE_CLASSES[3],
)

_EXECUTION_FULFILMENT_INDICES = (0, 4, 3)

UNINTENDED_ACTION_LABEL = MISTAKE_CLASSES[3]
UNINTENDED_ACTION_DEFINITION = MISTAKE_CLASS_DEFINITIONS[3]

FULFILMENT_RULE = (
    "Judge only the execution visible in the action segment against the "
    "instruction it belongs to. Select \"does not fulfil the standard "
    "procedure\" if the execution falls into one of the three listed "
    "deviation categories. Select \"fulfils the standard procedure\" if the "
    "instruction is visibly carried out and none of those categories occurs. "
    "Select \"cannot determine\" only when the visible evidence is "
    "insufficient."
)

TAXONOMY_RULE = (
    "The deviation categories listed above are the candidate answers. Select "
    "the one category that best describes the deviation visible in the action "
    "segment. Select \"cannot determine\" only when the visible evidence is "
    "insufficient to tell the categories apart."
)

CORRECTNESS_RULE = (
    "Judge only the execution visible in the action segment. Select \"mistake made\" "
    "only when an accidental or unintended event is visible in the execution, "
    "independent of whether it matches the documented procedure. Select "
    "\"performed correctly\" if the intended action is visibly carried out and no "
    "such accidental or unintended event occurs. Select \"cannot determine\" only "
    "when the visible evidence is insufficient. Whether an action belongs to the "
    "predefined step list, or otherwise deviates from the documented procedure "
    "without an accidental or unintended event occurring, does not by itself "
    "determine whether it is a mistake."
)

WINDOW_SEQUENCE_RULE = (
    "This clip is one continuous, unedited excerpt covering three consecutive "
    "annotated action segments; the unannotated gaps between them are included. "
    "Report the order in which the actions actually appear in the clip, not the "
    "order a procedure would prescribe. The same action may appear more than "
    "once, and an action that is not part of the procedure is named as such in "
    "the options. If the actions or their order cannot be identified, select "
    "\"cannot determine\"."
)

WINDOW_ORDER_RULE = (
    "This clip is one continuous, unedited excerpt covering three consecutive "
    "annotated action segments; the unannotated gaps between them are included. "
    "Use the documented procedure as the expected order. The observed order is "
    "\"not consistent\" whenever the three segments depart from the documented "
    "sequence in any way: a documented step is performed out of sequence, a "
    "documented step is skipped, a step is interrupted partway and resumed later, "
    "or an action not described in the procedure is inserted. It is "
    "\"consistent\" only when the segments carry out consecutive documented steps "
    "in their documented order. If the steps or their order cannot be identified, "
    "select \"cannot determine\"."
)

OBSERVED_ORDER_RULE = (
    "One step is observed before another only when its action segment ends no later "
    "than the other segment starts. If the steps or their order cannot be identified, "
    "select \"cannot determine\"."
)

DURATION_BIN_RULE = (
    "Measure only the annotated action segment; context padding is not part of the "
    "duration. The bins are: under 5 seconds; 5 to under 10 seconds; 10 to under 20 "
    "seconds; 20 to under 40 seconds; 40 to under 80 seconds; and 80 seconds or more. "
    "Select \"cannot determine\" only when the available evidence is insufficient to "
    "place the duration in any bin."
)

TEMPORAL_LOCALIZATION_RULE = (
    "Time is measured in seconds from the first frame of this clip, which is "
    "0.0 seconds; the clip is one continuous, unedited excerpt. Report the "
    "start and the end of the step itself, not of the surrounding context. The "
    "step is fully contained in the clip, so both times fall inside it."
)

DURATION_COMPARE_RULE = (
    "Compare only the annotated action segments; context padding is not part of either "
    "duration. Treat the durations as about the same when their absolute difference is "
    "at most the larger of 1 second and 10% of the longer duration. Select "
    "\"cannot determine\" only when the available evidence is insufficient to compare "
    "the two durations."
)


def assemble_prompt_context(
    instructions: Mapping[str, Sequence[str]],
    mistake_classes: Sequence[str],
    *,
    microqr: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble validated context from already loaded official source fields."""
    if tuple(mistake_classes) != MISTAKE_CLASSES:
        raise ValidationError(
            "EgoOops official mistake taxonomy does not match the audited six-class list"
        )
    sources = dict(PROMPT_CONTEXT_SOURCES)
    if microqr is not None:
        sources.update(MICROQR_CONTEXT_SOURCES)
    payload: dict[str, Any] = {
        "dataset": "egooops",
        "policy_version": PROMPT_CONTEXT_POLICY_VERSION,
        "schema_version": PROMPT_CONTEXT_SCHEMA_VERSION,
        "sources": sources,
        "procedures": {
            task_id: [
                {"index": index, "text": text}
                for index, text in enumerate(task_instructions)
            ]
            for task_id, task_instructions in sorted(instructions.items())
        },
        "mistake_taxonomy": [
            {
                "definition": definition,
                "definition_provenance": "audited_interpretation",
                "index": index,
                "label": label,
                "label_provenance": "official",
            }
            for index, (label, definition) in enumerate(
                zip(MISTAKE_CLASSES, MISTAKE_CLASS_DEFINITIONS)
            )
        ],
    }
    if microqr is not None:
        payload["microqr"] = dict(microqr)
    payload["content_hash"] = content_hash(payload)
    validate_prompt_context(payload)
    return payload


def build_prompt_context(source_dir: str | Path) -> dict[str, Any]:
    """Build the complete official procedure context and audited taxonomy."""
    source_dir = Path(source_dir)
    source = load_official_source(source_dir)
    microqr = _load_microqr_context(source_dir, source)
    return assemble_prompt_context(
        source.instructions,
        source.mistake_classes,
        microqr=microqr,
    )


def _read_json_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValidationError(f"invalid {label}: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValidationError(f"{label} must be an object: {path}")
    return value


def _normalize_microqr_track(
    value: Any,
    *,
    path: Path,
    line_number: int,
    task_id: str,
    video_id: str,
    inventory: Mapping[str, str],
    fps: float,
) -> dict[str, Any]:
    location = f"{path}:{line_number}"
    if not isinstance(value, Mapping):
        raise ValidationError(f"MicroQR track must be an object: {location}")
    marker = value.get("marker")
    if not isinstance(marker, str) or marker not in inventory:
        raise ValidationError(f"MicroQR track has an unknown marker: {location}")
    if value.get("object_name") != inventory[marker]:
        raise ValidationError(f"MicroQR track object name mismatch: {location}")
    if value.get("task_id") != task_id or value.get("video_id") != video_id:
        raise ValidationError(f"MicroQR track source identity mismatch: {location}")
    if value.get("policy_version") != MICROQR_SCAN_POLICY_VERSION:
        raise ValidationError(f"MicroQR track policy mismatch: {location}")
    grid = value.get("grid")
    if grid not in GRID_NAMES:
        raise ValidationError(f"MicroQR track has an invalid grid: {location}")
    start = value.get("t_start")
    end = value.get("t_end")
    hits = value.get("hit_count")
    if (
        not isinstance(start, (int, float))
        or isinstance(start, bool)
        or not math.isfinite(start)
        or not isinstance(end, (int, float))
        or isinstance(end, bool)
        or not math.isfinite(end)
        or float(start) < 0
        or float(end) < float(start)
    ):
        raise ValidationError(f"MicroQR track has an invalid interval: {location}")
    if not isinstance(hits, int) or isinstance(hits, bool) or hits <= 0:
        raise ValidationError(f"MicroQR track has an invalid hit count: {location}")
    expected_end = float(start) + (hits - 1) / fps
    if not math.isclose(float(end), expected_end, abs_tol=0.051):
        raise ValidationError(
            f"MicroQR track interval does not match its hit count: {location}"
        )
    return {
        "grid": grid,
        "hit_count": hits,
        "marker": marker,
        "t_end": round(float(end), 1),
        "t_start": round(float(start), 1),
    }


def _load_microqr_context(
    source_dir: Path,
    source: EgoOopsSource,
) -> dict[str, Any] | None:
    inventory_dir = source_dir / "EgoOops-annotations" / "meta" / "microqr"
    sightings_dir = source_dir / "derived" / "microqr_sightings"
    if not sightings_dir.exists():
        return None
    if not sightings_dir.is_dir():
        raise ValidationError(f"MicroQR sightings path is not a directory: {sightings_dir}")
    if not inventory_dir.is_dir():
        raise ValidationError(
            f"MicroQR sightings exist without official inventories: {inventory_dir}"
        )

    report_path = sightings_dir / "report.json"
    if not report_path.is_file():
        raise ValidationError(f"MicroQR sightings report not found: {report_path}")
    report = _read_json_object(report_path, "MicroQR sightings report")
    if report.get("policy_version") != MICROQR_SCAN_POLICY_VERSION:
        raise ValidationError("MicroQR sightings report has an unsupported policy")
    fps = report.get("fps")
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isfinite(fps)
        or not math.isclose(float(fps), MICROQR_LEGEND_FPS)
    ):
        raise ValidationError(
            f"MicroQR legend requires a {MICROQR_LEGEND_FPS:g} FPS scan report"
        )

    instructions = source.instructions
    inventories: dict[str, dict[str, str]] = {}
    for path in sorted(inventory_dir.glob("*.json")):
        task_id = path.stem
        if task_id not in instructions:
            raise ValidationError(f"MicroQR inventory has an unknown task: {task_id}")
        inventories[task_id] = load_inventory(path)

    official_video_tasks = {segment.video_id: segment.task_id for segment in source.segments}
    results = report.get("results")
    if not isinstance(results, list):
        raise ValidationError("MicroQR sightings report results must be an array")
    available_videos: list[str] = []
    video_tasks: dict[str, str] = {}
    sightings: dict[str, list[dict[str, Any]]] = {}
    seen_report_videos: set[str] = set()
    for result in results:
        if not isinstance(result, Mapping):
            raise ValidationError("MicroQR sightings report result must be an object")
        video_id = result.get("video_id")
        task_id = result.get("task_id")
        if (
            not isinstance(video_id, str)
            or video_id not in official_video_tasks
            or official_video_tasks[video_id] != task_id
        ):
            raise ValidationError("MicroQR sightings report has an invalid video/task pair")
        if video_id in seen_report_videos:
            raise ValidationError(f"duplicate MicroQR report video: {video_id}")
        seen_report_videos.add(video_id)
        if result.get("status") not in {"completed", "skipped"}:
            continue
        if task_id not in inventories:
            raise ValidationError(f"missing MicroQR inventory for task: {task_id}")
        jsonl_path = sightings_dir / f"{video_id}.jsonl"
        if not jsonl_path.is_file():
            raise ValidationError(
                f"completed MicroQR video has no JSONL output: {video_id}"
            )
        normalized: list[dict[str, Any]] = []
        seen_tracks: set[tuple[Any, ...]] = set()
        for line_number, line in enumerate(
            jsonl_path.read_text(encoding="utf-8").splitlines(), 1
        ):
            if not line.strip():
                continue
            try:
                raw_track = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(
                    f"invalid MicroQR JSONL at {jsonl_path}:{line_number}: {exc}"
                ) from exc
            track = _normalize_microqr_track(
                raw_track,
                path=jsonl_path,
                line_number=line_number,
                task_id=task_id,
                video_id=video_id,
                inventory=inventories[task_id],
                fps=float(fps),
            )
            identity = (
                track["marker"], track["t_start"], track["t_end"], track["grid"]
            )
            if identity in seen_tracks:
                raise ValidationError(f"duplicate MicroQR track: {jsonl_path}:{line_number}")
            seen_tracks.add(identity)
            normalized.append(track)
        normalized.sort(
            key=lambda item: (
                item["t_start"], item["t_end"], int(item["marker"]), item["grid"]
            )
        )
        available_videos.append(video_id)
        video_tasks[video_id] = task_id
        sightings[video_id] = normalized

    return {
        "available_videos": sorted(available_videos),
        "fps": float(fps),
        "inventory": {
            task_id: dict(inventory)
            for task_id, inventory in sorted(inventories.items())
        },
        "policy_version": MICROQR_LEGEND_POLICY_VERSION,
        "scan_policy_version": MICROQR_SCAN_POLICY_VERSION,
        "sightings": {video_id: sightings[video_id] for video_id in sorted(sightings)},
        "video_tasks": {video_id: video_tasks[video_id] for video_id in sorted(video_tasks)},
    }


def validate_prompt_context(value: Mapping[str, Any]) -> None:
    """Fail closed if prompt context is incomplete, reordered, or modified."""
    if not isinstance(value, Mapping):
        raise ValidationError("EgoOops prompt context must be an object")
    if value.get("dataset") != "egooops":
        raise ValidationError("EgoOops prompt context has the wrong dataset")
    if value.get("schema_version") != PROMPT_CONTEXT_SCHEMA_VERSION:
        raise ValidationError("unsupported EgoOops prompt-context schema version")
    if value.get("policy_version") != PROMPT_CONTEXT_POLICY_VERSION:
        raise ValidationError("unsupported EgoOops prompt-context policy version")
    expected_sources = dict(PROMPT_CONTEXT_SOURCES)
    if "microqr" in value:
        expected_sources.update(MICROQR_CONTEXT_SOURCES)
    if value.get("sources") != expected_sources:
        raise ValidationError("EgoOops prompt-context provenance is incomplete")
    recorded_hash = value.get("content_hash")
    unhashed = dict(value)
    unhashed.pop("content_hash", None)
    if not isinstance(recorded_hash, str) or recorded_hash != content_hash(unhashed):
        raise ValidationError("EgoOops prompt-context content hash mismatch")

    procedures = value.get("procedures")
    if not isinstance(procedures, Mapping) or not procedures:
        raise ValidationError("EgoOops prompt context has no procedures")
    for task_id, steps in procedures.items():
        if not isinstance(task_id, str) or not task_id or not isinstance(steps, list) or not steps:
            raise ValidationError("EgoOops prompt context has an invalid procedure")
        expected_indices = list(range(len(steps)))
        indices = [step.get("index") if isinstance(step, Mapping) else None for step in steps]
        texts = [step.get("text") if isinstance(step, Mapping) else None for step in steps]
        if indices != expected_indices or any(
            not isinstance(text, str) or not text.strip() for text in texts
        ):
            raise ValidationError(f"invalid ordered procedure in prompt context: {task_id}")

    taxonomy = value.get("mistake_taxonomy")
    if not isinstance(taxonomy, list) or len(taxonomy) != len(MISTAKE_CLASSES):
        raise ValidationError("EgoOops prompt context has an invalid mistake taxonomy")
    expected_taxonomy = [
        {
            "definition": definition,
            "definition_provenance": "audited_interpretation",
            "index": index,
            "label": label,
            "label_provenance": "official",
        }
        for index, (label, definition) in enumerate(
            zip(MISTAKE_CLASSES, MISTAKE_CLASS_DEFINITIONS)
        )
    ]
    if taxonomy != expected_taxonomy:
        raise ValidationError("EgoOops prompt context taxonomy is incomplete or reordered")

    if "microqr" in value:
        _validate_microqr_context(value["microqr"], procedures)


def _validate_microqr_context(
    value: Any,
    procedures: Mapping[str, Any],
) -> None:
    if not isinstance(value, Mapping) or set(value) != {
        "available_videos",
        "fps",
        "inventory",
        "policy_version",
        "scan_policy_version",
        "sightings",
        "video_tasks",
    }:
        raise ValidationError("EgoOops prompt context has an invalid MicroQR block")
    if value.get("policy_version") != MICROQR_LEGEND_POLICY_VERSION:
        raise ValidationError("unsupported EgoOops MicroQR legend policy")
    if value.get("scan_policy_version") != MICROQR_SCAN_POLICY_VERSION:
        raise ValidationError("unsupported EgoOops MicroQR scan policy")
    fps = value.get("fps")
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or not math.isclose(float(fps), MICROQR_LEGEND_FPS)
    ):
        raise ValidationError("EgoOops MicroQR legend has an invalid FPS")

    inventory = value.get("inventory")
    if not isinstance(inventory, Mapping) or not inventory:
        raise ValidationError("EgoOops MicroQR legend has no inventories")
    for task_id, entries in inventory.items():
        if task_id not in procedures or not isinstance(entries, Mapping) or not entries:
            raise ValidationError("EgoOops MicroQR legend has an invalid inventory")
        if any(
            not isinstance(marker, str)
            or not marker.isdigit()
            or int(marker) <= 0
            or not isinstance(name, str)
            or not name.strip()
            for marker, name in entries.items()
        ):
            raise ValidationError(f"invalid MicroQR inventory: {task_id}")

    available = value.get("available_videos")
    sightings = value.get("sightings")
    video_tasks = value.get("video_tasks")
    if (
        not isinstance(available, list)
        or not all(isinstance(video_id, str) and video_id for video_id in available)
        or available != sorted(available)
        or len(available) != len(set(available))
        or not isinstance(sightings, Mapping)
        or not isinstance(video_tasks, Mapping)
        or set(available) != set(sightings)
        or set(available) != set(video_tasks)
    ):
        raise ValidationError("EgoOops MicroQR available-video index is inconsistent")
    for video_id in available:
        task_id = video_tasks.get(video_id)
        tracks = sightings.get(video_id)
        if (
            not isinstance(video_id, str)
            or not video_id
            or task_id not in inventory
            or not isinstance(tracks, list)
        ):
            raise ValidationError(f"invalid MicroQR video entry: {video_id}")
        canonical: list[tuple[Any, ...]] = []
        seen_tracks: set[tuple[Any, ...]] = set()
        observations: dict[tuple[str, float], str] = {}
        for track in tracks:
            if not isinstance(track, Mapping) or set(track) != {
                "grid", "hit_count", "marker", "t_end", "t_start"
            }:
                raise ValidationError(f"invalid MicroQR track: {video_id}")
            marker = track.get("marker")
            grid = track.get("grid")
            hits = track.get("hit_count")
            start = track.get("t_start")
            end = track.get("t_end")
            if (
                not isinstance(marker, str)
                or marker not in inventory[task_id]
                or not isinstance(grid, str)
                or grid not in GRID_NAMES
                or not isinstance(hits, int)
                or isinstance(hits, bool)
                or hits <= 0
                or not isinstance(start, (int, float))
                or isinstance(start, bool)
                or not math.isfinite(start)
                or not isinstance(end, (int, float))
                or isinstance(end, bool)
                or not math.isfinite(end)
                or float(start) < 0
                or float(end) < float(start)
                or not math.isclose(
                    float(end), float(start) + (hits - 1) / float(fps), abs_tol=0.051
                )
            ):
                raise ValidationError(f"invalid MicroQR track values: {video_id}")
            identity = (float(start), float(end), int(marker), grid)
            if identity in seen_tracks:
                raise ValidationError(f"duplicate MicroQR track: {video_id}")
            seen_tracks.add(identity)
            canonical.append(identity)
            for index in range(hits):
                timestamp = round(float(start) + index / float(fps), 9)
                observation_key = (marker, timestamp)
                previous_grid = observations.setdefault(observation_key, grid)
                if previous_grid != grid:
                    raise ValidationError(
                        f"conflicting MicroQR observation geometry: {video_id}"
                    )
        if canonical != sorted(canonical):
            raise ValidationError(f"MicroQR tracks are not canonical: {video_id}")


def _procedure(value: Mapping[str, Any], task_id: str) -> list[Mapping[str, Any]]:
    # The workflow and gate entry points validate the complete context once.
    # Avoid hashing and walking the full sightings index for every question.
    procedures = value.get("procedures")
    if not isinstance(procedures, Mapping):
        raise ValidationError("EgoOops prompt context has no procedures")
    steps = procedures.get(task_id)
    if not isinstance(steps, list) or not steps:
        raise ValidationError(f"missing official procedure for task: {task_id}")
    return steps


def _procedure_text(steps: Sequence[Mapping[str, Any]]) -> str:
    return "\n".join(
        f'{int(step["index"]) + 1}. {step["text"]}'
        for step in steps
    )


def _execution_fulfilment_taxonomy_text() -> str:
    return "\n".join(
        f"{position}. {MISTAKE_CLASSES[index]}: {MISTAKE_CLASS_DEFINITIONS[index]}"
        for position, index in enumerate(_EXECUTION_FULFILMENT_INDICES, start=1)
    )


def _step_text(event: EventRecord) -> str:
    instruction = event.instruction or {}
    text = instruction.get("text") if isinstance(instruction, Mapping) else None
    return text if isinstance(text, str) and text else "unidentified action segment"


def _step_number(event: EventRecord) -> str:
    instruction = event.instruction or {}
    index = instruction.get("index") if isinstance(instruction, Mapping) else None
    return str(index + 1) if isinstance(index, int) and index >= 0 else "unknown"


def _ordered_unique_clip_spans(
    events: Sequence[EventRecord],
    clip_spans: Mapping[str, Sequence[float]],
) -> tuple[str, list[tuple[float, float]]]:
    if not events:
        raise ValidationError("authoritative background requires at least one event")
    event_ids = [event.event_id for event in events]
    if set(clip_spans) != set(event_ids):
        raise ValidationError("authoritative background clip spans do not match events")
    video_ids = {event.video_id for event in events}
    if len(video_ids) != 1:
        raise ValidationError("one question may reference only one source video")
    labeled: list[tuple[float, float, str]] = []
    for event_id, raw_span in clip_spans.items():
        if (
            not isinstance(raw_span, Sequence)
            or isinstance(raw_span, (str, bytes))
            or len(raw_span) != 2
        ):
            raise ValidationError(f"invalid authoritative clip span: {event_id}")
        start, end = raw_span
        if (
            not isinstance(start, (int, float))
            or isinstance(start, bool)
            or not math.isfinite(start)
            or not isinstance(end, (int, float))
            or isinstance(end, bool)
            or not math.isfinite(end)
            or float(start) < 0
            or float(start) >= float(end)
        ):
            raise ValidationError(f"invalid authoritative clip span: {event_id}")
        labeled.append((float(start), float(end), event_id.rsplit(":", 1)[-1]))
    labeled.sort()
    spans = list(dict.fromkeys((start, end) for start, end, _ in labeled))
    return next(iter(video_ids)), spans


def _format_anchor(timestamp: float, grid: str) -> str:
    return f"{timestamp:.1f}s {GRID_NAMES[grid]} ({grid})"


def _render_microqr_legend(
    *,
    task_id: str,
    events: Sequence[EventRecord],
    clip_spans: Mapping[str, Sequence[float]],
    prompt_context: Mapping[str, Any],
) -> tuple[str, dict[str, Any]] | None:
    microqr = prompt_context.get("microqr")
    if not isinstance(microqr, Mapping):
        return None
    video_id, spans = _ordered_unique_clip_spans(events, clip_spans)
    available = microqr.get("available_videos")
    if not isinstance(available, list) or video_id not in available:
        return None
    video_tasks = microqr.get("video_tasks")
    inventories = microqr.get("inventory")
    sightings = microqr.get("sightings")
    fps = microqr.get("fps")
    if (
        not isinstance(video_tasks, Mapping)
        or video_tasks.get(video_id) != task_id
        or not isinstance(inventories, Mapping)
        or not isinstance(inventories.get(task_id), Mapping)
        or not isinstance(sightings, Mapping)
        or not isinstance(sightings.get(video_id), list)
        or not isinstance(fps, (int, float))
    ):
        raise ValidationError(f"invalid MicroQR context for video: {video_id}")
    inventory = inventories[task_id]
    tracks = sightings[video_id]

    lines = [
        "Object markers (Micro QR labels physically attached to objects in this task):",
        "  " + "; ".join(
            f"{marker} = {name}"
            for marker, name in sorted(inventory.items(), key=lambda item: int(item[0]))
        ),
        "Markers decoded in this clip, by media segment:",
    ]
    segment_diagnostics: list[dict[str, Any]] = []
    all_markers: set[str] = set()
    total_hits = 0
    total_anchors = 0
    for segment_index, (span_start, span_end) in enumerate(spans, 1):
        by_marker: dict[str, list[tuple[float, str]]] = {}
        seen_observations: dict[tuple[str, float], str] = {}
        for track in tracks:
            marker = str(track["marker"])
            grid = str(track["grid"])
            for hit_index in range(int(track["hit_count"])):
                source_time = round(
                    float(track["t_start"]) + hit_index / float(fps), 9
                )
                if not span_start <= source_time < span_end:
                    continue
                observation_key = (marker, source_time)
                previous_grid = seen_observations.setdefault(observation_key, grid)
                if previous_grid != grid:
                    raise ValidationError(
                        f"conflicting MicroQR observation geometry: {video_id}"
                    )
        for (marker, source_time), grid in seen_observations.items():
            by_marker.setdefault(marker, []).append(
                (round(source_time - span_start, 1), grid)
            )

        marker_count = len(by_marker)
        matched_hits = sum(len(values) for values in by_marker.values())
        rendered_anchors = 0
        all_markers.update(by_marker)
        total_hits += matched_hits
        if not by_marker:
            lines.append(f"  Segment {segment_index}: no marker decoded.")
        else:
            lines.append(f"  Segment {segment_index}:")
            for marker in sorted(by_marker, key=int):
                observations = sorted(by_marker[marker])
                anchor_indices = sorted({
                    0,
                    (len(observations) - 1) // 2,
                    len(observations) - 1,
                })
                anchors = [observations[index] for index in anchor_indices]
                if len(anchors) > MICROQR_ANCHOR_LIMIT:
                    raise AssertionError("MicroQR anchor limit exceeded")
                rendered_anchors += len(anchors)
                anchor_text = ", ".join(
                    _format_anchor(timestamp, grid) for timestamp, grid in anchors
                )
                lines.append(
                    f"    {inventory[marker]} (marker {marker}): "
                    f"{len(observations)} decoded frames; anchors {anchor_text}."
                )
        total_anchors += rendered_anchors
        segment_diagnostics.append({
            "legend_marker_count": marker_count,
            "matched_hit_count": matched_hits,
            "rendered_anchor_count": rendered_anchors,
            "source_span": [span_start, span_end],
        })
    lines.extend([
        "When multiple media segments are present, black frames separate them.",
        "A marker is listed only when it was decoded; its absence does not prove the object is absent.",
        "Positions use a 3x3 grid over the source frame. No marker is associated with the hand.",
    ])
    diagnostics = {
        "legend_marker_count": len(all_markers),
        "matched_hit_count": total_hits,
        "policy_version": MICROQR_LEGEND_POLICY_VERSION,
        "rendered_anchor_count": total_anchors,
        "segments": segment_diagnostics,
        "video_id": video_id,
    }
    return "\n".join(lines), diagnostics


def build_authoritative_spec(
    implementation: str,
    task_id: str,
    events: Sequence[EventRecord],
    prompt_context: Mapping[str, Any],
    clip_spans: Mapping[str, Sequence[float]],
) -> dict[str, Any]:
    """Render the minimal sufficient, answer-independent background for a question."""
    steps = _procedure(prompt_context, task_id)
    procedure = _procedure_text(steps)
    if not events:
        raise ValidationError("authoritative background requires at least one event")
    if any(event.task_id != task_id for event in events):
        raise ValidationError("authoritative background events have mixed tasks")

    if implementation == "step_existence":
        text = (
            f"Predefined procedure for task {task_id}:\n{procedure}\n"
            "This list defines the candidate action space. If the clip clearly "
            "shows an action that is not one of these listed options, select "
            "\"another visible action not listed above\". If you genuinely "
            "cannot tell what action is shown, select \"cannot determine\"."
        )
    elif implementation == "duration_value":
        text = (
            f'Target procedure step {_step_number(events[0])}: '
            f'"{_step_text(events[0])}".\n{DURATION_BIN_RULE}'
        )
    elif implementation == "duration_compare":
        if len(events) != 2:
            raise ValidationError("duration comparison background requires two events")
        text = (
            "Compared steps: the first indicated action segment and the second "
            f"indicated action segment.\n{DURATION_COMPARE_RULE}"
        )
    elif implementation == "correct_or_mistake":
        text = (
            f"Predefined procedure for task {task_id}:\n{procedure}\n"
            f"Unintended-action definition: {UNINTENDED_ACTION_DEFINITION}\n"
            + CORRECTNESS_RULE
        )
    elif implementation in {"execution_mistake_fulfilment", "execution_mistake_taxonomy"}:
        text = (
            f"Predefined procedure for task {task_id}:\n{procedure}\n"
            f"Deviation categories for this probe:\n"
            f"{_execution_fulfilment_taxonomy_text()}\n"
            + (
                FULFILMENT_RULE
                if implementation == "execution_mistake_fulfilment"
                else TAXONOMY_RULE
            )
        )
    elif implementation == "instruction_membership":
        text = (
            f"Predefined procedure for task {task_id}:\n{procedure}\n"
            "An action belongs to a predefined step only when the visible action can be "
            "identified as one of the listed procedure steps."
        )
    elif implementation == "observed_order":
        text = OBSERVED_ORDER_RULE
    elif implementation == "window_action_sequence":
        # No procedure text here on purpose: two thirds of the gold sequences
        # are the documented order, so supplying it would let the question be
        # answered from the text alone. See the design document.
        text = WINDOW_SEQUENCE_RULE
    elif implementation == "window_order_consistency":
        # The window is deliberately not tied to a particular triple of
        # documented steps, so the whole procedure is the reference. Naming the
        # steps here would give away which ones the clip is supposed to show.
        text = (
            f"Documented procedure for task {task_id}:\n{procedure}\n"
            f"{WINDOW_ORDER_RULE}"
        )
    elif implementation == "temporal_localization":
        # Names the step being located and the coordinate system, and nothing
        # about where it falls: the boundary is exactly what is being asked.
        text = (
            f'Target procedure step {_step_number(events[0])}: '
            f'"{_step_text(events[0])}".\n{TEMPORAL_LOCALIZATION_RULE}'
        )
    else:
        raise ValidationError(
            f"no model-visible authoritative background for template: {implementation}"
        )

    legend = _render_microqr_legend(
        task_id=task_id,
        events=events,
        clip_spans=clip_spans,
        prompt_context=prompt_context,
    )
    if legend is not None:
        legend_text, diagnostics = legend
        text = f"{text}\n\n{legend_text}"

    context_hash = str(prompt_context["content_hash"])
    spec = {
        "background_policy_version": PROMPT_CONTEXT_POLICY_VERSION,
        "prompt_context_hash": context_hash,
        "required": True,
        "source_id": f"egooops:{context_hash}:task:{task_id}:{implementation}",
        "sources": prompt_context["sources"],
        "text": text,
    }
    if legend is not None:
        spec["microqr_diagnostics"] = diagnostics
    return spec


BADGE_LEGEND_POLICY_VERSION = "egooops_microqr_legend_v2_badge"
BADGE_BACKGROUND_POLICY_VERSION = "egooops_prompt_context_v3_badge"
LEGACY_MARKER_HEADER = "Object markers (Micro QR labels physically attached to objects in this task):"


def render_badge_legend(inventory: Mapping[str, str]) -> str:
    """Task-level mapping only: never consumes sightings, events, or gold."""
    if not inventory or any(not str(k).isdigit() or not isinstance(v, str) or not v.strip()
                            for k, v in inventory.items()):
        raise ValidationError("badge legend requires a nonempty official inventory")
    return (
        'Magenta badges labelled Q<number> identify decoded object markers in the video. '
        'The task-level legend below maps badge numbers to object names.\n'
        + '; '.join(f'Q{marker} = {name}' for marker, name in sorted(inventory.items(), key=lambda item: int(item[0])))
        + '\nA badge identifies an object; it does not establish that the object is being handled '
        'or that a particular action is occurring. An absent badge does not imply that the object is absent.'
    )


def adapt_badge_spec(spec: Mapping[str, Any], task_id: str,
                     inventory: Mapping[str, str]) -> dict[str, Any]:
    """Adapt a frozen legacy background while preserving its task rules verbatim."""
    text = spec["text"]
    if text.count(LEGACY_MARKER_HEADER) != 1:
        raise ValidationError("expected exactly one legacy marker block; refusing ambiguous migration")
    base, _ = text.split(LEGACY_MARKER_HEADER)
    base = base.rstrip()
    sources = {k: v for k, v in spec["sources"].items() if k != "microqr_sightings"}
    sources["microqr_inventories"] = MICROQR_CONTEXT_SOURCES["microqr_inventories"]
    legend = render_badge_legend(inventory)
    context_hash = content_hash({"policy": BADGE_LEGEND_POLICY_VERSION,
                                 "task_id": task_id, "inventory": dict(inventory)})
    updated = {k: v for k, v in spec.items() if k != "microqr_diagnostics"}
    updated.update({
        "text": base + "\n\n" + legend,
        "background_policy_version": BADGE_BACKGROUND_POLICY_VERSION,
        "marker_policy_version": BADGE_LEGEND_POLICY_VERSION,
        "prompt_context_hash": content_hash({"base": base, "legend_context_hash": context_hash, "sources": sources}),
        "sources": sources,
    })
    updated["source_id"] = f"egooops:{updated['prompt_context_hash']}:task:{task_id}:badge"
    return updated

"""Strict reader for the official EgoOops annotation repository."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from egoproof.models import ValidationError


@dataclass(frozen=True)
class SourceSegment:
    task_id: str
    video_id: str
    video_index: int
    segment_index: int
    start: float
    end: float
    instruction_index: int
    mistake_class_indices: tuple[int, ...]
    caption: str


@dataclass(frozen=True)
class EgoOopsSource:
    metadata_path: Path
    mistake_classes_path: Path
    instructions: dict[str, tuple[str, ...]]
    mistake_classes: tuple[str, ...]
    segments: tuple[SourceSegment, ...]


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(f"EgoOops source: {message}")


def load_official_source(source_dir: str | Path) -> EgoOopsSource:
    """Load and validate metadata.json without legacy intermediate labels."""
    source_dir = Path(source_dir)
    meta_dir = source_dir / "EgoOops-annotations" / "meta"
    metadata_path = meta_dir / "metadata.json"
    mistake_classes_path = meta_dir / "mistake_classes.json"
    if not metadata_path.is_file():
        raise FileNotFoundError(f"EgoOops metadata not found: {metadata_path}")
    if not mistake_classes_path.is_file():
        raise FileNotFoundError(f"EgoOops mistake classes not found: {mistake_classes_path}")

    metadata: Any = json.loads(metadata_path.read_text(encoding="utf-8"))
    mistake_classes_raw: Any = json.loads(mistake_classes_path.read_text(encoding="utf-8"))
    _require(isinstance(metadata, dict), "metadata root must be an object")
    _require(isinstance(metadata.get("videos"), list), "videos must be an array")
    _require(isinstance(metadata.get("instructions"), dict), "instructions must be an object")
    _require(
        isinstance(mistake_classes_raw, list)
        and all(isinstance(item, str) and item.strip() for item in mistake_classes_raw),
        "mistake_classes.json must be an array of non-empty strings",
    )

    instructions: dict[str, tuple[str, ...]] = {}
    for task_id, values in metadata["instructions"].items():
        _require(isinstance(task_id, str) and task_id, "instruction task ID must be non-empty")
        _require(
            isinstance(values, list)
            and all(isinstance(item, str) and item.strip() for item in values),
            f"instructions[{task_id!r}] must be an array of non-empty strings",
        )
        instructions[task_id] = tuple(values)

    segments: list[SourceSegment] = []
    seen_videos: set[str] = set()
    for video_index, video in enumerate(metadata["videos"]):
        location = f"videos[{video_index}]"
        _require(isinstance(video, dict), f"{location} must be an object")
        task_id = video.get("task_id")
        video_id = video.get("video_id")
        raw_segments = video.get("segments")
        _require(isinstance(task_id, str) and task_id in instructions,
                 f"{location}.task_id is missing or unknown")
        _require(isinstance(video_id, str) and video_id, f"{location}.video_id is required")
        _require(video_id not in seen_videos, f"duplicate video_id {video_id!r}")
        _require(isinstance(raw_segments, list), f"{location}.segments must be an array")
        seen_videos.add(video_id)
        for segment_index, segment in enumerate(raw_segments):
            segment_location = f"{location}.segments[{segment_index}]"
            _require(isinstance(segment, dict), f"{segment_location} must be an object")
            start = segment.get("startTime")
            end = segment.get("endTime")
            instruction_index = segment.get("instruction")
            labels = segment.get("labels", [])
            caption = segment.get("caption", "")
            _require(isinstance(start, (int, float)) and not isinstance(start, bool),
                     f"{segment_location}.startTime must be numeric")
            _require(isinstance(end, (int, float)) and not isinstance(end, bool),
                     f"{segment_location}.endTime must be numeric")
            _require(isinstance(instruction_index, int) and not isinstance(instruction_index, bool),
                     f"{segment_location}.instruction must be an integer")
            _require(isinstance(labels, list)
                     and all(isinstance(item, int) and not isinstance(item, bool) for item in labels),
                     f"{segment_location}.labels must be an array of integers")
            _require(
                all(0 <= item < len(mistake_classes_raw) for item in labels),
                f"{segment_location}.labels contains an unknown mistake-class index",
            )
            _require(isinstance(caption, str), f"{segment_location}.caption must be a string")
            segments.append(SourceSegment(
                task_id=task_id,
                video_id=video_id,
                video_index=video_index,
                segment_index=segment_index,
                start=float(start),
                end=float(end),
                instruction_index=instruction_index,
                mistake_class_indices=tuple(labels),
                caption=caption,
            ))

    return EgoOopsSource(
        metadata_path=metadata_path,
        mistake_classes_path=mistake_classes_path,
        instructions=instructions,
        mistake_classes=tuple(mistake_classes_raw),
        segments=tuple(segments),
    )

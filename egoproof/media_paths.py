"""Locate a source video from a label or video path."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

DEFAULT_BENCHMARK_DIR = Path(__file__).resolve().parent.parent


def infer_video_id(path: str) -> str:
    """Infer video_id from a video or label path, such as P03_sandwich.avi.labels -> P03_sandwich."""
    name = Path(path).name
    if name.endswith(".avi.labels"):
        return name[:-len(".avi.labels")]
    if name.endswith(".labels"):
        name = name[:-len(".labels")]
    for suffix in (".avi", ".mp4"):
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return Path(name).stem


def resolve_video_path(
    label_path: str,
    video_path: Optional[str] = None,
    benchmark_dir: Path | str = DEFAULT_BENCHMARK_DIR,
) -> Path:
    """Find the matching video file from a label path and optional video_path."""
    benchmark_root = Path(benchmark_dir)
    if video_path:
        path = Path(video_path)
        if path.exists():
            return path
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    label = Path(label_path)
    video_id = infer_video_id(str(label))
    candidates = [
        label.with_name(f"{video_id}.mp4"),
        label.with_name(f"{video_id}.avi"),
        label.with_name(f"{video_id}.MP4"),
        label.with_name(f"{video_id}.AVI"),
        label.parent.parent / "videos" / f"{video_id}.mp4",
        label.parent.parent / "videos" / f"{video_id}.avi",
        label.parent.parent / "videos" / f"{video_id}.MP4",
        label.parent.parent / "videos" / f"{video_id}.AVI",
        benchmark_root / "videos" / f"{video_id}.mp4",
        benchmark_root / "videos" / f"{video_id}.avi",
        benchmark_root / "videos" / f"{video_id}.MP4",
        benchmark_root / "videos" / f"{video_id}.AVI",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    for ext in (".mp4", ".MP4", ".avi", ".AVI"):
        hits = list(benchmark_root.rglob(f"**/{video_id}{ext}"))
        if hits:
            return hits[0]

    raise FileNotFoundError(f"Unable to find a video file matching label file: {label_path}")

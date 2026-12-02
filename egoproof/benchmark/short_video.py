"""Lossless single-frame transport for vLLM, without invented observation times."""
from __future__ import annotations

import base64
import json
import os
import subprocess
from functools import lru_cache
from pathlib import Path

POLICY = "duplicate_single_frame_v1"


class MediaInputError(ValueError):
    """Invalid or undecodable media; never retry as a provider error."""


def binary(name: str) -> str:
    root = os.environ.get("BENCHMARK_FFMPEG_ROOT")
    return str(Path(root) / name) if root else name


@lru_cache(maxsize=8192)
def _count(path: str, size: int, mtime: int) -> int:
    result = subprocess.run([
        binary("ffprobe"), "-v", "error", "-select_streams", "v:0",
        "-count_frames", "-show_entries", "stream=nb_read_frames", "-of", "json", path,
    ], capture_output=True, text=True, timeout=300)
    if result.returncode or result.stderr.strip():
        raise MediaInputError(f"Video decode failed: {path}: {result.stderr.strip()}")
    streams = json.loads(result.stdout).get("streams", [])
    value = streams[0].get("nb_read_frames") if streams else None
    return int(value) if value not in (None, "N/A") else 0


def decoded_frame_count(path: str | Path) -> int:
    path = Path(path).resolve()
    stat = path.stat()
    return _count(str(path), stat.st_size, stat.st_mtime_ns)


def single_frame_url(path: str | Path) -> str:
    result = subprocess.run([
        binary("ffmpeg"), "-v", "error", "-threads", "1", "-i", str(path),
        "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-threads", "1", "-",
    ], capture_output=True, timeout=60)
    if result.returncode or not result.stdout:
        raise MediaInputError(f"Cannot extract sole frame: {path}")
    # vLLM's video/jpeg sequence loader uses PIL to decode each payload;
    # PNG preserves the decoded pixels, avoiding a second lossy encoding.
    frame = base64.b64encode(result.stdout).decode("ascii")
    return f"data:video/jpeg;base64,{frame},{frame}"


def evidence_status(template: str, answer_format: str) -> str:
    temporal = ("order", "sequence", "duration", "temporal_localization")
    if answer_format == "interval" or any(term in template for term in temporal):
        return "insufficient_temporal_evidence"
    return "pending_single_frame_review"

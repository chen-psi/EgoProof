"""Decode EgoOops Micro QR object markers into temporal-spatial tracks."""

from __future__ import annotations

import json
import math
import os
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

from egoproof.io import atomic_write_json, atomic_write_jsonl
from egoproof.benchmark.common import sha256_file


MICROQR_SCAN_POLICY_VERSION = "egooops_microqr_scan_v1"
MICROQR_SCHEMA_VERSION = "egooops_microqr_sightings_v2"
VIDEO_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv"}
DEFAULT_SAMPLE_FPS = 2.0
DEFAULT_MERGE_GAP_SEC = 0.5
GRID_NAMES = {
    "r1c1": "upper-left",
    "r1c2": "upper-centre",
    "r1c3": "upper-right",
    "r2c1": "middle-left",
    "r2c2": "centre",
    "r2c3": "middle-right",
    "r3c1": "lower-left",
    "r3c2": "lower-centre",
    "r3c3": "lower-right",
}


@dataclass(frozen=True)
class ScanJob:
    task_id: str
    video_id: str
    video_path: Path
    inventory_path: Path
    jsonl_path: Path
    text_path: Path


@dataclass(frozen=True)
class Detection:
    frame_index: int
    t_sec: float
    marker: str
    bbox: tuple[float, float, float, float]
    grid: str
    mode: str
    corners: tuple[tuple[float, float], ...] = ()


@dataclass(frozen=True)
class Observation:
    frame_index: int
    t_sec: float
    marker: str
    bbox: tuple[float, float, float, float]
    grid: str
    modes: tuple[str, ...]
    corners: tuple[tuple[float, float], ...] = ()


def discover_videos(
    source_dir: str | Path,
    *,
    task: str | None = None,
    video_id: str | None = None,
) -> list[tuple[str, Path]]:
    """Find source videos and return ``(task_id, path)`` pairs."""
    videos_dir = Path(source_dir) / "videos"
    if not videos_dir.is_dir():
        raise FileNotFoundError(f"EgoOops videos directory not found: {videos_dir}")
    search_root = videos_dir / task if task else videos_dir
    if task and not search_root.is_dir():
        raise FileNotFoundError(f"EgoOops task video directory not found: {search_root}")

    matches: list[tuple[str, Path]] = []
    for path in search_root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        if video_id and path.stem != video_id:
            continue
        try:
            relative = path.relative_to(videos_dir)
        except ValueError:
            continue
        if len(relative.parts) < 2:
            continue
        task_id = relative.parts[0]
        if task and task_id != task:
            continue
        matches.append((task_id, path))
    return sorted(matches, key=lambda item: (item[0], item[1].stem, str(item[1])))


def load_inventory(path: str | Path) -> dict[str, str]:
    """Load and strictly validate one task's marker-to-object mapping."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"MicroQR inventory not found: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or not value:
        raise ValueError(f"MicroQR inventory must be a non-empty object: {path}")
    inventory: dict[str, str] = {}
    for raw_marker, raw_name in value.items():
        marker = str(raw_marker).strip()
        if not marker.isdigit() or int(marker) <= 0:
            raise ValueError(f"invalid MicroQR marker {raw_marker!r} in {path}")
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(f"invalid MicroQR object name for marker {marker} in {path}")
        inventory[marker] = raw_name.strip()
    return dict(sorted(inventory.items(), key=lambda item: int(item[0])))


def build_jobs(
    source_dir: str | Path,
    out_dir: str | Path,
    *,
    task: str | None = None,
    video_id: str | None = None,
) -> list[ScanJob]:
    source_dir = Path(source_dir)
    out_dir = Path(out_dir)
    inventory_dir = source_dir / "EgoOops-annotations" / "meta" / "microqr"
    return [
        ScanJob(
            task_id=task_id,
            video_id=path.stem,
            video_path=path,
            inventory_path=inventory_dir / f"{task_id}.json",
            jsonl_path=out_dir / f"{path.stem}.jsonl",
            text_path=out_dir / f"{path.stem}.txt",
        )
        for task_id, path in discover_videos(
            source_dir, task=task, video_id=video_id
        )
    ]


def normalize_bbox(
    points: Sequence[Sequence[float]], *, scale: float = 1.0
) -> tuple[float, float, float, float]:
    """Return ``left, top, right, bottom`` in source-frame coordinates."""
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("bbox scale must be positive")
    if len(points) < 2 or any(len(point) != 2 for point in points):
        raise ValueError("barcode position must contain at least two x/y points")
    xs = [float(point[0]) / scale for point in points]
    ys = [float(point[1]) / scale for point in points]
    if not all(math.isfinite(value) for value in (*xs, *ys)):
        raise ValueError("barcode position contains a non-finite coordinate")
    return min(xs), min(ys), max(xs), max(ys)


def grid_for_bbox(
    bbox: Sequence[float], *, width: int, height: int
) -> str:
    """Quantize a bbox centre to a one-indexed 3x3 frame grid."""
    if len(bbox) != 4 or width <= 0 or height <= 0:
        raise ValueError("grid assignment requires a bbox and positive frame size")
    left, top, right, bottom = (float(value) for value in bbox)
    centre_x = min(max((left + right) / 2.0, 0.0), math.nextafter(float(width), 0.0))
    centre_y = min(max((top + bottom) / 2.0, 0.0), math.nextafter(float(height), 0.0))
    column = min(2, int(centre_x / (width / 3.0))) + 1
    row = min(2, int(centre_y / (height / 3.0))) + 1
    return f"r{row}c{column}"


def consolidate_detections(
    detections: Iterable[Detection],
    inventory: Mapping[str, str],
) -> tuple[list[Observation], list[Observation], list[Detection]]:
    """Whitelist, combine decode modes, and separate confirmed from weak hits."""
    valid: dict[tuple[int, str], list[Detection]] = defaultdict(list)
    invalid: list[Detection] = []
    for detection in detections:
        if detection.marker not in inventory:
            invalid.append(detection)
            continue
        valid[(detection.frame_index, detection.marker)].append(detection)

    observations: list[Observation] = []
    marker_frames: dict[str, set[int]] = defaultdict(set)
    for (frame_index, marker), values in sorted(valid.items()):
        # Prefer the upscaled geometry when present because it has sub-source-pixel
        # precision after coordinates are divided by two.
        representative = sorted(
            values, key=lambda item: (item.mode != "up2", item.bbox)
        )[0]
        modes = tuple(sorted({item.mode for item in values}))
        observations.append(Observation(
            frame_index=frame_index,
            t_sec=representative.t_sec,
            marker=marker,
            bbox=representative.bbox,
            grid=representative.grid,
            modes=modes,
            corners=representative.corners,
        ))
        marker_frames[marker].add(frame_index)

    confirmed: list[Observation] = []
    weak: list[Observation] = []
    for observation in observations:
        repeated = len(marker_frames[observation.marker]) >= 2
        dual_scale = {"native", "up2"}.issubset(observation.modes)
        (confirmed if repeated or dual_scale else weak).append(observation)
    return confirmed, weak, sorted(
        invalid, key=lambda item: (item.frame_index, item.marker, item.mode)
    )


def merge_tracks(
    observations: Iterable[Observation],
    inventory: Mapping[str, str],
    *,
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
    decoder_version: str = "unknown",
) -> list[dict[str, Any]]:
    """Merge adjacent confirmed sightings without inferring across grid changes."""
    if not math.isfinite(merge_gap_sec) or merge_gap_sec < 0:
        raise ValueError("merge_gap_sec must be non-negative")
    grouped: dict[tuple[str, str], list[Observation]] = defaultdict(list)
    for observation in observations:
        grouped[(observation.marker, observation.grid)].append(observation)

    tracks: list[dict[str, Any]] = []
    for (marker, grid), values in sorted(
        grouped.items(), key=lambda item: (int(item[0][0]), item[0][1])
    ):
        ordered = sorted(values, key=lambda item: (item.t_sec, item.frame_index))
        current = [ordered[0]]
        for observation in ordered[1:]:
            if observation.t_sec - current[-1].t_sec <= merge_gap_sec + 1e-9:
                current.append(observation)
            else:
                tracks.append(_track_record(
                    marker, inventory[marker], grid, current, decoder_version
                ))
                current = [observation]
        tracks.append(_track_record(
            marker, inventory[marker], grid, current, decoder_version
        ))
    return sorted(
        tracks,
        key=lambda item: (item["t_start"], item["t_end"], int(item["marker"]), item["grid"]),
    )


def _track_record(
    marker: str,
    object_name: str,
    grid: str,
    observations: Sequence[Observation],
    decoder_version: str,
) -> dict[str, Any]:
    return {
        "schema_version": MICROQR_SCHEMA_VERSION,
        "observations": [
            {"frame_index": item.frame_index, "t_sec": item.t_sec,
             "corners": [list(point) for point in item.corners],
             "bbox": list(item.bbox)} for item in observations
        ],
        "decode_modes": sorted({mode for item in observations for mode in item.modes}),
        "decoder_version": decoder_version,
        "grid": grid,
        "hit_count": len(observations),
        "marker": marker,
        "object_name": object_name,
        "policy_version": MICROQR_SCAN_POLICY_VERSION,
        "t_end": round(observations[-1].t_sec, 1),
        "t_start": round(observations[0].t_sec, 1),
    }


def render_sightings_text(
    *,
    task_id: str,
    video_id: str,
    inventory: Mapping[str, str],
    tracks: Sequence[Mapping[str, Any]],
) -> str:
    """Render the complete inventory and confirmed source-video sightings."""
    lines = [
        f"Object markers for EgoOops task {task_id}:",
        "  " + "; ".join(
            f"{marker} = {name}"
            for marker, name in sorted(inventory.items(), key=lambda item: int(item[0]))
        ),
        f"Confirmed MicroQR sightings in source video {video_id}:",
    ]
    if tracks:
        for track in tracks:
            grid = str(track["grid"])
            lines.append(
                f'  {track["object_name"]} (marker {track["marker"]}): '
                f'{float(track["t_start"]):.1f}-{float(track["t_end"]):.1f}s, '
                f'{GRID_NAMES.get(grid, grid)} ({grid}); '
                f'hits={int(track["hit_count"])}.'
            )
    else:
        lines.append("  No marker was decoded with sufficient confidence.")
    lines.extend([
        "A marker is listed only when it was decoded; its absence does not prove the object is absent.",
        "Positions use a 3x3 grid over the source frame. No marker is associated with the hand.",
    ])
    return "\n".join(lines) + "\n"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", text=True
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _decoder_version() -> str:
    try:
        return metadata.version("zxing-cpp")
    except metadata.PackageNotFoundError:
        return "unknown"


def _barcode_points(barcode: Any) -> list[tuple[float, float]]:
    position = barcode.position
    return [
        (position.top_left.x, position.top_left.y),
        (position.top_right.x, position.top_right.y),
        (position.bottom_right.x, position.bottom_right.y),
        (position.bottom_left.x, position.bottom_left.y),
    ]


def _decode_frame(
    image: Any,
    *,
    frame_index: int,
    t_sec: float,
    width: int,
    height: int,
    mode: str,
    scale: float,
) -> list[Detection]:
    try:
        import zxingcpp
    except ImportError as exc:
        raise ImportError(
            "MicroQR scanning requires zxing-cpp; install project requirements"
        ) from exc
    barcodes = zxingcpp.read_barcodes(
        image,
        formats=zxingcpp.BarcodeFormat.MicroQRCode,
        try_rotate=True,
        try_downscale=False,
        try_invert=True,
    )
    detections: list[Detection] = []
    for barcode in barcodes:
        marker = str(barcode.text).strip()
        if not marker:
            continue
        points = _barcode_points(barcode)
        bbox = normalize_bbox(points, scale=scale)
        corners = tuple((float(x) / scale, float(y) / scale) for x, y in points)
        detections.append(Detection(
            frame_index=frame_index,
            t_sec=t_sec,
            marker=marker,
            bbox=bbox,
            grid=grid_for_bbox(bbox, width=width, height=height),
            mode=mode,
            corners=corners,
        ))
    return detections


def _read_exact(stream: Any, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def scan_video(
    job: ScanJob,
    *,
    fps: float = DEFAULT_SAMPLE_FPS,
    ffmpeg_bin: str = "ffmpeg",
    merge_gap_sec: float = DEFAULT_MERGE_GAP_SEC,
    overwrite: bool = False,
    decode_frame: Callable[..., list[Detection]] = _decode_frame,
) -> dict[str, Any]:
    """Scan one source video and atomically publish its tracks and text."""
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("scan fps must be positive")
    manifest_path = job.jsonl_path.with_suffix(".manifest.json")
    signature = {
        "schema_version": MICROQR_SCHEMA_VERSION,
        "policy_version": MICROQR_SCAN_POLICY_VERSION,
        "source_sha256": sha256_file(job.video_path),
        "inventory_sha256": sha256_file(job.inventory_path),
        "fps": fps,
        "merge_gap_sec": merge_gap_sec,
        "decoder_version": _decoder_version(),
        "ffmpeg_version": subprocess.check_output(
            [ffmpeg_bin, "-version"], text=True
        ).splitlines()[0],
    }
    if manifest_path.exists() and not overwrite:
        try:
            previous = json.loads(manifest_path.read_text())
            if (previous.get("signature") == signature
                    and previous.get("status") == "completed"
                    and previous.get("jsonl_sha256") == sha256_file(job.jsonl_path)
                    and previous.get("text_sha256") == sha256_file(job.text_path)):
                return {**previous["result"], "status": "skipped"}
        except (OSError, ValueError, KeyError):
            pass

    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "MicroQR scanning requires opencv-python and numpy; install project requirements"
        ) from exc

    inventory = load_inventory(job.inventory_path)
    capture = cv2.VideoCapture(str(job.video_path))
    try:
        if not capture.isOpened():
            raise ValueError(f"unable to read video metadata: {job.video_path}")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid video dimensions for {job.video_path}: {width}x{height}")

    command = [
        ffmpeg_bin,
        "-v", "error",
        "-threads", "1",
        "-i", str(job.video_path),
        "-map", "0:v:0",
        "-threads", "1", "-filter_threads", "1",
        "-vf", f"fps=fps={fps}:start_time=0:round=near,format=gray",
        "-f", "rawvideo",
        "-pix_fmt", "gray",
        "pipe:1",
    ]
    cv2.setNumThreads(1)
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    )
    if process.stdout is None or process.stderr is None:
        process.kill()
        raise RuntimeError("failed to open ffmpeg pipes")
    detections: list[Detection] = []
    frame_index = 0
    frame_size = width * height
    try:
        while True:
            payload = _read_exact(process.stdout, frame_size)
            if not payload:
                break
            if len(payload) != frame_size:
                raise ValueError(
                    f"ffmpeg returned a partial frame for {job.video_id}: "
                    f"{len(payload)}/{frame_size} bytes"
                )
            image = np.frombuffer(payload, dtype=np.uint8).reshape((height, width))
            t_sec = frame_index / fps
            detections.extend(decode_frame(
                image,
                frame_index=frame_index,
                t_sec=t_sec,
                width=width,
                height=height,
                mode="native",
                scale=1.0,
            ))
            upscaled = cv2.resize(
                image, (width * 2, height * 2), interpolation=cv2.INTER_LANCZOS4
            )
            detections.extend(decode_frame(
                upscaled,
                frame_index=frame_index,
                t_sec=t_sec,
                width=width,
                height=height,
                mode="up2",
                scale=2.0,
            ))
            frame_index += 1
    except Exception:
        process.kill()
        process.wait()
        raise
    finally:
        process.stdout.close()
    stderr = process.stderr.read().decode("utf-8", "replace")
    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(
            f"ffmpeg failed for {job.video_path} with code {return_code}: {stderr.strip()}"
        )

    confirmed, weak, invalid = consolidate_detections(detections, inventory)
    decoder_version = _decoder_version()
    tracks = merge_tracks(
        confirmed,
        inventory,
        merge_gap_sec=merge_gap_sec,
        decoder_version=decoder_version,
    )
    for track in tracks:
        track["task_id"] = job.task_id
        track["video_id"] = job.video_id

    text = render_sightings_text(
        task_id=job.task_id,
        video_id=job.video_id,
        inventory=inventory,
        tracks=tracks,
    )
    atomic_write_jsonl(job.jsonl_path, tracks)
    _atomic_write_text(job.text_path, text)

    invalid_counts = Counter(item.marker for item in invalid)
    result = {
        "schema_version": MICROQR_SCHEMA_VERSION,
        "width": width, "height": height,
        "confirmed_markers": sorted(
            {item.marker for item in confirmed}, key=int
        ),
        "confirmed_observations": len(confirmed),
        "elapsed_sec": round(time.monotonic() - started, 3),
        "fps": fps,
        "frames_scanned": frame_index,
        "invalid_detections": len(invalid),
        "invalid_payload_counts": dict(sorted(invalid_counts.items())),
        "jsonl_path": str(job.jsonl_path),
        "policy_version": MICROQR_SCAN_POLICY_VERSION,
        "status": "completed",
        "task_id": job.task_id,
        "text_path": str(job.text_path),
        "tracks": len(tracks),
        "video_id": job.video_id,
        "video_path": str(job.video_path),
        "weak_markers": sorted({item.marker for item in weak}, key=int),
        "weak_observations": len(weak),
    }

    atomic_write_json(manifest_path, {
        "status": "completed", "signature": signature, "result": result,
        "jsonl_sha256": sha256_file(job.jsonl_path),
        "text_sha256": sha256_file(job.text_path),
    })
    return result


def run_microqr_scan(
    source_dir: str | Path,
    *,
    out_dir: str | Path | None = None,
    task: str | None = None,
    video_id: str | None = None,
    fps: float = DEFAULT_SAMPLE_FPS,
    workers: int = 1,
    ffmpeg_bin: str = "ffmpeg",
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Scan selected EgoOops videos while isolating per-video failures."""
    source_dir = Path(source_dir)
    resolved_out = Path(out_dir) if out_dir else (
        source_dir / "derived" / "microqr_sightings_v2"
    )
    if workers <= 0:
        raise ValueError("workers must be positive")
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError("fps must be positive")
    jobs = build_jobs(
        source_dir, resolved_out, task=task, video_id=video_id
    )
    if not jobs:
        raise ValueError("no EgoOops videos matched the requested filters")

    if dry_run:
        return {
            "dry_run": True,
            "fps": fps,
            "jobs": [
                {
                    "jsonl_path": str(job.jsonl_path),
                    "task_id": job.task_id,
                    "text_path": str(job.text_path),
                    "video_id": job.video_id,
                    "video_path": str(job.video_path),
                }
                for job in jobs
            ],
            "output_dir": str(resolved_out),
            "policy_version": MICROQR_SCAN_POLICY_VERSION,
        }

    resolved_out.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []

    def execute(job: ScanJob) -> dict[str, Any]:
        try:
            return scan_video(
                job,
                fps=fps,
                ffmpeg_bin=ffmpeg_bin,
                overwrite=overwrite,
            )
        except Exception as exc:  # keep independent videos progressing
            return {
                "error": f"{type(exc).__name__}: {exc}",
                "status": "failed",
                "task_id": job.task_id,
                "video_id": job.video_id,
                "video_path": str(job.video_path),
            }

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(execute, job): job for job in jobs}
        for future in as_completed(futures):
            results.append(future.result())
    results.sort(key=lambda item: (item["task_id"], item["video_id"]))
    report = {
        "completed": sum(item["status"] == "completed" for item in results),
        "failed": sum(item["status"] == "failed" for item in results),
        "fps": fps,
        "output_dir": str(resolved_out),
        "policy_version": MICROQR_SCAN_POLICY_VERSION,
        "results": results,
        "skipped": sum(item["status"] == "skipped" for item in results),
        "videos": len(results),
    }
    atomic_write_json(resolved_out / "report.json", report)
    return report


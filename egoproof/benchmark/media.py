"""Exact-input video materialization for EgoProof pilot questions."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path
from typing import Any

from egoproof.io import atomic_write_json, read_json
from egoproof.media_paths import resolve_video_path

from .common import canonical_hash, load_run, sha256_file


MEDIA_POLICY_VERSION = "chronological_concat_v1"


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command, check=True, capture_output=True, text=True, encoding="utf-8"
    )


def _ffprobe(path: Path, ffprobe_bin: str) -> dict[str, Any]:
    result = _run([
        ffprobe_bin, "-v", "error", "-select_streams", "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames:format=duration",
        "-of", "json", str(path),
    ])
    value = json.loads(result.stdout)
    streams = value.get("streams") or []
    if not streams:
        raise ValueError(f"video has no decodable video stream: {path}")
    duration = float((value.get("format") or {}).get("duration") or 0.0)
    if duration <= 0:
        raise ValueError(f"video has invalid duration: {path}")
    stream = streams[0]
    raw_fps = stream.get("avg_frame_rate")
    try:
        fps = float(Fraction(str(raw_fps))) if raw_fps not in (None, "0/0") else None
    except (ValueError, ZeroDivisionError):
        fps = None
    try:
        frame_count = int(stream["nb_frames"])
    except (KeyError, TypeError, ValueError):
        frame_count = round(duration * fps) if fps else None
    return {
        "duration": duration,
        "fps": fps,
        "frame_count": frame_count,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
    }


def _ffmpeg_version(ffmpeg_bin: str) -> str:
    return _run([ffmpeg_bin, "-version"]).stdout.splitlines()[0]


def _video_filter(fps: float, short_side: int) -> str:
    return (
        "scale=if(gt(iw\\,ih)\\,-2\\," + str(short_side) + ")"
        ":if(gt(iw\\,ih)\\," + str(short_side) + "\\,-2),"
        f"fps={fps:g},format=yuv420p"
    )


def _encode_span(
    source: Path,
    output: Path,
    span: tuple[float, float],
    *,
    fps: float,
    short_side: int,
    crf: int,
    ffmpeg_bin: str,
) -> None:
    start, end = span
    _run([
        ffmpeg_bin, "-y", "-ss", f"{start:.6f}", "-i", str(source),
        "-t", f"{end - start:.6f}", "-map", "0:v:0", "-an",
        "-vf", _video_filter(fps, short_side), "-c:v", "libx264",
        "-preset", "medium", "-crf", str(crf), "-movflags", "+faststart",
        str(output),
    ])


def _black_clip(
    output: Path,
    *,
    width: int,
    height: int,
    fps: float,
    duration: float,
    crf: int,
    ffmpeg_bin: str,
) -> None:
    _run([
        ffmpeg_bin, "-y", "-f", "lavfi", "-i",
        f"color=c=black:s={width}x{height}:r={fps:g}:d={duration:g}",
        "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
        "-pix_fmt", "yuv420p", str(output),
    ])


def _concat(parts: list[Path], output: Path, ffmpeg_bin: str) -> None:
    listing = output.with_suffix(".concat.txt")
    listing.write_text(
        "".join(f"file '{part.as_posix()}'\n" for part in parts), encoding="utf-8"
    )
    try:
        _run([
            ffmpeg_bin, "-y", "-f", "concat", "-safe", "0", "-i",
            str(listing), "-map", "0:v:0", "-an", "-c", "copy",
            "-movflags", "+faststart", str(output),
        ])
    finally:
        listing.unlink(missing_ok=True)


def _resolve_source(dataset_dir: Path, video_id: str) -> Path:
    label = dataset_dir / "labels" / f"{video_id}.avi.labels"
    return resolve_video_path(str(label), benchmark_dir=dataset_dir).resolve()


_UNSAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9_+-]")


def _sanitize_filename_part(value: str) -> str:
    return _UNSAFE_FILENAME_CHARS.sub("_", value)


def _segment_token(segment_labels: list[str]) -> str:
    if not segment_labels:
        return "segment-unknown"
    first, *rest = segment_labels
    prefix = first.rsplit("-", 1)[0] + "-"
    parts = [first]
    for label in rest:
        parts.append(label[len(prefix):] if label.startswith(prefix) else label)
    return "+".join(parts)


def _readable_stem(video_id: str, segment_labels: list[str], template_id: str) -> str:
    parts = [video_id, _segment_token(segment_labels), template_id]
    return "_".join(_sanitize_filename_part(part) for part in parts)


def _link_or_copy_file(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


MediaPoolIndex = dict[str, list[tuple[Path, Path]]]


def _index_media_pool(pool_dir: Path) -> MediaPoolIndex:
    """Index complete media/sidecar pairs at any depth in a media pool."""
    index: MediaPoolIndex = {}
    if not pool_dir.is_dir():
        return index
    for sidecar in sorted(pool_dir.rglob("*.json")):
        media = sidecar.with_suffix(".mp4")
        if media.is_file():
            index.setdefault(sidecar.stem, []).append((media, sidecar))
    return index


def _seed_from_pool(
    pool_index: MediaPoolIndex,
    media_hash: str,
    media_dir: Path,
    root: Path,
    policy: dict[str, Any],
    stem: str,
) -> tuple[Path, Path] | None:
    """Reuse an already-encoded asset when its exact policy (source video,
    clip spans, encode settings) matches a pooled one, instead of re-encoding.
    """
    for pool_media, pool_sidecar in pool_index.get(media_hash, []):
        try:
            sidecar = read_json(pool_sidecar)
            valid = (
                isinstance(sidecar, dict)
                and sidecar.get("media_hash") == media_hash
                and sidecar.get("policy") == policy
                and sidecar.get("output_sha256") == sha256_file(pool_media)
            )
        except (OSError, TypeError, ValueError):
            valid = False
        if not valid:
            continue
        output = media_dir / f"{stem}.mp4"
        sidecar_path = media_dir / f"{stem}.json"
        if not output.is_file():
            _link_or_copy_file(pool_media, output)
        elif sha256_file(output) != sidecar["output_sha256"]:
            continue
        updated_sidecar = dict(sidecar)
        updated_sidecar["output_path"] = str(output.relative_to(root))
        atomic_write_json(sidecar_path, updated_sidecar)
        return output, sidecar_path
    return None


def _publish_rendered(rendered: Path, output: Path) -> None:
    """Atomically publish a render even when the work directory is off-device."""
    descriptor, temporary_name = tempfile.mkstemp(
        dir=output.parent,
        prefix=f".{output.name}.",
        suffix=".tmp",
    )
    staged = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as destination:
            with rendered.open("rb") as source:
                shutil.copyfileobj(source, destination)
            destination.flush()
            os.fsync(destination.fileno())
        staged.replace(output)
    finally:
        staged.unlink(missing_ok=True)


def _materialize_asset(
    asset: dict[str, Any],
    *,
    root: Path,
    fps: float,
    short_side: int,
    crf: int,
    separator_sec: float,
    ffmpeg_bin: str,
    ffprobe_bin: str,
) -> dict[str, bool]:
    source = asset["source"]
    spans = asset["spans"]
    policy = asset["policy"]
    media_hash = asset["media_hash"]
    output = asset["output"]
    sidecar_path = asset["sidecar_path"]
    sidecar: dict[str, Any] = {}
    cached = False
    if output.is_file() and sidecar_path.is_file():
        sidecar = read_json(sidecar_path)
        cached = (
            sidecar.get("policy") == policy
            and sidecar.get("output_sha256") == sha256_file(output)
        )
    if not cached:
        with tempfile.TemporaryDirectory(prefix="egoproof-media-") as temporary:
            temp = Path(temporary)
            clips: list[Path] = []
            for index, span in enumerate(spans):
                clip = temp / f"clip-{index:03d}.mp4"
                _encode_span(
                    source, clip, span, fps=fps, short_side=short_side,
                    crf=crf, ffmpeg_bin=ffmpeg_bin,
                )
                clips.append(clip)
            rendered = temp / "rendered.mp4"
            if len(clips) == 1:
                shutil.copyfile(clips[0], rendered)
            else:
                clip_meta = _ffprobe(clips[0], ffprobe_bin)
                black = temp / "separator.mp4"
                _black_clip(
                    black, width=clip_meta["width"], height=clip_meta["height"],
                    fps=fps, duration=separator_sec, crf=crf,
                    ffmpeg_bin=ffmpeg_bin,
                )
                parts: list[Path] = []
                for index, clip in enumerate(clips):
                    if index:
                        parts.append(black)
                    parts.append(clip)
                _concat(parts, rendered, ffmpeg_bin)
            _publish_rendered(rendered, output)
    output_meta = _ffprobe(output, ffprobe_bin)
    output_fps = output_meta.get("fps")
    output_frame_count = output_meta.get("frame_count")
    if not isinstance(output_fps, (int, float)) or output_fps <= 0:
        raise ValueError(f"unable to determine output video FPS: {output}")
    if not isinstance(output_frame_count, int) or output_frame_count <= 0:
        raise ValueError(f"unable to determine output video frame count: {output}")
    updated_sidecar = {
        "media_hash": media_hash,
        "output_duration_sec": output_meta["duration"],
        "output_fps": float(output_fps),
        "output_frame_count": output_frame_count,
        "output_path": str(output.relative_to(root)),
        "output_sha256": (
            sidecar["output_sha256"] if cached else sha256_file(output)
        ),
        "policy": policy,
        "source_path": str(source),
    }
    metadata_enriched = cached and sidecar != updated_sidecar
    if not cached or metadata_enriched:
        atomic_write_json(sidecar_path, updated_sidecar)
    return {"cached": cached, "metadata_enriched": metadata_enriched}


def materialize_media(
    run_dir: str | Path,
    *,
    fps: float = 2.0,
    short_side: int = 448,
    crf: int = 20,
    separator_sec: float = 0.5,
    workers: int = 1,
    ffmpeg_bin: str = "ffmpeg",
    ffprobe_bin: str = "ffprobe",
    media_pool_dir: str | Path | None = None,
) -> dict[str, Any]:
    if (
        fps <= 0 or short_side <= 0 or not 0 <= crf <= 51
        or separator_sec <= 0 or workers <= 0
    ):
        raise ValueError("invalid media rendering parameters")
    if shutil.which(ffmpeg_bin) is None or shutil.which(ffprobe_bin) is None:
        raise ValueError("ffmpeg and ffprobe are required")
    root = Path(run_dir)
    run_manifest, questions, _ = load_run(root)
    dataset_dir = Path(run_manifest["dataset_dir"])
    media_dir = root / "media"
    media_dir.mkdir(parents=True, exist_ok=True)
    pool_dir = Path(media_pool_dir) if media_pool_dir is not None else None
    pool_index = _index_media_pool(pool_dir) if pool_dir is not None else {}
    pool_hits = 0
    version = _ffmpeg_version(ffmpeg_bin)
    source_hashes: dict[Path, str] = {}
    source_metadata: dict[Path, dict[str, Any]] = {}
    source_paths: dict[str, Path] = {}
    records: list[dict[str, Any]] = []
    assets: dict[str, dict[str, Any]] = {}

    for question in questions:
        if question.video_id not in source_paths:
            source_paths[question.video_id] = _resolve_source(
                dataset_dir, question.video_id
            )
        source = source_paths[question.video_id]
        if source not in source_metadata:
            source_metadata[source] = _ffprobe(source, ffprobe_bin)
        source_meta = source_metadata[source]
        labeled_spans = sorted(
            (float(span[0]), float(span[1]), key.rsplit(":", 1)[-1])
            for key, span in question.reference_clip_spans.items()
        )
        # Contiguous-window templates give every event the same span, so the
        # asset must be encoded once rather than concatenated with itself.
        # Per-event span policies produce distinct spans, where this is a no-op.
        spans = list(dict.fromkeys((start, end) for start, end, _ in labeled_spans))
        # Labels stay complete so filenames still name every referenced segment.
        segment_labels = [label for _, _, label in labeled_spans]
        for start, end in spans:
            if start < 0 or start >= end or end > source_meta["duration"] + 0.05:
                raise ValueError(
                    f"clip span outside source duration for {question.question_id}: "
                    f"{start}-{end} of {source_meta['duration']}"
                )
        if source not in source_hashes:
            source_hashes[source] = sha256_file(source)
        source_hash = source_hashes[source]
        policy = {
            "crf": crf,
            "ffmpeg_version": version,
            "fps": fps,
            "policy_version": MEDIA_POLICY_VERSION,
            "separator_sec": separator_sec,
            "short_side": short_side,
            "source_sha256": source_hash,
            "source_spans": [list(span) for span in spans],
        }
        media_hash = canonical_hash(policy)
        if media_hash not in assets:
            stem = _readable_stem(
                question.video_id, segment_labels, question.template_id
            )
            seeded = (
                _seed_from_pool(
                    pool_index, media_hash, media_dir, root, policy, stem,
                )
                if pool_dir is not None else None
            )
            if seeded is not None:
                output, sidecar_path = seeded
                pool_hits += 1
            else:
                output = media_dir / f"{stem}.mp4"
                sidecar_path = media_dir / f"{stem}.json"
            assets[media_hash] = {
                "media_hash": media_hash,
                "output": output,
                "policy": policy,
                "sidecar_path": sidecar_path,
                "source": source,
                "spans": spans,
            }
        asset = assets[media_hash]
        records.append({
            "media_hash": media_hash,
            "media_path": str(asset["output"].relative_to(root)),
            "question_id": question.question_id,
            "sidecar_path": str(asset["sidecar_path"].relative_to(root)),
        })

    def materialize(asset: dict[str, Any]) -> dict[str, bool]:
        return _materialize_asset(
            asset, root=root, fps=fps, short_side=short_side, crf=crf,
            separator_sec=separator_sec, ffmpeg_bin=ffmpeg_bin,
            ffprobe_bin=ffprobe_bin,
        )

    if workers == 1:
        asset_results = [materialize(asset) for asset in assets.values()]
    else:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            asset_results = list(executor.map(materialize, assets.values()))
    cached_assets = sum(result["cached"] for result in asset_results)
    metadata_enriched = sum(
        result["metadata_enriched"] for result in asset_results
    )

    from egoproof.io import atomic_write_jsonl
    atomic_write_jsonl(root / "media_manifest.jsonl", records)
    run_manifest["media"] = {
        "crf": crf, "fps": fps, "policy_version": MEDIA_POLICY_VERSION,
        "separator_sec": separator_sec, "short_side": short_side,
    }
    run_manifest["outputs"]["media_manifest"] = "media_manifest.jsonl"
    run_manifest["status"]["materialized"] = True
    atomic_write_json(root / "run_manifest.json", run_manifest)
    return {
        "cached_or_created": len(records),
        "cached_assets": cached_assets,
        "created_assets": len(assets) - cached_assets,
        "media_assets": len(assets),
        "metadata_enriched": metadata_enriched,
        "pool_hits": pool_hits,
    }

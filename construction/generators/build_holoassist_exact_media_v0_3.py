#!/usr/bin/env python3
"""Render and verify exact silent media for HoloAssist Stage-A v0.5."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[3]
STAGE_A = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_5"
)
REUSE_SOURCE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "dist"
    / "HoloAssist_99_Chain_Content_Review_20260727_v0_2"
)
OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_exact_media_v0_3"
)
SCHEMA = "process_hall.multidataset.holoassist_exact_media.v0.3"
LICENSE_SHA256 = (
    "4531a67d443284d93ffed0803df5b10634aff21c3d77e381f2d48af01d875868"
)
FFMPEG = Path(
    "/path/to/envs/ae2/bin/ffmpeg"
)
FFPROBE = FFMPEG.with_name("ffprobe")


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical_json(row) + "\n")


def write_checksums(root: Path) -> None:
    files = sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_file() and path.name != "SHA256SUMS.txt"
        ],
        key=lambda path: path.relative_to(root).as_posix(),
    )
    (root / "SHA256SUMS.txt").write_text(
        "".join(
            f"{sha256_file(path)}  {path.relative_to(root).as_posix()}\n"
            for path in files
        ),
        encoding="utf-8",
        newline="\n",
    )


def probe(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            str(FFPROBE),
            "-v",
            "error",
            "-show_entries",
            (
                "stream=codec_type,codec_name,pix_fmt,width,height,"
                "avg_frame_rate,nb_frames:format=format_name,duration,size"
            ),
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(completed.stdout)
    videos = [
        row
        for row in payload.get("streams", [])
        if row.get("codec_type") == "video"
    ]
    audios = [
        row
        for row in payload.get("streams", [])
        if row.get("codec_type") == "audio"
    ]
    if len(videos) != 1:
        raise ValueError(f"{path}: expected one video stream")
    video = videos[0]
    return {
        "format_name": payload["format"]["format_name"],
        "container_duration_sec": round(
            float(payload["format"]["duration"]), 6
        ),
        "size_bytes": int(payload["format"]["size"]),
        "video_codec": video["codec_name"],
        "pixel_format": video.get("pix_fmt"),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "avg_frame_rate": video["avg_frame_rate"],
        "frame_count": int(video["nb_frames"]),
        "audio_stream_count": len(audios),
    }


def decoded_pixel_hash(path: Path) -> str:
    process = subprocess.Popen(
        [
            str(FFMPEG),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-",
        ],
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    digest = hashlib.sha256()
    for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
        digest.update(block)
    if process.wait() != 0:
        raise ValueError(f"decoded-pixel hash failed: {path}")
    return digest.hexdigest()


def render_command(
    source: Path, start: float, duration: float, output: Path
) -> list[str]:
    return [
        str(FFMPEG),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.9f}",
        "-i",
        str(source),
        "-t",
        f"{duration:.9f}",
        "-map",
        "0:v:0",
        "-an",
        "-vf",
        "fps=30:round=near,format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-threads",
        "1",
        "-g",
        "60",
        "-keyint_min",
        "60",
        "-sc_threshold",
        "0",
        "-movflags",
        "+faststart",
        "-map_metadata",
        "-1",
        "-metadata",
        "creation_time=",
        "-y",
        str(output),
    ]


def normalized_command(
    source_relpath: str, start: float, duration: float, output_name: str
) -> list[str]:
    return render_command(
        Path(source_relpath), start, duration, Path(output_name)
    )


def render_one(
    item: tuple[int, dict[str, Any]],
    *,
    source_rows: Mapping[str, dict[str, Any]],
    old_rows: Mapping[str, dict[str, Any]],
    reuse_source: Path,
    output: Path,
    temporary_root: Path,
) -> dict[str, Any]:
    """Build and independently verify one derivative.

    Every path is chain-specific, so fixed-size thread workers can run without
    shared mutable output.  The caller collects returned rows in input order.
    """

    index, request = item
    chain_id = request["chain_id"]
    source_row = source_rows[chain_id]
    source_path = ROOT / request["source_media_relative_path"]
    target = output / request["output_relative_path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    start, end = map(float, request["requested_source_interval_sec"])
    duration = end - start
    if round(duration, 6) != request["requested_duration_sec"]:
        raise ValueError(f"{chain_id}: requested duration mismatch")
    source_probe = probe(source_path)
    if source_probe["audio_stream_count"] != 0:
        raise ValueError(f"{chain_id}: source unexpectedly has audio")
    source_sha = sha256_file(source_path)
    old = old_rows.get(chain_id)
    reuse = old is not None
    if reuse:
        old_interval = old["source_interval_sec"]
        expected_interval = [
            old_interval["requested_start_sec"],
            old_interval["requested_end_sec"],
        ]
        if expected_interval != [start, end]:
            raise ValueError(f"{chain_id}: old interval differs")
        old_path = reuse_source / old["rendered_media_relpath"]
        if sha256_file(old_path) != old["rendered_sha256"]:
            raise ValueError(f"{chain_id}: old derivative hash mismatch")
        shutil.copy2(old_path, target)
    else:
        subprocess.run(
            render_command(source_path, start, duration, target), check=True
        )
        verification = (
            temporary_root
            / f"{chain_id}_independent_second_render.mp4"
        )
        subprocess.run(
            render_command(source_path, start, duration, verification),
            check=True,
        )
        if (
            target.stat().st_size != verification.stat().st_size
            or sha256_file(target) != sha256_file(verification)
        ):
            raise ValueError(
                f"{chain_id}: independent render is not deterministic"
            )
        if decoded_pixel_hash(target) != decoded_pixel_hash(verification):
            raise ValueError(
                f"{chain_id}: independent decoded pixels differ"
            )
        verification.unlink()
    target_probe = probe(target)
    if (
        target_probe["video_codec"] != "h264"
        or target_probe["pixel_format"] != "yuv420p"
        or target_probe["avg_frame_rate"] != "30/1"
        or target_probe["audio_stream_count"] != 0
        or target_probe["width"] != source_row["width"]
        or target_probe["height"] != source_row["height"]
    ):
        raise ValueError(f"{chain_id}: derivative probe mismatch")
    pixel_sha = decoded_pixel_hash(target)
    target_sha = sha256_file(target)
    if reuse and (
        target_sha != old["rendered_sha256"]
        or pixel_sha != old["decoded_pixel_sha256"]
    ):
        raise ValueError(f"{chain_id}: reused media identity changed")
    frame_duration = round(target_probe["frame_count"] / 30.0, 6)
    return {
        "schema_version": f"{SCHEMA}.rendered_chain",
        "chain_id": chain_id,
        "chain_index": index,
        "media_id": f"HAMV3-{index:03d}",
        "rendered_media_relpath": request["output_relative_path"],
        "rendered_sha256": target_sha,
        "file_size_bytes": target.stat().st_size,
        "decoded_pixel_sha256": pixel_sha,
        "decoded_pixel_format": "ordered yuv420p raw frames",
        "video_codec": "h264",
        "pixel_format": "yuv420p",
        "fps": 30,
        "frame_count": target_probe["frame_count"],
        "width": target_probe["width"],
        "height": target_probe["height"],
        "audio_stream_count": 0,
        "container_duration_sec": target_probe[
            "container_duration_sec"
        ],
        "duration_by_frames_sec": frame_duration,
        "actual_output_interval_sec": [0.0, frame_duration],
        "source_interval_sec": {
            "convention": "half_open_[start,end)",
            "requested_start_sec": start,
            "requested_end_sec": end,
            "ffmpeg_seek_start_sec": start,
            "ffmpeg_duration_sec": duration,
            "bounds_verified_against_source_duration": (
                0 <= start < end <= source_probe["container_duration_sec"]
            ),
        },
        "source_media": {
            "recording_id": source_row["recording_id"],
            "relative_path": request["source_media_relative_path"],
            "sha256": source_sha,
            "size_bytes": source_path.stat().st_size,
            "video_codec": source_probe["video_codec"],
            "average_frame_rate": source_probe["avg_frame_rate"],
            "width": source_probe["width"],
            "height": source_probe["height"],
            "container_duration_sec": source_probe[
                "container_duration_sec"
            ],
            "audio_stream_count": 0,
        },
        "render": {
            "mode": (
                "byte_identical_reuse_from_verified_v0_2"
                if reuse
                else "independent_double_render_byte_identical"
            ),
            "worker_count": None,
            "normalized_command": normalized_command(
                request["source_media_relative_path"],
                start,
                duration,
                request["output_relative_path"],
            ),
            "determinism_controls": [
                "libx264 threads=1",
                "fixed 30 fps with round=near",
                "fixed GOP 60 and scene-cut disabled",
                "container metadata removed",
                "audio absent",
            ],
        },
    }


def build(args: argparse.Namespace) -> dict[str, Any]:
    stage_a = args.stage_a.resolve()
    reuse_source = args.reuse_source.resolve()
    output = args.output.resolve()
    if output.exists():
        raise FileExistsError(output)
    subprocess.run(
        [
            "python",
            str(
                Path(__file__).with_name(
                    "validate_holoassist_best_stage_a_v0_5.py"
                )
            ),
            str(stage_a),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if sha256_file(
        reuse_source / "LICENSE-CDLA-PERMISSIVE-2.0.txt"
    ) != LICENSE_SHA256:
        raise ValueError("reuse-source license hash mismatch")
    requests = load_jsonl(stage_a / "media_requests.jsonl")
    source_rows = {
        row["chain_id"]: row
        for row in load_jsonl(stage_a / "source_media_manifest.jsonl")
    }
    old_rows = {
        row["chain_id"]: row
        for row in load_jsonl(
            reuse_source / "RENDERED_MEDIA_MANIFEST.jsonl"
        )
    }
    output.mkdir(parents=True)
    (output / "media").mkdir()
    shutil.copy2(
        reuse_source / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
        output / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
    )
    render_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(
        prefix="holoassist_v06_render_verify_", dir=args.temp_dir
    ) as temporary:
        temporary_root = Path(temporary)
        worker = lambda item: render_one(
            item,
            source_rows=source_rows,
            old_rows=old_rows,
            reuse_source=reuse_source,
            output=output,
            temporary_root=temporary_root,
        )
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers,
            thread_name_prefix="holoassist-render",
        ) as executor:
            render_rows = list(
                executor.map(worker, enumerate(requests, 1))
            )
    for row in render_rows:
        row["render"]["worker_count"] = args.workers
    reused = sum(
        row["render"]["mode"]
        == "byte_identical_reuse_from_verified_v0_2"
        for row in render_rows
    )
    newly_rendered = sum(
        row["render"]["mode"]
        == "independent_double_render_byte_identical"
        for row in render_rows
    )
    if len(render_rows) != len(requests) or len(
        {row["chain_id"] for row in render_rows}
    ) != len(requests):
        raise ValueError("rendered chain coverage mismatch")
    write_jsonl(output / "RENDERED_MEDIA_MANIFEST.jsonl", render_rows)
    write_json(
        output / "MEDIA_PACKAGE_MANIFEST.json",
        {
            "schema_version": f"{SCHEMA}.manifest",
            "record_status": "verified_exact_silent_derivatives",
            "stage_a_relative_path": stage_a.relative_to(ROOT).as_posix(),
            "stage_a_sha256sums_sha256": sha256_file(
                stage_a / "SHA256SUMS.txt"
            ),
            "chain_count": len(render_rows),
            "reused_verified_derivatives": reused,
            "new_independent_double_renders": newly_rendered,
            "all_derivatives_full_decoded_pixel_verified": True,
            "new_derivatives_second_render_byte_identical": True,
            "fixed_parallel_worker_count": args.workers,
            "license": {
                "name": "CDLA-Permissive-2.0",
                "included_file": "LICENSE-CDLA-PERMISSIVE-2.0.txt",
                "sha256": LICENSE_SHA256,
            },
            "generator": {
                "relative_path": Path(__file__).relative_to(ROOT).as_posix(),
                "sha256": sha256_file(Path(__file__)),
            },
        },
    )
    write_checksums(output)
    return {
        "output": str(output),
        "chains": len(render_rows),
        "reused_verified_derivatives": reused,
        "new_independent_double_renders": newly_rendered,
        "all_decoded_pixels": "pass",
        "total_media_bytes": sum(
            row["file_size_bytes"] for row in render_rows
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a", type=Path, default=STAGE_A)
    parser.add_argument("--reuse-source", type=Path, default=REUSE_SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--temp-dir", type=Path, default=Path("/tmp"))
    parser.add_argument(
        "--workers",
        type=int,
        choices=(4,),
        default=4,
        help="Canonical fixed render worker count.",
    )
    return parser.parse_args()


def main() -> None:
    print(
        json.dumps(
            build(parse_args()), ensure_ascii=False, sort_keys=True, indent=2
        )
    )


if __name__ == "__main__":
    main()

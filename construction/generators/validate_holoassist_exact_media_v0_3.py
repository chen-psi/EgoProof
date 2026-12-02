#!/usr/bin/env python3
"""Strictly validate the canonical HoloAssist exact-media v0.3 package."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import subprocess
from pathlib import Path, PurePosixPath
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PACKAGE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_exact_media_v0_3"
)
DEFAULT_STAGE_A = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_5"
)
SCHEMA = "process_hall.multidataset.holoassist_exact_media.v0.3"
FFMPEG = Path(
    "/path/to/envs/ae2/bin/ffmpeg"
)
FFPROBE = FFMPEG.with_name("ffprobe")
LICENSE_SHA256 = (
    "4531a67d443284d93ffed0803df5b10634aff21c3d77e381f2d48af01d875868"
)
STATIC_FILES = {
    "LICENSE-CDLA-PERMISSIVE-2.0.txt",
    "MEDIA_PACKAGE_MANIFEST.json",
    "RENDERED_MEDIA_MANIFEST.jsonl",
    "SHA256SUMS.txt",
}
RENDER_KEYS = {
    "schema_version",
    "chain_id",
    "chain_index",
    "media_id",
    "rendered_media_relpath",
    "rendered_sha256",
    "file_size_bytes",
    "decoded_pixel_sha256",
    "decoded_pixel_format",
    "video_codec",
    "pixel_format",
    "fps",
    "frame_count",
    "width",
    "height",
    "audio_stream_count",
    "container_duration_sec",
    "duration_by_frames_sec",
    "actual_output_interval_sec",
    "source_interval_sec",
    "source_media",
    "render",
}


def strict_json_text(text: str, label: str) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"{label}: non-finite JSON constant {value}")

    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label}: duplicate JSON key {key}")
            result[key] = value
        return result

    return json.loads(
        text, parse_constant=reject, object_pairs_hook=unique_object
    )


def strict_json(path: Path) -> Any:
    return strict_json_text(path.read_text(encoding="utf-8"), str(path))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = strict_json_text(line, f"{path}:{line_number}")
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number}: row is not an object")
        rows.append(row)
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_relative(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "\x00" in value
        or "\\" in value
    ):
        raise ValueError(f"{label}: unsafe path")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or "." in path.parts
        or ".." in path.parts
        or path.as_posix() != value
    ):
        raise ValueError(f"{label}: non-canonical path {value!r}")
    return value


def verify_checksums(package: Path) -> None:
    rows: list[tuple[str, str]] = []
    for line in (package / "SHA256SUMS.txt").read_text(
        encoding="utf-8"
    ).splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([^\r\n]+)", line)
        if match is None:
            raise ValueError("malformed SHA256SUMS row")
        digest, name = match.groups()
        rows.append((digest, safe_relative(name, "SHA256SUMS")))
    if len({name for _, name in rows}) != len(rows):
        raise ValueError("duplicate SHA256SUMS path")
    expected = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.txt"
    }
    if {name for _, name in rows} != expected:
        raise ValueError("SHA256SUMS coverage mismatch")
    for digest, name in rows:
        if sha256_file(package / name) != digest:
            raise ValueError(f"checksum mismatch: {name}")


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
    value = strict_json_text(completed.stdout, f"ffprobe:{path}")
    videos = [
        row
        for row in value.get("streams", [])
        if row.get("codec_type") == "video"
    ]
    audios = [
        row
        for row in value.get("streams", [])
        if row.get("codec_type") == "audio"
    ]
    if len(videos) != 1:
        raise ValueError(f"{path}: expected exactly one video stream")
    video = videos[0]
    return {
        "format_name": value["format"]["format_name"],
        "container_duration_sec": round(
            float(value["format"]["duration"]), 6
        ),
        "size_bytes": int(value["format"]["size"]),
        "video_codec": video["codec_name"],
        "pixel_format": video["pix_fmt"],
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
        raise ValueError(f"{path}: decoded-pixel hashing failed")
    return digest.hexdigest()


def validate(package: Path, stage_a: Path) -> dict[str, Any]:
    if not package.is_dir() or package.is_symlink():
        raise ValueError("media package must be a real directory")
    for path in package.rglob("*"):
        if path.is_symlink():
            raise ValueError(
                "media package contains symlink: "
                f"{path.relative_to(package).as_posix()}"
            )
    manifest = strict_json(package / "MEDIA_PACKAGE_MANIFEST.json")
    rows = load_jsonl(package / "RENDERED_MEDIA_MANIFEST.jsonl")
    requests = load_jsonl(stage_a / "media_requests.jsonl")
    source_rows = {
        row["chain_id"]: row
        for row in load_jsonl(stage_a / "source_media_manifest.jsonl")
    }
    h4_rows = {
        row["chain_id"]: row
        for row in load_jsonl(
            stage_a / "h4_time_indexed_streaming_queue.jsonl"
        )
    }
    if not isinstance(manifest, dict):
        raise ValueError("media manifest is not an object")
    if (
        manifest.get("schema_version") != f"{SCHEMA}.manifest"
        or manifest.get("chain_count") != 199
        or manifest.get("reused_verified_derivatives") != 92
        or manifest.get("new_independent_double_renders") != 107
        or manifest.get("all_derivatives_full_decoded_pixel_verified")
        is not True
        or manifest.get("new_derivatives_second_render_byte_identical")
        is not True
        or manifest.get("fixed_parallel_worker_count") != 4
    ):
        raise ValueError("media package manifest contract mismatch")
    if (
        manifest.get("stage_a_sha256sums_sha256")
        != sha256_file(stage_a / "SHA256SUMS.txt")
        or manifest.get("license", {}).get("sha256") != LICENSE_SHA256
        or sha256_file(package / "LICENSE-CDLA-PERMISSIVE-2.0.txt")
        != LICENSE_SHA256
    ):
        raise ValueError("Stage-A or license binding mismatch")
    generator = ROOT / manifest.get("generator", {}).get("relative_path", "")
    if (
        not generator.is_file()
        or sha256_file(generator)
        != manifest.get("generator", {}).get("sha256")
    ):
        raise ValueError("media generator binding mismatch")
    if len(rows) != 199 or len(requests) != 199:
        raise ValueError("expected exactly 199 media rows and requests")
    request_ids = [row["chain_id"] for row in requests]
    row_ids = [row.get("chain_id") for row in rows]
    if (
        len(set(request_ids)) != 199
        or row_ids != request_ids
        or set(source_rows) != set(request_ids)
        or set(h4_rows) != set(request_ids)
    ):
        raise ValueError("Stage-A/media ordered coverage mismatch")
    media_paths = {
        safe_relative(row.get("rendered_media_relpath"), "rendered media")
        for row in rows
    }
    if len(media_paths) != 199:
        raise ValueError("media paths are not unique")
    actual_files = {
        path.relative_to(package).as_posix()
        for path in package.rglob("*")
        if path.is_file()
    }
    if actual_files != STATIC_FILES | media_paths:
        raise ValueError(
            "strict media allowlist mismatch: "
            f"missing={sorted((STATIC_FILES | media_paths) - actual_files)}, "
            f"extra={sorted(actual_files - (STATIC_FILES | media_paths))}"
        )
    verify_checksums(package)

    reused = 0
    new = 0
    decoded_hashes: set[str] = set()
    derivative_hashes: set[str] = set()
    source_recordings: set[str] = set()
    clamped_checkpoint_values = 0
    for index, (row, request) in enumerate(zip(rows, requests), 1):
        chain_id = request["chain_id"]
        if set(row) != RENDER_KEYS:
            raise ValueError(f"{chain_id}: rendered row key mismatch")
        if (
            row["schema_version"] != f"{SCHEMA}.rendered_chain"
            or row["chain_index"] != index
            or row["media_id"] != f"HAMV3-{index:03d}"
            or row["rendered_media_relpath"]
            != request["output_relative_path"]
            or row["render"]["worker_count"] != 4
        ):
            raise ValueError(f"{chain_id}: rendered identity mismatch")
        path = package / row["rendered_media_relpath"]
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"{chain_id}: derivative is not a regular file")
        if (
            path.stat().st_size != row["file_size_bytes"]
            or sha256_file(path) != row["rendered_sha256"]
        ):
            raise ValueError(f"{chain_id}: derivative file binding mismatch")
        info = probe(path)
        if (
            info["video_codec"] != "h264"
            or info["pixel_format"] != "yuv420p"
            or info["avg_frame_rate"] != "30/1"
            or info["audio_stream_count"] != 0
            or info["frame_count"] != row["frame_count"]
            or info["width"] != row["width"]
            or info["height"] != row["height"]
            or info["size_bytes"] != row["file_size_bytes"]
        ):
            raise ValueError(f"{chain_id}: derivative ffprobe mismatch")
        decoded = decoded_pixel_hash(path)
        if decoded != row["decoded_pixel_sha256"]:
            raise ValueError(f"{chain_id}: full decoded-pixel hash mismatch")
        frame_duration = round(info["frame_count"] / 30.0, 6)
        if (
            row["fps"] != 30
            or row["video_codec"] != "h264"
            or row["pixel_format"] != "yuv420p"
            or row["audio_stream_count"] != 0
            or row["decoded_pixel_format"] != "ordered yuv420p raw frames"
            or row["duration_by_frames_sec"] != frame_duration
            or row["actual_output_interval_sec"] != [0.0, frame_duration]
        ):
            raise ValueError(f"{chain_id}: decoded media semantics mismatch")
        start, end = map(
            float, request["requested_source_interval_sec"]
        )
        source = row["source_media"]
        source_path = ROOT / request["source_media_relative_path"]
        if (
            source["recording_id"]
            != source_rows[chain_id]["recording_id"]
            or source["relative_path"]
            != request["source_media_relative_path"]
            or source["size_bytes"] != source_path.stat().st_size
            or source["sha256"] != sha256_file(source_path)
            or row["source_interval_sec"]["requested_start_sec"] != start
            or row["source_interval_sec"]["requested_end_sec"] != end
            or row["source_interval_sec"][
                "bounds_verified_against_source_duration"
            ]
            is not True
        ):
            raise ValueError(f"{chain_id}: source/interval binding mismatch")
        mode = row["render"]["mode"]
        if mode == "byte_identical_reuse_from_verified_v0_2":
            reused += 1
        elif mode == "independent_double_render_byte_identical":
            new += 1
        else:
            raise ValueError(f"{chain_id}: unknown render verification mode")
        if row["render"]["normalized_command"][-1] != request[
            "output_relative_path"
        ]:
            raise ValueError(f"{chain_id}: normalized command output mismatch")
        raw_times = [
            float(checkpoint["relative_end_sec"])
            for checkpoint in h4_rows[chain_id]["checkpoints"]
        ]
        if (
            len(raw_times) != 3
            or raw_times != sorted(set(raw_times))
            or raw_times[0]
            < float(h4_rows[chain_id]["transcript_release_relative_sec"])
        ):
            raise ValueError(f"{chain_id}: invalid Stage-A H4 plan")
        bound_times = [
            min(value, frame_duration) for value in raw_times[:-1]
        ] + [frame_duration]
        clamped_checkpoint_values += sum(
            original != bound
            for original, bound in zip(raw_times, bound_times)
        )
        if (
            bound_times != sorted(set(bound_times))
            or any(value > frame_duration for value in bound_times)
            or bound_times[-1] != frame_duration
        ):
            raise ValueError(f"{chain_id}: H4 cannot bind to decoded media")
        derivative_hashes.add(row["rendered_sha256"])
        decoded_hashes.add(row["decoded_pixel_sha256"])
        source_recordings.add(source["recording_id"])
    if (
        reused != 92
        or new != 107
        or len(derivative_hashes) != 199
        or len(decoded_hashes) != 199
        or len(source_recordings) != 199
    ):
        raise ValueError("media uniqueness or render-mode counts mismatch")
    return {
        "schema_version": f"{SCHEMA}.validation",
        "status": "pass",
        "chains": 199,
        "recording_disjoint": 199,
        "reused_byte_identical": reused,
        "new_independent_double_renders": new,
        "ffprobe_all": "pass",
        "full_decoded_pixel_hash_all": "pass",
        "strict_allowlist_and_checksums": "pass",
        "source_and_interval_bindings": "pass",
        "H4_decoded_prefix_bindings": "pass",
        "H4_values_clamped_to_decoded_boundary": clamped_checkpoint_values,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", nargs="?", type=Path, default=DEFAULT_PACKAGE)
    parser.add_argument("--stage-a", type=Path, default=DEFAULT_STAGE_A)
    args = parser.parse_args()
    print(
        json.dumps(
            validate(args.package.resolve(), args.stage_a.resolve()),
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

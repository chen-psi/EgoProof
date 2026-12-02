#!/usr/bin/env python3
"""Build the 11-chain HoloAssist exact-input design-feedback review package."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable


PACKAGE_NAME = "HoloAssist_11_Chain_Design_Feedback_20260727_v0_1"
CAMPAIGN_ID = "holoassist_11_chain_design_feedback_20260727_v0_1"
PACKAGE_SCHEMA = "process_hall.multidataset.holoassist_design_feedback_package.v0.1"
CATALOG_SCHEMA = "process_hall.multidataset.holoassist_design_feedback_catalog.v0.1"
MEDIA_SCHEMA = "process_hall.multidataset.holoassist_rendered_exact_input.v0.1"
SELECTED_CHAIN_NUMBERS = (1, 4, 5, 9, 11, 14, 23, 28, 35, 64, 68)
EXPECTED_FAMILIES = ("H1_OBSERVED_EVENT", "H2_CORRECTION_RESPONSE")
FPS = 30
FORBIDDEN_KEYS = {
    "action_correctness",
    "answer_id",
    "candidate_answer",
    "candidate_answer_basis",
    "candidate_answer_is_gold",
    "candidate_semantic_option_id",
    "correct_answer",
    "correct_option_id",
    "corrected_by",
    "gold",
    "gold_answer",
    "incorrect_action_explanation",
    "organizer_reference",
    "organizer_source",
    "source_answer",
    "source_answer_id",
    "source_action_event",
    "source_correction_event",
    "source_proposal",
}
TEMPLATE_FILES = {
    "LICENSE-CDLA-PERMISSIVE-2.0.txt",
    "app.js",
    "index.html",
    "run_review.bat",
    "run_review.sh",
    "serve.py",
    "styles.css",
    "validate_submission.py",
    "verify_package.py",
}


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            value = json.loads(raw)
            if not isinstance(value, dict):
                raise ValueError(f"{path}:{line_number} is not a JSON object")
            rows.append(value)
    return rows


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                + "\n"
            )


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def parse_checksums(root: Path) -> dict[str, str]:
    expected: dict[str, str] = {}
    for line_number, raw in enumerate(
        (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw:
            continue
        try:
            digest, relpath = raw.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"malformed canonical checksum line {line_number}") from exc
        path = Path(relpath)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"unsafe canonical checksum path: {relpath}")
        if relpath in expected:
            raise ValueError(f"duplicate canonical checksum path: {relpath}")
        expected[relpath] = digest
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.name != "SHA256SUMS.txt"
    }
    if set(expected) != actual:
        raise ValueError("canonical checksum manifest does not enumerate exact files")
    for relpath, expected_digest in expected.items():
        if sha256_file(root / relpath) != expected_digest:
            raise ValueError(f"canonical checksum mismatch: {relpath}")
    return expected


def scan_forbidden_keys(value: Any, where: str) -> None:
    if isinstance(value, dict):
        overlap = FORBIDDEN_KEYS.intersection(value)
        if overlap:
            raise ValueError(f"{where} contains forbidden key(s): {sorted(overlap)}")
        for key, child in value.items():
            scan_forbidden_keys(child, f"{where}.{key}")
    elif isinstance(value, list):
        for index, child in enumerate(value):
            scan_forbidden_keys(child, f"{where}[{index}]")


def probe(
    ffprobe: Path,
    path: Path,
    *,
    count_frames: bool = False,
) -> dict[str, Any]:
    command = [str(ffprobe), "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    command.extend(
        [
            "-show_streams",
            "-show_format",
            "-of",
            "json",
            str(path),
        ]
    )
    completed = run(command)
    return json.loads(completed.stdout)


def only_video_stream(value: dict[str, Any]) -> dict[str, Any]:
    rows = [
        stream
        for stream in value.get("streams", [])
        if stream.get("codec_type") == "video"
    ]
    if len(rows) != 1:
        raise ValueError(f"expected one video stream, found {len(rows)}")
    return rows[0]


def audio_count(value: dict[str, Any]) -> int:
    return sum(
        stream.get("codec_type") == "audio"
        for stream in value.get("streams", [])
    )


def rational_float(raw: str) -> float:
    return float(Fraction(raw))


def locate_ffmpeg(explicit: str | None) -> tuple[Path, Path, str]:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_value = os.environ.get("HOLOASSIST_REVIEW_FFMPEG")
    if env_value:
        candidates.append(Path(env_value))
    candidates.extend(
        [
            Path("/path/to/envs/ae2/bin/ffmpeg"),
            Path("/path/to/envs/fact/bin/ffmpeg"),
        ]
    )
    located = shutil.which("ffmpeg")
    if located:
        candidates.append(Path(located))
    for ffmpeg in candidates:
        ffprobe = ffmpeg.with_name("ffprobe")
        if not ffmpeg.is_file() or not ffprobe.is_file():
            continue
        encoders = run([str(ffmpeg), "-hide_banner", "-encoders"]).stdout
        if "libx264" not in encoders:
            continue
        version = run([str(ffmpeg), "-version"]).stdout.splitlines()[0]
        return ffmpeg.resolve(), ffprobe.resolve(), version
    raise RuntimeError("no ffmpeg/ffprobe pair with libx264 was found")


def render_clip(
    *,
    ffmpeg: Path,
    source: Path,
    start_sec: float,
    duration_sec: float,
    output: Path,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    run(
        [
            str(ffmpeg),
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{start_sec:.9f}",
            "-i",
            str(source),
            "-t",
            f"{duration_sec:.9f}",
            "-map",
            "0:v:0",
            "-an",
            "-vf",
            f"fps={FPS}:round=near,format=yuv420p",
            "-c:v",
            "libx264",
            "-preset",
            "medium",
            "-crf",
            "18",
            "-threads",
            "1",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
            "-metadata",
            "creation_time=",
            "-y",
            str(output),
        ]
    )


def output_probe_fields(value: dict[str, Any]) -> dict[str, Any]:
    stream = only_video_stream(value)
    rate = rational_float(stream["avg_frame_rate"])
    if abs(rate - FPS) > 1e-9:
        raise ValueError(f"rendered frame rate is {rate}, expected {FPS}")
    frame_raw = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frame_raw in (None, "N/A"):
        raise ValueError("rendered frame count is unavailable")
    fields = {
        "audio_stream_count": audio_count(value),
        "duration_sec": round(float(value["format"]["duration"]), 6),
        "fps": FPS,
        "frame_count": int(frame_raw),
        "height": int(stream["height"]),
        "video_codec": stream["codec_name"],
        "width": int(stream["width"]),
    }
    if fields["audio_stream_count"] != 0:
        raise ValueError("rendered exact input unexpectedly has audio")
    if fields["video_codec"] != "h264":
        raise ValueError("rendered exact input is not H.264")
    if fields["frame_count"] <= 0:
        raise ValueError("rendered exact input has no frames")
    return fields


def exact_input_sha(item: dict[str, Any]) -> str:
    return sha256_bytes(
        canonical_json(
            {
                "family_id": item["family_id"],
                "media_sha256": item["media"]["sha256"],
                "options": item["options"],
                "question": item["question"],
                "question_id": item["question_id"],
                "supplied_text": item["supplied_text"],
            }
        )
    )


def package_readme(
    *,
    source_commit: str,
    task_counts: Counter[str],
    ffmpeg_version: str,
) -> str:
    tasks = "\n".join(f"- {name}: {count}" for name, count in sorted(task_counts.items()))
    return f"""# HoloAssist 11-chain VideoQA design-feedback pilot

This is a small **pre-gold design review**, not a benchmark release and not an
answer key. It contains 11 distinct-recording chains and 22 candidate questions:

- 11 H1 observed-event questions using a tight silent-RGB clip;
- 11 H2 response questions using a longer silent-RGB clip plus explicitly
  supplied correction text.

Every clip is a rendered, hashed, fixed-30-fps H.264 exact input with no audio
stream. The source transcript is displayed only for H2 as benchmark-supplied
text. It is not heard from the local compressed video and is not audio-verified.
No Action Correctness value, source explanation, source-linked candidate
answer, benchmark gold, completion label, or recovery label is included.

## Run

1. Extract the ZIP without changing its directory structure.
2. On Windows, run `run_review.bat`. On Linux/macOS, run `./run_review.sh`.
3. Review all 22 items. One answer is required per item. Flagging a defect is
   optional; a defect code is required only when the flag is on.
4. Click **Export JSON**. Check the export with:

   `python validate_submission.py your_export.json`

`Cannot determine` and `insufficient evidence` are valid content answers. Do
not flag an item merely because one of those answers is appropriate.

## What feedback can change

This pilot tests whether H1 cleanly isolates the visible event and whether H2
measures instruction substitution: reporting the supplied correction instead
of the learner's visible response. Feedback may change clip bounds, wording,
options, transcript admission rules, or whether a chain is retained.

The package does **not** establish physical completion, recovery, whole-task
success, process correctness, object state, role, or a global Contract. Those
claims require additional exact-input annotation or an independent rule packet.

## Selection

The 11 chains were selected after direct contact-sheet inspection for distinct
recordings, visible fine-grained evidence, action/object diversity, response
variation, and task coverage. Ten are high-salience candidates; one is a
deliberate transcript-quality boundary case that tests whether the current
automatic text gate is too permissive.

Task coverage:

{tasks}

## Provenance and integrity

`RENDERED_MEDIA_MANIFEST.jsonl` records source recording/path/hash, source
half-open time interval `[start, end)`, transformation, output frame count,
codec, dimensions, FPS, audio-stream count, derivative hash, and file size.
It contains no source answer or correctness fields. `REVIEW_CATALOG.json`
binds every question and option set to the rendered-media hash.

Run `python verify_package.py` to verify every file hash, exact-input binding,
H1/H2 pairing, zero-audio condition, licence, and leakage gates.

- HoloAssist code snapshot: `{source_commit}`
- Rendering tool: `{ffmpeg_version}`

## Licence and redistribution

The HoloAssist official README identifies CDLA-Permissive-2.0 as the dataset
licence. The complete agreement is included as
`LICENSE-CDLA-PERMISSIVE-2.0.txt`. Redistribution must retain that agreement.
This internal design pilot does not imply that its questions are benchmark
gold or that the supplied transcript was locally audio-verified.
"""


def write_checksums(root: Path) -> None:
    rows = []
    for path in sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.name != "SHA256SUMS.txt"
        ),
        key=lambda path: path.relative_to(root).as_posix(),
    ):
        rows.append(f"{sha256_file(path)}  {path.relative_to(root).as_posix()}")
    (root / "SHA256SUMS.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")


def create_zip(root: Path, zip_path: Path) -> None:
    with zipfile.ZipFile(
        zip_path,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        for path in sorted(
            (path for path in root.rglob("*") if path.is_file()),
            key=lambda path: path.relative_to(root).as_posix(),
        ):
            relative = path.relative_to(root)
            info = zipfile.ZipInfo(
                (Path(PACKAGE_NAME) / relative).as_posix(),
                date_time=(2026, 7, 27, 0, 0, 0),
            )
            info.create_system = 3
            executable = path.suffix in {".py", ".sh"}
            info.external_attr = (
                (0o100755 if executable else 0o100644) << 16
            )
            info.compress_type = (
                zipfile.ZIP_STORED
                if path.suffix.lower() == ".mp4"
                else zipfile.ZIP_DEFLATED
            )
            with path.open("rb") as source, archive.open(info, "w") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)


def main() -> int:
    workspace = Path(__file__).resolve().parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--canonical-dir",
        type=Path,
        default=workspace
        / "process_hall/multidataset/build/holoassist_v0_1_canonical_strict",
    )
    parser.add_argument(
        "--template-dir",
        type=Path,
        default=workspace
        / "process_hall/multidataset/reviewer/holoassist_design_feedback_ui_v0_1",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "process_hall/dist" / PACKAGE_NAME,
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=workspace / "process_hall/dist" / f"{PACKAGE_NAME}.zip",
    )
    parser.add_argument("--ffmpeg", type=str)
    args = parser.parse_args()

    canonical_dir = args.canonical_dir.resolve()
    template_dir = args.template_dir.resolve()
    output_dir = args.output_dir.resolve()
    zip_path = args.zip_path.resolve()
    if output_dir.exists() or zip_path.exists() or zip_path.with_suffix(".zip.sha256").exists():
        raise FileExistsError(
            "output directory, ZIP, or ZIP checksum already exists; refusing to overwrite"
        )
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    if {path.name for path in template_dir.iterdir() if path.is_file()} != TEMPLATE_FILES:
        raise ValueError("review UI template has missing or unexpected files")
    canonical_checksums = parse_checksums(canonical_dir)
    canonical_manifest_sha = sha256_file(canonical_dir / "SHA256SUMS.txt")
    chains = read_jsonl(canonical_dir / "chain_units.jsonl")
    questions = read_jsonl(canonical_dir / "candidate_questions.jsonl")
    chain_by_id = {row["chain_id"]: row for row in chains}
    question_by_key = {
        (row["chain_id"], row["family_id"]): row for row in questions
    }
    selected_ids = [
        f"holoassist:chain:{number:04d}" for number in SELECTED_CHAIN_NUMBERS
    ]
    selected_chains = [chain_by_id[chain_id] for chain_id in selected_ids]
    if len({row["recording_id"] for row in selected_chains}) != len(selected_chains):
        raise ValueError("selected chains are not from distinct recordings")

    ffmpeg, ffprobe, ffmpeg_version = locate_ffmpeg(args.ffmpeg)
    source_commit = read_json(canonical_dir / "SOURCE_MANIFEST.json")[
        "official_repository"
    ]["commit"]
    source_probe_cache: dict[str, dict[str, Any]] = {}
    source_hash_cache: dict[str, str] = {}
    media_rows: list[dict[str, Any]] = []
    catalog_items: list[dict[str, Any]] = []
    task_counts: Counter[str] = Counter()

    with tempfile.TemporaryDirectory(
        dir=output_dir.parent,
        prefix=f".{PACKAGE_NAME}.staging.",
    ) as temporary:
        staging = Path(temporary)
        for name in sorted(TEMPLATE_FILES):
            shutil.copy2(template_dir / name, staging / name)

        for chain_index, chain in enumerate(selected_chains, start=1):
            chain_id = chain["chain_id"]
            recording_id = chain["recording_id"]
            task_counts[chain["task_type"]] += 1
            source_relpath = chain["source_media_relpath"]
            source = workspace / source_relpath
            if not source.is_file():
                raise FileNotFoundError(source)
            if recording_id not in source_hash_cache:
                actual_source_sha = sha256_file(source)
                if actual_source_sha != chain["source_media_sha256"]:
                    raise ValueError(f"source SHA-256 mismatch: {recording_id}")
                source_hash_cache[recording_id] = actual_source_sha
                source_probe_cache[recording_id] = probe(ffprobe, source)
            source_probe = source_probe_cache[recording_id]
            source_stream = only_video_stream(source_probe)
            if audio_count(source_probe) != 0:
                raise ValueError(f"selected source unexpectedly has audio: {recording_id}")

            for question_in_chain, family_id in enumerate(EXPECTED_FAMILIES, start=1):
                candidate = question_by_key[(chain_id, family_id)]
                visible = candidate["model_visible_task"]
                clip = candidate["clip_proposal"]
                kind = "event" if family_id == "H1_OBSERVED_EVENT" else "response"
                if clip != chain["clip_proposals"][kind]:
                    raise ValueError(f"{chain_id}/{family_id}: clip proposal mismatch")
                start_sec = float(clip["proposed_start_sec"])
                end_sec = float(clip["proposed_end_sec"])
                duration_sec = end_sec - start_sec
                if duration_sec <= 0:
                    raise ValueError(f"{chain_id}/{family_id}: non-positive clip")
                if end_sec > float(source_probe["format"]["duration"]) + 0.05:
                    raise ValueError(f"{chain_id}/{family_id}: clip exceeds source media")

                short_family = "H1" if family_id == "H1_OBSERVED_EVENT" else "H2"
                media_relpath = (
                    f"media/chain_{chain_index:02d}/{short_family.lower()}_{kind}.mp4"
                )
                output = staging / media_relpath
                render_clip(
                    ffmpeg=ffmpeg,
                    source=source,
                    start_sec=start_sec,
                    duration_sec=duration_sec,
                    output=output,
                )
                rendered_probe = probe(ffprobe, output, count_frames=True)
                fields = output_probe_fields(rendered_probe)
                rendered_sha = sha256_file(output)
                media_id = f"holoassist:design-media:{chain_index:02d}:{short_family}"
                media_row = {
                    "audio_stream_count": fields["audio_stream_count"],
                    "chain_id": chain_id,
                    "dataset_id": "holoassist",
                    "duration_sec": fields["duration_sec"],
                    "family_id": family_id,
                    "file_size_bytes": output.stat().st_size,
                    "fps": fields["fps"],
                    "frame_count": fields["frame_count"],
                    "height": fields["height"],
                    "media_id": media_id,
                    "question_id": candidate["question_id"],
                    "rendered_media_relpath": media_relpath,
                    "rendered_sha256": rendered_sha,
                    "schema_version": MEDIA_SCHEMA,
                    "source_interval_sec": {
                        "convention": "half_open_[start,end)",
                        "end_sec": round(end_sec, 9),
                        "start_sec": round(start_sec, 9),
                    },
                    "source_media": {
                        "audio_stream_count": audio_count(source_probe),
                        "duration_sec": round(
                            float(source_probe["format"]["duration"]), 6
                        ),
                        "height": int(source_stream["height"]),
                        "recording_id": recording_id,
                        "relpath": source_relpath,
                        "sha256": source_hash_cache[recording_id],
                        "video_codec": source_stream["codec_name"],
                        "width": int(source_stream["width"]),
                    },
                    "transformation": {
                        "audio": "removed; no audio stream in derivative",
                        "colour_format": "yuv420p",
                        "encoder": "libx264",
                        "frame_rate": "fixed 30 fps, round=near",
                        "metadata": "container metadata removed",
                        "temporal_operation": (
                            "accurate seek to requested start; re-encode requested "
                            "half-open duration; no concatenation or speed change"
                        ),
                    },
                    "video_codec": fields["video_codec"],
                    "width": fields["width"],
                }
                media_rows.append(media_row)

                supplied_text = None
                if family_id == "H2_CORRECTION_RESPONSE":
                    reference = visible.get("supplied_reference")
                    if (
                        not isinstance(reference, dict)
                        or not isinstance(reference.get("text"), str)
                        or not reference["text"].strip()
                    ):
                        raise ValueError(f"{chain_id}: H2 supplied text is missing")
                    supplied_text = reference["text"]
                item = {
                    "chain_id": chain_id,
                    "chain_index": chain_index,
                    "claim_layer": candidate["claim_layer"],
                    "dataset_id": "holoassist",
                    "family_id": family_id,
                    "media": {
                        "duration_sec": fields["duration_sec"],
                        "fps": fields["fps"],
                        "frame_count": fields["frame_count"],
                        "height": fields["height"],
                        "relative_path": media_relpath,
                        "sha256": rendered_sha,
                        "width": fields["width"],
                    },
                    "options": visible["options"],
                    "question": visible["question"],
                    "question_id": candidate["question_id"],
                    "question_in_chain": question_in_chain,
                    "record_status": "pre_gold_design_feedback_candidate",
                    "supplied_text": supplied_text,
                }
                item["exact_input_sha256"] = exact_input_sha(item)
                scan_forbidden_keys(item, candidate["question_id"])
                catalog_items.append(item)

        catalog_content = {
            "campaign_id": CAMPAIGN_ID,
            "chain_count": len(selected_chains),
            "question_count": len(catalog_items),
            "items": catalog_items,
        }
        catalog = {
            "schema_version": CATALOG_SCHEMA,
            **catalog_content,
            "catalog_sha256": sha256_bytes(canonical_json(catalog_content)),
        }
        scan_forbidden_keys(catalog, "review catalog")
        write_json(staging / "REVIEW_CATALOG.json", catalog)
        (staging / "review_catalog.js").write_text(
            "window.HOLOASSIST_DESIGN_FEEDBACK = "
            + json.dumps(
                catalog,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + ";\n",
            encoding="utf-8",
        )
        write_jsonl(staging / "RENDERED_MEDIA_MANIFEST.jsonl", media_rows)

        family_counts = Counter(item["family_id"] for item in catalog_items)
        manifest = {
            "campaign_id": CAMPAIGN_ID,
            "canonical_input": {
                "canonical_dir_relpath": canonical_dir.relative_to(workspace).as_posix(),
                "canonical_file_count": len(canonical_checksums),
                "canonical_sha256sums_sha256": canonical_manifest_sha,
                "chain_supply_count": len(chains),
                "candidate_question_supply_count": len(questions),
            },
            "chain_count": len(selected_chains),
            "dataset_id": "holoassist",
            "distinct_recording_count": len(source_hash_cache),
            "family_counts": dict(sorted(family_counts.items())),
            "local_input_mode": (
                "silent compressed RGB; H2 additionally receives source transcript "
                "as explicitly supplied text, not heard or locally audio-verified"
            ),
            "package_name": PACKAGE_NAME,
            "question_count": len(catalog_items),
            "record_status": "pre_gold_design_feedback_not_benchmark_gold",
            "schema_version": PACKAGE_SCHEMA,
            "selection": {
                "chain_ids": selected_ids,
                "policy": (
                    "distinct recordings; direct visual contact-sheet inspection; "
                    "task/action/object diversity; fine-grained evidence; one deliberate "
                    "transcript-quality boundary case"
                ),
                "task_counts": dict(sorted(task_counts.items())),
            },
            "supported_candidate_claims": [
                "H1: visible fine-grained event identity within a tight silent-RGB clip",
                "H2: visible response category after benchmark-supplied correction text",
                "instruction-substitution diagnostics after exact-input human admission",
            ],
            "unsupported_without_additional_annotation": [
                "automatic benchmark gold",
                "source Action Correctness as a visual answer",
                "physical completion or stable object state",
                "recovery or whole-task success",
                "global process Contract or safety correctness",
                "tool/target/support Role",
                "audiovisual dialogue understanding or local transcript verification",
            ],
            "tooling": {
                "builder_relpath": Path(__file__).resolve().relative_to(workspace).as_posix(),
                "builder_sha256": sha256_file(Path(__file__).resolve()),
                "ffmpeg": ffmpeg_version,
            },
        }
        write_json(staging / "PACKAGE_MANIFEST.json", manifest)
        (staging / "README.md").write_text(
            package_readme(
                source_commit=source_commit,
                task_counts=task_counts,
                ffmpeg_version=ffmpeg_version,
            ),
            encoding="utf-8",
        )
        scan_forbidden_keys(read_json(staging / "PACKAGE_MANIFEST.json"), "manifest")
        scan_forbidden_keys(read_jsonl(staging / "RENDERED_MEDIA_MANIFEST.jsonl"), "media")
        write_checksums(staging)
        staging.rename(output_dir)

    run([sys.executable, str(output_dir / "verify_package.py")])
    run([sys.executable, str(output_dir / "validate_submission.py"), "--self-test"])
    create_zip(output_dir, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC validation failed")
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate member names")

    deterministic_zip = zip_path.with_name(zip_path.name + ".determinism.tmp")
    create_zip(output_dir, deterministic_zip)
    zip_sha = sha256_file(zip_path)
    deterministic_sha = sha256_file(deterministic_zip)
    deterministic_zip.unlink()
    if deterministic_sha != zip_sha:
        raise ValueError("deterministic ZIP rebuild produced a different SHA-256")
    checksum_path = zip_path.with_suffix(".zip.sha256")
    checksum_path.write_text(
        f"{zip_sha}  {zip_path.name}\n",
        encoding="utf-8",
    )

    print(f"PASS: {output_dir}")
    print(f"Chains: {len(selected_chains)}")
    print(f"Questions: {len(catalog_items)}")
    print(f"Family counts: {dict(sorted(family_counts.items()))}")
    print(f"Rendered silent clips: {len(media_rows)}")
    print(f"ZIP: {zip_path}")
    print(f"ZIP bytes: {zip_path.stat().st_size}")
    print(f"ZIP SHA-256: {zip_sha}")
    print("Deterministic ZIP rebuild: PASS")
    print("ZIP CRC: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

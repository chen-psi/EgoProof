#!/usr/bin/env python3
"""Materialize the 99-chain HoloAssist v0.3 blind content-review package."""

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
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[3]
SOURCE_BUILD = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_3"
)
UI_TEMPLATE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "reviewer"
    / "holoassist_content_review_ui_v0_2"
)
LICENSE_SOURCE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "reviewer"
    / "holoassist_design_feedback_ui_v0_1"
    / "LICENSE-CDLA-PERMISSIVE-2.0.txt"
)
PACKAGE_NAME = "HoloAssist_99_Chain_Content_Review_20260727_v0_3"
OUTPUT = ROOT / "process_hall" / "multidataset" / "dist" / PACKAGE_NAME
ZIP_PATH = OUTPUT.with_suffix(".zip")

SCHEMA = "process_hall.multidataset.holoassist_content_review_package.v0.3"
CATALOG_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_catalog.v0.3"
)
MEDIA_SCHEMA = (
    "process_hall.multidataset.holoassist_rendered_exact_chain.v0.3"
)
CAMPAIGN_ID = "holoassist_99_chain_content_review_20260727_v0_3"
FPS = 30
EXPECTED_CHAINS = 99
LICENSE_SHA256 = (
    "4531a67d443284d93ffed0803df5b10634aff21c3d77e381f2d48af01d875868"
)

TEMPLATE_FILES = {
    "app.js",
    "index.html",
    "run_review.bat",
    "run_review.sh",
    "serve.py",
    "styles.css",
    "validate_submission.py",
    "verify_package.py",
}
FORBIDDEN_CATALOG_KEYS = {
    "action_correctness",
    "answer",
    "candidate_answer",
    "candidate_semantic_option_id",
    "correct_answer",
    "corrected_by",
    "event_id",
    "gold",
    "incorrect_action_explanation",
    "options",
    "organizer",
    "recording_id",
    "source_action",
    "source_correctness",
    "source_explanation",
    "source_interval_sec",
    "source_media",
    "source_proposal",
    "normalized_command",
    "organizer_source_map",
}

DECISION_REASONS = [
    {"id": "media_error", "label": "Media does not render correctly"},
    {"id": "interval_misaligned", "label": "H1 or H3 interval is misaligned"},
    {"id": "h1_not_decidable", "label": "H1 event is not visually decidable"},
    {
        "id": "text_not_self_contained",
        "label": "Supplied text is not self-contained",
    },
    {
        "id": "text_referent_ambiguous",
        "label": "Supplied text has no unique visible referent",
    },
    {"id": "h3_not_decidable", "label": "H3 event is not visually decidable"},
    {
        "id": "outcome_window_inadequate",
        "label": "Local-outcome / reversal window is inadequate",
    },
    {"id": "question_wording", "label": "Question wording needs revision"},
    {"id": "other", "label": "Other"},
]

H4_IDS = [
    "no_relevant_visible_behavior",
    "compatible_attempt_or_onset_only",
    "local_endpoint_visible_no_reversal",
    "local_endpoint_visible_then_reversed",
    "visible_behavior_inconsistent",
    "cannot_determine_exact_input",
]
H4_LABELS = [
    "no visually relevant behavior is shown within the registered local-outcome window",
    (
        "behavior consistent with the supplied local proposition is attempted or "
        "begins, but the relevant visible endpoint is not established by the "
        "registered assessment time"
    ),
    (
        "the relevant local endpoint is visibly established and no reversal is "
        "visible before the registered assessment time"
    ),
    (
        "the relevant local endpoint is visibly established and then visibly "
        "reversed before the registered assessment time"
    ),
    "the visible behavior is inconsistent with the supplied local proposition",
    "cannot determine from the registered exact input",
]
CHECKPOINT_MARKERS = {
    "linked_event_onset": "correction_linked_event_onset",
    "linked_event_offset": "correction_linked_event_offset",
    "text_interval_onset": "supplied_utterance_onset",
    "pre_text_release_same_visual_prefix": (
        "before_supplied_utterance_release_same_visual_prefix"
    ),
    "post_text_release_same_visual_prefix": (
        "after_supplied_utterance_release_same_visual_prefix"
    ),
    "correction_aligned_event_proposal_onset": "correction_aligned_event_onset",
    "correction_aligned_event_proposal_offset": "correction_aligned_event_offset",
    "four_seconds_after_text_release": "four_seconds_after_supplied_utterance_release",
    "clip_end": "registered_assessment_time",
}


def canonical_json(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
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
            stream.write(canonical_json(row).decode("utf-8"))
            stream.write("\n")


def run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    )


def parse_and_verify_checksums(root: Path) -> dict[str, str]:
    rows: dict[str, str] = {}
    for number, raw in enumerate(
        (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not raw:
            continue
        try:
            digest, relpath = raw.split("  ", 1)
        except ValueError as exc:
            raise ValueError(f"malformed source checksum line {number}") from exc
        path = Path(relpath)
        if path.is_absolute() or ".." in path.parts or relpath in rows:
            raise ValueError(f"unsafe or duplicate source checksum: {relpath}")
        rows[relpath] = digest
    actual = {
        path.relative_to(root).as_posix()
        for path in root.iterdir()
        if path.is_file() and path.name != "SHA256SUMS.txt"
    }
    if set(rows) != actual:
        raise ValueError("source Stage-A checksum coverage differs from files")
    for relpath, expected in rows.items():
        if sha256_file(root / relpath) != expected:
            raise ValueError(f"source Stage-A checksum mismatch: {relpath}")
    return rows


def key_hits(value: Any, forbidden: set[str], path: str = "$") -> list[str]:
    hits: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in forbidden:
                hits.append(f"{path}.{key}")
            hits.extend(key_hits(child, forbidden, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(key_hits(child, forbidden, f"{path}[{index}]"))
    return hits


def locate_ffmpeg(explicit: str | None) -> tuple[Path, Path, str]:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    if os.environ.get("HOLOASSIST_REVIEW_FFMPEG"):
        candidates.append(Path(os.environ["HOLOASSIST_REVIEW_FFMPEG"]))
    candidates.extend(
        [
            Path(
                "/path/to/envs/ae2/bin/ffmpeg"
            ),
            Path(
                "/path/to/envs/fact/bin/ffmpeg"
            ),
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


def probe(
    ffprobe: Path,
    path: Path,
    *,
    count_frames: bool = False,
) -> dict[str, Any]:
    command = [str(ffprobe), "-v", "error"]
    if count_frames:
        command.append("-count_frames")
    command.extend(["-show_streams", "-show_format", "-of", "json", str(path)])
    return json.loads(run(command).stdout)


def video_stream(value: Mapping[str, Any]) -> Mapping[str, Any]:
    streams = [
        row
        for row in value.get("streams", [])
        if row.get("codec_type") == "video"
    ]
    if len(streams) != 1:
        raise ValueError(f"expected one video stream, found {len(streams)}")
    return streams[0]


def audio_count(value: Mapping[str, Any]) -> int:
    return sum(
        row.get("codec_type") == "audio"
        for row in value.get("streams", [])
    )


def render_clip(
    ffmpeg: Path,
    source: Path,
    start: float,
    duration: float,
    output: Path,
) -> list[str]:
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        str(ffmpeg),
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
        f"fps={FPS}:round=near,format=yuv420p",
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
    run(command)
    return command


def normalized_command(
    command: list[str],
    *,
    ffmpeg: Path,
    source: Path,
    output: Path,
) -> list[str]:
    result = []
    for token in command:
        if token == str(ffmpeg):
            result.append("ffmpeg")
        elif token == str(source):
            result.append(source.relative_to(ROOT).as_posix())
        elif token == str(output):
            result.append(output.name)
        else:
            result.append(token)
    return result


def rendered_fields(value: Mapping[str, Any]) -> dict[str, Any]:
    stream = video_stream(value)
    rate = float(Fraction(str(stream["avg_frame_rate"])))
    frames = stream.get("nb_read_frames") or stream.get("nb_frames")
    if frames in (None, "N/A"):
        raise ValueError("rendered frame count is unavailable")
    fields = {
        "audio_stream_count": audio_count(value),
        "container_duration_sec": round(
            float(value["format"]["duration"]), 6
        ),
        "fps": FPS,
        "frame_count": int(frames),
        "height": int(stream["height"]),
        "video_codec": str(stream["codec_name"]),
        "width": int(stream["width"]),
    }
    if fields["audio_stream_count"] != 0:
        raise ValueError("rendered clip unexpectedly has audio")
    if fields["video_codec"] != "h264" or abs(rate - FPS) > 1e-9:
        raise ValueError("rendered clip is not fixed-30-fps H.264")
    if fields["frame_count"] <= 0:
        raise ValueError("rendered clip contains no frames")
    fields["duration_by_frames_sec"] = round(
        fields["frame_count"] / FPS, 6
    )
    return fields


def decoded_pixel_sha256(ffmpeg: Path, path: Path) -> str:
    process = subprocess.Popen(
        [
            str(ffmpeg),
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-pix_fmt",
            "yuv420p",
            "-f",
            "rawvideo",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if process.stdout is None or process.stderr is None:
        raise RuntimeError("failed to open ffmpeg pixel-hash pipes")
    digest = hashlib.sha256()
    for block in iter(lambda: process.stdout.read(1024 * 1024), b""):
        digest.update(block)
    stderr = process.stderr.read()
    returncode = process.wait()
    if returncode:
        raise RuntimeError(
            f"ffmpeg pixel decode failed for {path}: "
            f"{stderr.decode('utf-8', errors='replace')}"
        )
    return digest.hexdigest()


def exact_input_sha(chain: Mapping[str, Any]) -> str:
    return sha256_bytes(
        canonical_json(
            {
                "chain_id": chain["chain_id"],
                "media_sha256": chain["media"]["sha256"],
                "decoded_pixel_sha256": chain["media"][
                    "decoded_pixel_sha256"
                ],
                "h1": chain["h1"],
                "h3": chain["h3"],
                "supplied_text": chain["supplied_text"],
                "h4": chain["h4"],
                "evidence_plan": chain["evidence_plan"],
            }
        )
    )


def write_checksums(root: Path) -> None:
    files = sorted(
        (
            path
            for path in root.rglob("*")
            if path.is_file() and path.name != "SHA256SUMS.txt"
        ),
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


def create_zip(root: Path, destination: Path) -> None:
    with zipfile.ZipFile(
        destination,
        "w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=9,
        allowZip64=True,
    ) as archive:
        for path in sorted(
            (item for item in root.rglob("*") if item.is_file()),
            key=lambda item: item.relative_to(root).as_posix(),
        ):
            relative = (Path(PACKAGE_NAME) / path.relative_to(root)).as_posix()
            info = zipfile.ZipInfo(relative, date_time=(2026, 7, 27, 0, 0, 0))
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


def readme(
    *,
    ffmpeg_version: str,
    total_media_bytes: int,
) -> str:
    return f"""# HoloAssist 99-chain pre-gold content review

This English local package contains 99 distinct-recording natural-correction
chains and 99 exact silent-RGB clips. It contains no model answer options,
source action labels, source identities, organizer proposals, candidate
answers or benchmark gold.

## Run

1. Extract the ZIP without changing its directory structure.
2. Run `run_review.bat` on Windows or `./run_review.sh` on Linux/macOS.
3. Enter reviewer ID and session ID once and accept the blind-review
   attestation.
4. Review one chain per screen. Use the H1/H3 interval buttons to inspect the
   correction-linked and correction-aligned event windows.
5. Export JSON. Validate it with:

   `python validate_submission.py your_export.json`

The browser autosaves locally. Draft export is allowed.

## Two-stage interaction

Stage 1 records six quick validity gates and Accept/Revise/Reject. Only a chain
with six `Yes` gates can be accepted. Revise/Reject requires one reason and
does not expose or require Stage 2.

For accepted chains, Stage 2 records independent H1 and H3 visible-action
descriptions, the H2 local proposition and referent, and a conditional H4
local-outcome judgment at one registered assessment time. H5 records human
boundary annotations for future exact atomic replays of H1 and H4. If H4 is
not judgeable, its outcome and H4-specific replay boundaries are omitted; the
independent H1 replay boundaries remain reviewable. No reviewer is forced to
invent a fulfilment label.

## Exact media

All clips are 30-fps H.264/yuv420p with no audio. The rendered-media manifest
records only blind derivative properties: output bounds, codec, dimensions,
frame count, derivative SHA-256 and the SHA-256 of ordered decoded `yuv420p`
frames. Source identity, source path, absolute source timestamps, source
action proposals and rendering commands remain organizer-side and are not
included in this reviewer package. Total rendered media size:
{total_media_bytes:,} bytes.

Rendering tool: `{ffmpeg_version}`

`verify_package.py` checks the strict file allowlist, all hashes, media probes,
catalog bindings, registered-assessment invariants, sanitized checkpoint
semantics, absence of source/organizer/answer leakage and the included
CDLA-Permissive-2.0 agreement.

## H4 versus H5

H4 is a conditional **State/Outcome** judgment about local fulfilment of the
supplied proposition. Its question and outcome space use a registered
assessment time fixed from the start of the exact input. That time does not
move when less video is later made available.

H5 is a **human streaming-boundary plan**, not an additional VideoQA item and
not yet an EvidencePairExact evaluation. This package contains no prefix
media. After H1/H2/H3/H4 review and adjudication, an EvidencePairExact or
streaming release must replay the admitted atomic question verbatim, preserve
its options, supplied text and—where applicable—registered assessment, and
change only the available video prefix. The H1 and H4 boundary fields are
separate because they refer to different atomic questions.

## Scientific boundary

The supplied transcript is annotation text, not heard or audio-verified from
the silent clip. H1 is a correction-linked event; H3 is a separate
correction-aligned visible event that may overlap or follow the supplied
utterance. Alignment is temporal/source provenance and does not establish
causation, response, completion or recovery. Local
fulfilment tests only the supplied local proposition; it is not an
authoritative process Contract or whole-task success. The current package
collects content review; it creates no gold and no model-facing options.
"""


def build(args: argparse.Namespace) -> dict[str, Any]:
    source_build = args.source_build.resolve()
    template = args.template.resolve()
    output = args.output.resolve()
    zip_path = args.zip_path.resolve()
    checksum_path = zip_path.with_suffix(".zip.sha256")
    for path in (source_build, template, LICENSE_SOURCE):
        if not path.exists():
            raise FileNotFoundError(path)
    if output.exists() or zip_path.exists() or checksum_path.exists():
        raise FileExistsError(
            "output directory, ZIP or external checksum already exists"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    source_checksums = parse_and_verify_checksums(source_build)
    if {path.name for path in template.iterdir() if path.is_file()} != TEMPLATE_FILES:
        raise ValueError("UI template file contract differs")
    if sha256_file(LICENSE_SOURCE) != LICENSE_SHA256:
        raise ValueError("upstream licence text changed")

    chains = read_jsonl(source_build / "candidate_chains.jsonl")
    questions = read_jsonl(source_build / "candidate_questions.jsonl")
    fulfilments = read_jsonl(
        source_build / "conditional_fulfilment_queue.jsonl"
    )
    replays = read_jsonl(source_build / "streaming_replay_queue.jsonl")
    media_requests = read_jsonl(source_build / "media_requests.jsonl")
    source_media = read_jsonl(source_build / "source_media_manifest.jsonl")
    if not all(
        len(rows) == EXPECTED_CHAINS
        for rows in (
            chains,
            fulfilments,
            replays,
            media_requests,
            source_media,
        )
    ) or len(questions) != 2 * EXPECTED_CHAINS:
        raise ValueError("source Stage-A typed counts differ")

    questions_by_chain: dict[str, dict[str, dict[str, Any]]] = {}
    for row in questions:
        questions_by_chain.setdefault(row["chain_id"], {})[row["family"]] = row
    fulfilment_by_chain = {row["chain_id"]: row for row in fulfilments}
    replay_by_chain = {row["chain_id"]: row for row in replays}
    request_by_chain = {row["chain_id"]: row for row in media_requests}
    source_media_by_chain = {row["chain_id"]: row for row in source_media}
    if any(
        row["review_taxonomy"] != fulfilments[0]["review_taxonomy"]
        for row in fulfilments
    ):
        raise ValueError("H4 review taxonomy differs across source chains")

    ffmpeg, ffprobe, ffmpeg_version = locate_ffmpeg(args.ffmpeg)
    rendered_rows: list[dict[str, Any]] = []
    catalog_chains: list[dict[str, Any]] = []
    source_hashes: dict[str, str] = {}
    source_probes: dict[str, dict[str, Any]] = {}

    with tempfile.TemporaryDirectory(
        dir=output.parent,
        prefix=f".{PACKAGE_NAME}.staging.",
    ) as temporary:
        staging = Path(temporary)
        for name in sorted(TEMPLATE_FILES):
            shutil.copy2(template / name, staging / name)
        shutil.copy2(
            LICENSE_SOURCE,
            staging / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
        )

        for chain_index, chain in enumerate(
            sorted(chains, key=lambda row: row["chain_id"]), start=1
        ):
            chain_id = chain["chain_id"]
            direct = questions_by_chain.get(chain_id, {})
            if set(direct) != {
                "H1_OBSERVED_LINKED_EVENT",
                "H3_CORRECTION_ALIGNED_VISIBLE_EVENT",
            }:
                raise ValueError(f"{chain_id}: direct question families differ")
            h1 = direct["H1_OBSERVED_LINKED_EVENT"]
            h3 = direct["H3_CORRECTION_ALIGNED_VISIBLE_EVENT"]
            h4 = fulfilment_by_chain[chain_id]
            replay = replay_by_chain[chain_id]
            request = request_by_chain[chain_id]
            source_row = source_media_by_chain[chain_id]
            source_relpath = request["source_media_relative_path"]
            source = ROOT / source_relpath
            if not source.is_file():
                raise FileNotFoundError(source)
            if source_relpath not in source_hashes:
                source_hashes[source_relpath] = sha256_file(source)
                source_probes[source_relpath] = probe(ffprobe, source)
            source_probe = source_probes[source_relpath]
            if audio_count(source_probe) != 0:
                raise ValueError(f"{chain_id}: source media unexpectedly has audio")
            source_video = video_stream(source_probe)
            if source_hashes[source_relpath] == "":
                raise AssertionError("empty source hash")
            if source_row["relative_path"] != source_relpath:
                raise ValueError(f"{chain_id}: source path mismatch")

            start, end = [
                float(value)
                for value in request["requested_source_interval_sec"]
            ]
            duration = end - start
            source_duration = float(source_probe["format"]["duration"])
            if duration <= 0 or start < 0 or end > source_duration + 0.05:
                raise ValueError(f"{chain_id}: invalid source bounds")
            media_relpath = f"media/chain_{chain_index:03d}.mp4"
            destination = staging / media_relpath
            command = render_clip(
                ffmpeg, source, start, duration, destination
            )
            output_probe = probe(ffprobe, destination, count_frames=True)
            fields = rendered_fields(output_probe)
            if abs(fields["frame_count"] - round(duration * FPS)) > 1:
                raise ValueError(f"{chain_id}: unexpected frame count for bounds")
            derivative_sha = sha256_file(destination)
            pixel_sha = decoded_pixel_sha256(ffmpeg, destination)

            rendered_row = {
                "schema_version": MEDIA_SCHEMA,
                "chain_id": chain_id,
                "media_id": f"HAMR2-{chain_index:03d}",
                "rendered_media_relpath": media_relpath,
                "rendered_sha256": derivative_sha,
                "decoded_pixel_sha256": pixel_sha,
                "decoded_pixel_format": "ordered yuv420p raw frames",
                "file_size_bytes": destination.stat().st_size,
                "actual_output_interval_sec": [
                    0.0,
                    fields["duration_by_frames_sec"],
                ],
                "container_duration_sec": fields["container_duration_sec"],
                "duration_by_frames_sec": fields["duration_by_frames_sec"],
                "frame_count": fields["frame_count"],
                "fps": fields["fps"],
                "video_codec": fields["video_codec"],
                "width": fields["width"],
                "height": fields["height"],
                "audio_stream_count": fields["audio_stream_count"],
                "pixel_format": "yuv420p",
                "render": {
                    "ffmpeg_version": ffmpeg_version,
                    "operation": (
                        "organizer-verified accurate seek and deterministic "
                        "silent-RGB re-encode"
                    ),
                    "blind_package_withholds_source_identity_and_absolute_bounds": True,
                    "determinism_controls": [
                        "libx264 threads=1",
                        "fixed 30 fps with round=near",
                        "fixed GOP 60 and scene-cut disabled",
                        "container metadata removed",
                        "audio absent",
                    ],
                },
            }
            rendered_hits = key_hits(rendered_row, FORBIDDEN_CATALOG_KEYS)
            if rendered_hits:
                raise ValueError(
                    f"{chain_id}: rendered manifest leakage: {rendered_hits[:8]}"
                )
            rendered_rows.append(rendered_row)

            text_arm = [
                arm
                for arm in chain["input_arms"]
                if arm["input_arm_id"] == "rgb_plus_endogenous_text"
            ]
            if len(text_arm) != 1 or not text_arm[0]["supplied_text"].strip():
                raise ValueError(f"{chain_id}: supplied text arm differs")
            h4_texts = h4["review_taxonomy"]
            if len(h4_texts) != len(H4_IDS):
                raise ValueError(f"{chain_id}: H4 taxonomy length differs")
            outcomes = [
                {"id": identifier, "label": label}
                for identifier, label in zip(H4_IDS, H4_LABELS)
            ]
            if replay["replayed_question_ids"] != [
                h1["question_id"],
                h4["question_id"],
            ]:
                raise ValueError(f"{chain_id}: replay parents differ")
            timeline = chain.get("timeline_relative_sec", {})
            assessment_window = timeline.get("local_outcome_assessment_window")
            if (
                not isinstance(assessment_window, list)
                or len(assessment_window) != 2
            ):
                raise ValueError(f"{chain_id}: local-outcome window is missing")
            assessment_start, assessment_time = [
                round(float(value), 6) for value in assessment_window
            ]
            if not (
                0 <= assessment_start < assessment_time
                and abs(assessment_time - duration) <= 1e-6
            ):
                raise ValueError(
                    f"{chain_id}: registered assessment differs from exact-input bounds"
                )
            registered_assessment = {
                "assessment_id": f"{chain_id}-H4-A",
                "anchor": "start_of_registered_exact_input",
                "display_text": (
                    f"{assessment_time:.2f} seconds from the start of the "
                    "registered exact input"
                ),
                "local_outcome_window_start_sec": assessment_start,
                "time_sec_from_exact_input_start": assessment_time,
                "time_semantics": (
                    "fixed independently of the amount of video made available"
                ),
            }
            h4_question = (
                f"At {registered_assessment['display_text']}, what does the "
                "available video establish relative to the supplied local proposition?"
            )
            public_checkpoints: list[dict[str, Any]] = []
            for checkpoint in replay["checkpoint_plan"]:
                marker = CHECKPOINT_MARKERS.get(checkpoint["marker"])
                if marker is None:
                    raise ValueError(
                        f"{chain_id}: unmapped organizer checkpoint marker "
                        f"{checkpoint['marker']!r}"
                    )
                public_checkpoints.append(
                    {
                        "checkpoint_id": checkpoint["checkpoint_id"],
                        "marker": marker,
                        "relative_end_sec": checkpoint["relative_end_sec"],
                        "supplied_utterance_text_available": checkpoint[
                            "supplied_text_available"
                        ],
                    }
                )
            if (
                public_checkpoints[-1]["marker"]
                != "registered_assessment_time"
                or abs(
                    float(public_checkpoints[-1]["relative_end_sec"])
                    - assessment_time
                )
                > 1e-6
            ):
                raise ValueError(
                    f"{chain_id}: final checkpoint is not the registered assessment"
                )
            evidence_plan = {
                "human_annotation_only": True,
                "kind": "future_exact_atomic_replay_boundary_plan",
                "prefix_media_included": False,
                "semantic_question_count": 0,
                "targets": ["h1", "h4"],
                "h4_registered_assessment_must_remain_fixed": True,
                "checkpoints": public_checkpoints,
            }
            catalog_chain = {
                "chain_id": chain_id,
                "chain_index": chain_index,
                "record_status": "pre_gold_content_review_not_gold",
                "media": {
                    "relative_path": media_relpath,
                    "sha256": derivative_sha,
                    "decoded_pixel_sha256": pixel_sha,
                    "duration_sec": fields["duration_by_frames_sec"],
                    "container_duration_sec": fields["container_duration_sec"],
                    "frame_count": fields["frame_count"],
                    "fps": fields["fps"],
                    "video_codec": fields["video_codec"],
                    "width": fields["width"],
                    "height": fields["height"],
                    "audio_stream_count": 0,
                },
                "supplied_text": text_arm[0]["supplied_text"],
                "h1": {
                    "node_label": "correction-linked event",
                    "question": h1["question"],
                    "interval": h1["focus_interval_relative_sec"],
                },
                "h3": {
                    "node_label": "correction-aligned visible event",
                    "question": h3["question"],
                    "interval": h3["focus_interval_relative_sec"],
                },
                "h4": {
                    "claim_layer": "State/Outcome",
                    "question": h4_question,
                    "registered_assessment": registered_assessment,
                    "scope": (
                        "local supplied-proposition fulfilment only; not an "
                        "authoritative process Contract, recovery, or whole-task success"
                    ),
                    "outcomes": outcomes,
                },
                "evidence_plan": evidence_plan,
            }
            catalog_chain["exact_input_sha256"] = exact_input_sha(catalog_chain)
            hits = key_hits(catalog_chain, FORBIDDEN_CATALOG_KEYS)
            if hits:
                raise ValueError(f"{chain_id}: catalog leakage: {hits[:8]}")
            catalog_chains.append(catalog_chain)

        catalog_content = {
            "schema_version": CATALOG_SCHEMA,
            "campaign_id": CAMPAIGN_ID,
            "chain_count": len(catalog_chains),
            "record_status": "pre_gold_content_review_not_benchmark_gold",
            "decision_reasons": DECISION_REASONS,
            "decision_reason_ids": [row["id"] for row in DECISION_REASONS],
            "chains": catalog_chains,
        }
        catalog = {
            **catalog_content,
            "catalog_sha256": sha256_bytes(canonical_json(catalog_content)),
        }
        if key_hits(catalog, FORBIDDEN_CATALOG_KEYS):
            raise ValueError("catalog contains forbidden source/answer fields")
        write_json(staging / "REVIEW_CATALOG.json", catalog)
        (staging / "review_catalog.js").write_text(
            "window.HOLOASSIST_CONTENT_REVIEW = "
            + canonical_json(catalog).decode("utf-8")
            + ";\n",
            encoding="utf-8",
            newline="\n",
        )
        write_jsonl(
            staging / "RENDERED_MEDIA_MANIFEST.jsonl", rendered_rows
        )

        total_media_bytes = sum(
            row["file_size_bytes"] for row in rendered_rows
        )
        package_manifest = {
            "schema_version": SCHEMA,
            "package_name": PACKAGE_NAME,
            "campaign_id": CAMPAIGN_ID,
            "dataset_id": "holoassist",
            "record_status": "pre_gold_content_review_not_benchmark_gold",
            "chain_count": len(catalog_chains),
            "media_count": len(rendered_rows),
            "gold_count": 0,
            "model_option_count": 0,
            "verified_build_input": {
                "kind": "answer_free_stage_a_ledger",
                "checksum_manifest_sha256": sha256_file(
                    source_build / "SHA256SUMS.txt"
                ),
                "verified_file_count": len(source_checksums),
                "included_in_blind_package": False,
            },
            "rendered_media": {
                "total_bytes": total_media_bytes,
                "source_files_hashed_and_verified_during_build": len(
                    source_hashes
                ),
                "derivative_files_hashed": len(rendered_rows),
                "decoded_pixel_streams_hashed": len(rendered_rows),
                "all_audio_stream_counts_zero": True,
                "all_fixed_fps": FPS,
                "all_codec": "h264",
            },
            "review_contract": {
                "one_chain_per_screen": True,
                "identity_and_blinding_attestation_once_per_session": True,
                "stage1_fast_gate_count": 6,
                "stage2_visible_only_after_accept": True,
                "H4_not_forced_when_parent_gate_fails": True,
                "H1_and_H4_streaming_boundaries_kept_separate": True,
                "H4_registered_assessment_fixed_across_future_replays": True,
                "H5_is_human_boundary_planning_not_semantic_vqa": True,
                "draft_export_allowed": True,
            },
            "scientific_boundaries": [
                "transcript is supplied annotation text, not heard evidence",
                "source identity, source action labels and organizer hypotheses are absent",
                "correction-linked and correction-aligned events do not establish causation",
                "local fulfilment is State/Outcome, not process Contract or recovery",
                "streaming boundaries are not yet fixed-assessment EvidencePairExact items",
                "no benchmark gold or model-facing options are generated",
            ],
            "tooling": {
                "builder_sha256": sha256_file(Path(__file__)),
                "ffmpeg_version": ffmpeg_version,
            },
            "license": {
                "name": "CDLA-Permissive-2.0",
                "included_file": "LICENSE-CDLA-PERMISSIVE-2.0.txt",
                "included_sha256": LICENSE_SHA256,
            },
        }
        manifest_hits = key_hits(package_manifest, FORBIDDEN_CATALOG_KEYS)
        if manifest_hits:
            raise ValueError(
                f"package manifest leakage: {manifest_hits[:8]}"
            )
        write_json(staging / "PACKAGE_MANIFEST.json", package_manifest)
        (staging / "README.md").write_text(
            readme(
                ffmpeg_version=ffmpeg_version,
                total_media_bytes=total_media_bytes,
            ),
            encoding="utf-8",
            newline="\n",
        )
        write_checksums(staging)
        staging.rename(output)

    run([sys.executable, str(output / "verify_package.py")])
    run(
        [
            sys.executable,
            str(output / "validate_submission.py"),
            "--self-test",
        ]
    )
    create_zip(output, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        if archive.testzip() is not None:
            raise ValueError("ZIP CRC failed")
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("ZIP contains duplicate names")
    second = zip_path.with_name(f"{zip_path.name}.determinism.tmp")
    create_zip(output, second)
    zip_sha = sha256_file(zip_path)
    if sha256_file(second) != zip_sha:
        raise ValueError("deterministic ZIP rebuild differs")
    second.unlink()
    checksum_path.write_text(
        f"{zip_sha}  {zip_path.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "output": output.as_posix(),
        "zip": zip_path.as_posix(),
        "zip_bytes": zip_path.stat().st_size,
        "zip_sha256": zip_sha,
        "chain_count": len(catalog_chains),
        "media_count": len(rendered_rows),
        "media_bytes": sum(row["file_size_bytes"] for row in rendered_rows),
        "gold_count": 0,
        "model_option_count": 0,
        "deterministic_zip": True,
        "zip_crc": True,
        "package_validator": "passed",
        "submission_validator_self_test": "passed",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-build", type=Path, default=SOURCE_BUILD)
    parser.add_argument("--template", type=Path, default=UI_TEMPLATE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--zip-path", type=Path, default=ZIP_PATH)
    parser.add_argument("--ffmpeg", type=str)
    return parser.parse_args()


def main() -> None:
    print(json.dumps(build(parse_args()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the canonical HoloAssist v0.4 dual-review campaign.

The campaign has three balanced 33-chain partitions and two independent
replicates per partition.  Each reviewer receives exactly one self-contained
assignment ZIP.  H1/H3 are authored and irreversibly locked while the
transcript is hidden; only then is the transcript revealed for H2/H4.

The 99 already verified silent RGB derivatives are reused byte-for-byte.
Their derivative and decoded-pixel hashes remain invariant.
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import io
import json
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[3]
STAGE_A = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_4"
)
MEDIA_SOURCE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "dist"
    / "HoloAssist_99_Chain_Content_Review_20260727_v0_2"
)
UI_SOURCE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "reviewer"
    / "holoassist_content_review_ui_v0_4"
)
OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "dist"
    / "HoloAssist_99_Chain_Content_Review_20260727_v0_4"
)
MASTER_ZIP = OUTPUT.with_suffix(".zip")
CAMPAIGN_ID = "holoassist_99_chain_content_review_20260727_v0_4"
CATALOG_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_catalog.v0.4"
)
ASSIGNMENT_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_assignment.v0.4"
)
CAMPAIGN_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_campaign.v0.4"
)
FIXED_ZIP_TIME = (2026, 7, 27, 0, 0, 0)
LICENSE_SHA256 = (
    "4531a67d443284d93ffed0803df5b10634aff21c3d77e381f2d48af01d875868"
)
UI_FILES = [
    "index.html",
    "styles.css",
    "app.js",
    "serve.py",
    "run_review.sh",
    "run_review.bat",
    "validate_submission.py",
    "verify_package.py",
]

REVIEW_CONTRACT = {
    "visual_stage": {
        "transcript_visibility": (
            "withheld until the visual stage is irreversibly locked"
        ),
        "required_gate_ids": [
            "exact_media_renderable",
            "registered_intervals_aligned",
            "H1_visually_decidable",
            "H3_visually_decidable",
        ],
        "normal_required_content": [
            "H1_visible_event_description",
            "H3_visible_event_description",
        ],
        "normal_gate_rule": "all four visual gates must be yes",
        "defect_rule": (
            "content fields may be omitted, but one defect code is required"
        ),
        "lock_rule": (
            "H1/H3 descriptions and visual gates become immutable before the "
            "transcript is revealed"
        ),
    },
    "proposition_stage": {
        "unlock_condition": (
            "visual stage locked with a normal disposition"
        ),
        "required_gate_ids": [
            "transcript_self_contained",
            "transcript_referent_unique",
        ],
        "normal_required_content": [
            "H2_canonical_local_proposition",
            "H2_canonical_referent",
            "H4_applicability",
        ],
        "H4_if_applicable": [
            "H4_canonical_observable_local_criterion",
            "one status at every registered checkpoint",
        ],
        "status_transition_rule": (
            "derive transitions and the first established checkpoint from "
            "statuses; request a finer boundary only for an observed adjacent "
            "status transition"
        ),
        "reversal_rule": (
            "assess reversal separately only after the local condition is "
            "established"
        ),
        "defect_rule": (
            "content fields may be omitted, but one defect code is required"
        ),
    },
}


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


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


def catalog_hash(catalog: dict[str, Any]) -> str:
    payload = dict(catalog)
    payload["catalog_sha256"] = None
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def visual_binding(chain: dict[str, Any]) -> str:
    payload = {
        "schema": "holoassist_visual_content_input.v0.4",
        "chain_id": chain["chain_id"],
        "media": {
            key: chain["media"][key]
            for key in (
                "relative_path",
                "sha256",
                "decoded_pixel_sha256",
                "fps",
                "frame_count",
                "width",
                "height",
                "duration_sec",
                "audio_stream_count",
            )
        },
        "H1": chain["H1"],
        "H3": chain["H3"],
        "visual_stage_contract": REVIEW_CONTRACT["visual_stage"],
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def exact_binding(chain: dict[str, Any]) -> str:
    payload = {
        "schema": "holoassist_full_content_review_input.v0.4",
        "chain_id": chain["chain_id"],
        "visual_stage_binding_sha256": chain[
            "visual_stage_binding_sha256"
        ],
        "H2": chain["H2"],
        "H4": chain["H4"],
        "proposition_stage_contract": REVIEW_CONTRACT["proposition_stage"],
    }
    return sha256_bytes(canonical_json(payload).encode("utf-8"))


def probe(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,avg_frame_rate,nb_frames:"
            "format=duration",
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
        row for row in payload["streams"] if row["codec_type"] == "video"
    ]
    audios = [
        row for row in payload["streams"] if row["codec_type"] == "audio"
    ]
    if len(videos) != 1:
        raise ValueError(f"{path}: expected one video stream")
    video = videos[0]
    return {
        "codec": video["codec_name"],
        "width": int(video["width"]),
        "height": int(video["height"]),
        "fps": video["avg_frame_rate"],
        "frame_count": int(video["nb_frames"]),
        "audio_stream_count": len(audios),
        "container_duration_sec": float(payload["format"]["duration"]),
    }


def decoded_pixel_hash(path: Path) -> str:
    process = subprocess.Popen(
        [
            "ffmpeg",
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
        raise ValueError(f"pixel decode failed: {path}")
    return digest.hexdigest()


def deterministic_zip(source: Path, target: Path) -> None:
    files = sorted(
        [
            path
            for path in source.rglob("*")
            if path.is_file() and "__pycache__" not in path.parts
        ],
        key=lambda path: path.relative_to(source).as_posix(),
    )
    with zipfile.ZipFile(target, "w", allowZip64=True) as archive:
        for path in files:
            relative = path.relative_to(source).as_posix()
            info = zipfile.ZipInfo(relative, FIXED_ZIP_TIME)
            info.create_system = 3
            mode = 0o755 if path.suffix == ".sh" else 0o644
            info.external_attr = mode << 16
            if path.suffix in {".mp4", ".zip"}:
                info.compress_type = zipfile.ZIP_STORED
                archive.writestr(info, path.read_bytes())
            else:
                info.compress_type = zipfile.ZIP_DEFLATED
                archive.writestr(
                    info,
                    path.read_bytes(),
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )


def write_checksums(root: Path) -> None:
    files = sorted(
        [
            path
            for path in root.rglob("*")
            if path.is_file()
            and path.name != "SHA256SUMS.txt"
            and "__pycache__" not in path.parts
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


def balanced_partitions(
    organizer_rows: list[dict[str, Any]],
) -> tuple[dict[str, list[str]], dict[str, dict[str, int]]]:
    by_task: dict[str, list[str]] = collections.defaultdict(list)
    for row in organizer_rows:
        by_task[str(row["task_type"])].append(row["chain_id"])
    partitions = {f"P{index:02d}": [] for index in range(1, 4)}
    task_counts = {
        partition: collections.Counter() for partition in partitions
    }
    for task, chain_ids in sorted(
        by_task.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        ordered = sorted(
            chain_ids,
            key=lambda chain_id: sha256_bytes(
                f"holoassist-v0.4-partition|{chain_id}".encode()
            ),
        )
        for chain_id in ordered:
            candidates = [
                partition
                for partition in partitions
                if len(partitions[partition]) < 33
            ]
            chosen = min(
                candidates,
                key=lambda partition: (
                    task_counts[partition][task],
                    len(partitions[partition]),
                    partition,
                ),
            )
            partitions[chosen].append(chain_id)
            task_counts[chosen][task] += 1
    for partition in partitions:
        partitions[partition].sort()
        if len(partitions[partition]) != 33:
            raise ValueError("balanced partition does not contain 33 chains")
    flat = [chain for rows in partitions.values() for chain in rows]
    if len(flat) != 99 or len(set(flat)) != 99:
        raise ValueError("partition coverage is not exactly 99 unique chains")
    return partitions, {
        key: dict(sorted(value.items())) for key, value in task_counts.items()
    }


def assignment_readme(
    assignment_id: str, partition_id: str, replicate_id: str
) -> str:
    return f"""# HoloAssist v0.4 independent content assignment

Assignment: `{assignment_id}`  
Partition: `{partition_id}`  
Replicate: `{replicate_id}`

This self-contained assignment contains 33 silent RGB chains.  It is one of
six assignments in a dual-review campaign.  A reviewer must receive only one
assignment.

## Run

Windows: double-click `run_review.bat`.

Linux/macOS:

```bash
./run_review.sh
```

Open the localhost address printed by the server.  Review one chain per
screen.  Progress is saved in the browser.  Export the JSON submission and
run:

```bash
python validate_submission.py submission.json
```

## Blinding order

Phase A contains silent media and fixed H1/H3 Event questions only.  The
transcript is hidden.  H1/H3 must be described and irreversibly locked before
Phase B reveals the transcript.  Phase B records H2 proposition/referent and,
when applicable, a canonical observable criterion plus three or four
time-indexed H4 statuses.

H3 is an independent Event control, not a causal parent of H4.  Reversal is a
separate applicable-only transition.  The first established checkpoint is
derived from H4 statuses rather than separately entered.

This is pre-gold content review.  No source action label, model option, gold
answer, text-intervention arm, or future history variant is included.
"""


def synthetic_normal_submission(
    catalog: dict[str, Any], path: Path
) -> None:
    timestamp = "2026-07-27T00:00:00+00:00"
    responses = []
    for chain in catalog["chains"]:
        statuses = {
            row["checkpoint_id"]: "NO_RELEVANT_VISIBLE_BEHAVIOR"
            for row in chain["H4"]["checkpoints"]
        }
        responses.append(
            {
                "chain_id": chain["chain_id"],
                "exact_input_sha256": chain["exact_input_sha256"],
                "visual_stage_binding_sha256": chain[
                    "visual_stage_binding_sha256"
                ],
                "visual_stage": {
                    "gates": {
                        key: "yes"
                        for key in REVIEW_CONTRACT["visual_stage"][
                            "required_gate_ids"
                        ]
                    },
                    "H1_visible_event_description": "synthetic visible event",
                    "H3_visible_event_description": "synthetic visible event",
                    "disposition": "normal",
                    "defect_code": "",
                    "note": "",
                    "locked": True,
                    "locked_at_utc": timestamp,
                },
                "proposition_stage": {
                    "transcript_revealed_at_utc": timestamp,
                    "gates": {
                        key: "yes"
                        for key in REVIEW_CONTRACT["proposition_stage"][
                            "required_gate_ids"
                        ]
                    },
                    "H2_canonical_local_proposition": "synthetic proposition",
                    "H2_canonical_referent": "synthetic referent",
                    "H4_applicability": (
                        "APPLICABLE_UNIQUE_OBSERVABLE_CRITERION"
                    ),
                    "H4_canonical_observable_local_criterion": (
                        "synthetic visible criterion"
                    ),
                    "H4_checkpoint_statuses": statuses,
                    "status_transition_boundaries": {},
                    "reversal_assessment": "",
                    "reversal_checkpoint_id": "",
                    "reversal_boundary_sec": None,
                    "reversal_cannot_localize": False,
                    "disposition": "normal",
                    "defect_code": "",
                    "note": "",
                },
                "first_modified_at_utc": timestamp,
                "last_modified_at_utc": timestamp,
            }
        )
    write_json(
        path,
        {
            "schema_version": (
                "process_hall.multidataset."
                "holoassist_content_review_submission.v0.4"
            ),
            "assignment_id": catalog["assignment_id"],
            "partition_id": catalog["partition_id"],
            "replicate_id": catalog["replicate_id"],
            "catalog_sha256": catalog["catalog_sha256"],
            "reviewer_id": "SYNTHETIC_SELF_TEST",
            "session_id": "SYNTHETIC_SELF_TEST",
            "blinding_attestation": True,
            "assignment_exclusivity_attestation": True,
            "started_at_utc": timestamp,
            "exported_at_utc": timestamp,
            "response_count": len(responses),
            "complete_count": len(responses),
            "responses": responses,
        },
    )


def make_chain_catalog(
    chain_id: str,
    global_index: int,
    stage_rows: dict[str, dict[str, Any]],
    media_row: dict[str, Any],
) -> dict[str, Any]:
    event_rows = stage_rows["events"]
    h1 = event_rows[f"{chain_id}-H1"]
    h3 = event_rows[f"{chain_id}-H3"]
    h2 = stage_rows["h2"][chain_id]
    h4_source = stage_rows["h4"][chain_id]
    release = stage_rows["h1_pair"][chain_id]["visual_prefix_end_sec"]
    media = {
        "relative_path": media_row["rendered_media_relpath"],
        "sha256": media_row["rendered_sha256"],
        "decoded_pixel_sha256": media_row["decoded_pixel_sha256"],
        "video_codec": media_row["video_codec"],
        "fps": media_row["fps"],
        "frame_count": media_row["frame_count"],
        "width": media_row["width"],
        "height": media_row["height"],
        "duration_sec": media_row["duration_by_frames_sec"],
        "audio_stream_count": media_row["audio_stream_count"],
    }
    chain = {
        "chain_id": chain_id,
        "global_chain_index": global_index,
        "record_status": "pre_gold_dual_content_review_not_gold",
        "media": media,
        "H1": {
            "question_id": h1["question_id"],
            "family": h1["family"],
            "claim_layer": h1["claim_layer"],
            "question": h1["question"],
            "registered_interval_relative_sec": h1[
                "registered_interval_relative_sec"
            ],
        },
        "H2": {
            "review_id": h2["review_id"],
            "family": h2["family"],
            "supplied_transcript": h2["supplied_transcript"],
            "transcript_provenance": h2["transcript_provenance"],
            "interpretation_boundaries": h2["interpretation_boundaries"],
        },
        "H3": {
            "question_id": h3["question_id"],
            "family": h3["family"],
            "claim_layer": h3["claim_layer"],
            "question": h3["question"],
            "registered_interval_relative_sec": h3[
                "registered_interval_relative_sec"
            ],
            "logical_role": h3["logical_role"],
        },
        "H4": {
            "plan_id": h4_source["plan_id"],
            "family": h4_source["family"],
            "claim_layer": h4_source["claim_layer"],
            "required_parent_reviews": h4_source["required_parent_reviews"],
            "independent_control_not_parent": h4_source[
                "independent_control_not_parent"
            ],
            "transcript_release_relative_sec": release,
            "transcript_fixed_available_in_every_arm": h4_source[
                "transcript_fixed_available_in_every_arm"
            ],
            "applicability_choices": h4_source["applicability_choices"],
            "canonical_observable_local_criterion_definition": h4_source[
                "canonical_observable_local_criterion_definition"
            ],
            "status_axis": h4_source["status_axis"],
            "checkpoints": h4_source["checkpoints"],
            "status_semantics": h4_source["status_semantics"],
            "reversal_policy": h4_source["reversal_policy"],
            "boundary_policy": h4_source["boundary_policy"],
            "scope_boundary": h4_source["scope_boundary"],
        },
        "visual_stage_binding_sha256": None,
        "exact_input_sha256": None,
    }
    chain["visual_stage_binding_sha256"] = visual_binding(chain)
    chain["exact_input_sha256"] = exact_binding(chain)
    return chain


def build(args: argparse.Namespace) -> dict[str, Any]:
    stage_a = args.stage_a.resolve()
    media_source = args.media_source.resolve()
    ui_source = args.ui_source.resolve()
    output = args.output.resolve()
    master_zip = args.master_zip.resolve()
    if output.exists() or master_zip.exists():
        raise FileExistsError(
            "v0.4 output already exists; choose new --output/--master-zip"
        )
    subprocess.run(
        [
            "python",
            str(
                Path(__file__).with_name(
                    "validate_holoassist_best_stage_a_v0_4.py"
                )
            ),
            str(stage_a),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    if sha256_file(
        media_source / "LICENSE-CDLA-PERMISSIVE-2.0.txt"
    ) != LICENSE_SHA256:
        raise ValueError("license hash mismatch")
    for name in UI_FILES:
        if not (ui_source / name).is_file():
            raise FileNotFoundError(f"UI source missing: {name}")

    chains = load_jsonl(stage_a / "candidate_chains.jsonl")
    events = {
        row["question_id"]: row
        for row in load_jsonl(stage_a / "event_questions.jsonl")
    }
    h2 = {
        row["chain_id"]: row
        for row in load_jsonl(stage_a / "proposition_review_queue.jsonl")
    }
    h1_pairs = {
        row["chain_id"]: row
        for row in load_jsonl(
            stage_a / "h1_text_release_intervention_queue.jsonl"
        )
    }
    h4 = {
        row["chain_id"]: row
        for row in load_jsonl(
            stage_a / "h4_time_indexed_streaming_queue.jsonl"
        )
    }
    reviewers = load_jsonl(stage_a / "reviewer_manifest.jsonl")
    organizer = load_jsonl(stage_a / "organizer_source_map.jsonl")
    defect_codes = reviewers[0]["allowed_defect_codes"]
    if any(row["allowed_defect_codes"] != defect_codes for row in reviewers):
        raise ValueError("defect code contract varies across chains")
    media_rows = load_jsonl(
        media_source / "RENDERED_MEDIA_MANIFEST.jsonl"
    )
    media_by_chain = {row["chain_id"]: row for row in media_rows}
    chain_ids = sorted(row["chain_id"] for row in chains)
    if (
        len(chain_ids) != 99
        or set(chain_ids) != set(media_by_chain)
        or len(media_by_chain) != 99
    ):
        raise ValueError("Stage-A/media chain coverage mismatch")

    validation_rows = []
    for index, chain_id in enumerate(chain_ids, 1):
        media_row = media_by_chain[chain_id]
        media_path = media_source / media_row["rendered_media_relpath"]
        file_hash = sha256_file(media_path)
        if file_hash != media_row["rendered_sha256"]:
            raise ValueError(f"{chain_id}: source derivative hash mismatch")
        info = probe(media_path)
        if (
            info["codec"] != "h264"
            or info["audio_stream_count"] != 0
            or info["fps"] != "30/1"
            or info["frame_count"] != media_row["frame_count"]
            or info["width"] != media_row["width"]
            or info["height"] != media_row["height"]
        ):
            raise ValueError(f"{chain_id}: source derivative probe mismatch")
        if args.skip_pixel_decode:
            pixel_status = "trusted_existing_manifest"
        else:
            decoded = decoded_pixel_hash(media_path)
            if decoded != media_row["decoded_pixel_sha256"]:
                raise ValueError(f"{chain_id}: decoded-pixel hash mismatch")
            pixel_status = "independently_redecoded_and_matched"
        validation_rows.append(
            {
                "chain_id": chain_id,
                "chain_index": index,
                "rendered_sha256": file_hash,
                "decoded_pixel_sha256": media_row[
                    "decoded_pixel_sha256"
                ],
                "pixel_validation": pixel_status,
                "probe": info,
            }
        )

    partitions, task_balance = balanced_partitions(organizer)
    global_index = {
        chain_id: index for index, chain_id in enumerate(chain_ids, 1)
    }
    stage_rows = {
        "events": events,
        "h2": h2,
        "h1_pair": h1_pairs,
        "h4": h4,
    }
    output.mkdir(parents=True)
    assignment_dir = output / "assignments"
    assignment_dir.mkdir()
    assignment_records = []
    assignment_validation = []

    with tempfile.TemporaryDirectory(
        prefix="holoassist_v04_assignment_", dir=args.temp_dir
    ) as temporary:
        temporary_root = Path(temporary)
        for partition_id, partition_chains in sorted(partitions.items()):
            for replicate_index in (1, 2):
                replicate_id = f"R{replicate_index}"
                assignment_id = (
                    f"HA_V04_{partition_id}_{replicate_id}"
                )
                work = temporary_root / assignment_id
                work.mkdir()
                (work / "media").mkdir()
                for name in UI_FILES:
                    shutil.copy2(ui_source / name, work / name)
                shutil.copy2(
                    media_source / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
                    work / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
                )
                selected_media_rows = []
                catalog_chains = []
                for chain_id in partition_chains:
                    media_row = media_by_chain[chain_id]
                    source_path = (
                        media_source / media_row["rendered_media_relpath"]
                    )
                    target_path = work / media_row["rendered_media_relpath"]
                    shutil.copy2(source_path, target_path)
                    selected_media_rows.append(media_row)
                    catalog_chains.append(
                        make_chain_catalog(
                            chain_id,
                            global_index[chain_id],
                            stage_rows,
                            media_row,
                        )
                    )
                catalog_chains.sort(key=lambda row: row["chain_id"])
                catalog = {
                    "schema_version": CATALOG_SCHEMA,
                    "campaign_id": CAMPAIGN_ID,
                    "assignment_id": assignment_id,
                    "partition_id": partition_id,
                    "replicate_id": replicate_id,
                    "chain_count": len(catalog_chains),
                    "catalog_sha256": None,
                    "review_contract": REVIEW_CONTRACT,
                    "defect_codes": defect_codes,
                    "chains": catalog_chains,
                }
                catalog["catalog_sha256"] = catalog_hash(catalog)
                write_json(work / "REVIEW_CATALOG.json", catalog)
                (work / "review_catalog.js").write_text(
                    "window.HOLOASSIST_V04_REVIEW = "
                    + json.dumps(
                        catalog,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    )
                    + ";\n",
                    encoding="utf-8",
                    newline="\n",
                )
                write_jsonl(
                    work / "RENDERED_MEDIA_MANIFEST.jsonl",
                    sorted(
                        selected_media_rows, key=lambda row: row["chain_id"]
                    ),
                )
                (work / "README.md").write_text(
                    assignment_readme(
                        assignment_id, partition_id, replicate_id
                    ),
                    encoding="utf-8",
                    newline="\n",
                )
                assignment_manifest = {
                    "schema_version": ASSIGNMENT_SCHEMA,
                    "campaign_id": CAMPAIGN_ID,
                    "assignment_id": assignment_id,
                    "partition_id": partition_id,
                    "replicate_id": replicate_id,
                    "chain_count": 33,
                    "media_count": 33,
                    "catalog_sha256": catalog["catalog_sha256"],
                    "reviewer_scope": {
                        "one_reviewer_one_assignment": True,
                        "other_assignment_access_prohibited": True,
                    },
                    "blinding": {
                        "transcript_hidden_until_visual_lock": True,
                        "visual_lock_irreversible": True,
                        "stage_order_exported": True,
                    },
                    "content_exclusions": {
                        "source_action_labels": 0,
                        "gold_answers": 0,
                        "model_options": 0,
                        "text_intervention_arms": 0,
                        "future_history_variants": 0,
                    },
                    "source_stage_a": {
                        "relative_path": stage_a.relative_to(ROOT).as_posix(),
                        "sha256sums_sha256": sha256_file(
                            stage_a / "SHA256SUMS.txt"
                        ),
                    },
                    "media_reuse": {
                        "source_package": media_source.name,
                        "byte_identical_derivatives": True,
                        "derivative_and_decoded_pixel_hashes_preserved": True,
                    },
                    "tooling": {
                        "builder_relative_path": Path(__file__)
                        .relative_to(ROOT)
                        .as_posix(),
                        "builder_sha256": sha256_file(Path(__file__)),
                    },
                }
                write_json(work / "PACKAGE_MANIFEST.json", assignment_manifest)
                write_checksums(work)

                synthetic = temporary_root / f"{assignment_id}_synthetic.json"
                synthetic_normal_submission(catalog, synthetic)
                submission_test = subprocess.run(
                    [
                        "python",
                        str(work / "validate_submission.py"),
                        str(synthetic),
                        "--catalog",
                        str(work / "REVIEW_CATALOG.json"),
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                package_test = subprocess.run(
                    [
                        "python",
                        str(work / "verify_package.py"),
                        str(work),
                        "--skip-pixel-decode",
                    ],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                assignment_zip = assignment_dir / f"{assignment_id}.zip"
                deterministic_zip(work, assignment_zip)
                with zipfile.ZipFile(assignment_zip) as archive:
                    bad = archive.testzip()
                    if bad is not None:
                        raise ValueError(
                            f"{assignment_id}: ZIP CRC failure at {bad}"
                        )
                assignment_records.append(
                    {
                        "assignment_id": assignment_id,
                        "partition_id": partition_id,
                        "replicate_id": replicate_id,
                        "chain_count": 33,
                        "chain_ids": partition_chains,
                        "relative_zip_path": assignment_zip
                        .relative_to(output)
                        .as_posix(),
                        "zip_sha256": sha256_file(assignment_zip),
                        "zip_bytes": assignment_zip.stat().st_size,
                        "catalog_sha256": catalog["catalog_sha256"],
                    }
                )
                assignment_validation.append(
                    {
                        "assignment_id": assignment_id,
                        "package_validator": json.loads(
                            package_test.stdout
                        ),
                        "submission_validator_self_test": json.loads(
                            submission_test.stdout
                        ),
                    }
                )
                shutil.rmtree(work)
                synthetic.unlink()

    roster_buffer = io.StringIO(newline="")
    writer = csv.writer(roster_buffer, lineterminator="\n")
    writer.writerow(
        [
            "assignment_id",
            "partition_id",
            "replicate_id",
            "reviewer_id",
            "submission_path",
            "status",
        ]
    )
    for row in assignment_records:
        writer.writerow(
            [
                row["assignment_id"],
                row["partition_id"],
                row["replicate_id"],
                "",
                "",
                "unassigned",
            ]
        )
    (output / "ROSTER_TEMPLATE.csv").write_text(
        roster_buffer.getvalue(), encoding="utf-8", newline="\n"
    )

    allocation = {
        "schema_version": (
            "process_hall.multidataset."
            "holoassist_content_review_allocation.v0.4"
        ),
        "campaign_id": CAMPAIGN_ID,
        "partition_count": 3,
        "replicates_per_partition": 2,
        "assignment_count": 6,
        "chains_per_assignment": 33,
        "unique_chains": 99,
        "independent_chain_reviews": 198,
        "allocation_rule": (
            "task-stratified deterministic greedy allocation with exactly "
            "33 chains per partition; each partition is independently "
            "replicated twice"
        ),
        "reviewer_rule": (
            "reviewer IDs must be unique across all six assignments"
        ),
        "task_balance_by_partition": task_balance,
        "assignments": assignment_records,
    }
    write_json(output / "ALLOCATION_MANIFEST.json", allocation)
    write_jsonl(
        output / "UNIQUE_MEDIA_VALIDATION.jsonl", validation_rows
    )
    write_json(
        output / "ASSIGNMENT_VALIDATION.json",
        {
            "schema_version": (
                "process_hall.multidataset."
                "holoassist_assignment_validation.v0.4"
            ),
            "assignments": assignment_validation,
        },
    )
    for name in ("validate_campaign.py", "verify_master.py"):
        shutil.copy2(ui_source / name, output / name)
    shutil.copy2(
        media_source / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
        output / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
    )

    decision_counts = {
        "independent_chain_reviews": 198,
        "blind_visual_gate_judgements": 198 * 4,
        "transcript_gate_judgements_if_visual_normal": 198 * 2,
        "H1_H3_descriptions_if_visual_normal": 198 * 2,
        "H2_proposition_referent_pairs_if_both_stages_normal": 198,
        "H4_applicability_decisions_if_both_stages_normal": 198,
        "H4_checkpoint_statuses_if_all_applicable": 2
        * sum(len(row["checkpoints"]) for row in h4.values()),
        "transition_boundary_decisions": "conditional_on_status_change",
        "reversal_decisions": "conditional_on_established_condition",
    }
    build_audit = {
        "schema_version": (
            "process_hall.multidataset."
            "holoassist_content_review_build_audit.v0.4"
        ),
        "stage_a": load_json(stage_a / "audit_report.json"),
        "allocation": {
            "partitions": {
                key: len(value) for key, value in partitions.items()
            },
            "replicates": 2,
            "assignments": 6,
            "reviewer_assignment_exclusivity": True,
        },
        "decision_counts": decision_counts,
        "media_validation": {
            "unique_derivatives": len(validation_rows),
            "all_ffprobe_passed": True,
            "all_derivative_hashes_matched": True,
            "all_decoded_pixel_hashes": (
                "trusted_existing_manifest"
                if args.skip_pixel_decode
                else "independently_redecoded_and_matched"
            ),
        },
        "assignment_validators": {
            "package_validators_passed": len(assignment_validation),
            "submission_self_tests_passed": len(assignment_validation),
            "ZIP_CRC_passed": len(assignment_validation),
        },
        "scientific_invariants": {
            "H1_H3_authored_before_transcript_reveal": True,
            "H3_independent_not_H4_parent": True,
            "H4_no_pre_text_checkpoint": True,
            "H4_transcript_fixed": True,
            "H4_checkpoint_count_three_or_four": True,
            "canonical_observable_criterion_if_H4_applicable": True,
            "reversal_separate": True,
            "first_established_derived": True,
            "text_intervention_arms_absent_from_content_assignments": True,
            "required_evidence_sufficiency": False,
        },
    }
    write_json(output / "BUILD_AUDIT.json", build_audit)

    coordinator_readme = f"""# HoloAssist v0.4 dual content-review campaign

This coordinator package contains six self-contained reviewer assignments:
three balanced 33-chain partitions and two independent replicates per
partition.  It covers 99 unique chains and {decision_counts['independent_chain_reviews']}
independent chain reviews.

## Allocation

Give each reviewer exactly one ZIP from `assignments/`.  Enter the reviewer ID
and returned submission path in `ROSTER_TEMPLATE.csv`.  Reviewer IDs must not
repeat.  Do not send the coordinator archive or another assignment to a
reviewer.

Each assignment independently verifies its media and exact inputs:

```bash
python verify_package.py
```

After all six submissions are returned:

```bash
python validate_campaign.py ROSTER.csv
```

## Scientific order

H1/H3 are authored from silent RGB while the transcript is hidden and are
irreversibly locked before transcript reveal.  H2 then freezes the local
proposition and referent.  Applicable H4 rows additionally freeze one
canonical observable local criterion and three or four post-text,
time-indexed statuses.

The content assignments contain no text-intervention arms.  After dual review
and adjudication, H1 may be instantiated as a matched transcript-absent versus
transcript-present intervention with identical decoded visual prefix,
question, options, and gold.  H4 is a related-semantics streaming series, not
Evidence Sufficiency.
"""
    (output / "COORDINATOR_README.md").write_text(
        coordinator_readme, encoding="utf-8", newline="\n"
    )
    master_manifest = {
        "schema_version": CAMPAIGN_SCHEMA,
        "campaign_id": CAMPAIGN_ID,
        "dataset_id": "holoassist",
        "record_status": "pre_gold_dual_content_review_not_benchmark_gold",
        "unique_chain_count": 99,
        "unique_media_count": 99,
        "assignment_count": 6,
        "chains_per_assignment": 33,
        "independent_review_count_per_chain": 2,
        "independent_chain_review_count": 198,
        "assignment_zip_total_bytes": sum(
            row["zip_bytes"] for row in assignment_records
        ),
        "decision_counts": decision_counts,
        "license": {
            "name": "CDLA-Permissive-2.0",
            "included_file": "LICENSE-CDLA-PERMISSIVE-2.0.txt",
            "included_sha256": LICENSE_SHA256,
        },
        "source_stage_a": {
            "relative_path": stage_a.relative_to(ROOT).as_posix(),
            "sha256sums_sha256": sha256_file(
                stage_a / "SHA256SUMS.txt"
            ),
        },
        "source_exact_media_package": {
            "relative_path": media_source.relative_to(ROOT).as_posix(),
            "rendered_manifest_sha256": sha256_file(
                media_source / "RENDERED_MEDIA_MANIFEST.jsonl"
            ),
            "media_reused_byte_identically": True,
        },
        "tooling": {
            "builder_relative_path": Path(__file__)
            .relative_to(ROOT)
            .as_posix(),
            "builder_sha256": sha256_file(Path(__file__)),
        },
    }
    write_json(output / "MASTER_MANIFEST.json", master_manifest)
    write_checksums(output)

    master_validation = subprocess.run(
        [
            "python",
            str(output / "verify_master.py"),
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    deterministic_zip(output, master_zip)
    with zipfile.ZipFile(master_zip) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"master ZIP CRC failure at {bad}")
    checksum_path = master_zip.with_suffix(master_zip.suffix + ".sha256")
    checksum_path.write_text(
        f"{sha256_file(master_zip)}  {master_zip.name}\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "campaign_id": CAMPAIGN_ID,
        "output_directory": str(output),
        "master_zip": str(master_zip),
        "master_zip_bytes": master_zip.stat().st_size,
        "master_zip_sha256": sha256_file(master_zip),
        "unique_chains": 99,
        "assignments": 6,
        "chains_per_assignment": 33,
        "independent_chain_reviews": 198,
        "H4_checkpoint_status_decisions_if_all_applicable": decision_counts[
            "H4_checkpoint_statuses_if_all_applicable"
        ],
        "unique_media_full_validation": (
            "trusted_existing_manifest"
            if args.skip_pixel_decode
            else "pass"
        ),
        "assignment_package_validators": "6/6 pass",
        "assignment_submission_self_tests": "6/6 pass",
        "master_validator": json.loads(master_validation.stdout),
        "master_ZIP_CRC": "pass",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-a", type=Path, default=STAGE_A)
    parser.add_argument("--media-source", type=Path, default=MEDIA_SOURCE)
    parser.add_argument("--ui-source", type=Path, default=UI_SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--master-zip", type=Path, default=MASTER_ZIP)
    parser.add_argument("--temp-dir", type=Path, default=Path("/tmp"))
    parser.add_argument(
        "--skip-pixel-decode",
        action="store_true",
        help="Trust the existing decoded-pixel manifest (not for final build).",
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

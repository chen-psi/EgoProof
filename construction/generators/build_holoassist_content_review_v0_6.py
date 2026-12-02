#!/usr/bin/env python3
"""Build the canonical HoloAssist v0.6 H3-independent review campaign.

Six balanced 33/34-chain partitions are independently replicated twice.
H1 and an optional H3 are authored and locked while the transcript is hidden;
only then is the transcript revealed for H2/H4.  H3 never affects admission
and never parents H4.

The 199 verified silent RGB derivatives are reused byte-for-byte.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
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
    / "holoassist_best_stage_a_v0_5"
)
MEDIA_SOURCE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_exact_media_v0_3"
)
UI_SOURCE = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "reviewer"
    / "holoassist_content_review_ui_v0_6"
)
OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "dist"
    / "HoloAssist_199_Chain_Content_Review_20260728_v0_6"
)
MASTER_ZIP = OUTPUT.with_suffix(".zip")
CAMPAIGN_ID = "holoassist_199_chain_content_review_20260728_v0_6"
CATALOG_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_catalog.v0.6"
)
ASSIGNMENT_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_assignment.v0.6"
)
CAMPAIGN_SCHEMA = (
    "process_hall.multidataset.holoassist_content_review_campaign.v0.6"
)
FIXED_ZIP_TIME = (2026, 7, 28, 0, 0, 0)
LICENSE_SHA256 = (
    "4531a67d443284d93ffed0803df5b10634aff21c3d77e381f2d48af01d875868"
)
FFMPEG = Path(
    "/path/to/envs/ae2/bin/ffmpeg"
)
FFPROBE = FFMPEG.with_name("ffprobe")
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

CRITERION_TEMPORALITY_CHOICES = [
    {
        "id": "PERSISTENT_LOCAL_CONDITION",
        "label": "persistent local condition",
        "definition": (
            "Once established, the visible condition is expected to continue "
            "to hold until a visible loss or reversal."
        ),
    },
    {
        "id": "TRANSIENT_VISIBLE_BEHAVIOR",
        "label": "transient visible behavior",
        "definition": (
            "The proposition is satisfied by a time-bounded visible behavior "
            "that may naturally end without constituting a reversal."
        ),
    },
    {
        "id": "H4_NOT_DEFINABLE",
        "label": "H4 not definable",
        "definition": (
            "No unique, visually testable local criterion can support a "
            "time-indexed H4 trajectory."
        ),
    },
]

PERSISTENT_STATUS_AXIS = [
    {
        "id": "PERSISTENT_CONDITION_VISIBLY_ABSENT",
        "label": "required condition visibly absent",
        "definition": (
            "The referent is visible enough to judge, the required condition "
            "does not hold, and neither an explicit incompatible configuration "
            "nor a compatible attempt is visible."
        ),
    },
    {
        "id": "PERSISTENT_COMPATIBLE_ATTEMPT_ONLY",
        "label": "compatible attempt only; condition not established",
        "definition": (
            "Compatible behavior is visible, but the persistent condition "
            "does not yet visibly hold at this checkpoint. Use this instead of "
            "visibly absent when a goal-directed attempt is present."
        ),
    },
    {
        "id": "PERSISTENT_CONDITION_ESTABLISHED",
        "label": "persistent condition visibly established and holding",
        "definition": (
            "The required persistent condition visibly holds at this "
            "checkpoint."
        ),
    },
    {
        "id": "PERSISTENT_INCOMPATIBLE_CONFIGURATION",
        "label": "visible configuration conflicts with the condition",
        "definition": (
            "An explicit opposite or conflicting local configuration is "
            "visible. Use this instead of visibly absent or attempt-only when "
            "the conflict is clear."
        ),
    },
    {
        "id": "PERSISTENT_CANNOT_DETERMINE",
        "label": "cannot determine at this checkpoint",
        "definition": (
            "The exact visual prefix does not establish whether the "
            "persistent condition currently holds."
        ),
    },
]

TRANSIENT_STATUS_AXIS = [
    {
        "id": "TRANSIENT_NOT_YET_OBSERVED",
        "label": "behavior not yet observed",
        "definition": (
            "The target transient behavior has not been visibly supported by "
            "this checkpoint, and no compatible attempt or explicit "
            "incompatible behavior is visible."
        ),
    },
    {
        "id": "TRANSIENT_COMPATIBLE_ATTEMPT_ONLY",
        "label": "compatible attempt or onset only",
        "definition": (
            "A compatible attempt or onset is visible, but the target "
            "transient behavior itself has not yet been visibly supported. Use "
            "this instead of not-yet-observed when a goal-directed onset is "
            "present."
        ),
    },
    {
        "id": "TRANSIENT_CURRENTLY_VISIBLE",
        "label": "target behavior currently visible",
        "definition": (
            "The target transient behavior is visibly occurring at this "
            "checkpoint."
        ),
    },
    {
        "id": "TRANSIENT_OBSERVED_EARLIER_NOT_CURRENTLY_VISIBLE",
        "label": "observed earlier; no longer currently visible",
        "definition": (
            "The prefix visibly supports that the target behavior occurred, "
            "but it is no longer occurring at this checkpoint."
        ),
    },
    {
        "id": "TRANSIENT_INCOMPATIBLE_VISIBLE_BEHAVIOR",
        "label": "incompatible behavior visible",
        "definition": (
            "An explicit opposite or conflicting behavior is visible, and the "
            "target transient behavior has not been supported by this "
            "checkpoint. Use this instead of attempt or not-yet-observed when "
            "the conflict is clear."
        ),
    },
    {
        "id": "TRANSIENT_CANNOT_DETERMINE",
        "label": "cannot determine at this checkpoint",
        "definition": (
            "Before support, the prefix cannot resolve whether the behavior "
            "has occurred. After prior support, the endpoint cannot resolve "
            "whether the behavior is still current or already ended; prior "
            "support itself remains known."
        ),
    },
]

PERSISTENT_STATUS_SELECTION_PRIORITY = [
    "If the persistent condition visibly holds, select established.",
    (
        "Otherwise, if an explicit opposite or conflicting configuration is "
        "visible, select incompatible configuration."
    ),
    (
        "Otherwise, if compatible goal-directed behavior is visible but the "
        "condition does not hold, select compatible attempt only."
    ),
    (
        "Otherwise, if the referent is visible enough to judge and the "
        "condition does not hold, select visibly absent."
    ),
    "Select cannot determine only when the visual evidence is insufficient.",
]

TRANSIENT_STATUS_SELECTION_PRIORITY = [
    "If the target behavior is occurring now, select currently visible.",
    (
        "Otherwise, if the target behavior was already supported earlier in "
        "the prefix, select observed earlier / not currently visible."
    ),
    (
        "Otherwise, if an explicit opposite or conflicting behavior is "
        "visible, select incompatible behavior."
    ),
    (
        "Otherwise, if a compatible attempt/onset is visible but the target "
        "behavior itself is not, select compatible attempt only."
    ),
    (
        "Otherwise, when evidence is adequate and no relevant support is "
        "visible, select not yet observed."
    ),
    (
        "Select cannot determine only when evidence is insufficient. After "
        "prior support it may represent unresolved currently-visible versus "
        "observed-earlier status, but never erases the prior support."
    ),
]

REVIEW_CONTRACT = {
    "visual_stage": {
        "transcript_visibility": (
            "withheld until the visual stage is irreversibly locked"
        ),
        "base_required_gate_ids": [
            "exact_media_renderable",
            "registered_intervals_aligned",
            "H1_visually_decidable",
        ],
        "optional_H3_gate_id": "H3_visually_decidable",
        "normal_required_content": ["H1_visible_event_description"],
        "optional_H3_required_content": "H3_visible_event_description",
        "normal_gate_rule": "all gates present for this chain must be yes",
        "defect_rule": (
            "content fields may be omitted, but one defect code is required"
        ),
        "lock_rule": (
            "H1 and any optional H3 descriptions and visual gates become "
            "immutable before the transcript is revealed"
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
            "criterion_temporality",
        ],
        "H4_if_applicable": [
            "H4_canonical_observable_local_criterion",
            "one status at every registered checkpoint",
        ],
        "status_transition_rule": (
            "use the temporality-specific status axis; derive persistent "
            "first-established or transient first-supported from statuses; "
            "request a finer boundary only for an observed adjacent "
            "substantive status transition; cannot-determine endpoints are "
            "excluded"
        ),
        "status_selection_rule": (
            "apply the track-specific mutually exclusive priority: supported "
            "target state/behavior first, then explicit conflict, then "
            "compatible attempt, then adequate-evidence absence/not-yet, and "
            "cannot-determine only for insufficient evidence; transient "
            "observed-earlier support precedes unsupported categories and "
            "cannot regress to not-yet, attempt, or incompatible after "
            "support because every checkpoint is cumulative; after prior "
            "support cannot-determine is allowed only when the endpoint "
            "cannot resolve currently-visible versus observed-earlier"
        ),
        "reversal_rule": (
            "reversal applies only to persistent conditions after a derived "
            "first-established checkpoint; a later substantive non-established "
            "status requires visible loss, cannot-determine alone does not, "
            "and a loss boundary must be later than the last preceding "
            "established checkpoint and no later than the first explicit loss "
            "checkpoint; when loss is an adjacent substantive status "
            "transition, the same localization is reused rather than entered "
            "twice"
        ),
        "derived_field_rule": (
            "first-established and first-supported are computed from checkpoint "
            "statuses and are never reviewer-entered fields"
        ),
        "reporting_rule": (
            "persistent and transient H4 tracks must be reported separately; "
            "transient completion is not a reversal and must not enter "
            "persistent loss or time-to-reversal metrics"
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
        "schema": "holoassist_visual_content_input.v0.6",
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
        "schema": "holoassist_full_content_review_input.v0.6",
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
            str(FFPROBE),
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
    partitions = {f"P{index:02d}": [] for index in range(1, 7)}
    capacities = {"P01": 34, **{f"P{index:02d}": 33 for index in range(2, 7)}}
    task_counts = {
        partition: collections.Counter() for partition in partitions
    }
    for task, chain_ids in sorted(
        by_task.items(), key=lambda item: (-len(item[1]), item[0])
    ):
        ordered = sorted(
            chain_ids,
            key=lambda chain_id: sha256_bytes(
                f"holoassist-v0.6-h3-independent-partition|{chain_id}".encode()
            ),
        )
        for chain_id in ordered:
            candidates = [
                partition
                for partition in partitions
                if len(partitions[partition]) < capacities[partition]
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
        if len(partitions[partition]) != capacities[partition]:
            raise ValueError(
                f"{partition}: balanced partition does not contain "
                f"{capacities[partition]} chains"
            )
    flat = [chain for rows in partitions.values() for chain in rows]
    if len(flat) != 199 or len(set(flat)) != 199:
        raise ValueError("partition coverage is not exactly 199 unique chains")
    return partitions, {
        key: dict(sorted(value.items())) for key, value in task_counts.items()
    }


def assignment_readme(
    assignment_id: str,
    partition_id: str,
    replicate_id: str,
    chain_count: int,
) -> str:
    return f"""# HoloAssist v0.6 independent content assignment

Assignment: `{assignment_id}`  
Partition: `{partition_id}`  
Replicate: `{replicate_id}`

This self-contained assignment contains {chain_count} silent RGB chains.  It
is one of twelve assignments in a dual-review campaign.  A reviewer must
receive only one assignment.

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

Phase A contains silent media, a fixed H1 Event question, and an optional H3
Event-control question.  The transcript is hidden.  H1 and, when present, H3
must be described and irreversibly locked before Phase B reveals the
transcript.  Phase B records the H2 proposition/referent and, when applicable,
a canonical observable criterion plus exactly three time-indexed H4 statuses.

H3 is optional.  It never admits a chain and is an independent Event control,
not a causal parent of H4.  Each
applicable H4 criterion is classified as either a persistent local condition
or a transient visible behavior.  Persistent and transient tracks use
different status axes.  First-established and first-supported checkpoints are
derived rather than entered.  Reversal/loss applies only to a persistent
condition; the natural end of a transient behavior is not a reversal.
`Cannot determine` records evidence uncertainty: it neither establishes loss
nor requires a transition boundary when it is one endpoint of an adjacent
status change.  A compatible transient attempt/onset is not yet support that
the target behavior occurred.  Because each checkpoint is a cumulative exact
visual prefix, once transient support is visible, every later checkpoint may
remain visibly supported or become `cannot determine` only when the endpoint
cannot distinguish currently visible from observed earlier.  That endpoint
uncertainty preserves prior support.  It cannot return to not-yet, attempt,
or incompatible.

Use the displayed track-specific priority so statuses remain mutually
exclusive: established/currently visible (and, for transient events,
observed-earlier support) first; then explicit conflict; then compatible
attempt; then adequate-evidence absence/not-yet; use cannot-determine only
when the evidence is insufficient.

All checkpoint times are bound to the decoded 30-fps derivative and are no
later than its decoded-duration boundary.

This is semantic authoring, not gold.  No source action label, model option,
gold answer, text-intervention arm, or future history variant is included.
After adjudication and freeze, every model-facing exact input requires a
second independent exact-input double audit before benchmark admission.
"""


def visual_gate_ids(chain: dict[str, Any]) -> list[str]:
    ids = list(
        REVIEW_CONTRACT["visual_stage"]["base_required_gate_ids"]
    )
    if chain.get("H3") is not None:
        ids.append(REVIEW_CONTRACT["visual_stage"]["optional_H3_gate_id"])
    return ids


def synthetic_normal_submission(
    catalog: dict[str, Any],
    path: Path,
    reviewer_id: str = "SYNTHETIC_SELF_TEST",
) -> None:
    timestamp = "2026-07-28T00:00:00+00:00"
    responses = []
    for chain in catalog["chains"]:
        statuses = {
            row["checkpoint_id"]: "TRANSIENT_NOT_YET_OBSERVED"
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
                        key: "yes" for key in visual_gate_ids(chain)
                    },
                    "H1_visible_event_description": "synthetic visible event",
                    "H3_visible_event_description": (
                        "synthetic visible event"
                        if chain.get("H3") is not None
                        else ""
                    ),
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
                    "criterion_temporality": "TRANSIENT_VISIBLE_BEHAVIOR",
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
                "holoassist_content_review_submission.v0.6"
            ),
            "assignment_id": catalog["assignment_id"],
            "partition_id": catalog["partition_id"],
            "replicate_id": catalog["replicate_id"],
            "catalog_sha256": catalog["catalog_sha256"],
            "reviewer_id": reviewer_id,
            "session_id": f"SYNTHETIC_SELF_TEST_{catalog['assignment_id']}",
            "blinding_attestation": True,
            "assignment_exclusivity_attestation": True,
            "started_at_utc": timestamp,
            "exported_at_utc": timestamp,
            "response_count": len(responses),
            "complete_count": len(responses),
            "responses": responses,
        },
    )


def campaign_submission_self_test(
    output: Path,
    assignment_records: list[dict[str, Any]],
    temp_dir: Path,
) -> dict[str, Any]:
    """Exercise the valid campaign and its two cheapest isolation failures."""

    with tempfile.TemporaryDirectory(
        prefix="holoassist_v06_campaign_selftest_", dir=temp_dir
    ) as temporary:
        root = Path(temporary)
        roster_rows = []
        for index, row in enumerate(
            sorted(assignment_records, key=lambda value: value["assignment_id"]),
            1,
        ):
            assignment_zip = output / row["relative_zip_path"]
            with zipfile.ZipFile(assignment_zip) as archive:
                catalog = json.loads(
                    archive.read("REVIEW_CATALOG.json").decode("utf-8")
                )
            reviewer_id = f"SYNTHETIC_REVIEWER_{index:02d}"
            submission = root / f"{row['assignment_id']}_submission.json"
            synthetic_normal_submission(
                catalog, submission, reviewer_id=reviewer_id
            )
            roster_rows.append(
                [
                    row["assignment_id"],
                    row["partition_id"],
                    row["replicate_id"],
                    reviewer_id,
                    str(submission),
                    "complete",
                ]
            )

        def write_roster(
            path: Path,
            rows: list[list[str]],
            extra_column: bool = False,
        ) -> None:
            buffer = io.StringIO(newline="")
            writer = csv.writer(buffer, lineterminator="\n")
            header = [
                "assignment_id",
                "partition_id",
                "replicate_id",
                "reviewer_id",
                "submission_path",
                "status",
            ]
            if extra_column:
                header.append("unexpected")
            writer.writerow(header)
            for row in rows:
                writer.writerow(row + (["must reject"] if extra_column else []))
            path.write_text(
                buffer.getvalue(), encoding="utf-8", newline="\n"
            )

        valid_roster = root / "valid_roster.csv"
        write_roster(valid_roster, roster_rows)
        valid = subprocess.run(
            [
                "python",
                str(output / "validate_campaign.py"),
                str(valid_roster),
                "--root",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if valid.returncode != 0:
            raise ValueError(
                "synthetic campaign self-test failed: "
                f"{valid.stderr or valid.stdout}"
            )

        duplicate_rows = json.loads(json.dumps(roster_rows))
        duplicate_rows[1][3] = duplicate_rows[0][3]
        duplicate_roster = root / "duplicate_reviewer_roster.csv"
        write_roster(duplicate_roster, duplicate_rows)
        duplicate = subprocess.run(
            [
                "python",
                str(output / "validate_campaign.py"),
                str(duplicate_roster),
                "--root",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if duplicate.returncode == 0:
            raise ValueError("campaign validator accepted duplicate reviewer ID")

        extra_roster = root / "extra_column_roster.csv"
        write_roster(extra_roster, roster_rows, extra_column=True)
        extra = subprocess.run(
            [
                "python",
                str(output / "validate_campaign.py"),
                str(extra_roster),
                "--root",
                str(output),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if extra.returncode == 0:
            raise ValueError("campaign validator accepted an extra roster column")
        return {
            "valid_twelve_submission_campaign": "pass",
            "duplicate_reviewer_id": "rejected_as_required",
            "extra_roster_column": "rejected_as_required",
            "validator_result": json.loads(valid.stdout),
        }


def adversarial_submission_self_test(
    catalog: dict[str, Any],
    validator: Path,
    synthetic_path: Path,
    temporary_root: Path,
) -> dict[str, Any]:
    """Exercise semantic failures that ordinary schema self-tests can miss."""

    base = load_json(synthetic_path)
    chain = catalog["chains"][0]
    checkpoints = chain["H4"]["checkpoints"]
    first = checkpoints[0]
    second = checkpoints[1]
    transition_key = (
        f"{first['checkpoint_id']}__{second['checkpoint_id']}"
    )
    transition_boundary = round(
        (
            float(first["relative_end_sec"])
            + float(second["relative_end_sec"])
        )
        / 2.0,
        6,
    )

    def clone() -> dict[str, Any]:
        return json.loads(json.dumps(base))

    def persistent_loss_payload(reversal: str) -> dict[str, Any]:
        payload = clone()
        prop = payload["responses"][0]["proposition_stage"]
        prop["criterion_temporality"] = "PERSISTENT_LOCAL_CONDITION"
        prop["H4_checkpoint_statuses"] = {
            checkpoint["checkpoint_id"]: (
                "PERSISTENT_CONDITION_ESTABLISHED"
                if index == 0
                else "PERSISTENT_CONDITION_VISIBLY_ABSENT"
            )
            for index, checkpoint in enumerate(checkpoints)
        }
        prop["status_transition_boundaries"] = {
            transition_key: {
                "boundary_sec": transition_boundary,
                "cannot_localize": False,
            }
        }
        prop["reversal_assessment"] = reversal
        prop["reversal_checkpoint_id"] = ""
        prop["reversal_boundary_sec"] = None
        prop["reversal_cannot_localize"] = False
        return payload

    cases: list[tuple[str, dict[str, Any], bool]] = []
    cases.append(
        (
            "explicit_loss_plus_no_reversal_rejected",
            persistent_loss_payload("NO_VISIBLE_REVERSAL"),
            False,
        )
    )
    cases.append(
        (
            "explicit_loss_plus_cannot_determine_rejected",
            persistent_loss_payload("CANNOT_DETERMINE"),
            False,
        )
    )

    valid_loss = persistent_loss_payload("VISIBLE_REVERSAL")
    valid_loss_prop = valid_loss["responses"][0]["proposition_stage"]
    valid_loss_prop["reversal_checkpoint_id"] = second["checkpoint_id"]
    valid_loss_prop["reversal_boundary_sec"] = transition_boundary
    cases.append(
        ("explicit_loss_with_valid_boundary_accepted", valid_loss, True)
    )

    early_boundary = persistent_loss_payload("VISIBLE_REVERSAL")
    early_prop = early_boundary["responses"][0]["proposition_stage"]
    early_prop["reversal_checkpoint_id"] = second["checkpoint_id"]
    early_prop["reversal_boundary_sec"] = 0.0
    cases.append(
        ("boundary_before_establishment_rejected", early_boundary, False)
    )

    no_establishment = clone()
    no_est_prop = no_establishment["responses"][0]["proposition_stage"]
    no_est_prop["criterion_temporality"] = "PERSISTENT_LOCAL_CONDITION"
    no_est_prop["H4_checkpoint_statuses"] = {
        checkpoint["checkpoint_id"]: "PERSISTENT_CONDITION_VISIBLY_ABSENT"
        for checkpoint in checkpoints
    }
    no_est_prop["status_transition_boundaries"] = {}
    no_est_prop["reversal_assessment"] = "VISIBLE_REVERSAL"
    no_est_prop["reversal_checkpoint_id"] = first["checkpoint_id"]
    no_est_prop["reversal_boundary_sec"] = first["relative_end_sec"]
    cases.append(
        ("reversal_without_establishment_rejected", no_establishment, False)
    )

    cd_legal = clone()
    cd_prop = cd_legal["responses"][0]["proposition_stage"]
    cd_prop["criterion_temporality"] = "PERSISTENT_LOCAL_CONDITION"
    cd_prop["H4_checkpoint_statuses"] = {
        checkpoint["checkpoint_id"]: (
            "PERSISTENT_CONDITION_ESTABLISHED"
            if index == 0
            else "PERSISTENT_CANNOT_DETERMINE"
        )
        for index, checkpoint in enumerate(checkpoints)
    }
    cd_prop["status_transition_boundaries"] = {}
    cd_prop["reversal_assessment"] = "CANNOT_DETERMINE"
    cd_prop["reversal_checkpoint_id"] = ""
    cd_prop["reversal_boundary_sec"] = None
    cd_prop["reversal_cannot_localize"] = False
    cases.append(
        ("cannot_determine_without_transition_boundary_accepted", cd_legal, True)
    )

    transient_end = clone()
    transient_prop = transient_end["responses"][0]["proposition_stage"]
    transient_prop["criterion_temporality"] = "TRANSIENT_VISIBLE_BEHAVIOR"
    transient_prop["H4_checkpoint_statuses"] = {
        checkpoint["checkpoint_id"]: (
            "TRANSIENT_CURRENTLY_VISIBLE"
            if index == 0
            else "TRANSIENT_OBSERVED_EARLIER_NOT_CURRENTLY_VISIBLE"
        )
        for index, checkpoint in enumerate(checkpoints)
    }
    transient_prop["status_transition_boundaries"] = {
        transition_key: {
            "boundary_sec": transition_boundary,
            "cannot_localize": False,
        }
    }
    cases.append(
        ("transient_end_without_reversal_accepted", transient_end, True)
    )

    transient_attempt = clone()
    attempt_prop = transient_attempt["responses"][0]["proposition_stage"]
    attempt_prop["criterion_temporality"] = "TRANSIENT_VISIBLE_BEHAVIOR"
    attempt_prop["H4_checkpoint_statuses"] = {
        checkpoint["checkpoint_id"]: "TRANSIENT_COMPATIBLE_ATTEMPT_ONLY"
        for checkpoint in checkpoints
    }
    attempt_prop["status_transition_boundaries"] = {}
    cases.append(
        (
            "transient_attempt_without_first_support_accepted",
            transient_attempt,
            True,
        )
    )

    derived_injection = clone()
    derived_injection["responses"][0]["proposition_stage"][
        "first_established_checkpoint_id"
    ] = first["checkpoint_id"]
    cases.append(
        ("reviewer_entered_first_established_rejected", derived_injection, False)
    )
    supported_injection = clone()
    supported_injection["responses"][0]["proposition_stage"][
        "first_supported_checkpoint_id"
    ] = first["checkpoint_id"]
    cases.append(
        ("reviewer_entered_first_supported_rejected", supported_injection, False)
    )

    extra_submission = clone()
    extra_submission["unexpected"] = "must reject"
    cases.append(
        ("submission_extra_top_level_key_rejected", extra_submission, False)
    )

    extra_response = clone()
    extra_response["responses"][0]["unexpected"] = "must reject"
    cases.append(("response_extra_key_rejected", extra_response, False))

    extra_visual = clone()
    extra_visual["responses"][0]["visual_stage"]["unexpected"] = "must reject"
    cases.append(("visual_extra_key_rejected", extra_visual, False))

    extra_proposition = clone()
    extra_proposition["responses"][0]["proposition_stage"][
        "unexpected"
    ] = "must reject"
    cases.append(
        ("proposition_extra_key_rejected", extra_proposition, False)
    )

    extra_transition = json.loads(json.dumps(valid_loss))
    extra_transition["responses"][0]["proposition_stage"][
        "status_transition_boundaries"
    ][transition_key]["unexpected"] = "must reject"
    cases.append(
        ("transition_extra_key_rejected", extra_transition, False)
    )

    visual_defect_residual = clone()
    visual_defect = visual_defect_residual["responses"][0]["visual_stage"]
    visual_defect["disposition"] = "defect"
    visual_defect["defect_code"] = catalog["defect_codes"][0]
    cases.append(
        (
            "visual_defect_with_residual_proposition_rejected",
            visual_defect_residual,
            False,
        )
    )

    proposition_defect_residual = clone()
    proposition_defect = proposition_defect_residual["responses"][0][
        "proposition_stage"
    ]
    proposition_defect["disposition"] = "defect"
    proposition_defect["defect_code"] = catalog["defect_codes"][0]
    cases.append(
        (
            "proposition_defect_with_residual_semantics_rejected",
            proposition_defect_residual,
            False,
        )
    )

    transient_regression = clone()
    regression_prop = transient_regression["responses"][0]["proposition_stage"]
    regression_prop["H4_checkpoint_statuses"] = {
        checkpoint["checkpoint_id"]: (
            "TRANSIENT_CURRENTLY_VISIBLE"
            if index == 0
            else "TRANSIENT_NOT_YET_OBSERVED"
        )
        for index, checkpoint in enumerate(checkpoints)
    }
    cases.append(
        ("transient_support_regression_rejected", transient_regression, False)
    )

    transient_cd_uncertainty = clone()
    cd_regression_prop = transient_cd_uncertainty["responses"][0][
        "proposition_stage"
    ]
    cd_regression_prop["H4_checkpoint_statuses"] = {
        checkpoint["checkpoint_id"]: (
            "TRANSIENT_CURRENTLY_VISIBLE"
            if index == 0
            else "TRANSIENT_CANNOT_DETERMINE"
        )
        for index, checkpoint in enumerate(checkpoints)
    }
    cases.append(
        (
            "transient_support_to_endpoint_uncertainty_accepted",
            transient_cd_uncertainty,
            True,
        )
    )

    for status, case_name in (
        (
            "TRANSIENT_COMPATIBLE_ATTEMPT_ONLY",
            "transient_support_to_attempt_rejected",
        ),
        (
            "TRANSIENT_INCOMPATIBLE_VISIBLE_BEHAVIOR",
            "transient_support_to_incompatible_rejected",
        ),
    ):
        payload = clone()
        prop = payload["responses"][0]["proposition_stage"]
        prop["H4_checkpoint_statuses"] = {
            checkpoint["checkpoint_id"]: (
                "TRANSIENT_CURRENTLY_VISIBLE" if index == 0 else status
            )
            for index, checkpoint in enumerate(checkpoints)
        }
        cases.append((case_name, payload, False))

    absent_h3_index = next(
        index
        for index, candidate in enumerate(catalog["chains"])
        if candidate.get("H3") is None
    )
    absent_h3_extra = clone()
    absent_h3_visual = absent_h3_extra["responses"][absent_h3_index][
        "visual_stage"
    ]
    absent_h3_visual["gates"]["H3_visually_decidable"] = "yes"
    absent_h3_visual["H3_visible_event_description"] = "must be rejected"
    cases.append(
        ("absent_H3_extra_content_rejected", absent_h3_extra, False)
    )

    present_h3_index = next(
        index
        for index, candidate in enumerate(catalog["chains"])
        if candidate.get("H3") is not None
    )
    present_h3_missing_gate = clone()
    del present_h3_missing_gate["responses"][present_h3_index][
        "visual_stage"
    ]["gates"]["H3_visually_decidable"]
    cases.append(
        ("present_H3_missing_gate_rejected", present_h3_missing_gate, False)
    )
    present_h3_missing_description = clone()
    present_h3_missing_description["responses"][present_h3_index][
        "visual_stage"
    ]["H3_visible_event_description"] = ""
    cases.append(
        (
            "present_H3_missing_description_rejected",
            present_h3_missing_description,
            False,
        )
    )

    shared_mismatch = json.loads(json.dumps(valid_loss))
    mismatch_prop = shared_mismatch["responses"][0]["proposition_stage"]
    mismatch_prop["reversal_boundary_sec"] = round(
        float(first["relative_end_sec"])
        + 0.75
        * (
            float(second["relative_end_sec"])
            - float(first["relative_end_sec"])
        ),
        6,
    )
    cases.append(
        ("shared_loss_boundary_mismatch_rejected", shared_mismatch, False)
    )

    results = []
    for case_name, payload, should_pass in cases:
        path = temporary_root / f"{catalog['assignment_id']}_{case_name}.json"
        write_json(path, payload)
        completed = subprocess.run(
            [
                "python",
                str(validator),
                str(path),
                "--catalog",
                str(validator.with_name("REVIEW_CATALOG.json")),
            ],
            capture_output=True,
            text=True,
        )
        passed = completed.returncode == 0
        if passed != should_pass:
            raise ValueError(
                f"{catalog['assignment_id']}: adversarial case {case_name} "
                f"expected pass={should_pass}, got returncode="
                f"{completed.returncode}; stdout={completed.stdout!r}; "
                f"stderr={completed.stderr!r}"
            )
        results.append(
            {
                "case": case_name,
                "expected": "accept" if should_pass else "reject",
                "result": "pass",
            }
        )
        path.unlink()
    return {
        "assignment_id": catalog["assignment_id"],
        "case_count": len(results),
        "cases": results,
    }


def clamp_h4_checkpoints(
    checkpoints: list[dict[str, Any]], decoded_duration_sec: float
) -> tuple[list[dict[str, Any]], int]:
    """Bind checkpoints to the half-open decoded-frame duration boundary."""

    decoded_end = round(float(decoded_duration_sec), 6)
    merged: dict[float, list[str]] = {}
    clamp_count = 0
    for checkpoint in checkpoints:
        source_time = round(float(checkpoint["relative_end_sec"]), 6)
        markers = str(checkpoint["marker"]).split("+")
        bound_time = (
            decoded_end
            if "media_end" in markers
            else min(source_time, decoded_end)
        )
        if bound_time != source_time:
            clamp_count += 1
        merged.setdefault(bound_time, []).extend(markers)
    rows = []
    for index, bound_time in enumerate(sorted(merged), 1):
        markers = list(dict.fromkeys(merged[bound_time]))
        rows.append(
            {
                "checkpoint_id": f"S{index:02d}",
                "marker": "+".join(markers),
                "relative_end_sec": bound_time,
                "question": (
                    f"As of {bound_time:.2f} seconds, what does the visible "
                    "evidence establish about the supplied local proposition?"
                ),
                "supplied_transcript_available": True,
            }
        )
    if len(rows) != 3:
        raise ValueError(
            "decoded-duration checkpoint clamping changed the H4 plan to "
            f"{len(rows)} checkpoints"
        )
    if rows[-1]["relative_end_sec"] != decoded_end:
        raise ValueError("final H4 checkpoint is not the decoded media boundary")
    return rows, clamp_count


def make_chain_catalog(
    chain_id: str,
    global_index: int,
    stage_rows: dict[str, dict[str, Any]],
    media_row: dict[str, Any],
) -> dict[str, Any]:
    event_rows = stage_rows["events"]
    h1 = event_rows[f"{chain_id}-H1"]
    h3 = event_rows.get(f"{chain_id}-H3")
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
    h4_checkpoints, checkpoint_clamp_count = clamp_h4_checkpoints(
        h4_source["checkpoints"], media["duration_sec"]
    )
    chain = {
        "chain_id": chain_id,
        "global_chain_index": global_index,
        "record_status": (
            "semantic_authoring_requires_adjudication_then_exact_input_"
            "double_audit_not_gold"
        ),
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
        "H3_available": h3 is not None,
        "H3": (
            {
                "question_id": h3["question_id"],
                "family": h3["family"],
                "claim_layer": h3["claim_layer"],
                "question": h3["question"],
                "registered_interval_relative_sec": h3[
                    "registered_interval_relative_sec"
                ],
                "logical_role": h3["logical_role"],
            }
            if h3 is not None
            else None
        ),
        "H4": {
            "plan_id": h4_source["plan_id"],
            "family": h4_source["family"],
            "claim_layer": h4_source["claim_layer"],
            "required_parent_reviews": h4_source["required_parent_reviews"],
            "optional_H3_not_parent": h4_source[
                "optional_H3_not_parent"
            ],
            "transcript_release_relative_sec": release,
            "transcript_fixed_available_in_every_arm": h4_source[
                "transcript_fixed_available_in_every_arm"
            ],
            "applicability_choices": h4_source["applicability_choices"],
            "canonical_observable_local_criterion_definition": h4_source[
                "canonical_observable_local_criterion_definition"
            ],
            "criterion_temporality_choices": CRITERION_TEMPORALITY_CHOICES,
            "persistent_status_axis": PERSISTENT_STATUS_AXIS,
            "transient_status_axis": TRANSIENT_STATUS_AXIS,
            "persistent_status_selection_priority": (
                PERSISTENT_STATUS_SELECTION_PRIORITY
            ),
            "transient_status_selection_priority": (
                TRANSIENT_STATUS_SELECTION_PRIORITY
            ),
            "checkpoints": h4_checkpoints,
            "checkpoint_time_basis": (
                "decoded 30-fps half-open prefix; final checkpoint equals "
                "frame_count/fps decoded-duration boundary"
            ),
            "checkpoint_clamp_count": checkpoint_clamp_count,
            "persistent_status_semantics": (
                "current visible state of the persistent condition at each "
                "checkpoint; a later explicit non-established status after "
                "establishment is a visible loss"
            ),
            "transient_status_semantics": (
                "cumulative-prefix support plus current-checkpoint behavior; "
                "after first support, cannot-determine is allowed only as "
                "endpoint uncertainty between currently visible and "
                "observed earlier and therefore preserves prior support; the "
                "trajectory cannot regress to not-yet, attempt, or "
                "incompatible; natural behavior offset is not reversal"
            ),
            "reversal_policy": (
                "persistent track only: derive first establishment; "
                "cannot-determine does not itself imply loss; a later "
                "substantive non-established status requires visible loss and "
                "a boundary strictly after the last preceding established "
                "checkpoint and no later than the first explicit loss "
                "checkpoint; reuse the adjacent status-transition "
                "localization when it is the same loss"
            ),
            "boundary_policy": (
                "derive persistent first-established or transient "
                "first-supported from statuses; never collect either as a "
                "reviewer-entered field; request transition boundaries only "
                "for adjacent registered status changes"
            ),
            "reporting_policy": (
                "report persistent and transient H4 tracks separately; do not "
                "pool transient first-supported with persistent "
                "first-established or reversal metrics"
            ),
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
            "v0.6 output already exists; choose new --output/--master-zip"
        )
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
    h3_nta_rows = load_jsonl(
        stage_a / "h3_natural_text_agreement_registration_queue.jsonl"
    )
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
        len(chain_ids) != 199
        or set(chain_ids) != set(media_by_chain)
        or len(media_by_chain) != 199
    ):
        raise ValueError("Stage-A/media chain coverage mismatch")
    if (
        len(h3_nta_rows) != 92
        or len({row["chain_id"] for row in h3_nta_rows}) != 92
        or not {row["chain_id"] for row in h3_nta_rows}.issubset(chain_ids)
    ):
        raise ValueError("optional H3 NTA registration coverage mismatch")

    def validate_media(
        indexed_chain: tuple[int, str],
    ) -> dict[str, Any]:
        index, chain_id = indexed_chain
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
        return {
            "chain_id": chain_id,
            "chain_index": index,
            "rendered_sha256": file_hash,
            "decoded_pixel_sha256": media_row[
                "decoded_pixel_sha256"
            ],
            "pixel_validation": pixel_status,
            "probe": info,
        }

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=4,
        thread_name_prefix="holoassist-content-media-validation",
    ) as executor:
        validation_rows = list(
            executor.map(validate_media, enumerate(chain_ids, 1))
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
    checkpoint_clamp_by_chain = {}
    media_end_delta_by_chain = {}
    for chain_id in chain_ids:
        _, clamp_count = clamp_h4_checkpoints(
            h4[chain_id]["checkpoints"],
            media_by_chain[chain_id]["duration_by_frames_sec"],
        )
        checkpoint_clamp_by_chain[chain_id] = clamp_count
        source_media_end = next(
            float(checkpoint["relative_end_sec"])
            for checkpoint in h4[chain_id]["checkpoints"]
            if "media_end" in str(checkpoint["marker"]).split("+")
        )
        media_end_delta_by_chain[chain_id] = (
            source_media_end
            - float(media_by_chain[chain_id]["duration_by_frames_sec"])
        )
    output.mkdir(parents=True)
    assignment_dir = output / "assignments"
    assignment_dir.mkdir()
    assignment_records = []
    assignment_validation = []

    with tempfile.TemporaryDirectory(
        prefix="holoassist_v06_assignment_", dir=args.temp_dir
    ) as temporary:
        temporary_root = Path(temporary)
        for partition_id, partition_chains in sorted(partitions.items()):
            for replicate_index in (1, 2):
                replicate_id = f"R{replicate_index}"
                assignment_id = (
                    f"HA_V06_{partition_id}_{replicate_id}"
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
                    "window.HOLOASSIST_V06_REVIEW = "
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
                        assignment_id,
                        partition_id,
                        replicate_id,
                        len(catalog_chains),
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
                    "chain_count": len(catalog_chains),
                    "media_count": len(catalog_chains),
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
                        "intervention_targets": 0,
                    },
                    "semantic_contract": {
                        "criterion_temporality_required_if_H4_applicable": True,
                        "persistent_and_transient_status_axes_separate": True,
                        "track_status_selection_priority_explicit": True,
                        "derived_first_established_not_entered": True,
                        "derived_first_supported_not_entered": True,
                        "H3_optional": True,
                        "H3_never_admission": True,
                        "H3_not_H4_parent": True,
                        "transient_prior_support_endpoint_CD_allowed": True,
                        "transient_prior_support_unsupported_regression_rejected": True,
                        "reversal_persistent_only": True,
                        "cannot_determine_transition_boundary_required": False,
                        "checkpoints_bound_to_decoded_media_duration": True,
                        "semantic_authoring_requires_later_adjudication_and_exact_input_double_audit": True,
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
                adversarial_test = adversarial_submission_self_test(
                    catalog,
                    work / "validate_submission.py",
                    synthetic,
                    temporary_root,
                )
                package_test = subprocess.run(
                    [
                        "python",
                        str(work / "verify_package.py"),
                        str(work),
                        "--skip-pixel-decode",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if package_test.returncode != 0:
                    raise ValueError(
                        f"{assignment_id}: package self-validator failed: "
                        f"{package_test.stderr or package_test.stdout}"
                    )
                unexpected_file = work / "UNEXPECTED_MALICIOUS_EXTRA.txt"
                unexpected_file.write_text(
                    "strict package validators must reject this file\n",
                    encoding="utf-8",
                    newline="\n",
                )
                malicious_package_test = subprocess.run(
                    [
                        "python",
                        str(work / "verify_package.py"),
                        str(work),
                        "--skip-pixel-decode",
                    ],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                unexpected_file.unlink()
                if malicious_package_test.returncode == 0:
                    raise ValueError(
                        f"{assignment_id}: package validator accepted an "
                        "unexpected extra file"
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
                        "chain_count": len(catalog_chains),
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
                        "adversarial_submission_self_test": adversarial_test,
                        "malicious_extra_file_self_test": "rejected_as_required",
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
            "holoassist_content_review_allocation.v0.6"
        ),
        "campaign_id": CAMPAIGN_ID,
        "partition_count": 6,
        "replicates_per_partition": 2,
        "assignment_count": 12,
        "chains_per_assignment": {
            key: len(value) for key, value in partitions.items()
        },
        "unique_chains": 199,
        "independent_chain_reviews": 398,
        "allocation_rule": (
            "H3-independent task-stratified deterministic greedy allocation "
            "into one 34-chain and five 33-chain partitions; each partition "
            "is independently replicated twice"
        ),
        "reviewer_rule": (
            "reviewer IDs must be unique across all twelve assignments"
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
                "holoassist_assignment_validation.v0.6"
            ),
            "assignments": assignment_validation,
        },
    )
    for name in ("validate_campaign.py", "verify_master.py"):
        shutil.copy2(ui_source / name, output / name)
    shutil.copy2(
        stage_a / "h1_text_release_intervention_queue.jsonl",
        output / "H1_TEXT_RELEASE_REGISTRATION.jsonl",
    )
    shutil.copy2(
        stage_a / "h3_natural_text_agreement_registration_queue.jsonl",
        output / "H3_NATURAL_TEXT_AGREEMENT_REGISTRATION.jsonl",
    )
    shutil.copy2(
        media_source / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
        output / "LICENSE-CDLA-PERMISSIVE-2.0.txt",
    )

    decision_counts = {
        "independent_chain_reviews": 398,
        "blind_visual_base_gate_judgements": 398 * 3,
        "optional_H3_visual_gate_judgements": 92 * 2,
        "transcript_gate_judgements_if_visual_normal": 398 * 2,
        "H1_descriptions_if_visual_normal": 398,
        "optional_H3_descriptions_if_visual_normal": 92 * 2,
        "H2_proposition_referent_pairs_if_both_stages_normal": 398,
        "H4_applicability_decisions_if_both_stages_normal": 398,
        "H4_temporality_decisions_if_applicable": (
            "one persistent-versus-transient decision per applicable review"
        ),
        "H4_checkpoint_statuses_if_all_applicable": 2
        * sum(len(row["checkpoints"]) for row in h4.values()),
        "transition_boundary_decisions": (
            "conditional on adjacent unequal substantive statuses; transitions "
            "from or to cannot-determine are excluded"
        ),
        "persistent_loss_decisions": (
            "persistent track only, conditional on a derived first-established "
            "checkpoint"
        ),
    }
    build_audit = {
        "schema_version": (
            "process_hall.multidataset."
            "holoassist_content_review_build_audit.v0.6"
        ),
        "source_stage_a_v0_5": load_json(stage_a / "audit_report.json"),
        "v0_6_semantic_transform": {
            "criterion_temporality_tracks": [
                "PERSISTENT_LOCAL_CONDITION",
                "TRANSIENT_VISIBLE_BEHAVIOR",
                "H4_NOT_DEFINABLE",
            ],
            "persistent_status_count": len(PERSISTENT_STATUS_AXIS),
            "transient_status_count": len(TRANSIENT_STATUS_AXIS),
            "persistent_first_established": "derived",
            "transient_first_supported": "derived",
            "transient_compatible_attempt_is_not_support": True,
            "transient_prior_support_endpoint_uncertainty_allowed": True,
            "transient_prior_support_unsupported_regression_rejected": True,
            "H3_optional_and_never_used_for_admission": True,
            "H3_not_H4_parent": True,
            "persistent_reversal_only": True,
            "cannot_determine_is_evidence_state": True,
            "cannot_determine_transition_refinement": False,
            "checkpoint_time_basis": (
                "decoded 30-fps half-open duration boundary"
            ),
            "chains_with_checkpoint_clamp": sum(
                count > 0 for count in checkpoint_clamp_by_chain.values()
            ),
            "checkpoint_values_clamped": sum(
                checkpoint_clamp_by_chain.values()
            ),
            "source_media_end_after_decoded_end": sum(
                delta > 0 for delta in media_end_delta_by_chain.values()
            ),
            "source_media_end_before_decoded_end": sum(
                delta < 0 for delta in media_end_delta_by_chain.values()
            ),
            "source_media_end_exactly_decoded_end": sum(
                delta == 0 for delta in media_end_delta_by_chain.values()
            ),
            "max_checkpoint_overrun_removed_sec": max(
                max(
                    float(checkpoint["relative_end_sec"])
                    - float(
                        media_by_chain[chain_id][
                            "duration_by_frames_sec"
                        ]
                    ),
                    0.0,
                )
                for chain_id, plan in h4.items()
                for checkpoint in plan["checkpoints"]
            ),
            "max_media_end_extension_to_decoded_duration_sec": max(
                max(-delta, 0.0)
                for delta in media_end_delta_by_chain.values()
            ),
        },
        "allocation": {
            "partitions": {
                key: len(value) for key, value in partitions.items()
            },
            "replicates": 2,
            "assignments": 12,
            "reviewer_assignment_exclusivity": True,
        },
        "decision_counts": decision_counts,
        "media_validation": {
            "unique_derivatives": len(validation_rows),
            "fixed_parallel_worker_count": 4,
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
            "adversarial_submission_test_suites_passed": len(
                assignment_validation
            ),
            "adversarial_submission_cases_passed": sum(
                row["adversarial_submission_self_test"]["case_count"]
                for row in assignment_validation
            ),
            "malicious_extra_package_tests_passed": sum(
                row["malicious_extra_file_self_test"]
                == "rejected_as_required"
                for row in assignment_validation
            ),
            "ZIP_CRC_passed": len(assignment_validation),
        },
        "scientific_invariants": {
            "H1_and_optional_H3_authored_before_transcript_reveal": True,
            "H3_optional": True,
            "H3_never_used_for_admission": True,
            "H3_independent_not_H4_parent": True,
            "H4_no_pre_text_checkpoint": True,
            "H4_transcript_fixed": True,
            "H4_checkpoint_count_exactly_three": True,
            "H4_checkpoints_clamped_to_decoded_duration": True,
            "canonical_observable_criterion_if_H4_applicable": True,
            "criterion_temporality_required_if_H4_applicable": True,
            "persistent_transient_status_axes_separate": True,
            "track_status_selection_priority_explicit": True,
            "persistent_reversal_separate": True,
            "transient_offset_not_reversal": True,
            "first_established_derived_not_entered": True,
            "first_supported_derived_not_entered": True,
            "transient_prior_support_endpoint_uncertainty_allowed": True,
            "transient_prior_support_unsupported_regression_rejected": True,
            "cannot_determine_transition_boundary_excluded": True,
            "persistent_and_transient_reporting_separate": True,
            "text_intervention_arms_absent_from_content_assignments": True,
            "intervention_targets_outer_coordinator_only": True,
            "semantic_authoring_requires_later_adjudication": True,
            "gold_requires_later_exact_input_double_audit": True,
            "required_evidence_sufficiency": False,
        },
    }
    write_json(output / "BUILD_AUDIT.json", build_audit)

    coordinator_readme = f"""# HoloAssist v0.6 dual content-review campaign

This coordinator package contains twelve self-contained reviewer assignments:
six balanced 33/34-chain partitions and two independent replicates per
partition.  It covers 199 unique recording-disjoint chains and
{decision_counts['independent_chain_reviews']} independent human review rows.
These are two reviews of each of 199 evidence chains, not 398 statistically
independent video samples.  The chain/recording remains the analysis block.

## Allocation

Give each reviewer exactly one ZIP from `assignments/`.  Enter the reviewer ID
and returned submission path in `ROSTER_TEMPLATE.csv`.  Reviewer IDs must not
repeat.  Do not send the coordinator archive or another assignment to a
reviewer.

Each assignment independently verifies its media and exact inputs:

```bash
python verify_package.py
```

After all twelve submissions are returned:

```bash
python verify_master.py
python validate_campaign.py ROSTER.csv
```

## Scientific order

H1 and an optional H3 are authored from silent RGB while the transcript is
hidden and are irreversibly locked before transcript reveal.  H3 is absent
for chains without a structurally available independent Event control; it
never affects chain admission and is never a parent of H4.  H2 then freezes
the local proposition and referent.  Applicable H4 rows additionally freeze
one canonical observable local criterion and exactly three post-text,
time-indexed statuses.

The reviewer classifies each applicable criterion as a **persistent local
condition** or a **transient visible behavior**.  The tracks have separate
status axes and must remain separate in reporting.  Only the persistent track
has first-establishment and loss/reversal.  A transient behavior may naturally
end; its first-supported checkpoint and current-checkpoint status are
reported without a reversal claim.  A compatible transient attempt/onset is
not yet support that the target behavior occurred.

H4 checkpoints are cumulative exact visual prefixes.  Once a transient
behavior has been visibly supported, that evidence remains in every later
prefix.  Later statuses may therefore be currently visible,
observed-earlier/not-currently-visible, or `cannot determine` only when the
endpoint cannot distinguish those two supported states.  This endpoint
uncertainty preserves the earlier support.  The series may not regress to
not-yet, attempt-only, or incompatible.

First-established and first-supported checkpoints are derived from the status
series and are never entered by the reviewer.  A later explicit persistent
loss forces a visible-loss record.  Its boundary is later than the last
preceding established checkpoint; when that loss is already an adjacent
status transition, one shared localization is reused.  `Cannot determine` is an evidence state,
does not itself imply loss, and does not trigger transition-boundary
refinement when either adjacent status is `cannot determine`.

Within each track the displayed priority makes answer categories mutually
exclusive: supported target state/behavior (and transient observed-earlier
support) takes priority, followed by explicit conflict, compatible attempt,
adequate-evidence absence/not-yet, and finally `cannot determine` only when
evidence is insufficient.

Every H4 checkpoint is bound to the decoded 30-fps prefix.  The final
checkpoint equals the decoded `frame_count / fps` duration boundary, so no
question timestamp exceeds the supplied media.

The content assignments contain no text-intervention targets or arms.  The
coordinator-only registration files identify conditional targets.  After
dual review and adjudication, H1 may be instantiated as Instruction
Substitution using matched transcript-absent versus transcript-present arms.
Optional H3 may be instantiated separately as Natural Text Agreement only
when blind visual review passes and the adjudicated Event agrees with the
text; it is never interpreted as response, fulfilment, recovery, or causation.
Both controls require identical decoded visual prefix, question, options, and
gold across their two arms.  H4 is a related-semantics streaming series, not
Evidence Sufficiency.

This archive is a semantic-authoring campaign.  It is not benchmark gold.
After the two independent submissions are adjudicated and the model-facing
options and answers are frozen, every exact model input must undergo a second
independent exact-input double audit before benchmark admission.
"""
    (output / "COORDINATOR_README.md").write_text(
        coordinator_readme, encoding="utf-8", newline="\n"
    )
    master_manifest = {
        "schema_version": CAMPAIGN_SCHEMA,
        "campaign_id": CAMPAIGN_ID,
        "dataset_id": "holoassist",
        "record_status": (
            "semantic_authoring_requires_adjudication_then_exact_input_"
            "double_audit_not_benchmark_gold"
        ),
        "unique_chain_count": 199,
        "unique_media_count": 199,
        "assignment_count": 12,
        "chains_per_assignment": {
            key: len(value) for key, value in partitions.items()
        },
        "independent_review_count_per_chain": 2,
        "independent_chain_review_count": 398,
        "statistical_unit": (
            "199 chain/recording blocks; duplicate human reviews are not "
            "independent evidence samples"
        ),
        "supersedes_for_review_campaign": (
            "holoassist_99_chain_content_review_20260728_v0_5"
        ),
        "historical_pilot_note": (
            "v0.5 is retained only as a selection-biased historical pilot; "
            "v0.6 admission is H3-independent"
        ),
        "optional_H3": {
            "available_chain_count": 92,
            "used_for_admission": False,
            "H4_parent": False,
            "conditional_control": "Natural Text Agreement",
        },
        "semantic_tracks": {
            "persistent_local_condition": "first-established plus loss/reversal",
            "transient_visible_behavior": (
                "first-supported plus current-checkpoint status; no reversal"
            ),
            "H4_not_definable": "no time-indexed trajectory",
            "reporting": "tracks must remain separate",
        },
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

    initial_master_validation = subprocess.run(
        [
            "python",
            str(output / "verify_master.py"),
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if initial_master_validation.returncode != 0:
        raise ValueError(
            "initial master validator failed: "
            f"{initial_master_validation.stderr or initial_master_validation.stdout}"
        )
    campaign_self_test = campaign_submission_self_test(
        output, assignment_records, args.temp_dir
    )
    unexpected_master_file = output / "UNEXPECTED_MALICIOUS_EXTRA.txt"
    unexpected_master_file.write_text(
        "strict master validators must reject this file\n",
        encoding="utf-8",
        newline="\n",
    )
    malicious_master_test = subprocess.run(
        [
            "python",
            str(output / "verify_master.py"),
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    unexpected_master_file.unlink()
    if malicious_master_test.returncode == 0:
        raise ValueError(
            "master validator accepted an unexpected extra file"
        )
    build_audit["campaign_validator_self_test"] = campaign_self_test
    build_audit["malicious_extra_master_file_self_test"] = (
        "rejected_as_required"
    )
    write_json(output / "BUILD_AUDIT.json", build_audit)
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
    outer_validation = subprocess.run(
        [
            "python",
            str(output / "verify_master.py"),
            str(master_zip),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    with tempfile.TemporaryDirectory(
        prefix="holoassist_v06_malicious_outer_", dir=args.temp_dir
    ) as temporary:
        malicious_zip = Path(temporary) / "malicious_extra_outer.zip"
        shutil.copy2(master_zip, malicious_zip)
        with zipfile.ZipFile(
            malicious_zip, "a", allowZip64=True
        ) as archive:
            info = zipfile.ZipInfo(
                "UNEXPECTED_MALICIOUS_EXTRA.txt", FIXED_ZIP_TIME
            )
            info.create_system = 3
            info.external_attr = 0o644 << 16
            archive.writestr(info, b"must reject\n")
        malicious_outer_test = subprocess.run(
            [
                "python",
                str(output / "verify_master.py"),
                str(malicious_zip),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        if malicious_outer_test.returncode == 0:
            raise ValueError(
                "outer ZIP validator accepted an unexpected extra member"
            )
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
        "unique_chains": 199,
        "assignments": 12,
        "chains_per_assignment": {
            key: len(value) for key, value in partitions.items()
        },
        "independent_chain_reviews": 398,
        "H4_checkpoint_status_decisions_if_all_applicable": decision_counts[
            "H4_checkpoint_statuses_if_all_applicable"
        ],
        "chains_with_checkpoint_clamp": sum(
            count > 0 for count in checkpoint_clamp_by_chain.values()
        ),
        "checkpoint_values_clamped": sum(
            checkpoint_clamp_by_chain.values()
        ),
        "unique_media_full_validation": (
            "trusted_existing_manifest"
            if args.skip_pixel_decode
            else "pass"
        ),
        "assignment_package_validators": "12/12 pass",
        "assignment_submission_self_tests": "12/12 pass",
        "assignment_adversarial_self_tests": (
            f"{sum(row['adversarial_submission_self_test']['case_count'] for row in assignment_validation)}/"
            f"{sum(row['adversarial_submission_self_test']['case_count'] for row in assignment_validation)} pass"
        ),
        "campaign_submission_self_test": campaign_self_test,
        "malicious_extra_master_file_self_test": "rejected_as_required",
        "master_validator": json.loads(master_validation.stdout),
        "outer_ZIP_validator": json.loads(outer_validation.stdout),
        "malicious_extra_outer_member_self_test": "rejected_as_required",
        "master_ZIP_CRC": "pass",
    }


def deterministic_double_build(args: argparse.Namespace) -> dict[str, Any]:
    """Build twice from source and require byte-identical nested/outer ZIPs."""

    if args.single_build:
        return build(args)
    if args.skip_pixel_decode:
        raise ValueError(
            "--skip-pixel-decode is diagnostic-only and requires --single-build"
        )
    if args.output.resolve().exists() or args.master_zip.resolve().exists():
        raise FileExistsError(
            "final v0.6 output already exists; remove only the declared "
            "intermediate artifact or choose new output paths"
        )
    args.temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="holoassist_v06_determinism_", dir=args.temp_dir
    ) as temporary:
        temporary_root = Path(temporary)
        first_args = argparse.Namespace(**vars(args))
        first_args.single_build = True
        first_args.output = temporary_root / "first_build"
        first_args.master_zip = temporary_root / "first_build.zip"
        first = build(first_args)
        second = build(args)
        first_sha = sha256_file(first_args.master_zip)
        second_sha = sha256_file(args.master_zip)
        if (
            first_sha != second_sha
            or first_args.master_zip.stat().st_size
            != args.master_zip.stat().st_size
        ):
            raise ValueError("independent outer ZIP rebuild is not deterministic")
        first_allocation = load_json(
            first_args.output / "ALLOCATION_MANIFEST.json"
        )
        second_allocation = load_json(
            args.output / "ALLOCATION_MANIFEST.json"
        )
        first_nested = {
            row["assignment_id"]: (
                row["zip_sha256"],
                row["zip_bytes"],
                row["catalog_sha256"],
            )
            for row in first_allocation["assignments"]
        }
        second_nested = {
            row["assignment_id"]: (
                row["zip_sha256"],
                row["zip_bytes"],
                row["catalog_sha256"],
            )
            for row in second_allocation["assignments"]
        }
        if first_nested != second_nested:
            raise ValueError(
                "independent nested assignment rebuild is not deterministic"
            )
        second["deterministic_rebuild"] = {
            "independent_builds": 2,
            "outer_ZIP_sha256_identical": True,
            "outer_ZIP_bytes_identical": True,
            "nested_assignment_ZIP_hashes_identical": "12/12",
            "nested_assignment_ZIP_bytes_identical": "12/12",
            "full_decoded_pixel_validation_in_each_build": True,
        }
        return second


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
    parser.add_argument(
        "--single-build",
        action="store_true",
        help="Diagnostic only: do not perform the independent second rebuild.",
    )
    return parser.parse_args()


def main() -> None:
    print(
        json.dumps(
            deterministic_double_build(parse_args()),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

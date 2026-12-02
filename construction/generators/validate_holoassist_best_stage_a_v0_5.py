#!/usr/bin/env python3
"""Strict validation for HoloAssist H3-independent Stage-A v0.5."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


SCHEMA = "process_hall.multidataset.holoassist_best_stage_a.v0.5"
REQUIRED_FILES = {
    "LICENSE_AND_PROVENANCE.md",
    "README.md",
    "SHA256SUMS.txt",
    "audit_report.json",
    "build_manifest.json",
    "candidate_chains.jsonl",
    "event_questions.jsonl",
    "h1_text_release_intervention_queue.jsonl",
    "h3_natural_text_agreement_registration_queue.jsonl",
    "h4_time_indexed_streaming_queue.jsonl",
    "media_requests.jsonl",
    "organizer_source_map.jsonl",
    "proposition_review_queue.jsonl",
    "reviewer_manifest.jsonl",
    "source_manifest.json",
    "source_media_manifest.jsonl",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def strict_loads(text: str, label: str) -> Any:
    def reject(value: str) -> None:
        raise ValueError(f"{label}: non-finite JSON constant {value}")

    def unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"{label}: duplicate JSON key {key}")
            result[key] = value
        return result

    return json.loads(
        text, parse_constant=reject, object_pairs_hook=unique
    )


def load_json(path: Path) -> dict[str, Any]:
    value = strict_loads(path.read_text(encoding="utf-8"), str(path))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: expected JSON object")
    return value


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for index, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        row = strict_loads(line, f"{path}:{index}")
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{index}: expected JSON object")
        rows.append(row)
    return rows


def validate_checksums(root: Path) -> None:
    rows = []
    for line in (root / "SHA256SUMS.txt").read_text(
        encoding="utf-8"
    ).splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  ([A-Za-z0-9_.-]+)", line)
        if match is None:
            raise ValueError("malformed SHA256SUMS row")
        rows.append(match.groups())
    expected = REQUIRED_FILES - {"SHA256SUMS.txt"}
    if {name for _, name in rows} != expected or len(rows) != len(expected):
        raise ValueError("SHA256SUMS coverage mismatch")
    for digest, name in rows:
        if sha256_file(root / name) != digest:
            raise ValueError(f"checksum mismatch: {name}")


def validate(root: Path) -> dict[str, Any]:
    if not root.is_dir() or root.is_symlink():
        raise ValueError("Stage-A root must be a real directory")
    actual = {path.name for path in root.iterdir() if path.is_file()}
    if actual != REQUIRED_FILES:
        raise ValueError(
            f"strict file allowlist mismatch: missing={REQUIRED_FILES-actual}, "
            f"extra={actual-REQUIRED_FILES}"
        )
    if any(path.is_symlink() for path in root.iterdir()):
        raise ValueError("symbolic links are prohibited")
    validate_checksums(root)

    audit = load_json(root / "audit_report.json")
    chains = load_jsonl(root / "candidate_chains.jsonl")
    events = load_jsonl(root / "event_questions.jsonl")
    h2_rows = load_jsonl(root / "proposition_review_queue.jsonl")
    h1_pairs = load_jsonl(
        root / "h1_text_release_intervention_queue.jsonl"
    )
    h3_controls = load_jsonl(
        root / "h3_natural_text_agreement_registration_queue.jsonl"
    )
    h4_rows = load_jsonl(root / "h4_time_indexed_streaming_queue.jsonl")
    reviewers = load_jsonl(root / "reviewer_manifest.jsonl")
    organizers = load_jsonl(root / "organizer_source_map.jsonl")
    media = load_jsonl(root / "media_requests.jsonl")
    source_media = load_jsonl(root / "source_media_manifest.jsonl")

    supply = audit["source_supply"]
    expected_main = supply["recording_disjoint_structural_supply"]
    if expected_main != supply["admitted_main_chains"]:
        raise ValueError("admission count is not the structural supply")
    if len(chains) != expected_main:
        raise ValueError("main chain count mismatch")
    chain_ids = [row["chain_id"] for row in chains]
    if len(set(chain_ids)) != len(chain_ids):
        raise ValueError("duplicate main chain")
    organizer_by_chain = {row["chain_id"]: row for row in organizers}
    if set(organizer_by_chain) != set(chain_ids):
        raise ValueError("organizer coverage mismatch")
    recording_ids = [
        organizer_by_chain[chain_id]["recording_id"] for chain_id in chain_ids
    ]
    if len(set(recording_ids)) != len(recording_ids):
        raise ValueError("main chains are not recording-disjoint")
    if any(
        row.get("H3_used_for_admission") is not False
        for row in organizers
    ):
        raise ValueError("H3 leaked into admission")

    h1_by_chain = {
        row["chain_id"]: row
        for row in events
        if row["family"] == "H1_FIXED_SEMANTIC_VISIBLE_EVENT"
    }
    h3_by_chain = {
        row["chain_id"]: row
        for row in events
        if row["family"]
        == "H3_OPTIONAL_CORRECTION_ALIGNED_VISIBLE_EVENT"
    }
    maps = [
        {row["chain_id"]: row for row in rows}
        for rows in (h2_rows, h1_pairs, h4_rows, reviewers, media, source_media)
    ]
    for mapping in [h1_by_chain, *maps]:
        if set(mapping) != set(chain_ids):
            raise ValueError("required H1/H2/H4/media coverage mismatch")
    h2_by_chain, h1_pair_by_chain, h4_by_chain, reviewer_by_chain, media_by_chain, _ = maps
    if set(h3_by_chain) != {row["chain_id"] for row in h3_controls}:
        raise ValueError("optional H3/control coverage mismatch")
    if len(h3_by_chain) != supply["optional_H3_diagnostic_chains"]:
        raise ValueError("optional H3 count mismatch")

    for chain in chains:
        chain_id = chain["chain_id"]
        has_h3 = chain_id in h3_by_chain
        if chain["required_nodes"] != [
            f"{chain_id}-H1",
            f"{chain_id}-H2",
            f"{chain_id}-H4",
        ]:
            raise ValueError(f"{chain_id}: required nodes mismatch")
        if chain["H3_available"] is not has_h3:
            raise ValueError(f"{chain_id}: H3 availability mismatch")
        if chain["H3_admission_dependency"] is not False:
            raise ValueError(f"{chain_id}: H3 admission dependency")
        if chain["optional_nodes"] != (
            [f"{chain_id}-H3"] if has_h3 else []
        ):
            raise ValueError(f"{chain_id}: optional H3 node mismatch")
        h1_interval = h1_by_chain[chain_id][
            "registered_interval_relative_sec"
        ]
        release = h1_pair_by_chain[chain_id]["visual_prefix_end_sec"]
        if not 0 <= h1_interval[0] < h1_interval[1] <= release:
            raise ValueError(f"{chain_id}: H1 is not release-bounded")
        h4 = h4_by_chain[chain_id]
        checkpoints = h4["checkpoints"]
        times = [row["relative_end_sec"] for row in checkpoints]
        if (
            len(times) < 3
            or times != sorted(set(times))
            or times[0] < h4["transcript_release_relative_sec"]
            or any(
                row.get("prefix_semantics")
                != "cumulative_exact_visual_prefix"
                for row in checkpoints
            )
            or "H3-independent" not in h4["checkpoint_generation_rule"]
        ):
            raise ValueError(f"{chain_id}: H4 structure mismatch")
        if h4["required_parent_reviews"] != [f"{chain_id}-H2"]:
            raise ValueError(f"{chain_id}: H4 parent mismatch")
        if h4["optional_H3_not_parent"] != (
            f"{chain_id}-H3" if has_h3 else None
        ):
            raise ValueError(f"{chain_id}: optional H3 relation mismatch")
        if reviewer_by_chain[chain_id]["H3_available"] is not has_h3:
            raise ValueError(f"{chain_id}: reviewer H3 mismatch")
        if (
            ("H3_visually_decidable" in reviewer_by_chain[chain_id][
                "stage1_gate_fields"
            ])
            is not has_h3
        ):
            raise ValueError(f"{chain_id}: conditional H3 gate mismatch")
        media_end = media_by_chain[chain_id]["requested_duration_sec"]
        if times[-1] != media_end:
            raise ValueError(f"{chain_id}: H4 does not end at media end")

    for row in h3_controls:
        chain_id = row["chain_id"]
        if row["admission_dependency"] is not False:
            raise ValueError(f"{chain_id}: NTA admission dependency")
        if row["same_decoded_visual_prefix"] is not True:
            raise ValueError(f"{chain_id}: NTA visual mismatch")
        if [arm["arm_id"] for arm in row["arms"]] != [
            "TRANSCRIPT_ABSENT",
            "TRANSCRIPT_PRESENT",
        ]:
            raise ValueError(f"{chain_id}: NTA arms mismatch")
        if (
            row["arms"][0]["supplied_transcript"] is not None
            or row["arms"][1]["supplied_transcript"]
            != h2_by_chain[chain_id]["supplied_transcript"]
        ):
            raise ValueError(f"{chain_id}: NTA transcript mismatch")
        if "not a response" not in row["prohibited_interpretation"]:
            raise ValueError(f"{chain_id}: NTA scope boundary missing")

    public_text = "\n".join(
        (root / name).read_text(encoding="utf-8")
        for name in (
            "candidate_chains.jsonl",
            "event_questions.jsonl",
            "proposition_review_queue.jsonl",
            "reviewer_manifest.jsonl",
        )
    )
    for prohibited in (
        "Action Correctness",
        "Wrong Action",
        '"gold"',
        "candidate_answer",
    ):
        if prohibited in public_text:
            raise ValueError(f"review-facing Stage A leaks {prohibited}")
    if any(
        row.get("answer") is not None or row.get("options") != []
        for row in events + h1_pairs + h3_controls
    ):
        raise ValueError("answer or option leaked into Stage A")
    return {
        "main_chains": len(chains),
        "recording_disjoint": "pass",
        "H1_H2_H4_required": "pass",
        "H4_checkpoints": sum(
            len(row["checkpoints"]) for row in h4_rows
        ),
        "optional_H3": len(h3_by_chain),
        "H3_admission_independence": "pass",
        "H3_NTA_registrations": len(h3_controls),
        "generated_answers": 0,
        "checksums": "pass",
        "strict_allowlist": "pass",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            validate(args.root.resolve()), sort_keys=True, indent=2
        )
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Validate the HoloAssist v0.3 media-free Stage-A build."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_INPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_3"
)

EXPECTED_FILES = {
    "LICENSE_AND_PROVENANCE.md",
    "README.md",
    "SHA256SUMS.txt",
    "audit_report.json",
    "build_manifest.json",
    "candidate_chains.jsonl",
    "candidate_questions.jsonl",
    "conditional_fulfilment_queue.jsonl",
    "media_requests.jsonl",
    "organizer_source_map.jsonl",
    "proposition_review_queue.jsonl",
    "reviewer_manifest.jsonl",
    "source_manifest.json",
    "source_media_manifest.jsonl",
    "streaming_replay_queue.jsonl",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"non-object row in {path}")
    return rows


def validate(path: Path) -> dict[str, Any]:
    actual_files = {
        item.name for item in path.iterdir() if item.is_file()
    }
    if actual_files != EXPECTED_FILES:
        raise ValueError(
            f"file contract mismatch: {sorted(actual_files ^ EXPECTED_FILES)}"
        )
    if any(item.is_dir() for item in path.iterdir()):
        raise ValueError("media-free package must contain no directories")

    checksum_rows = [
        line.split("  ", 1)
        for line in (path / "SHA256SUMS.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    checksum_names = {name for _, name in checksum_rows}
    if checksum_names != EXPECTED_FILES - {"SHA256SUMS.txt"}:
        raise ValueError("checksum membership differs from file contract")
    for expected_hash, name in checksum_rows:
        if sha256_file(path / name) != expected_hash:
            raise ValueError(f"checksum mismatch: {name}")

    chains = load_jsonl(path / "candidate_chains.jsonl")
    questions = load_jsonl(path / "candidate_questions.jsonl")
    propositions = load_jsonl(path / "proposition_review_queue.jsonl")
    fulfilments = load_jsonl(path / "conditional_fulfilment_queue.jsonl")
    replays = load_jsonl(path / "streaming_replay_queue.jsonl")
    reviewers = load_jsonl(path / "reviewer_manifest.jsonl")
    organizers = load_jsonl(path / "organizer_source_map.jsonl")
    media = load_jsonl(path / "media_requests.jsonl")
    source_media = load_jsonl(path / "source_media_manifest.jsonl")

    expected = 99
    if not all(
        len(rows) == expected
        for rows in (
            chains,
            propositions,
            fulfilments,
            replays,
            reviewers,
            organizers,
            media,
            source_media,
        )
    ):
        raise ValueError("expected 99 rows for every chain-level artifact")
    if len(questions) != 2 * expected:
        raise ValueError("expected 198 direct questions")
    family_counts: dict[str, int] = {}
    for row in questions:
        family_counts[row["family"]] = family_counts.get(row["family"], 0) + 1
        if row["answer"] is not None or row["options"]:
            raise ValueError("direct question contains answer/options")
        if row["claim_layer"] != "Entity_Event":
            raise ValueError("H1/H3 must be typed as independent Event nodes")
    if family_counts != {
        "H1_OBSERVED_LINKED_EVENT": expected,
        "H3_CORRECTION_ALIGNED_VISIBLE_EVENT": expected,
    }:
        raise ValueError(f"unexpected direct families: {family_counts}")
    if any(row["answer"] is not None or row["options"] for row in fulfilments):
        raise ValueError("conditional fulfilment contains answer/options")

    chain_ids = {row["chain_id"] for row in chains}
    if len(chain_ids) != expected:
        raise ValueError("duplicate chain IDs")
    for rows in (propositions, fulfilments, replays, reviewers, organizers, media):
        if {row["chain_id"] for row in rows} != chain_ids:
            raise ValueError("chain membership differs across artifacts")
    if len({row["recording_id"] for row in organizers}) != expected:
        raise ValueError("one-chain-per-recording invariant failed")
    if any(row["exact_input_sha256"] is not None for row in chains):
        raise ValueError("exact input hash invented before rendering")
    if any(row["output_sha256"] is not None for row in media):
        raise ValueError("derivative hash invented before rendering")
    if any(row["audio_stream_count"] != 0 for row in source_media):
        raise ValueError("selected compressed source has audio")

    forbidden_public_keys = {
        "source_correctness",
        "source_explanation",
        "source_corrected_by",
        "conversation_purpose",
        "source_action_proposal",
    }

    def key_hits(value: Any) -> set[str]:
        hits: set[str] = set()
        if isinstance(value, dict):
            for key, child in value.items():
                if key in forbidden_public_keys:
                    hits.add(key)
                hits |= key_hits(child)
        elif isinstance(value, list):
            for child in value:
                hits |= key_hits(child)
        return hits

    public_hits = key_hits([chains, questions, fulfilments, replays, reviewers])
    if public_hits:
        raise ValueError(f"organizer-only source keys leaked: {public_hits}")

    for replay in replays:
        pair = replay["same_visual_prefix_text_only_pair"]
        checkpoints = {
            row["checkpoint_id"]: row for row in replay["checkpoint_plan"]
        }
        if len(pair) != 2:
            raise ValueError("text-release pair is not binary")
        before, after = [checkpoints[item] for item in pair]
        if before["relative_end_sec"] != after["relative_end_sec"]:
            raise ValueError("text release pair changes visual prefix")
        if before["supplied_text_available"] or not after[
            "supplied_text_available"
        ]:
            raise ValueError("text release pair has wrong text availability")
        if "meta-question" not in replay["evaluation_rule"]:
            raise ValueError("atomic replay rule missing")
        release_time = before["relative_end_sec"]
        for checkpoint in replay["checkpoint_plan"]:
            if checkpoint["checkpoint_id"] in pair:
                continue
            expected_text_available = (
                checkpoint["relative_end_sec"] >= release_time
            )
            if (
                checkpoint["supplied_text_available"]
                != expected_text_available
            ):
                raise ValueError(
                    "checkpoint text availability is not derived from time: "
                    f"{replay['replay_id']} {checkpoint['checkpoint_id']}"
                )

    audit = json.loads((path / "audit_report.json").read_text(encoding="utf-8"))
    if not all(audit["self_checks"].values()):
        raise ValueError("build self-check failed")
    if audit["output_counts"]["chains"] != expected:
        raise ValueError("audit count differs")
    if audit["media"]["media_copied_or_rendered"] != 0:
        raise ValueError("audit unexpectedly reports materialized media")

    manifest = json.loads(
        (path / "build_manifest.json").read_text(encoding="utf-8")
    )
    for name, record in manifest["artifacts"].items():
        if sha256_file(path / name) != record["sha256"]:
            raise ValueError(f"build manifest hash mismatch: {name}")

    return {
        "valid": True,
        "chain_count": expected,
        "direct_question_count": len(questions),
        "conditional_fulfilment_count": len(fulfilments),
        "streaming_replay_count": len(replays),
        "all_answer_free": True,
        "all_selected_media_silent": True,
        "no_media_present": True,
        "same_visual_prefix_pairs_valid": True,
        "organizer_fields_absent_from_public_review_artifacts": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    args = parser.parse_args()
    print(json.dumps(validate(args.input.resolve()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

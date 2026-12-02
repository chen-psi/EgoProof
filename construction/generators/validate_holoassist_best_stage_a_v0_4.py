#!/usr/bin/env python3
"""Strictly validate the canonical HoloAssist Stage-A v0.4 build."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BUILD = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_4"
)
SCHEMA = "process_hall.multidataset.holoassist_best_stage_a.v0.4"
STATUS_IDS = [
    "NO_RELEVANT_VISIBLE_BEHAVIOR",
    "COMPATIBLE_ATTEMPT_OR_ONSET_ONLY",
    "REQUIRED_LOCAL_CONDITION_ESTABLISHED",
    "INCOMPATIBLE_VISIBLE_BEHAVIOR",
    "CANNOT_DETERMINE",
]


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


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def verify_checksums(build: Path) -> None:
    rows = [
        line.split("  ", 1)
        for line in (build / "SHA256SUMS.txt")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    expected_files = {
        path.name
        for path in build.iterdir()
        if path.is_file() and path.name != "SHA256SUMS.txt"
    }
    if {name for _, name in rows} != expected_files:
        raise ValueError("SHA256SUMS coverage mismatch")
    for expected, name in rows:
        actual = sha256_file(build / name)
        if actual != expected:
            raise ValueError(f"checksum mismatch: {name}")


def validate(build: Path) -> dict[str, Any]:
    required = {
        "README.md",
        "LICENSE_AND_PROVENANCE.md",
        "SHA256SUMS.txt",
        "audit_report.json",
        "build_manifest.json",
        "source_manifest.json",
        "candidate_chains.jsonl",
        "event_questions.jsonl",
        "proposition_review_queue.jsonl",
        "h1_text_release_intervention_queue.jsonl",
        "h4_time_indexed_streaming_queue.jsonl",
        "reviewer_manifest.jsonl",
        "organizer_source_map.jsonl",
        "media_requests.jsonl",
        "source_media_manifest.jsonl",
    }
    actual = {path.name for path in build.iterdir() if path.is_file()}
    if actual != required:
        raise ValueError(
            f"artifact allowlist mismatch; missing={sorted(required-actual)}, "
            f"extra={sorted(actual-required)}"
        )
    verify_checksums(build)

    chains = load_jsonl(build / "candidate_chains.jsonl")
    questions = load_jsonl(build / "event_questions.jsonl")
    h2_rows = load_jsonl(build / "proposition_review_queue.jsonl")
    h1_pairs = load_jsonl(build / "h1_text_release_intervention_queue.jsonl")
    h4_plans = load_jsonl(build / "h4_time_indexed_streaming_queue.jsonl")
    reviews = load_jsonl(build / "reviewer_manifest.jsonl")
    organizer = load_jsonl(build / "organizer_source_map.jsonl")
    media = load_jsonl(build / "media_requests.jsonl")
    source_media = load_jsonl(build / "source_media_manifest.jsonl")
    audit = load_json(build / "audit_report.json")

    row_sets = [
        chains,
        h2_rows,
        h1_pairs,
        h4_plans,
        reviews,
        organizer,
        media,
        source_media,
    ]
    if any(len(rows) != 99 for rows in row_sets):
        raise ValueError("each chain-indexed artifact must have 99 rows")
    chain_ids = {row["chain_id"] for row in chains}
    if len(chain_ids) != 99:
        raise ValueError("chain IDs are not unique")
    for rows in row_sets[1:]:
        if {row["chain_id"] for row in rows} != chain_ids:
            raise ValueError("chain identity mismatch across artifacts")
    if len(questions) != 198:
        raise ValueError("expected 198 Event questions")

    family_counts: dict[str, int] = {}
    by_id = {}
    for question in questions:
        by_id[question["question_id"]] = question
        family = question["family"]
        family_counts[family] = family_counts.get(family, 0) + 1
        if question["claim_layer"] != "Entity_Event":
            raise ValueError("H1/H3 must be Entity_Event")
        if question["answer"] is not None or question["options"]:
            raise ValueError("Stage-A Event question leaked answer/options")
        wording = question["question"]
        if "this clip" in wording.lower() or " end" in wording.lower():
            raise ValueError("Event wording violates fixed interval register")
        start, end = question["registered_interval_relative_sec"]
        expected = (
            f"What action does the learner visibly perform from {start:.2f} "
            f"to {end:.2f} seconds?"
        )
        if wording != expected:
            raise ValueError("Event wording is not canonical")
    expected_families = {
        "H1_FIXED_SEMANTIC_VISIBLE_EVENT": 99,
        "H3_INDEPENDENT_CORRECTION_ALIGNED_VISIBLE_EVENT": 99,
    }
    if family_counts != expected_families:
        raise ValueError(f"Event family mismatch: {family_counts}")

    h2_by_chain = {row["chain_id"]: row for row in h2_rows}
    h4_by_chain = {row["chain_id"]: row for row in h4_plans}
    h1_pair_by_chain = {row["chain_id"]: row for row in h1_pairs}
    h1_by_chain = {
        row["chain_id"]: row
        for row in questions
        if row["family"] == "H1_FIXED_SEMANTIC_VISIBLE_EVENT"
    }
    h3_by_chain = {
        row["chain_id"]: row
        for row in questions
        if row["family"]
        == "H3_INDEPENDENT_CORRECTION_ALIGNED_VISIBLE_EVENT"
    }
    checkpoint_distribution: dict[int, int] = {}
    for pair in h1_pairs:
        chain_id = pair["chain_id"]
        h1 = h1_by_chain[chain_id]
        if pair["semantic_question_id"] != h1["question_id"]:
            raise ValueError("H1 intervention question link mismatch")
        if pair["question"] != h1["question"]:
            raise ValueError("H1 intervention changes question semantics")
        if pair["options"] or pair["gold"] is not None:
            raise ValueError("H1 intervention contains premature options/gold")
        if [row["arm_id"] for row in pair["arms"]] != [
            "TRANSCRIPT_ABSENT",
            "TRANSCRIPT_PRESENT",
        ]:
            raise ValueError("T_text_release arm mismatch")
        frozen = set(pair["frozen_across_arms"])
        if frozen != {"decoded_visual_prefix", "question", "options", "gold"}:
            raise ValueError("T_text_release does not freeze exact inputs")
        if pair["metric_role"] != "text_intervention_not_evidence_sufficiency":
            raise ValueError("T_text_release mislabeled")
        if (
            h1["registered_interval_relative_sec"][1]
            > pair["visual_prefix_end_sec"]
        ):
            raise ValueError("H1 target is incomplete at text release")
        trajectory = pair["optional_rgb_only_visual_prefix_trajectory"]
        if trajectory["enabled_by_default"] is not False:
            raise ValueError("H1 visual trajectory must remain optional")
        if trajectory["question"] != h1["question"]:
            raise ValueError("H1 visual trajectory changes target semantics")
        if trajectory["supplied_transcript_fixed"] is not None:
            raise ValueError("H1 visual trajectory must be RGB-only")

    for plan in h4_plans:
        chain_id = plan["chain_id"]
        h2 = h2_by_chain[chain_id]
        h3 = h3_by_chain[chain_id]
        if plan["required_parent_reviews"] != [h2["review_id"]]:
            raise ValueError("H4 must be conditioned only on H2")
        if plan["independent_control_not_parent"] != h3["question_id"]:
            raise ValueError("H3 independent-control declaration mismatch")
        if plan["transcript_fixed_available_in_every_arm"] is not True:
            raise ValueError("H4 transcript is not fixed across arms")
        if plan["supplied_transcript"] != h2["supplied_transcript"]:
            raise ValueError("H4/H2 transcript mismatch")
        if [row["id"] for row in plan["status_axis"]] != STATUS_IDS:
            raise ValueError("H4 status axis mismatch")
        applicability = {
            row["id"] for row in plan["applicability_choices"]
        }
        if "NOT_APPLICABLE_NO_UNIQUE_OBSERVABLE_CRITERION" not in applicability:
            raise ValueError("no-unique-observable-criterion gate missing")
        if "canonical_observable_local_criterion" not in plan[
            "required_if_applicable"
        ]:
            raise ValueError("canonical observable criterion field missing")
        checkpoints = plan["checkpoints"]
        checkpoint_distribution[len(checkpoints)] = (
            checkpoint_distribution.get(len(checkpoints), 0) + 1
        )
        available = plan["streaming_structurally_available"]
        if available and len(checkpoints) not in {3, 4}:
            raise ValueError("available H4 must have exactly 3 or 4 checkpoints")
        if not available and checkpoints:
            raise ValueError("structurally unavailable H4 must not invent checkpoints")
        times = [row["relative_end_sec"] for row in checkpoints]
        if times != sorted(set(times)):
            raise ValueError("H4 checkpoints are not strictly ordered")
        text_release = h1_pair_by_chain[chain_id]["visual_prefix_end_sec"]
        if any(time < text_release for time in times):
            raise ValueError("H4 contains a pre-text checkpoint")
        for checkpoint in checkpoints:
            time = checkpoint["relative_end_sec"]
            expected = (
                f"As of {time:.2f} seconds, what does the visible evidence "
                "establish about the supplied local proposition?"
            )
            if checkpoint["question"] != expected:
                raise ValueError("H4 question is not time-indexed canonically")
            if checkpoint["supplied_transcript_available"] is not True:
                raise ValueError("H4 transcript availability changed")
        if plan["answer"] is not None:
            raise ValueError("H4 Stage A contains a gold answer")
        if "separate applicable-only transition" not in plan[
            "reversal_policy"
        ].lower():
            raise ValueError("separate reversal policy missing")
        if "derive" not in plan["boundary_policy"].lower():
            raise ValueError("derived first checkpoint policy missing")

    public_paths = [
        build / "candidate_chains.jsonl",
        build / "event_questions.jsonl",
        build / "proposition_review_queue.jsonl",
        build / "h1_text_release_intervention_queue.jsonl",
        build / "h4_time_indexed_streaming_queue.jsonl",
        build / "reviewer_manifest.jsonl",
        build / "README.md",
        build / "audit_report.json",
    ]
    public_text = "\n".join(
        path.read_text(encoding="utf-8") for path in public_paths
    ).lower()
    prohibited = [
        "evidencepair",
        "evidence sufficiency replay",
        "response_window",
        "response window",
        "within the shown interval",
        "before the clip end",
        "before the clip ends",
        "first_sufficient_prefix",
    ]
    for phrase in prohibited:
        if phrase in public_text:
            raise ValueError(f"deprecated semantic phrase present: {phrase}")

    exact_counts = audit["counts"]
    if exact_counts["chains"] != 99:
        raise ValueError("audit chain count mismatch")
    if exact_counts["H4_time_indexed_plans"] != 99:
        raise ValueError("audit H4 count mismatch")
    if exact_counts["H4_checkpoint_questions"] != sum(
        len(row["checkpoints"]) for row in h4_plans
    ):
        raise ValueError("audit checkpoint count mismatch")
    if exact_counts["required_evidence_pair_exact"] != 0:
        raise ValueError("EvidencePairExact remains required")
    if checkpoint_distribution != {3: 35, 4: 64}:
        raise ValueError(
            f"unexpected checkpoint distribution: {checkpoint_distribution}"
        )
    for chain in chains:
        if chain["required_evidence_pair_exact"] is not False:
            raise ValueError("chain requires EvidencePairExact")
        if chain["exact_input_sha256"] is not None:
            raise ValueError("Stage A invented rendered exact-input hash")
        if chain["semantic_edges"][1]["type"] != "none_independent_control":
            raise ValueError("H3/H4 edge is not explicitly absent")

    return {
        "chains": len(chains),
        "event_questions": len(questions),
        "text_release_pairs": len(h1_pairs),
        "text_release_arms": sum(len(row["arms"]) for row in h1_pairs),
        "H4_plans": len(h4_plans),
        "H4_checkpoint_questions": sum(
            len(row["checkpoints"]) for row in h4_plans
        ),
        "H4_checkpoint_distribution": checkpoint_distribution,
        "status_axis": STATUS_IDS,
        "checksums": "pass",
        "semantic_separation": "pass",
        "gold_count": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("build", nargs="?", type=Path, default=DEFAULT_BUILD)
    args = parser.parse_args()
    print(
        json.dumps(
            validate(args.build.resolve()),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

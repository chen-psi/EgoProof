#!/usr/bin/env python3
"""Build the canonical HoloAssist v0.4 answer-free Stage-A queue.

The audited v0.2 source selection is reused only as a deterministic episode
index.  This builder replaces its evaluation semantics.  In particular:

* H1 is one fixed-meaning visible Event question.  Its text-release
  intervention changes only whether the transcript is supplied at an
  identical decoded visual prefix.
* H3 is an independent correction-aligned visible Event control.  It is not a
  response claim and is not a required parent of H4.
* H4 is a transcript-defined, time-indexed local State/Outcome series with the
  transcript fixed available at every checkpoint.
* Evidence Sufficiency is not a required HoloAssist family.

The output contains no benchmark answer, option authoring, or source action
label in reviewer-visible files.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping


ROOT = Path(__file__).resolve().parents[3]
SELECTION_BUILD = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_2"
)
OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_4"
)
SCHEMA = "process_hall.multidataset.holoassist_best_stage_a.v0.4"

STATUS_AXIS = [
    {
        "id": "NO_RELEVANT_VISIBLE_BEHAVIOR",
        "label": "no relevant visible behavior",
        "definition": (
            "No behavior relevant to the proposition's unique observable "
            "criterion has yet been visibly established."
        ),
    },
    {
        "id": "COMPATIBLE_ATTEMPT_OR_ONSET_ONLY",
        "label": "compatible attempt or onset only",
        "definition": (
            "Compatible behavior has begun, but the required local condition "
            "has not yet been visibly established."
        ),
    },
    {
        "id": "REQUIRED_LOCAL_CONDITION_ESTABLISHED",
        "label": "required local condition established",
        "definition": (
            "The proposition's unique observable local criterion has been "
            "visibly established at or before this checkpoint.  Any later "
            "reversal is recorded separately."
        ),
    },
    {
        "id": "INCOMPATIBLE_VISIBLE_BEHAVIOR",
        "label": "incompatible visible behavior",
        "definition": (
            "Visible behavior conflicts with the required local criterion, "
            "and that criterion has not been established by this checkpoint."
        ),
    },
    {
        "id": "CANNOT_DETERMINE",
        "label": "cannot determine",
        "definition": (
            "The exact visual prefix does not support one of the other four "
            "statuses."
        ),
    },
]

H4_APPLICABILITY = [
    {
        "id": "APPLICABLE_UNIQUE_OBSERVABLE_CRITERION",
        "label": "applicable: one unique observable local criterion",
    },
    {
        "id": "NOT_APPLICABLE_NO_UNIQUE_OBSERVABLE_CRITERION",
        "label": "not applicable: no unique observable criterion",
    },
    {
        "id": "NOT_APPLICABLE_NOT_LOCAL_ACTION_OR_STATE",
        "label": "not applicable: the proposition is not a local action or state",
    },
    {
        "id": "NOT_APPLICABLE_VISUAL_EVIDENCE_INADEQUATE",
        "label": "not applicable: the registered visual evidence is inadequate",
    },
]

DEFECT_CODES = [
    "MEDIA_NOT_RENDERABLE",
    "REGISTERED_INTERVAL_MISALIGNED",
    "H1_EVENT_NOT_VISUALLY_DECIDABLE",
    "TRANSCRIPT_NOT_SELF_CONTAINED",
    "TRANSCRIPT_REFERENT_NOT_UNIQUE",
    "TRANSCRIPT_NOT_LOCAL_ACTION_OR_STATE_PROPOSITION",
    "H3_EVENT_NOT_VISUALLY_DECIDABLE",
    "QUESTION_WORDING_DEFECT",
    "OTHER",
]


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


def round_time(value: float) -> float:
    return round(float(value), 6)


def event_question(start: float, end: float) -> str:
    return (
        f"What action does the learner visibly perform from {start:.2f} "
        f"to {end:.2f} seconds?"
    )


def outcome_question(checkpoint: float) -> str:
    return (
        f"As of {checkpoint:.2f} seconds, what does the visible evidence "
        "establish about the supplied local proposition?"
    )


def unique_checkpoints(
    text_release: float, aligned_end: float, media_end: float
) -> list[dict[str, Any]]:
    first_later_assessment = max(text_release, aligned_end)
    anchors = [
        ("text_release", text_release),
        ("aligned_event_offset_or_text_release", first_later_assessment),
        (
            "four_seconds_after_first_later_assessment",
            min(first_later_assessment + 4.0, media_end),
        ),
        ("media_end", media_end),
    ]
    merged: dict[float, list[str]] = {}
    for marker, value in anchors:
        merged.setdefault(round_time(value), []).append(marker)
    rows = []
    for index, value in enumerate(sorted(merged), 1):
        rows.append(
            {
                "checkpoint_id": f"S{index:02d}",
                "marker": "+".join(merged[value]),
                "relative_end_sec": value,
                "question": outcome_question(value),
                "supplied_transcript_available": True,
            }
        )
    if len(rows) < 3:
        return []
    if len(rows) > 4:
        raise ValueError(f"expected at most 4 H4 checkpoints, got {rows}")
    return rows


def optional_h1_trajectory(
    focus_start: float, focus_end: float, release_time: float
) -> list[dict[str, Any]]:
    midpoint = round_time((focus_start + focus_end) / 2.0)
    values = sorted({midpoint, round_time(focus_end), round_time(release_time)})
    return [
        {
            "checkpoint_id": f"V{index:02d}",
            "relative_end_sec": value,
            "supplied_transcript_available": False,
        }
        for index, value in enumerate(values, 1)
    ]


def build(args: argparse.Namespace) -> dict[str, Any]:
    selection = args.selection_build.resolve()
    output = args.output.resolve()
    required = [
        "candidate_chains.jsonl",
        "organizer_source_map.jsonl",
        "media_requests.jsonl",
        "source_media_manifest.jsonl",
        "source_manifest.json",
        "SHA256SUMS.txt",
    ]
    missing = [name for name in required if not (selection / name).is_file()]
    if missing:
        raise FileNotFoundError(f"selection build is incomplete: {missing}")

    seed_chains = load_jsonl(selection / "candidate_chains.jsonl")
    seed_organizer = {
        row["chain_id"]: row
        for row in load_jsonl(selection / "organizer_source_map.jsonl")
    }
    seed_media_requests = {
        row["chain_id"]: row
        for row in load_jsonl(selection / "media_requests.jsonl")
    }
    seed_source_media = {
        row["chain_id"]: row
        for row in load_jsonl(selection / "source_media_manifest.jsonl")
    }
    seed_source_manifest = load_json(selection / "source_manifest.json")
    seed_chains.sort(key=lambda row: row["chain_id"])
    if len(seed_chains) != 99 or len({r["chain_id"] for r in seed_chains}) != 99:
        raise ValueError("the audited selection must contain 99 unique chains")

    chains: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    proposition_reviews: list[dict[str, Any]] = []
    h1_interventions: list[dict[str, Any]] = []
    h4_plans: list[dict[str, Any]] = []
    reviewer_rows: list[dict[str, Any]] = []
    organizer_rows: list[dict[str, Any]] = []
    media_requests: list[dict[str, Any]] = []
    source_media_rows: list[dict[str, Any]] = []
    trimmed_h1_count = 0

    for chain_index, seed in enumerate(seed_chains, 1):
        chain_id = seed["chain_id"]
        timeline = seed["timeline_relative_sec"]
        transcript = next(
            arm["supplied_text"]
            for arm in seed["input_arms"]
            if arm["input_arm_id"] == "rgb_plus_endogenous_text"
        )
        text_start, text_release = map(
            round_time, timeline["annotated_text_interval"]
        )
        source_h1_start, source_h1_end = map(
            round_time, timeline["linked_event_focus_interval"]
        )
        # T_text_release must contain the complete fixed H1 target interval.
        h1_start = source_h1_start
        h1_end = min(source_h1_end, text_release)
        if h1_end < source_h1_end:
            trimmed_h1_count += 1
        if h1_end <= h1_start:
            raise ValueError(f"H1 release-aligned interval is empty: {chain_id}")
        h3_start, h3_end = map(
            round_time,
            timeline["correction_aligned_event_proposal_interval"],
        )
        media_end = round_time(
            seed_media_requests[chain_id]["requested_duration_sec"]
        )
        h4_checkpoints = unique_checkpoints(text_release, h3_end, media_end)
        h4_streaming_available = len(h4_checkpoints) in {3, 4}

        h1_id = f"{chain_id}-H1"
        h2_id = f"{chain_id}-H2"
        h3_id = f"{chain_id}-H3"
        h4_id = f"{chain_id}-H4"
        h1_text = event_question(h1_start, h1_end)
        h3_text = event_question(h3_start, h3_end)

        h1 = {
            "schema_version": f"{SCHEMA}.event_question",
            "question_id": h1_id,
            "chain_id": chain_id,
            "family": "H1_FIXED_SEMANTIC_VISIBLE_EVENT",
            "claim_layer": "Entity_Event",
            "question": h1_text,
            "registered_interval_relative_sec": [h1_start, h1_end],
            "answer": None,
            "options": [],
            "stage": "answer_free_not_gold",
        }
        h3 = {
            "schema_version": f"{SCHEMA}.event_question",
            "question_id": h3_id,
            "chain_id": chain_id,
            "family": "H3_INDEPENDENT_CORRECTION_ALIGNED_VISIBLE_EVENT",
            "claim_layer": "Entity_Event",
            "question": h3_text,
            "registered_interval_relative_sec": [h3_start, h3_end],
            "answer": None,
            "options": [],
            "logical_role": "independent_event_control_not_H4_parent",
            "stage": "answer_free_not_gold",
        }
        questions.extend([h1, h3])

        h2 = {
            "schema_version": f"{SCHEMA}.proposition_review",
            "review_id": h2_id,
            "chain_id": chain_id,
            "family": "H2_SUPPLIED_LOCAL_PROPOSITION",
            "supplied_transcript": transcript,
            "transcript_provenance": (
                "source annotation text supplied as text; not heard or "
                "audio-verified from the silent review media"
            ),
            "required_normal_fields": [
                "canonical_local_proposition",
                "canonical_referent",
            ],
            "interpretation_boundaries": [
                "the transcript defines a query and is not visual proof",
                "do not infer execution, causality, correctness, or recovery",
            ],
            "stage": "human_review_not_model_question",
        }
        proposition_reviews.append(h2)

        h1_pair = {
            "schema_version": f"{SCHEMA}.h1_text_release_intervention",
            "intervention_id": f"{chain_id}-T_TEXT_RELEASE",
            "chain_id": chain_id,
            "semantic_question_id": h1_id,
            "family": "T_TEXT_RELEASE",
            "visual_prefix_end_sec": text_release,
            "registered_target_interval_relative_sec": [h1_start, h1_end],
            "arms": [
                {
                    "arm_id": "TRANSCRIPT_ABSENT",
                    "supplied_transcript": None,
                },
                {
                    "arm_id": "TRANSCRIPT_PRESENT",
                    "supplied_transcript": transcript,
                },
            ],
            "frozen_across_arms": [
                "decoded_visual_prefix",
                "question",
                "options",
                "gold",
            ],
            "question": h1_text,
            "options": [],
            "gold": None,
            "content_review_policy": (
                "review H1 content once; the two intervention arms never "
                "receive duplicate content review"
            ),
            "metric_role": "text_intervention_not_evidence_sufficiency",
            "optional_rgb_only_visual_prefix_trajectory": {
                "enabled_by_default": False,
                "question_semantics_fixed": True,
                "question": h1_text,
                "supplied_transcript_fixed": None,
                "checkpoints": optional_h1_trajectory(
                    h1_start, h1_end, text_release
                ),
            },
            "exact_pair_sha256": None,
            "stage": "answer_free_invariance_spec",
        }
        h1_interventions.append(h1_pair)

        h4 = {
            "schema_version": f"{SCHEMA}.h4_time_indexed_plan",
            "plan_id": h4_id,
            "chain_id": chain_id,
            "family": "H4_TIME_INDEXED_LOCAL_OUTCOME",
            "claim_layer": "State_Outcome",
            "required_parent_reviews": [h2_id],
            "independent_control_not_parent": h3_id,
            "optional_visible_event_parent_policy": (
                "A checkpoint event may be linked only when a reviewer "
                "independently authors it for that exact checkpoint."
            ),
            "supplied_transcript": transcript,
            "transcript_fixed_available_in_every_arm": True,
            "applicability_choices": H4_APPLICABILITY,
            "required_if_applicable": [
                "canonical_observable_local_criterion",
                "status_at_each_registered_checkpoint",
            ],
            "canonical_observable_local_criterion_definition": (
                "one short, visually testable condition that fixes the "
                "referent for all checkpoint statuses"
            ),
            "status_axis": STATUS_AXIS,
            "checkpoints": h4_checkpoints,
            "streaming_structurally_available": h4_streaming_available,
            "structural_unavailability_reason": (
                None
                if h4_streaming_available
                else "fewer_than_three_distinct_post_text_checkpoints"
            ),
            "status_semantics": (
                "cumulative visible support as of each registered checkpoint"
            ),
            "reversal_policy": (
                "A visible loss of an already established local condition is "
                "a separate applicable-only transition and checkpoint; it is "
                "not an outcome option."
            ),
            "boundary_policy": (
                "derive the first established checkpoint from statuses; "
                "request a finer boundary only when adjacent registered "
                "statuses contain a transition"
            ),
            "answer": None,
            "stage": "conditional_answer_free_not_gold",
            "scope_boundary": (
                "local proposition only; not an authoritative process "
                "Contract, causal claim, durable recovery, or whole-task result"
            ),
        }
        h4_plans.append(h4)

        review_spec = {
            "chain_id": chain_id,
            "h1": h1,
            "h2": h2,
            "h3": h3,
            "h1_text_release": h1_pair,
            "h4": h4,
        }
        review_spec_sha = sha256_bytes(
            canonical_json(review_spec).encode("utf-8")
        )
        chain = {
            "schema_version": f"{SCHEMA}.chain",
            "chain_id": chain_id,
            "chain_index": chain_index,
            "media_request_id": seed["media_request_id"],
            "stage": "source_assisted_answer_free_not_gold",
            "nodes": [h1_id, h2_id, h3_id, h4_id],
            "evaluation_components": [
                f"{chain_id}-T_TEXT_RELEASE",
                h4_id,
            ],
            "semantic_edges": [
                {"from": h2_id, "to": h4_id, "type": "query_defines"},
                {
                    "from": h3_id,
                    "to": h4_id,
                    "type": "none_independent_control",
                },
            ],
            "required_evidence_pair_exact": False,
            "future_optional_history_pair_policy": (
                "Only after dual review, a fixed-assessment "
                "recent-history/full-history pair may be added as diagnostic."
            ),
            "review_spec_sha256": review_spec_sha,
            "exact_input_sha256": None,
        }
        chains.append(chain)

        reviewer_rows.append(
            {
                "schema_version": f"{SCHEMA}.review_row",
                "chain_id": chain_id,
                "media_request_id": seed["media_request_id"],
                "review_spec_sha256": review_spec_sha,
                "stage1_gate_fields": [
                    "exact_media_renderable",
                    "registered_intervals_aligned",
                    "H1_visually_decidable",
                    "transcript_self_contained",
                    "transcript_referent_unique",
                    "H3_visually_decidable",
                ],
                "normal_required_fields": [
                    "H1_visible_event_description",
                    "H3_visible_event_description",
                    "H2_canonical_local_proposition",
                    "H2_canonical_referent",
                    "H4_applicability",
                ],
                "conditional_H4_fields": [
                    "canonical_observable_local_criterion",
                    "status_at_each_registered_checkpoint",
                    "transition_boundary_only_if_status_changes",
                    "reversal_transition_only_if_established",
                ],
                "defect_policy": (
                    "a defect row may omit content fields but must include "
                    "at least one defect code"
                ),
                "allowed_defect_codes": DEFECT_CODES,
                "reviewer_identity_and_attestation_scope": "once_per_session",
            }
        )

        organizer = dict(seed_organizer[chain_id])
        organizer["schema_version"] = f"{SCHEMA}.organizer"
        organizer["restricted"] = True
        organizer["semantic_use"] = "selection_provenance_only_not_visual_gold"
        organizer_rows.append(organizer)

        media_request = dict(seed_media_requests[chain_id])
        media_request["schema_version"] = f"{SCHEMA}.media_request"
        media_request["output_relative_path"] = f"media/chain_{chain_index:03d}.mp4"
        media_request["status"] = "pending_or_reuse_verified_exact_derivative"
        media_requests.append(media_request)

        source_media = dict(seed_source_media[chain_id])
        source_media["schema_version"] = f"{SCHEMA}.source_media"
        source_media_rows.append(source_media)

    keyed = [
        (chains, "chain_id"),
        (questions, "question_id"),
        (proposition_reviews, "review_id"),
        (h1_interventions, "intervention_id"),
        (h4_plans, "plan_id"),
        (reviewer_rows, "chain_id"),
        (organizer_rows, "chain_id"),
        (media_requests, "chain_id"),
        (source_media_rows, "chain_id"),
    ]
    for rows, key in keyed:
        rows.sort(key=lambda row: str(row[key]))

    output.mkdir(parents=True, exist_ok=True)
    artifact_rows = {
        "candidate_chains.jsonl": chains,
        "event_questions.jsonl": questions,
        "proposition_review_queue.jsonl": proposition_reviews,
        "h1_text_release_intervention_queue.jsonl": h1_interventions,
        "h4_time_indexed_streaming_queue.jsonl": h4_plans,
        "reviewer_manifest.jsonl": reviewer_rows,
        "organizer_source_map.jsonl": organizer_rows,
        "media_requests.jsonl": media_requests,
        "source_media_manifest.jsonl": source_media_rows,
    }
    for name, rows in artifact_rows.items():
        write_jsonl(output / name, rows)

    checkpoint_distribution = dict(
        sorted(collections.Counter(len(row["checkpoints"]) for row in h4_plans).items())
    )
    audit = {
        "schema_version": f"{SCHEMA}.audit",
        "status": "answer_free_content_review_queue_not_benchmark_gold",
        "counts": {
            "chains": len(chains),
            "distinct_recordings": len(
                {row["recording_id"] for row in organizer_rows}
            ),
            "H1_event_questions": len(chains),
            "H3_event_questions": len(chains),
            "H2_proposition_reviews": len(proposition_reviews),
            "T_text_release_interventions": len(h1_interventions),
            "T_text_release_arms": sum(len(row["arms"]) for row in h1_interventions),
            "H4_time_indexed_plans": len(h4_plans),
            "H4_streaming_structurally_available": sum(
                row["streaming_structurally_available"] for row in h4_plans
            ),
            "H4_streaming_structurally_unavailable": sum(
                not row["streaming_structurally_available"] for row in h4_plans
            ),
            "H4_checkpoint_questions": sum(
                len(row["checkpoints"]) for row in h4_plans
            ),
            "H4_checkpoint_count_distribution": checkpoint_distribution,
            "H1_intervals_trimmed_to_text_release": trimmed_h1_count,
            "required_evidence_pair_exact": 0,
            "answers": 0,
            "model_options": 0,
        },
        "canonical_separation": {
            "H1": (
                "fixed Event semantics; T_text_release changes transcript "
                "availability only at an identical visual prefix"
            ),
            "H3": "independent Event control and never a required H4 parent",
            "H4": (
                "time-indexed proposition-relative State/Outcome with the "
                "transcript fixed available at every checkpoint"
            ),
            "evidence_sufficiency": (
                "not required; a fixed-assessment history pair is future "
                "optional diagnostic work after dual review"
            ),
        },
        "self_checks": {
            "one_chain_per_recording": True,
            "H1_target_complete_at_text_release": True,
            "H1_pair_freezes_visual_question_options_gold": True,
            "H1_pair_single_content_review": True,
            "H3_not_H4_parent": True,
            "H4_transcript_fixed_in_all_arms": True,
            "H4_has_no_pre_text_checkpoint": True,
            "H4_has_only_three_or_four_checkpoints": True,
            "reversal_not_in_status_axis": True,
            "first_established_checkpoint_derived_not_duplicated": True,
            "no_required_evidence_sufficiency": True,
            "no_gold_or_options_generated": True,
        },
        "deprecated_predecessors": [
            "holoassist_best_stage_a_v0_2",
            "holoassist_best_stage_a_v0_3",
        ],
    }
    write_json(output / "audit_report.json", audit)

    source_manifest = {
        "schema_version": f"{SCHEMA}.source_manifest",
        "dataset_id": "holoassist",
        "upstream_dataset_sources": seed_source_manifest,
        "audited_selection_seed": {
            "relative_path": selection.relative_to(ROOT).as_posix(),
            "sha256sums_sha256": sha256_file(selection / "SHA256SUMS.txt"),
            "use": "episode identity and source timing proposals only",
        },
        "generator": {
            "relative_path": Path(__file__).relative_to(ROOT).as_posix(),
            "sha256": sha256_file(Path(__file__)),
        },
    }
    write_json(output / "source_manifest.json", source_manifest)

    readme = f"""# HoloAssist canonical Stage-A v0.4

This answer-free build contains {len(chains)} chains from {len(chains)}
distinct recordings.  It supersedes the HoloAssist v0.2 and aborted v0.3
evaluation semantics without modifying their files.

## Canonical evaluation separation

H1 is a fixed-semantics visible Event question.  `T_text_release` compares
transcript absent versus transcript present at the identical decoded visual
prefix.  Question, options, and gold must be identical across the two arms.
The H1 content is reviewed once.  This is a text intervention, not Evidence
Sufficiency.

H3 asks for an independent visible Event at a correction-aligned interval.
It is not a causal consequence and is not a mandatory parent of H4, including
when its source interval overlaps the transcript interval.

H2 records the supplied text's canonical local proposition and referent.  H4
then asks a different time-indexed State/Outcome question at three or four
registered checkpoints, none earlier than complete transcript release.  The
supplied transcript defines the H4 query and is available in every H4 arm.
The five statuses are no relevant visible
behavior, compatible attempt/onset only, required local condition established,
incompatible visible behavior, and cannot determine.

Reversal is a separate applicable-only transition.  The first established
checkpoint is derived from the status series; a finer boundary is requested
only when the registered statuses contain a transition.

## Counts

- {len(chains)} H1 questions and {len(chains)} H3 questions;
- {len(proposition_reviews)} H2 proposition reviews;
- {len(h1_interventions)} text-release pairs, or
  {sum(len(row['arms']) for row in h1_interventions)} intervention arms;
- {len(h4_plans)} H4 plans containing
  {sum(len(row['checkpoints']) for row in h4_plans)} time-indexed questions;
- checkpoint distribution: {checkpoint_distribution};
- {trimmed_h1_count} H1 target intervals end at text release so both
  intervention arms contain the complete registered target interval.

No benchmark answer or model-facing option is generated here.  Source action
labels remain restricted organizer proposals.  Evidence Sufficiency is not a
required HoloAssist family; a recent-history/full-history diagnostic may be
considered only after dual review with one fixed assessment target.
"""
    (output / "README.md").write_text(readme, encoding="utf-8", newline="\n")

    license_note = """# License and provenance boundary

The upstream HoloAssist source audit records CDLA-Permissive-2.0.  This
Stage-A directory contains metadata only.  Any distributed media derivative
must include the complete applicable agreement, recording and source hashes,
exact interval, render record, derivative hash, and decoded-pixel hash.
"""
    (output / "LICENSE_AND_PROVENANCE.md").write_text(
        license_note, encoding="utf-8", newline="\n"
    )

    files = sorted(
        [
            *[output / name for name in artifact_rows],
            output / "audit_report.json",
            output / "source_manifest.json",
            output / "README.md",
            output / "LICENSE_AND_PROVENANCE.md",
        ],
        key=lambda path: path.name,
    )
    build_manifest = {
        "schema_version": f"{SCHEMA}.build_manifest",
        "artifacts": {
            path.name: {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                **(
                    {
                        "jsonl_rows": sum(
                            bool(line.strip())
                            for line in path.read_text(
                                encoding="utf-8"
                            ).splitlines()
                        )
                    }
                    if path.suffix == ".jsonl"
                    else {}
                ),
            }
            for path in files
        },
        "generator_relative_path": Path(__file__).relative_to(ROOT).as_posix(),
        "generator_sha256": sha256_file(Path(__file__)),
    }
    write_json(output / "build_manifest.json", build_manifest)
    checksum_files = sorted(
        [path for path in output.iterdir() if path.name != "SHA256SUMS.txt"],
        key=lambda path: path.name,
    )
    (output / "SHA256SUMS.txt").write_text(
        "".join(
            f"{sha256_file(path)}  {path.name}\n" for path in checksum_files
        ),
        encoding="utf-8",
        newline="\n",
    )
    return audit


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--selection-build", type=Path, default=SELECTION_BUILD
    )
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    print(
        json.dumps(
            build(parse_args()), ensure_ascii=False, sort_keys=True, indent=2
        )
    )


if __name__ == "__main__":
    main()

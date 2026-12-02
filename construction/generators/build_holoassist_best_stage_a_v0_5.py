#!/usr/bin/env python3
"""Build the HoloAssist v0.5 media-free, H3-independent Stage-A queue.

Admission depends only on the conservative natural-text gate, a non-empty H1
interval, an H3-independent three-prefix H4 plan, exact source-media
availability, and one chain per recording.  A correction-aligned H3 Event is
attached only when it naturally exists; it never changes admission and never
parents H4.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

from build_holoassist_best_stage_a import (
    FINE,
    build_source_bundles,
    ffprobe_header,
    find_text_aligned_event_proposal,
    make_id,
    parse_splits,
    phrase_surface,
    select_diverse,
)


ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "datasets" / "holoassist"
SOURCE_AUDIT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_source_audit_v0_1"
    / "SOURCE_AUDIT.json"
)
OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_best_stage_a_v0_5"
)
SCHEMA = "process_hall.multidataset.holoassist_best_stage_a.v0.5"
EXPECTED_ANNOTATION_SHA256 = (
    "cc7898b49958a62fe021ae2ffa53a709c3fd6f45fd3f893960b8aac6d13dfe9c"
)
RESPONSE_HORIZON_SEC = 15.0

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
        "label": "not applicable: not a local action or state proposition",
    },
    {
        "id": "NOT_APPLICABLE_VISUAL_EVIDENCE_INADEQUATE",
        "label": "not applicable: registered visual evidence is inadequate",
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
            for path in root.iterdir()
            if path.is_file() and path.name != "SHA256SUMS.txt"
        ],
        key=lambda path: path.name,
    )
    (root / "SHA256SUMS.txt").write_text(
        "".join(f"{sha256_file(path)}  {path.name}\n" for path in files),
        encoding="utf-8",
        newline="\n",
    )


def round_time(value: float) -> float:
    return round(float(value), 6)


def event_question(start: float, end: float) -> str:
    return (
        f"What action does the learner visibly perform from {start:.2f} "
        f"to {end:.2f} seconds?"
    )


def h4_checkpoints(
    text_release: float, media_end: float
) -> list[dict[str, Any]]:
    anchors = [
        ("text_release", round_time(text_release)),
        (
            "four_seconds_after_text_release",
            round_time(min(text_release + 4.0, media_end)),
        ),
        ("media_end", round_time(media_end)),
    ]
    merged: dict[float, list[str]] = {}
    for marker, value in anchors:
        merged.setdefault(value, []).append(marker)
    return [
        {
            "checkpoint_id": f"S{index:02d}",
            "marker": "+".join(merged[value]),
            "relative_end_sec": value,
            "question": (
                f"As of {value:.2f} seconds, what does the visible evidence "
                "establish about the supplied local proposition?"
            ),
            "supplied_transcript_available": True,
            "prefix_semantics": "cumulative_exact_visual_prefix",
        }
        for index, value in enumerate(sorted(merged), 1)
    ]


def optional_h3(
    row: Mapping[str, Any],
    record: Mapping[str, Any],
) -> dict[str, Any] | None:
    if row["instruction_action_candidate"] is None:
        return None
    proposal = find_text_aligned_event_proposal(row, record["events"])
    if (
        proposal is None
        or proposal["temporal_relation_to_text"] == "before_text_interval"
    ):
        return None
    event = proposal["event"]
    if int(event["id"]) == int(row["action_event"]["id"]):
        raise ValueError("optional H3 is not distinct from H1")
    return proposal


def build(args: argparse.Namespace) -> dict[str, Any]:
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    annotation_path = data_root / "data-annotation-trainval-v1_1.json"
    split_path = data_root / "data-splits-v1_2.zip"
    if output.exists():
        raise FileExistsError(output)
    for path in (annotation_path, split_path, SOURCE_AUDIT):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256_file(annotation_path) != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("unexpected HoloAssist annotation SHA-256")

    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    records = {str(row["video_name"]): row for row in annotations}
    splits = parse_splits(split_path)
    split_by_name = {
        name: split for split, names in splits.items() for name in names
    }
    media_paths = {
        path.parent.parent.name: path
        for path in data_root.glob("*/Export_py/Video_compress.mp4")
    }
    eligible_names = (
        set(records)
        & set(media_paths)
        & (set(splits["train"]) | set(splits["val"]))
    )
    if len(eligible_names) != 1673:
        raise ValueError(
            f"expected 1,673 eligible recordings, got {len(eligible_names)}"
        )
    noun_surfaces = sorted(
        {
            phrase_surface(str(event["attributes"]["Noun"]))
            for record in annotations
            if record["video_name"] in eligible_names
            for event in record["events"]
            if event["label"] == FINE
        }
    )
    bundles, _ = build_source_bundles(
        annotations, eligible_names, split_by_name, noun_surfaces
    )
    text_pool = [
        row
        for row in bundles
        if row["source_text_gate"]["automatic_gate_pass"]
    ]

    probes: dict[str, dict[str, Any]] = {}
    structural_pool = []
    rejection_counts = collections.Counter()
    for row in text_pool:
        recording_id = str(row["recording_id"])
        action = row["action_event"]
        speech = row["correction_event"]
        h1_end = min(float(action["end"]), float(speech["end"]))
        if h1_end <= float(action["start"]):
            rejection_counts["H1_interval_empty_before_text_release"] += 1
            continue
        if recording_id not in probes:
            probes[recording_id] = ffprobe_header(media_paths[recording_id])
        probe = probes[recording_id]
        if probe["audio_stream_count"] != 0:
            rejection_counts["source_compressed_media_has_audio"] += 1
            continue
        clip_start = max(
            0.0, min(float(action["start"]), float(speech["start"])) - 2.0
        )
        base_clip_end = min(
            float(probe["duration_sec"]),
            max(
                float(action["end"]) + 2.0,
                float(speech["end"]) + RESPONSE_HORIZON_SEC,
            ),
        )
        text_release = float(speech["end"]) - clip_start
        media_end = base_clip_end - clip_start
        if len(h4_checkpoints(text_release, media_end)) < 3:
            rejection_counts["fewer_than_three_H3_independent_H4_prefixes"] += 1
            continue
        structural_pool.append(row)

    unique_recording_supply = len(
        {str(row["recording_id"]) for row in structural_pool}
    )
    selected = select_diverse(
        structural_pool,
        unique_recording_supply,
        identity_key="bundle_key",
        unique_recording=True,
    )
    if (
        len(selected) != unique_recording_supply
        or len({str(row["recording_id"]) for row in selected})
        != unique_recording_supply
    ):
        raise ValueError("one-chain-per-recording structural selection failed")

    output.mkdir(parents=True)
    chains = []
    events = []
    h2_rows = []
    h1_pairs = []
    h3_controls = []
    h4_rows = []
    reviewer_rows = []
    organizer_rows = []
    media_requests = []
    source_media_rows = []
    optional_h3_count = 0
    for chain_index, row in enumerate(
        sorted(
            selected,
            key=lambda value: (
                str(value["recording_id"]),
                int(value["correction_event"]["id"]),
                int(value["action_event"]["id"]),
            ),
        ),
        1,
    ):
        recording_id = str(row["recording_id"])
        record = records[recording_id]
        action = row["action_event"]
        speech = row["correction_event"]
        h3_proposal = optional_h3(row, record)
        identity = {
            "recording_id": recording_id,
            "conversation_id": int(speech["id"]),
            "linked_action_id": int(action["id"]),
        }
        chain_id = make_id("HAC2", identity)
        media_request_id = make_id("HAM2", identity)
        probe = probes[recording_id]
        clip_start = max(
            0.0, min(float(action["start"]), float(speech["start"])) - 2.0
        )
        anchor_end = max(float(action["end"]), float(speech["end"]))
        if h3_proposal is not None:
            anchor_end = max(anchor_end, float(h3_proposal["event"]["end"]))
        clip_end = min(
            float(probe["duration_sec"]),
            max(anchor_end + 2.0, float(speech["end"]) + RESPONSE_HORIZON_SEC),
        )
        media_end = round_time(clip_end - clip_start)
        text_interval = [
            round_time(float(speech["start"]) - clip_start),
            round_time(float(speech["end"]) - clip_start),
        ]
        h1_interval = [
            round_time(float(action["start"]) - clip_start),
            round_time(
                min(float(action["end"]), float(speech["end"])) - clip_start
            ),
        ]
        checkpoints = h4_checkpoints(text_interval[1], media_end)
        if len(checkpoints) < 3:
            raise ValueError(f"{chain_id}: admitted H4 lost structural prefixes")
        transcript = str(speech["attributes"]["Transcription"]).strip()
        h1_id = f"{chain_id}-H1"
        h2_id = f"{chain_id}-H2"
        h4_id = f"{chain_id}-H4"
        node_ids = [h1_id, h2_id, h4_id]

        h1 = {
            "schema_version": f"{SCHEMA}.event_question",
            "question_id": h1_id,
            "chain_id": chain_id,
            "family": "H1_FIXED_SEMANTIC_VISIBLE_EVENT",
            "claim_layer": "Entity_Event",
            "question": event_question(*h1_interval),
            "registered_interval_relative_sec": h1_interval,
            "answer": None,
            "options": [],
            "stage": "answer_free_not_gold",
        }
        events.append(h1)
        h3 = None
        if h3_proposal is not None:
            optional_h3_count += 1
            h3_event = h3_proposal["event"]
            h3_interval = [
                round_time(float(h3_event["start"]) - clip_start),
                round_time(float(h3_event["end"]) - clip_start),
            ]
            h3_id = f"{chain_id}-H3"
            node_ids.insert(2, h3_id)
            h3 = {
                "schema_version": f"{SCHEMA}.event_question",
                "question_id": h3_id,
                "chain_id": chain_id,
                "family": "H3_OPTIONAL_CORRECTION_ALIGNED_VISIBLE_EVENT",
                "claim_layer": "Entity_Event",
                "question": event_question(*h3_interval),
                "registered_interval_relative_sec": h3_interval,
                "answer": None,
                "options": [],
                "logical_role": (
                    "optional_text_specificity_diagnostic_not_admission_"
                    "gate_not_H4_parent"
                ),
                "stage": "answer_free_not_gold",
            }
            events.append(h3)
            control_prefix = round_time(
                max(text_interval[1], h3_interval[1])
            )
            h3_controls.append(
                {
                    "schema_version": f"{SCHEMA}.h3_natural_text_agreement",
                    "registration_id": f"{chain_id}-T_H3_NTA",
                    "chain_id": chain_id,
                    "semantic_question_id": h3_id,
                    "family": "H3_NATURAL_TEXT_AGREEMENT",
                    "visual_prefix_end_sec": control_prefix,
                    "registered_target_interval_relative_sec": h3_interval,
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
                    "same_decoded_visual_prefix": True,
                    "admission_dependency": False,
                    "activation_condition": (
                        "H3 passes blind visual review and adjudicated H3 "
                        "Event semantically agrees with the supplied natural "
                        "text; source labels cannot activate this control"
                    ),
                    "estimand": (
                        "Natural Text Agreement, reported separately from H1 "
                        "Instruction Substitution"
                    ),
                    "prohibited_interpretation": (
                        "not a response, fulfilment, recovery, or causal claim"
                    ),
                    "answer": None,
                    "options": [],
                    "stage": "conditional_registration_not_gold",
                }
            )

        h2_rows.append(
            {
                "schema_version": f"{SCHEMA}.proposition_review",
                "review_id": h2_id,
                "chain_id": chain_id,
                "family": "H2_SUPPLIED_LOCAL_PROPOSITION",
                "supplied_transcript": transcript,
                "transcript_provenance": (
                    "source annotation text supplied as text; not heard or "
                    "audio-verified from silent review media"
                ),
                "required_normal_fields": [
                    "canonical_local_proposition",
                    "canonical_referent",
                ],
                "interpretation_boundaries": [
                    "the transcript defines a query and is not visual proof",
                    "do not infer execution, causality, correctness, or recovery",
                ],
                "stage": "human_semantic_authoring_not_model_question",
            }
        )
        h1_pairs.append(
            {
                "schema_version": f"{SCHEMA}.h1_text_release_intervention",
                "intervention_id": f"{chain_id}-T_TEXT_RELEASE",
                "chain_id": chain_id,
                "semantic_question_id": h1_id,
                "family": "T_TEXT_RELEASE_INSTRUCTION_SUBSTITUTION",
                "visual_prefix_end_sec": text_interval[1],
                "registered_target_interval_relative_sec": h1_interval,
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
                "same_decoded_visual_prefix": True,
                "activation_condition": (
                    "adjudicated H1 Event and H2 proposition are semantically "
                    "distinct; source wrong-action labels cannot define gold"
                ),
                "answer": None,
                "options": [],
                "stage": "conditional_registration_not_gold",
            }
        )
        h4_rows.append(
            {
                "schema_version": f"{SCHEMA}.h4_time_indexed_plan",
                "plan_id": h4_id,
                "chain_id": chain_id,
                "family": "H4_TIME_INDEXED_LOCAL_STATE_OUTCOME",
                "claim_layer": "State_Outcome",
                "required_parent_reviews": [h2_id],
                "optional_H3_not_parent": (
                    h3["question_id"] if h3 is not None else None
                ),
                "transcript_release_relative_sec": text_interval[1],
                "transcript_fixed_available_in_every_arm": True,
                "applicability_choices": H4_APPLICABILITY,
                "canonical_observable_local_criterion_definition": (
                    "one short, visually testable local condition or behavior "
                    "that fixes the referent across cumulative prefixes"
                ),
                "checkpoints": checkpoints,
                "checkpoint_generation_rule": (
                    "H3-independent text release, four seconds after release, "
                    "and decoded media end"
                ),
                "streaming_structurally_available": True,
                "scope_boundary": (
                    "local proposition only; not an authoritative Contract, "
                    "causal claim, durable recovery, or whole-task result"
                ),
                "answer": None,
                "stage": "conditional_semantic_authoring_not_gold",
            }
        )

        reviewer = {
            "schema_version": f"{SCHEMA}.review_row",
            "chain_id": chain_id,
            "media_request_id": media_request_id,
            "H3_available": h3 is not None,
            "stage1_gate_fields": [
                "exact_media_renderable",
                "registered_intervals_aligned",
                "H1_visually_decidable",
            ]
            + (["H3_visually_decidable"] if h3 is not None else []),
            "stage2_gate_fields": [
                "transcript_self_contained",
                "transcript_referent_unique",
            ],
            "normal_required_fields": [
                "H1_visible_event_description",
                "H2_canonical_local_proposition",
                "H2_canonical_referent",
                "H4_applicability",
            ]
            + (["H3_visible_event_description"] if h3 is not None else []),
            "conditional_H4_fields": [
                "canonical_observable_local_criterion",
                "criterion_temporality",
                "status_at_each_registered_checkpoint",
                "transition_boundary_only_if_substantive_status_changes",
                "persistent_loss_only_if_established",
            ],
            "allowed_defect_codes": DEFECT_CODES,
            "review_scope": (
                "semantic authoring only; adjudication and a second exact-input "
                "gold audit are required before benchmark release"
            ),
        }
        reviewer["review_spec_sha256"] = sha256_bytes(
            canonical_json(reviewer).encode("utf-8")
        )
        reviewer_rows.append(reviewer)
        chain = {
            "schema_version": f"{SCHEMA}.chain",
            "chain_id": chain_id,
            "chain_index": chain_index,
            "stage": "source_assisted_semantic_authoring_not_gold",
            "media_request_id": media_request_id,
            "nodes": node_ids,
            "required_nodes": [h1_id, h2_id, h4_id],
            "optional_nodes": (
                [h3["question_id"]] if h3 is not None else []
            ),
            "H3_available": h3 is not None,
            "H3_admission_dependency": False,
            "semantic_edges": [
                {"from": h2_id, "to": h4_id, "type": "query_defines"}
            ]
            + (
                [
                    {
                        "from": h3["question_id"],
                        "to": h4_id,
                        "type": "none_optional_diagnostic",
                    }
                ]
                if h3 is not None
                else []
            ),
            "evaluation_components": [
                f"{chain_id}-T_TEXT_RELEASE",
                h4_id,
            ]
            + ([f"{chain_id}-T_H3_NTA"] if h3 is not None else []),
            "exact_input_sha256": None,
            "review_spec_sha256": reviewer["review_spec_sha256"],
        }
        chains.append(chain)

        source_path = media_paths[recording_id]
        source_relpath = source_path.relative_to(ROOT).as_posix()
        media_requests.append(
            {
                "schema_version": f"{SCHEMA}.media_request",
                "media_request_id": media_request_id,
                "chain_id": chain_id,
                "source_media_relative_path": source_relpath,
                "requested_source_interval_sec": [
                    round_time(clip_start),
                    round_time(clip_end),
                ],
                "requested_duration_sec": media_end,
                "output_relative_path": f"media/chain_{chain_index:03d}.mp4",
                "audio_policy": "strip or verify absent; input is silent RGB",
                "status": "pending_or_reuse_verified_exact_derivative",
                "output_sha256": None,
            }
        )
        source_media_rows.append(
            {
                "schema_version": f"{SCHEMA}.source_media",
                "chain_id": chain_id,
                "recording_id": recording_id,
                "relative_path": source_relpath,
                **probe,
                "full_source_sha256": None,
                "hash_policy": (
                    "source file not copied; exact derivative must record "
                    "source and derivative provenance"
                ),
            }
        )
        organizer_rows.append(
            {
                "schema_version": f"{SCHEMA}.organizer",
                "chain_id": chain_id,
                "recording_id": recording_id,
                "split": row["split"],
                "task_type": row["task_type"],
                "automatic_text_gate": row["source_text_gate"],
                "source_linked_event": {
                    "event_id": int(action["id"]),
                    "interval_sec": [
                        float(action["start"]),
                        float(action["end"]),
                    ],
                    "source_action_proposal": {
                        key: action["attributes"].get(key)
                        for key in (
                            "Verb",
                            "Adjective",
                            "Noun",
                            "adverbial",
                        )
                    },
                    "source_correctness": action["attributes"].get(
                        "Action Correctness"
                    ),
                },
                "source_text_event": {
                    "event_id": int(speech["id"]),
                    "interval_sec": [
                        float(speech["start"]),
                        float(speech["end"]),
                    ],
                    "transcription": transcript,
                    "audio_verified": False,
                },
                "optional_H3_source_proposal": (
                    {
                        "event_id": int(h3_proposal["event"]["id"]),
                        "interval_sec": [
                            float(h3_proposal["event"]["start"]),
                            float(h3_proposal["event"]["end"]),
                        ],
                        "temporal_relation_to_text": h3_proposal[
                            "temporal_relation_to_text"
                        ],
                        "heuristic_score": int(h3_proposal["score"]),
                    }
                    if h3_proposal is not None
                    else None
                ),
                "H3_used_for_admission": False,
                "restricted": True,
                "prohibited_export": (
                    "do not give source proposals to reviewers or models"
                ),
                "all_source_fields_are_proposals_not_visual_gold": True,
            }
        )

    write_jsonl(output / "candidate_chains.jsonl", chains)
    write_jsonl(
        output / "event_questions.jsonl",
        sorted(events, key=lambda row: row["question_id"]),
    )
    write_jsonl(output / "proposition_review_queue.jsonl", h2_rows)
    write_jsonl(
        output / "h1_text_release_intervention_queue.jsonl", h1_pairs
    )
    write_jsonl(
        output / "h3_natural_text_agreement_registration_queue.jsonl",
        h3_controls,
    )
    write_jsonl(output / "h4_time_indexed_streaming_queue.jsonl", h4_rows)
    write_jsonl(output / "reviewer_manifest.jsonl", reviewer_rows)
    write_jsonl(output / "organizer_source_map.jsonl", organizer_rows)
    write_jsonl(output / "media_requests.jsonl", media_requests)
    write_jsonl(output / "source_media_manifest.jsonl", source_media_rows)

    source_supply = {
        "strict_single_target_correction_bundles": len(bundles),
        "automatic_self_contained_non_deictic_text_gate_bundles": len(
            text_pool
        ),
        "automatic_text_gate_distinct_recordings": len(
            {str(row["recording_id"]) for row in text_pool}
        ),
        "structurally_admissible_bundles_before_recording_dedup": len(
            structural_pool
        ),
        "recording_disjoint_structural_supply": unique_recording_supply,
        "admitted_main_chains": len(chains),
        "optional_H3_diagnostic_chains": optional_h3_count,
        "structural_rejections": dict(sorted(rejection_counts.items())),
    }
    audit = {
        "schema_version": f"{SCHEMA}.audit",
        "status": "media_free_semantic_authoring_queue_not_gold",
        "source_supply": source_supply,
        "counts": {
            "main_chains": len(chains),
            "H1": len(chains),
            "H2": len(h2_rows),
            "H4": len(h4_rows),
            "H4_checkpoints": sum(
                len(row["checkpoints"]) for row in h4_rows
            ),
            "optional_H3": optional_h3_count,
            "conditional_H3_NTA_registrations": len(h3_controls),
            "H1_text_release_registrations": len(h1_pairs),
            "generated_answers": 0,
        },
        "selection_contract": {
            "automatic_text_gate": True,
            "H1_nonempty_before_text_release": True,
            "H4_three_distinct_cumulative_prefixes_without_H3": True,
            "one_chain_per_recording": True,
            "H3_never_used_for_admission": True,
            "selection_size_equals_recording_disjoint_structural_supply": True,
        },
        "semantic_contract": {
            "required_chain": ["H1", "H2", "H4"],
            "H3_optional_diagnostic": True,
            "H3_not_H4_parent": True,
            "H3_NTA_requires_human_agreement_adjudication": True,
            "H1_instruction_substitution_separate_from_H3_NTA": True,
            "persistent_transient_not_definable_tracks": True,
            "transient_prior_support_may_enter_endpoint_uncertainty": True,
            "transient_prior_support_cannot_return_to_unsupported_status": True,
            "semantic_authoring_precedes_adjudication_and_exact_input_gold_audit": True,
        },
    }
    write_json(output / "audit_report.json", audit)
    write_json(
        output / "source_manifest.json",
        {
            "schema_version": f"{SCHEMA}.source_manifest",
            "dataset_id": "holoassist",
            "annotation": {
                "relative_path": annotation_path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(annotation_path),
                "records": len(annotations),
            },
            "splits": {
                "relative_path": split_path.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(split_path),
            },
            "source_audit": {
                "relative_path": SOURCE_AUDIT.relative_to(ROOT).as_posix(),
                "sha256": sha256_file(SOURCE_AUDIT),
            },
            "generator": {
                "relative_path": Path(__file__).relative_to(ROOT).as_posix(),
                "sha256": sha256_file(Path(__file__)),
            },
        },
    )
    write_json(
        output / "build_manifest.json",
        {
            "schema_version": f"{SCHEMA}.build_manifest",
            "stage": "media_free_semantic_authoring_not_gold",
            "source_supply": source_supply,
            "files": [
                "candidate_chains.jsonl",
                "event_questions.jsonl",
                "proposition_review_queue.jsonl",
                "h1_text_release_intervention_queue.jsonl",
                "h3_natural_text_agreement_registration_queue.jsonl",
                "h4_time_indexed_streaming_queue.jsonl",
                "reviewer_manifest.jsonl",
                "organizer_source_map.jsonl",
                "media_requests.jsonl",
                "source_media_manifest.jsonl",
            ],
        },
    )
    (output / "LICENSE_AND_PROVENANCE.md").write_text(
        "# License and provenance\n\n"
        "HoloAssist is distributed under CDLA-Permissive-2.0. This Stage-A "
        "queue contains metadata only and no copied media. Reviewer media "
        "packages must include the license text and exact derivative "
        "provenance.\n",
        encoding="utf-8",
        newline="\n",
    )
    (output / "README.md").write_text(
        "# HoloAssist H3-independent Stage A v0.5\n\n"
        "This media-free queue admits every recording-disjoint chain that "
        "passes the conservative natural-text gate, has a non-empty H1 "
        "interval, and supports three H3-independent cumulative H4 prefixes. "
        "H3 is an optional Event diagnostic and never affects admission or "
        "parents H4. H3 Natural Text Agreement is registered only "
        "conditionally and remains separate from H1 Instruction "
        "Substitution.\n\n"
        "All rows are semantic-authoring inputs, not answers or gold. Dual "
        "authoring must be adjudicated, frozen, and followed by a second "
        "exact-input double audit before benchmark release.\n",
        encoding="utf-8",
        newline="\n",
    )
    write_checksums(output)
    return {
        "output": str(output),
        **source_supply,
        "H4_checkpoints": sum(len(row["checkpoints"]) for row in h4_rows),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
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

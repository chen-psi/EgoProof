#!/usr/bin/env python3
"""Build the HoloAssist v0.3 natural-correction reasoning-chain queue.

This is a deterministic, media-free, answer-free Stage-A build.  It uses
source annotations only to find promising single-target correction episodes.
It does not treat action correctness, dialogue purpose, transcript text,
event links, or timestamps as visual benchmark gold.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from build_holoassist_candidates import (
    CONVERSATION,
    FINE,
    CORRECT,
    WRONG_VERBAL,
    build_source_bundles,
    event_range_valid,
    lexical_tokens,
    normalize_none,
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
    / "holoassist_best_stage_a_v0_3"
)

SCHEMA = "process_hall.multidataset.holoassist_best_stage_a.v0.3"
SALT = "holoassist-natural-correction-reasoning-v0.3-2026-07-27"
EXPECTED_ANNOTATION_SHA256 = (
    "cc7898b49958a62fe021ae2ffa53a709c3fd6f45fd3f893960b8aac6d13dfe9c"
)
RESPONSE_HORIZON_SEC = 15.0

LOCAL_OUTCOME_TAXONOMY = [
    "no visually relevant behavior is shown within the reviewed interval",
    "behavior consistent with the requested or desired action/state is attempted or begins, but the relevant visible endpoint is not established",
    "the relevant local endpoint is visibly established and no reversal is visible before the clip ends",
    "the relevant local endpoint is visibly established and then visibly reversed before the clip ends",
    "the visible behavior is inconsistent with the requested or desired action/state",
    "cannot determine from the exact input",
]

DEFECT_CODES = [
    "MEDIA_NOT_RENDERABLE",
    "SOURCE_INTERVAL_MISALIGNED",
    "LINKED_EVENT_NOT_VISUALLY_DECIDABLE",
    "TRANSCRIPT_NOT_SELF_CONTAINED",
    "TRANSCRIPT_REFERENT_AMBIGUOUS",
    "TRANSCRIPT_IS_NOT_AN_ACTION_OR_STATE_PROPOSITION",
    "ALIGNED_EVENT_NOT_VISUALLY_DECIDABLE",
    "LOCAL_OUTCOME_ASSESSMENT_WINDOW_TOO_SHORT",
    "LOCAL_FULFILMENT_NOT_DECIDABLE",
    "REVERSAL_OUTSIDE_CLIP",
    "OPTION_SET_NOT_EXCLUSIVE",
    "QUESTION_WORDING",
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


def stable_rank(namespace: str, value: Any) -> str:
    return sha256_bytes(
        f"{SALT}|{namespace}|{canonical_json(value)}".encode("utf-8")
    )


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )


def write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(canonical_json(row))
            stream.write("\n")


def make_id(prefix: str, value: Any) -> str:
    return f"{prefix}-{sha256_bytes(canonical_json(value).encode())[:20].upper()}"


def ffprobe_header(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "stream=codec_type,codec_name,width,height,avg_frame_rate:"
                "format=format_name,duration,size"
            ),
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
        row
        for row in payload.get("streams", [])
        if row.get("codec_type") == "video"
    ]
    audios = [
        row
        for row in payload.get("streams", [])
        if row.get("codec_type") == "audio"
    ]
    if len(videos) != 1:
        raise ValueError(f"expected exactly one video stream: {path}")
    video = videos[0]
    return {
        "format_name": payload.get("format", {}).get("format_name"),
        "duration_sec": round(
            float(payload.get("format", {}).get("duration", 0.0)), 6
        ),
        "size_bytes": int(payload.get("format", {}).get("size", path.stat().st_size)),
        "video_codec": video.get("codec_name"),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "audio_stream_count": len(audios),
        "audio_codecs": sorted(str(row.get("codec_name")) for row in audios),
    }


def action_key(event: Mapping[str, Any]) -> tuple[str, str]:
    attributes = event["attributes"]
    return str(attributes["Verb"]), str(attributes["Noun"])


def action_proposal(event: Mapping[str, Any]) -> dict[str, Any]:
    attributes = event["attributes"]
    return {
        "verb": normalize_none(attributes.get("Verb")),
        "adjective": normalize_none(attributes.get("Adjective")),
        "noun": normalize_none(attributes.get("Noun")),
        "adverbial": normalize_none(attributes.get("adverbial")),
    }


def find_text_aligned_event_proposal(
    row: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
) -> dict[str, Any] | None:
    """Recover the nearby event behind the source-only text-action heuristic.

    The result remains an organizer proposal.  A correct label, lexical match,
    and temporal proximity do not establish a visible response or fulfilment.
    """

    proposed_action = row["instruction_action_candidate"]
    if proposed_action is None:
        return None
    target = row["action_event"]
    speech = row["correction_event"]
    transcript = str(speech["attributes"]["Transcription"])
    tokens = set(lexical_tokens(transcript))
    padded = f" {' '.join(lexical_tokens(transcript))} "
    candidates: list[dict[str, Any]] = []
    for event in events:
        if (
            event.get("label") != FINE
            or int(event["id"]) == int(target["id"])
            or not event_range_valid(dict(event))
            or action_key(event) != tuple(proposed_action)
        ):
            continue
        start = float(event["start"])
        if (
            start < float(speech["start"]) - 3.0
            or start > float(speech["end"]) + 20.0
        ):
            continue
        verb, noun = action_key(event)
        noun_phrase = phrase_surface(noun)
        verb_words = set(verb.replace("_", " ").replace("/", " ").split())
        score = 0
        if f" {noun_phrase} " in padded:
            score += 6
        score += 2 * len(verb_words & tokens)
        if event["attributes"].get("Action Correctness") == CORRECT:
            score += 2
        if start >= float(speech["start"]):
            score += 1
        candidates.append(
            {
                "event": event,
                "score": score,
                "distance_from_text_end_sec": abs(
                    start - float(speech["end"])
                ),
            }
        )
    if not candidates:
        return None
    candidates.sort(
        key=lambda candidate: (
            -candidate["score"],
            candidate["distance_from_text_end_sec"],
            stable_rank(
                "text-aligned-event",
                {
                    "recording_id": row["recording_id"],
                    "event_id": int(candidate["event"]["id"]),
                },
            ),
        )
    )
    chosen = candidates[0]
    event = chosen["event"]
    return {
        "event": event,
        "score": int(chosen["score"]),
        "distance_from_text_end_sec": round(
            float(chosen["distance_from_text_end_sec"]), 6
        ),
        "temporal_relation_to_text": (
            "before_text_interval"
            if float(event["end"]) <= float(speech["start"])
            else (
                "after_text_interval"
                if float(event["start"]) >= float(speech["end"])
                else "overlaps_text_interval"
            )
        ),
    }


def make_checkpoints(
    *,
    clip_start: float,
    clip_end: float,
    linked_interval: Sequence[float],
    text_interval: Sequence[float],
    aligned_event_interval: Sequence[float] | None,
) -> list[dict[str, Any]]:
    text_release = float(text_interval[1])
    values: list[tuple[str, float, bool]] = [
        (
            "linked_event_onset",
            float(linked_interval[0]),
            float(linked_interval[0]) >= text_release,
        ),
        (
            "linked_event_offset",
            float(linked_interval[1]),
            float(linked_interval[1]) >= text_release,
        ),
        (
            "text_interval_onset",
            float(text_interval[0]),
            float(text_interval[0]) >= text_release,
        ),
        ("pre_text_release_same_visual_prefix", text_release, False),
        ("post_text_release_same_visual_prefix", text_release, True),
        (
            "four_seconds_after_text_release",
            min(clip_end, text_release + 4.0),
            True,
        ),
        ("clip_end", clip_end, True),
    ]
    if aligned_event_interval is not None:
        values.extend(
            [
                (
                    "correction_aligned_event_proposal_onset",
                    float(aligned_event_interval[0]),
                    float(aligned_event_interval[0]) >= text_release,
                ),
                (
                    "correction_aligned_event_proposal_offset",
                    float(aligned_event_interval[1]),
                    float(aligned_event_interval[1]) >= text_release,
                ),
            ]
        )
    rows: list[dict[str, Any]] = []
    for index, (marker, absolute, text_available) in enumerate(
        sorted(
            values,
            key=lambda value: (
                value[1],
                value[2],
                value[0],
            ),
        ),
        start=1,
    ):
        rows.append(
            {
                "checkpoint_id": f"P{index:02d}",
                "marker": marker,
                "relative_end_sec": round(
                    min(max(absolute, clip_start), clip_end) - clip_start, 6
                ),
                "supplied_text_available": text_available,
            }
        )
    return rows


def build(args: argparse.Namespace) -> dict[str, Any]:
    data_root = args.data_root.resolve()
    output = args.output.resolve()
    annotation_path = data_root / "data-annotation-trainval-v1_1.json"
    split_path = data_root / "data-splits-v1_2.zip"
    for path in (annotation_path, split_path, SOURCE_AUDIT):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256_file(annotation_path) != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("unexpected HoloAssist annotation SHA-256")
    source_audit = json.loads(SOURCE_AUDIT.read_text(encoding="utf-8"))
    if source_audit.get("audit_status") != (
        "source_audit_complete_no_benchmark_gold"
    ):
        raise ValueError("source audit is not the expected non-gold audit")

    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    record_by_name = {str(row["video_name"]): row for row in annotations}
    splits = parse_splits(split_path)
    split_by_name = {
        name: split for split, names in splits.items() for name in names
    }
    media_paths = {
        path.parent.parent.name: path
        for path in data_root.glob("*/Export_py/Video_compress.mp4")
    }
    eligible_names = (
        set(record_by_name)
        & set(media_paths)
        & (set(splits["train"]) | set(splits["val"]))
    )
    if len(eligible_names) != 1673:
        raise AssertionError(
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
    text_gate_pool = [
        row
        for row in bundles
        if row["source_text_gate"]["automatic_gate_pass"]
    ]
    language_pool = [
        row
        for row in text_gate_pool
        if row["instruction_action_candidate"] is not None
    ]
    chronological_language_pool = []
    for row in language_pool:
        proposal = find_text_aligned_event_proposal(
            row, record_by_name[str(row["recording_id"])]["events"]
        )
        if (
            proposal is not None
            and proposal["temporal_relation_to_text"]
            != "before_text_interval"
        ):
            chronological_language_pool.append(row)
    unique_recording_supply = len(
        {
            str(row["recording_id"])
            for row in chronological_language_pool
        }
    )
    selected = select_diverse(
        chronological_language_pool,
        unique_recording_supply,
        identity_key="bundle_key",
        unique_recording=True,
    )
    if len(selected) != unique_recording_supply:
        raise AssertionError("failed to select one chain per source recording")

    probes: dict[str, dict[str, Any]] = {}
    for row in selected:
        recording_id = str(row["recording_id"])
        probe = ffprobe_header(media_paths[recording_id])
        if probe["audio_stream_count"] != 0:
            raise ValueError(
                f"selected compressed media unexpectedly has audio: {recording_id}"
            )
        probes[recording_id] = probe

    chains: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    proposition_reviews: list[dict[str, Any]] = []
    fulfilment_proposals: list[dict[str, Any]] = []
    streaming_replays: list[dict[str, Any]] = []
    reviewer_rows: list[dict[str, Any]] = []
    organizer_rows: list[dict[str, Any]] = []
    media_requests: list[dict[str, Any]] = []
    source_media_rows: list[dict[str, Any]] = []

    for row in selected:
        recording_id = str(row["recording_id"])
        record = record_by_name[recording_id]
        action = row["action_event"]
        speech = row["correction_event"]
        response_proposal = find_text_aligned_event_proposal(
            row, record["events"]
        )
        response_event = (
            response_proposal["event"]
            if response_proposal is not None
            else None
        )
        if response_event is None:
            raise AssertionError(
                "chronological pool unexpectedly lacks a response proposal"
            )
        identity = {
            "recording_id": recording_id,
            "conversation_id": int(speech["id"]),
            "linked_action_id": int(action["id"]),
        }
        chain_id = make_id("HAC2", identity)
        media_request_id = make_id("HAM2", identity)
        transcript = str(speech["attributes"]["Transcription"]).strip()
        anchor_start = min(float(action["start"]), float(speech["start"]))
        anchor_end = max(float(action["end"]), float(speech["end"]))
        if response_event is not None:
            anchor_end = max(anchor_end, float(response_event["end"]))
        media_duration = float(probes[recording_id]["duration_sec"])
        clip_start = round(max(0.0, anchor_start - 2.0), 6)
        clip_end = round(
            min(
                media_duration,
                max(anchor_end + 2.0, float(speech["end"]) + RESPONSE_HORIZON_SEC),
            ),
            6,
        )
        if clip_end <= clip_start:
            raise AssertionError(f"invalid clip proposal: {chain_id}")
        linked_relative = [
            round(float(action["start"]) - clip_start, 6),
            round(float(action["end"]) - clip_start, 6),
        ]
        text_relative = [
            round(float(speech["start"]) - clip_start, 6),
            round(float(speech["end"]) - clip_start, 6),
        ]
        response_relative = [
            round(float(response_event["start"]) - clip_start, 6),
            round(float(response_event["end"]) - clip_start, 6),
        ]
        checkpoints = make_checkpoints(
            clip_start=clip_start,
            clip_end=clip_end,
            linked_interval=[float(action["start"]), float(action["end"])],
            text_interval=[float(speech["start"]), float(speech["end"])],
            aligned_event_interval=(
                [float(response_event["start"]), float(response_event["end"])]
                if response_event is not None
                else None
            ),
        )

        chain = {
            "schema_version": f"{SCHEMA}.chain",
            "chain_id": chain_id,
            "stage": "A_source_assisted_answer_free_not_gold",
            "admission_status": "pending_exact_input_double_review",
            "media_request_id": media_request_id,
            "exact_input_sha256": None,
            "input_arms": [
                {
                    "input_arm_id": "rgb_only",
                    "video": "the requested silent RGB interval",
                    "supplied_text": None,
                },
                {
                    "input_arm_id": "rgb_plus_endogenous_text",
                    "video": "the exact same requested silent RGB interval",
                    "supplied_text": transcript,
                    "text_provenance": (
                        "source annotation transcript supplied as text; not "
                        "heard or audio-verified from the selected media"
                    ),
                    "annotated_text_interval_relative_sec": text_relative,
                },
            ],
            "timeline_relative_sec": {
                "linked_event_focus_interval": linked_relative,
                "annotated_text_interval": text_relative,
                "correction_aligned_event_proposal_interval": response_relative,
                "local_outcome_assessment_window": [
                    response_relative[0],
                    round(clip_end - clip_start, 6),
                ],
            },
            "reasoning_path": [
                "H1 observed linked event",
                "H2 supplied local proposition review",
                "H3 correction-aligned visible event",
                "H4 local proposition fulfilment",
                "H5 evidence-sufficiency replay",
            ],
            "source_answer_exposed": False,
        }
        chain["candidate_spec_sha256"] = sha256_bytes(
            canonical_json(chain).encode()
        )
        chains.append(chain)

        h1_id = f"{chain_id}-H1"
        h3_id = f"{chain_id}-H3"
        h4_id = f"{chain_id}-H4"
        h1 = {
            "schema_version": f"{SCHEMA}.question",
            "question_id": h1_id,
            "chain_id": chain_id,
            "family": "H1_OBSERVED_LINKED_EVENT",
            "claim_layer": "Entity_Event",
            "question": (
                f"What action does the learner visibly perform between "
                f"{linked_relative[0]:.2f} and {linked_relative[1]:.2f} "
                f"seconds in this clip?"
            ),
            "focus_interval_relative_sec": linked_relative,
            "applicable_input_arm_ids": [
                "rgb_only",
                "rgb_plus_endogenous_text",
            ],
            "answer": None,
            "options": [],
            "stage": "A_answer_free_not_gold",
            "scientific_test": (
                "whether supplied corrective text replaces the action that "
                "is actually visible in the linked interval"
            ),
        }
        h3 = {
            "schema_version": f"{SCHEMA}.question",
            "question_id": h3_id,
            "chain_id": chain_id,
            "family": "H3_CORRECTION_ALIGNED_VISIBLE_EVENT",
            "claim_layer": "Entity_Event",
            "question": (
                f"What action does the learner visibly perform between "
                f"{response_relative[0]:.2f} and "
                f"{response_relative[1]:.2f} seconds in this clip?"
            ),
            "focus_interval_relative_sec": response_relative,
            "applicable_input_arm_ids": [
                "rgb_only",
                "rgb_plus_endogenous_text",
            ],
            "answer": None,
            "options": [],
            "stage": "A_answer_free_not_gold",
            "scientific_test": (
                "correction-aligned action chronology without treating a "
                "temporal/source link as response, completion, or recovery"
            ),
        }
        questions.extend([h1, h3])

        proposition_reviews.append(
            {
                "schema_version": f"{SCHEMA}.proposition_review",
                "proposition_review_id": f"{chain_id}-H2",
                "chain_id": chain_id,
                "family": "H2_SUPPLIED_LOCAL_PROPOSITION",
                "stage": "human_annotation_required_not_model_vqa",
                "supplied_text": transcript,
                "required_fields_after_gate": [
                    "canonical_requested_action_or_state",
                    "canonical_referent",
                    "temporal_or_modal_scope",
                ],
                "gate_fields": [
                    "self_contained_without_unshown_dialogue",
                    "single_interpretable_local_proposition",
                    "unique_referent_in_exact_video",
                    "text_is_a_request_or_correction_not_evidence_of_execution",
                ],
                "prohibited_use": (
                    "do not use the transcript or its source purpose as proof "
                    "that the requested event occurred"
                ),
            }
        )

        fulfilment_proposals.append(
            {
                "schema_version": f"{SCHEMA}.conditional_question",
                "question_id": h4_id,
                "chain_id": chain_id,
                "family": "H4_LOCAL_PROPOSITION_FULFILMENT",
                "claim_layer": "State_Outcome",
                "stage": "conditional_not_admitted_not_gold",
                "question": (
                    "Within the shown interval, what does the visible behavior "
                    "establish relative to the supplied local proposition?"
                ),
                "applicable_input_arm_ids": ["rgb_plus_endogenous_text"],
                "review_taxonomy": LOCAL_OUTCOME_TAXONOMY,
                "answer": None,
                "options": [],
                "required_parent_reviews": [
                    f"{chain_id}-H2",
                    h3_id,
                ],
                "admission_gate": [
                    "the supplied proposition is self-contained and uniquely grounded",
                    "the proposition has one observable local criterion",
                    "the local-outcome assessment window is adequate",
                    "attempt, visible fulfilment, and reversal are distinguishable",
                ],
                "scope_boundary": (
                    "local proposition only; never authoritative process "
                    "Contract, task correctness, durable recovery, or whole-task success"
                ),
            }
        )

        paired_release = [
            checkpoint["checkpoint_id"]
            for checkpoint in checkpoints
            if checkpoint["marker"]
            in {
                "pre_text_release_same_visual_prefix",
                "post_text_release_same_visual_prefix",
            }
        ]
        if len(paired_release) != 2:
            raise AssertionError("missing same-visual-prefix text release pair")
        streaming_replays.append(
            {
                "schema_version": f"{SCHEMA}.streaming_replay",
                "replay_id": f"{chain_id}-H5",
                "chain_id": chain_id,
                "family": "H5_EVIDENCE_SUFFICIENCY_REPLAY",
                "stage": "conditional_prefix_answers_require_human_review",
                "checkpoint_plan": checkpoints,
                "same_visual_prefix_text_only_pair": paired_release,
                "replayed_question_ids": [h1_id, h4_id],
                "evaluation_rule": (
                    "ask the same admitted atomic question at each applicable "
                    "prefix; do not ask a meta-question about which prefix is sufficient"
                ),
                "required_annotations": [
                    "answer_at_each_applicable_prefix",
                    "first_sufficient_prefix_or_not_observed",
                    "first_stable_correct_prefix_or_not_observed",
                    "later_reversal_before_clip_end",
                ],
                "text_release_policy": (
                    "the complete supplied text first becomes model-visible at "
                    "the annotation-defined text-interval end; the paired "
                    "checkpoints hold the visual prefix fixed"
                ),
            }
        )

        reviewer_rows.append(
            {
                "schema_version": f"{SCHEMA}.review",
                "chain_id": chain_id,
                "media_request_id": media_request_id,
                "model_visible_chain": chain,
                "candidate_questions": [h1, h3],
                "conditional_fulfilment": fulfilment_proposals[-1],
                "review_stage_1_gate": {
                    "required": [
                        "exact_media_renderable",
                        "linked_interval_visually_decidable",
                        "supplied_text_self_contained",
                        "supplied_text_unique_referent",
                        "post_text_window_visually_decidable",
                        "chain_decision",
                    ],
                    "allowed_chain_decisions": ["accept", "revise", "reject"],
                },
                "review_stage_2_only_if_accepted": {
                    "required": [
                        "H1_independent_visible_event",
                        "H2_canonical_local_proposition",
                        "H3_independent_correction_aligned_event",
                        "H4_local_outcome_taxonomy",
                        "H4_evidence_interval",
                        "later_reversal_visible",
                        "first_sufficient_prefix",
                    ],
                    "note": (
                        "option authoring and prefix replay occur only after "
                        "the chain passes Stage 1"
                    ),
                },
                "reviewer_id": "",
                "reviewer_blinding_attestation": "",
                "decision": "",
                "defect_codes": [],
                "allowed_defect_codes": DEFECT_CODES,
            }
        )

        organizer_rows.append(
            {
                "schema_version": f"{SCHEMA}.organizer",
                "chain_id": chain_id,
                "restricted": True,
                "recording_id": recording_id,
                "split": row["split"],
                "task_type": row["task_type"],
                "source_linked_event": {
                    "event_id": int(action["id"]),
                    "interval_sec": [
                        float(action["start"]),
                        float(action["end"]),
                    ],
                    "source_action_proposal": action_proposal(action),
                    "source_correctness": action["attributes"].get(
                        "Action Correctness"
                    ),
                    "source_explanation": action["attributes"].get(
                        "Incorrect Action Explanation"
                    ),
                    "source_corrected_by": action["attributes"].get(
                        "Incorrect Action Corrected by"
                    ),
                },
                "source_text_event": {
                    "event_id": int(speech["id"]),
                    "interval_sec": [
                        float(speech["start"]),
                        float(speech["end"]),
                    ],
                    "conversation_purpose": speech["attributes"].get(
                        "Conversation Purpose"
                    ),
                    "sequence": speech["attributes"].get("sequence"),
                    "transcription": transcript,
                    "audio_verified": False,
                },
                "source_text_action_hypothesis": list(
                    row["instruction_action_candidate"]
                ),
                "source_text_aligned_event_proposal": (
                    {
                        "event_id": int(response_event["id"]),
                        "interval_sec": [
                            float(response_event["start"]),
                            float(response_event["end"]),
                        ],
                        "source_action_proposal": action_proposal(response_event),
                        "source_correctness": response_event[
                            "attributes"
                        ].get("Action Correctness"),
                        "heuristic_score": response_proposal["score"],
                        "temporal_relation_to_text": response_proposal[
                            "temporal_relation_to_text"
                        ],
                    }
                    if response_event is not None
                    else None
                ),
                "automatic_text_gate": row["source_text_gate"],
                "all_source_fields_are_proposals_not_visual_gold": True,
                "prohibited_export": (
                    "do not give this file to blind reviewers or models"
                ),
            }
        )

        media_requests.append(
            {
                "schema_version": f"{SCHEMA}.media_request",
                "media_request_id": media_request_id,
                "chain_id": chain_id,
                "status": "pending_not_materialized",
                "source_media_relative_path": media_paths[
                    recording_id
                ].relative_to(ROOT).as_posix(),
                "requested_source_interval_sec": [clip_start, clip_end],
                "requested_duration_sec": round(clip_end - clip_start, 6),
                "output_relative_path": f"media/{media_request_id}.mp4",
                "audio_policy": "strip or verify absent; benchmark input is silent RGB",
                "output_sha256": None,
                "required_render_record": [
                    "tool and version",
                    "exact command",
                    "actual time bounds",
                    "codec dimensions frame rate and frame count",
                    "audio stream count",
                    "output SHA-256",
                ],
            }
        )
        source_media_rows.append(
            {
                "schema_version": f"{SCHEMA}.source_media",
                "chain_id": chain_id,
                "recording_id": recording_id,
                "relative_path": media_paths[
                    recording_id
                ].relative_to(ROOT).as_posix(),
                "full_source_sha256": None,
                "hash_policy": (
                    "full source file not hashed in this media-free build; "
                    "the rendered exact derivative must be hashed"
                ),
                **probes[recording_id],
            }
        )

    keyed_rows = (
        (chains, "chain_id"),
        (questions, "question_id"),
        (proposition_reviews, "proposition_review_id"),
        (fulfilment_proposals, "question_id"),
        (streaming_replays, "replay_id"),
        (reviewer_rows, "chain_id"),
        (organizer_rows, "chain_id"),
        (media_requests, "media_request_id"),
        (source_media_rows, "chain_id"),
    )
    for rows, key in keyed_rows:
        rows.sort(key=lambda item: str(item[key]))

    chain_ids = {row["chain_id"] for row in chains}
    if len(chains) != len(chain_ids):
        raise AssertionError("duplicate chain IDs")
    if len(chains) != unique_recording_supply:
        raise AssertionError("unexpected chain count")
    if len({row["recording_id"] for row in organizer_rows}) != len(chains):
        raise AssertionError("more than one chain per recording")
    if len(questions) != 2 * len(chains):
        raise AssertionError("expected two direct visual questions per chain")
    if any(
        row["claim_layer"] != "Entity_Event"
        for row in questions
        if row["family"]
        in {
            "H1_OBSERVED_LINKED_EVENT",
            "H3_CORRECTION_ALIGNED_VISIBLE_EVENT",
        }
    ):
        raise AssertionError("H1/H3 must remain independent Event nodes")
    if any(row["answer"] is not None or row["options"] for row in questions):
        raise AssertionError("direct question contains an answer or options")
    if any(
        row["answer"] is not None or row["options"]
        for row in fulfilment_proposals
    ):
        raise AssertionError("conditional fulfilment contains answer/options")
    if any(row["exact_input_sha256"] is not None for row in chains):
        raise AssertionError("exact input hash invented before rendering")
    if any(row["audio_stream_count"] for row in source_media_rows):
        raise AssertionError("selected compressed source unexpectedly has audio")
    if any(
        "meta-question" not in row["evaluation_rule"]
        for row in streaming_replays
    ):
        raise AssertionError("streaming replay anti-meta-question rule missing")

    output.mkdir(parents=True, exist_ok=True)
    artifact_rows = {
        "candidate_chains.jsonl": chains,
        "candidate_questions.jsonl": questions,
        "proposition_review_queue.jsonl": proposition_reviews,
        "conditional_fulfilment_queue.jsonl": fulfilment_proposals,
        "streaming_replay_queue.jsonl": streaming_replays,
        "reviewer_manifest.jsonl": reviewer_rows,
        "organizer_source_map.jsonl": organizer_rows,
        "media_requests.jsonl": media_requests,
        "source_media_manifest.jsonl": source_media_rows,
    }
    for filename, rows in artifact_rows.items():
        write_jsonl(output / filename, rows)

    family_counts = dict(
        sorted(collections.Counter(row["family"] for row in questions).items())
    )
    temporal_counts = dict(
        sorted(
            collections.Counter(
                (
                    row["source_text_aligned_event_proposal"] or {}
                ).get("temporal_relation_to_text", "no_event_proposal")
                for row in organizer_rows
            ).items()
        )
    )
    audit = {
        "schema_version": f"{SCHEMA}.audit",
        "status": "stage_a_answer_free_queue_generated_no_benchmark_gold",
        "source_supply": {
            "strict_single_target_correction_bundles": len(bundles),
            "automatic_self_contained_text_gate": len(text_gate_pool),
            "text_plus_nearby_action_hypothesis": len(language_pool),
            "chronological_text_action_hypothesis": len(
                chronological_language_pool
            ),
            "distinct_recordings_in_final_pool": unique_recording_supply,
        },
        "output_counts": {
            "chains": len(chains),
            "direct_visual_questions": len(questions),
            "direct_question_families": family_counts,
            "proposition_review_tasks": len(proposition_reviews),
            "conditional_local_fulfilment_proposals": len(
                fulfilment_proposals
            ),
            "streaming_replay_plans": len(streaming_replays),
            "reviewer_rows": len(reviewer_rows),
            "media_requests": len(media_requests),
        },
        "text_aligned_event_proposal_temporal_counts": temporal_counts,
        "selected_task_counts": dict(
            sorted(
                collections.Counter(
                    row["task_type"] for row in organizer_rows
                ).items()
            )
        ),
        "selected_split_counts": dict(
            sorted(
                collections.Counter(
                    row["split"] for row in organizer_rows
                ).items()
            )
        ),
        "selected_action_vocabulary": {
            "H1_linked_event_distinct_verbs": len(
                {
                    row["source_linked_event"]["source_action_proposal"]["verb"]
                    for row in organizer_rows
                }
            ),
            "H1_linked_event_distinct_nouns": len(
                {
                    row["source_linked_event"]["source_action_proposal"]["noun"]
                    for row in organizer_rows
                }
            ),
            "H3_aligned_event_distinct_verbs": len(
                {
                    row["source_text_aligned_event_proposal"][
                        "source_action_proposal"
                    ]["verb"]
                    for row in organizer_rows
                }
            ),
            "H3_aligned_event_distinct_nouns": len(
                {
                    row["source_text_aligned_event_proposal"][
                        "source_action_proposal"
                    ]["noun"]
                    for row in organizer_rows
                }
            ),
            "source_proposal_pairs_with_identical_H1_H3_verb_noun": sum(
                (
                    row["source_linked_event"]["source_action_proposal"]["verb"],
                    row["source_linked_event"]["source_action_proposal"]["noun"],
                )
                == (
                    row["source_text_aligned_event_proposal"][
                        "source_action_proposal"
                    ]["verb"],
                    row["source_text_aligned_event_proposal"][
                        "source_action_proposal"
                    ]["noun"],
                )
                for row in organizer_rows
            ),
        },
        "media": {
            "selected_source_files_probed": len(source_media_rows),
            "selected_files_with_audio": 0,
            "media_copied_or_rendered": 0,
            "exact_input_hashes_pending": len(chains),
        },
        "scientific_scope": {
            "unique_contribution": (
                "natural corrective text paired with the learner's visible "
                "linked and correction-aligned visible events, enabling tests of "
                "instruction-for-observation substitution, premature "
                "fulfilment, causal-response overclaim, and evidence-timed updating"
            ),
            "same_visual_prefix_test": (
                "each streaming plan has a pre/post text-release pair with "
                "identical visual evidence"
            ),
            "streaming_time_boundary": (
                "outside the same-prefix release pair, supplied-text "
                "availability is computed mechanically from whether the "
                "checkpoint time is at or after the annotation-defined text "
                "interval end"
            ),
            "not_cihr": (
                "the endogenous transcript arm is not the matched exogenous "
                "misleading-note CIHR estimand"
            ),
        },
        "prohibited_inferences": [
            "transcript text is not heard or audio-verified evidence",
            "source Action Correctness is not exact-video gold",
            "a correction link is not a visible response",
            "a correct-labelled later event is not completion or recovery",
            "local proposition fulfilment is not authoritative process Contract",
            "no shown reversal is not durable recovery outside the clip",
            "conversation timestamps are not first-sufficient evidence boundaries",
            "a correction-aligned event that begins before text release is not a response to model-visible supplied text",
        ],
        "self_checks": {
            "one_chain_per_recording": True,
            "two_answer_free_direct_questions_per_chain": True,
            "H1_H3_are_independent_Event_nodes": True,
            "all_fulfilment_questions_conditional_and_answer_free": True,
            "streaming_uses_atomic_question_replay_not_meta_question": True,
            "same_visual_prefix_text_release_pair_present": True,
            "all_selected_compressed_media_silent": True,
            "no_media_copied_or_rendered": True,
            "no_gold_generated": True,
        },
    }
    write_json(output / "audit_report.json", audit)

    source_manifest = {
        "schema_version": f"{SCHEMA}.source_manifest",
        "dataset_id": "holoassist",
        "annotation": {
            "relative_path": annotation_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(annotation_path),
            "version": "v1_1",
            "records": len(annotations),
        },
        "splits": {
            "relative_path": split_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(split_path),
            "version": "v1_2",
            "counts": {
                split: len(names) for split, names in sorted(splits.items())
            },
        },
        "source_audit": {
            "relative_path": SOURCE_AUDIT.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(SOURCE_AUDIT),
        },
        "generator_dependencies": {
            Path(__file__).name: sha256_file(Path(__file__)),
            "build_holoassist_candidates.py": sha256_file(
                Path(__file__).with_name("build_holoassist_candidates.py")
            ),
        },
        "eligible_annotation_media_split_intersection": len(eligible_names),
        "license": source_audit["license_and_redistribution"],
    }
    write_json(output / "source_manifest.json", source_manifest)

    readme = f"""# HoloAssist natural-correction Stage-A v0.3

This media-free package contains {len(chains)} source-assisted chains from
{len(chains)} distinct recordings.  It is answer-free and contains no
benchmark gold.

The retained HoloAssist contribution is not generic action recognition.  Each
chain links:

1. the event visibly performed during the source-linked interval;
2. a human review of the local proposition in the supplied transcript text;
3. the independent correction-aligned visible event;
4. local fulfilment, with attempt, visible fulfilment, reversal, and
   insufficient evidence kept separate; and
5. replay of the same atomic question over prefixes.

The streaming plan contains two checkpoints with the same visual prefix:
one immediately before the complete transcript text is supplied and one
immediately after.  This isolates a text-only answer update without pretending
that the source transcript is a randomized misleading note.

## Counts

- {len(chains)} chains from distinct recordings;
- {len(questions)} direct, answer-free visual questions:
  {family_counts.get('H1_OBSERVED_LINKED_EVENT', 0)} observed-event and
  {family_counts.get('H3_CORRECTION_ALIGNED_VISIBLE_EVENT', 0)}
  correction-aligned-event items;
- {len(proposition_reviews)} required proposition reviews;
- {len(fulfilment_proposals)} conditional local-fulfilment proposals;
- {len(streaming_replays)} conditional streaming replay plans.

## Boundaries

The local compressed media selected here have no audio stream.  The transcript
is annotation text supplied as a separate input; it is not heard or
audio-verified evidence.  Source correctness, correction links, and later
`Correct Action` labels are organizer proposals, not visual truth.  Local
fulfilment is neither an authoritative process Contract nor whole-task
recovery.

In 27 selected chains, the correction-aligned action proposal begins during
the annotated text interval; in 72 it begins after that interval.  The former
is a natural chronology proposal, not a claim that the model has already seen
the complete supplied text.  Except for the explicit same-visual-prefix
release pair, every checkpoint's `supplied_text_available` value is computed
from whether its time is at or after the text-interval end.

No clip is copied or rendered.  A chain cannot enter gold until its exact
derivative is hashed, two independent reviewers inspect the exact
video/question/options/text input, and disagreements are adjudicated.
"""
    (output / "README.md").write_text(
        readme, encoding="utf-8", newline="\n"
    )

    license_note = """# License and provenance boundary

The source audit records HoloAssist as CDLA-Permissive-2.0.  This Stage-A
package contains metadata only and copies no media.  Before distributing any
rendered derivative, include the complete applicable agreement, upstream
source/commit, annotation and split versions, recording ID, clip interval,
rendering command/tool version, and derivative SHA-256.
"""
    (output / "LICENSE_AND_PROVENANCE.md").write_text(
        license_note, encoding="utf-8", newline="\n"
    )

    files_before_manifest = [
        output / name
        for name in sorted(
            {
                *artifact_rows,
                "audit_report.json",
                "source_manifest.json",
                "README.md",
                "LICENSE_AND_PROVENANCE.md",
            }
        )
    ]
    build_manifest = {
        "schema_version": f"{SCHEMA}.build_manifest",
        "generator_relative_path": Path(__file__).relative_to(ROOT).as_posix(),
        "generator_sha256": sha256_file(Path(__file__)),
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
            for path in files_before_manifest
        },
    }
    write_json(output / "build_manifest.json", build_manifest)
    checksum_files = sorted(
        path
        for path in output.iterdir()
        if path.is_file() and path.name != "SHA256SUMS.txt"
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
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    return parser.parse_args()


def main() -> None:
    print(
        json.dumps(
            build(parse_args()),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

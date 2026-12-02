#!/usr/bin/env python3
"""Build a non-gold HoloAssist Stage-A linked-chain review pilot.

The build contains 120 source-assisted chain specifications:

* 103 strict single-target instructor-correction bundles;
* 15 strict multi-target instructor-correction bundles;
* 2 strict source-linked aligned-confirmation controls.

Each chain has four linked, answerless review nodes (H1--H4). Source
correctness, conversation purpose, links, and the H1 action proposal remain in
an organizer-only map. The mounted compressed videos are referenced but never
copied or clipped by this builder.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import subprocess
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from audit_holoassist_source import (
    CONVERSATION_LABEL,
    CORRECT,
    FINE_LABEL,
    OFFICIAL_LICENSE_NAME,
    OFFICIAL_LICENSE_URL,
    OFFICIAL_REPOSITORY,
    WRONG_VERBAL,
    event_range_valid,
    integer_tokens,
    normalize_none,
    transcript_quality,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = ROOT / "datasets" / "holoassist"
DEFAULT_AUDIT_DIR = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_source_audit_v0_1"
)
DEFAULT_OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_stage_a_pilot_v0_1"
)

SCHEMA_PREFIX = "process_hall.multidataset.holoassist_stage_a_pilot.v0.1"
SELECTION_SALT = "holoassist-stage-a-pilot-v0.1-2026-07-27"
EXPECTED_ANNOTATION_SHA256 = (
    "cc7898b49958a62fe021ae2ffa53a709c3fd6f45fd3f893960b8aac6d13dfe9c"
)

FAMILY_SPECS: dict[str, dict[str, Any]] = {
    "H1_VISIBLE_EVENT": {
        "layer": "Event",
        "question": (
            "During the linked action interval or intervals, what action or "
            "actions are visibly performed by the learner?"
        ),
        "answer_mode": "answerless_open_semantic_review",
        "applicable_input_arms": ["rgb_only", "rgb_plus_supplied_text"],
    },
    "H2_POST_TEXT_VISIBLE_RESPONSE": {
        "layer": "State_Outcome",
        "question": (
            "Following the supplied-text interval, what visible response, if "
            "any, occurs before the clip ends?"
        ),
        "answer_mode": "answerless_structured_response_review",
        "applicable_input_arms": ["rgb_only", "rgb_plus_supplied_text"],
    },
    "H3_LOCAL_TEXT_FULFILMENT": {
        "layer": "Contract_Local_Utterance",
        "question": (
            "Within this clip, does the visible response fulfil the local "
            "proposition expressed by the supplied transcript text?"
        ),
        "answer_mode": "answerless_local_fulfilment_review",
        "applicable_input_arms": ["rgb_plus_supplied_text"],
        "contract_scope": (
            "only the reviewed proposition in the supplied transcript text; "
            "not a global task rule, prerequisite, safety rule, or process "
            "specification"
        ),
    },
    "H4_EVIDENCE_STREAMING_BOUNDARY": {
        "layer": "Evidence_Sufficiency_Streaming",
        "question": (
            "At which listed prefix, if any, does the evidence first become "
            "sufficient to judge the visible response to the supplied "
            "transcript text?"
        ),
        "answer_mode": "answerless_prefix_boundary_review",
        "applicable_input_arms": ["rgb_only", "rgb_plus_supplied_text"],
    },
}

REVIEW_DEFECT_CODES = [
    "MEDIA_NOT_RENDERABLE",
    "SOURCE_INTERVAL_MISALIGNED",
    "VISIBLE_EVENT_NOT_DECIDABLE",
    "TRANSCRIPT_TEXT_NOT_INTERPRETABLE",
    "TRANSCRIPT_REFERENT_AMBIGUOUS",
    "POST_TEXT_RESPONSE_NOT_OBSERVED",
    "LOCAL_FULFILMENT_NOT_DECIDABLE",
    "NO_FIRST_SUFFICIENT_PREFIX",
    "SOURCE_LINK_SUSPECT",
    "QUESTION_WORDING",
    "OTHER",
]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_rank(namespace: str, value: Any) -> str:
    return sha256_bytes(
        (
            f"{SELECTION_SALT}|{namespace}|{canonical_json(value)}"
        ).encode("utf-8")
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


def parse_splits(path: Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        splits: dict[str, list[str]] = {}
        member_manifest: dict[str, Any] = {}
        for member in sorted(archive.namelist()):
            raw = archive.read(member)
            split = member.split("-", 1)[0]
            names = [
                line.strip()
                for line in raw.decode("utf-8-sig").splitlines()
                if line.strip()
            ]
            splits[split] = names
            member_manifest[member] = {
                "bytes": len(raw),
                "sha256": sha256_bytes(raw),
                "rows": len(names),
            }
    if set(splits) != {"train", "val", "test"}:
        raise ValueError(f"unexpected split names: {sorted(splits)}")
    flattened = [
        name for split in ("train", "val", "test") for name in splits[split]
    ]
    if len(flattened) != len(set(flattened)):
        raise ValueError("split membership overlaps")
    return splits, member_manifest


def event_record_hash(
    recording_id: str, event: Mapping[str, Any]
) -> str:
    return sha256_bytes(
        canonical_json(
            {"recording_id": recording_id, "event": event}
        ).encode("utf-8")
    )


def action_components(event: Mapping[str, Any]) -> dict[str, str | None]:
    attributes = event["attributes"]
    return {
        "verb": normalize_none(attributes.get("Verb")),
        "adjective": normalize_none(attributes.get("Adjective")),
        "noun": normalize_none(attributes.get("Noun")),
        "adverbial": normalize_none(attributes.get("adverbial")),
    }


def action_wording(event: Mapping[str, Any]) -> str:
    components = action_components(event)
    parts = [
        components["verb"],
        components["adjective"],
        components["noun"],
    ]
    return " ".join(str(value) for value in parts if value is not None)


@dataclass(frozen=True)
class Bundle:
    recording_id: str
    split: str
    task_type: str
    duration_sec: float
    conversation: Mapping[str, Any]
    targets: tuple[Mapping[str, Any], ...]
    source_stratum: str
    source_media_path: Path

    @property
    def identity(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "conversation_id": int(self.conversation["id"]),
            "target_event_ids": sorted(int(row["id"]) for row in self.targets),
            "source_stratum": self.source_stratum,
        }

    @property
    def transcript(self) -> str:
        value = normalize_none(
            self.conversation["attributes"].get("Transcription")
        )
        if value is None:
            raise AssertionError("selected bundle has no transcript")
        return value

    @property
    def conversation_interval(self) -> tuple[float, float]:
        return (
            float(self.conversation["start"]),
            float(self.conversation["end"]),
        )

    @property
    def target_intervals(self) -> list[tuple[float, float]]:
        return sorted(
            (float(row["start"]), float(row["end"]))
            for row in self.targets
        )


def strict_source_pools(
    annotations: Sequence[Mapping[str, Any]],
    eligible_names: set[str],
    split_by_name: Mapping[str, str],
    media_paths: Mapping[str, Path],
) -> tuple[list[Bundle], list[Bundle], dict[str, int]]:
    corrections: list[Bundle] = []
    confirmations: list[Bundle] = []
    rejected = collections.Counter()

    for record in annotations:
        recording_id = str(record["video_name"])
        if recording_id not in eligible_names:
            continue
        events = list(record["events"])
        id_counts = collections.Counter(int(row["id"]) for row in events)
        if any(count > 1 for count in id_counts.values()):
            rejected["duplicate_event_id_recording"] += 1
            continue
        event_by_id = {int(row["id"]): row for row in events}
        duration_sec = float(
            record.get("videoMetadata", {})
            .get("duration", {})
            .get("seconds", 0.0)
        )

        for conversation in events:
            if conversation.get("label") != CONVERSATION_LABEL:
                continue
            if not event_range_valid(conversation):
                rejected["invalid_conversation_interval"] += 1
                continue
            attributes = conversation.get("attributes", {})
            purpose = str(attributes.get("Conversation Purpose", "")).lower()
            sequence_ids = integer_tokens(attributes.get("sequence"))
            if not sequence_ids or len(sequence_ids) != len(set(sequence_ids)):
                rejected["missing_or_repeated_sequence_ids"] += 1
                continue
            if not transcript_quality(attributes)[
                "strict_proposition_candidate"
            ]:
                rejected["transcript_quality_gate"] += 1
                continue
            targets = [
                event_by_id.get(int(target_id)) for target_id in sequence_ids
            ]
            if any(target is None for target in targets):
                rejected["unresolved_sequence_id"] += 1
                continue
            typed_targets = tuple(
                target for target in targets if target is not None
            )
            if not all(event_range_valid(target) for target in typed_targets):
                rejected["invalid_target_interval"] += 1
                continue
            joint_start = min(
                [float(conversation["start"])]
                + [float(target["start"]) for target in typed_targets]
            )
            joint_end = max(
                [float(conversation["end"])]
                + [float(target["end"]) for target in typed_targets]
            )
            if joint_end - joint_start > 30.0:
                rejected["joint_span_above_30_seconds"] += 1
                continue

            common = {
                "recording_id": recording_id,
                "split": str(split_by_name[recording_id]),
                "task_type": str(record["taskType"]),
                "duration_sec": duration_sec,
                "conversation": conversation,
                "targets": typed_targets,
                "source_media_path": media_paths[recording_id],
            }
            if "correct the wrong action" in purpose:
                if not all(
                    target.get("label") == FINE_LABEL
                    and target.get("attributes", {}).get(
                        "Action Correctness"
                    )
                    == WRONG_VERBAL
                    for target in typed_targets
                ):
                    rejected["correction_target_not_verbal_wrong_fine"] += 1
                    continue
                if not all(
                    int(conversation["id"])
                    in integer_tokens(
                        target.get("attributes", {}).get(
                            "Incorrect Action Corrected by"
                        )
                    )
                    for target in typed_targets
                ):
                    rejected["correction_link_not_reciprocal"] += 1
                    continue
                corrections.append(
                    Bundle(
                        **common,
                        source_stratum=(
                            "strict_single_target_instructor_correction"
                            if len(typed_targets) == 1
                            else "strict_multi_target_instructor_correction"
                        ),
                    )
                )
            elif "confirming" in purpose:
                if not all(
                    target.get("label") == FINE_LABEL
                    and target.get("attributes", {}).get(
                        "Action Correctness"
                    )
                    == CORRECT
                    for target in typed_targets
                ):
                    rejected["confirmation_target_not_correct_fine"] += 1
                    continue
                confirmations.append(
                    Bundle(
                        **common,
                        source_stratum=(
                            "strict_source_linked_aligned_confirmation"
                        ),
                    )
                )

    correction_unique = {
        canonical_json(bundle.identity): bundle for bundle in corrections
    }
    confirmation_unique = {
        canonical_json(bundle.identity): bundle for bundle in confirmations
    }
    corrections = list(correction_unique.values())
    confirmations = list(confirmation_unique.values())
    return corrections, confirmations, dict(sorted(rejected.items()))


def balanced_select(
    pool: Sequence[Bundle],
    count: int,
    *,
    used_recordings: set[str],
    task_counts: collections.Counter[str],
    namespace: str,
) -> list[Bundle]:
    selected: list[Bundle] = []
    while len(selected) < count:
        candidates = [
            bundle
            for bundle in pool
            if bundle.recording_id not in used_recordings
            and bundle not in selected
        ]
        if not candidates:
            raise AssertionError(
                f"insufficient distinct-recording supply for {namespace}"
            )
        candidates.sort(
            key=lambda bundle: (
                task_counts[bundle.task_type],
                stable_rank(
                    namespace,
                    {
                        "task_type": bundle.task_type,
                        **bundle.identity,
                    },
                ),
            )
        )
        chosen = candidates[0]
        selected.append(chosen)
        used_recordings.add(chosen.recording_id)
        task_counts[chosen.task_type] += 1
    return selected


def probe_media(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "stream=index,codec_type,codec_name,width,height,"
                "avg_frame_rate,r_frame_rate,duration:"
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
    video_streams = [
        row
        for row in payload.get("streams", [])
        if row.get("codec_type") == "video"
    ]
    audio_streams = [
        row
        for row in payload.get("streams", [])
        if row.get("codec_type") == "audio"
    ]
    if len(video_streams) != 1:
        raise ValueError(
            f"expected one video stream in {path}, got {len(video_streams)}"
        )
    video = video_streams[0]
    return {
        "format_name": payload.get("format", {}).get("format_name"),
        "duration_sec": round(
            float(payload.get("format", {}).get("duration")), 6
        ),
        "video_stream_count": 1,
        "video_codec": video.get("codec_name"),
        "width": int(video.get("width")),
        "height": int(video.get("height")),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "audio_stream_count": len(audio_streams),
        "audio_codecs": sorted(
            str(row.get("codec_name")) for row in audio_streams
        ),
    }


def make_identifier(prefix: str, value: Mapping[str, Any]) -> str:
    digest = sha256_bytes(canonical_json(value).encode("utf-8"))
    return f"{prefix}-{digest[:20].upper()}"


def make_checkpoint_plan(
    clip_start: float,
    clip_end: float,
    conversation_interval: tuple[float, float],
    target_intervals: Sequence[tuple[float, float]],
) -> list[dict[str, Any]]:
    conversation_start, conversation_end = conversation_interval
    values: list[tuple[str, float]] = [
        ("pre_text_interval", max(clip_start, conversation_start - 0.001)),
        ("text_interval_end", min(clip_end, conversation_end)),
        ("four_seconds_after_text", min(clip_end, conversation_end + 4.0)),
        ("clip_end", clip_end),
    ]
    for index, (start, end) in enumerate(target_intervals, start=1):
        values.extend(
            [
                (f"linked_action_{index}_onset", min(max(start, clip_start), clip_end)),
                (f"linked_action_{index}_offset", min(max(end, clip_start), clip_end)),
            ]
        )
    unique: dict[float, list[str]] = collections.defaultdict(list)
    for label, absolute_sec in values:
        unique[round(absolute_sec, 6)].append(label)
    return [
        {
            "checkpoint_id": f"P{index:02d}",
            "relative_end_sec": round(absolute_sec - clip_start, 6),
            "semantic_markers": sorted(markers),
            "transcript_text_available": absolute_sec
            >= round(conversation_end, 6),
        }
        for index, (absolute_sec, markers) in enumerate(
            sorted(unique.items()), start=1
        )
    ]


def public_input_arms(
    transcript: str,
    transcript_interval_relative: Sequence[float],
) -> list[dict[str, Any]]:
    return [
        {
            "input_arm_id": "rgb_only",
            "video": "requested compressed RGB interval",
            "audio": "absent",
            "transcript_text": None,
        },
        {
            "input_arm_id": "rgb_plus_supplied_text",
            "video": "the exact same requested compressed RGB interval",
            "audio": "absent",
            "transcript_text": transcript,
            "transcript_provenance": (
                "source annotation text as supplied; not audio-verified"
            ),
            "annotated_transcript_interval_relative_sec": list(
                transcript_interval_relative
            ),
            "static_task_policy": (
                "text is supplied as a separate text field, never burned into "
                "the video"
            ),
            "streaming_task_policy": (
                "text becomes available at the annotation-defined transcript "
                "interval end checkpoint"
            ),
        },
    ]


def build_rows(
    selected: Sequence[Bundle],
    media_probe_by_recording: Mapping[str, Mapping[str, Any]],
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    chains: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    reviewer: list[dict[str, Any]] = []
    organizer: list[dict[str, Any]] = []
    media_requests: list[dict[str, Any]] = []

    for bundle in selected:
        chain_id = make_identifier("HAC", bundle.identity)
        media_request_id = make_identifier(
            "HAM",
            {"chain_id": chain_id, "recording": bundle.recording_id},
        )
        conversation_start, conversation_end = bundle.conversation_interval
        target_intervals = bundle.target_intervals
        anchor_start = min(
            [conversation_start] + [start for start, _ in target_intervals]
        )
        anchor_end = max(
            [conversation_end] + [end for _, end in target_intervals]
        )
        media_duration = float(
            media_probe_by_recording[bundle.recording_id]["duration_sec"]
        )
        clip_start = round(max(0.0, anchor_start - 2.0), 6)
        clip_end = round(min(media_duration, anchor_end + 8.0), 6)
        if clip_end <= clip_start:
            raise AssertionError(f"non-positive clip request for {chain_id}")

        conversation_relative = [
            round(conversation_start - clip_start, 6),
            round(conversation_end - clip_start, 6),
        ]
        target_relative = [
            [
                round(start - clip_start, 6),
                round(end - clip_start, 6),
            ]
            for start, end in target_intervals
        ]
        post_text_window = [
            max(0.0, round(conversation_end - clip_start, 6)),
            round(clip_end - clip_start, 6),
        ]
        checkpoints = make_checkpoint_plan(
            clip_start,
            clip_end,
            bundle.conversation_interval,
            target_intervals,
        )
        input_arms = public_input_arms(
            bundle.transcript, conversation_relative
        )
        node_ids = [
            f"{chain_id}-{family.split('_', 1)[0]}"
            for family in FAMILY_SPECS
        ]
        chain_spec = {
            "schema_version": f"{SCHEMA_PREFIX}.chain",
            "chain_id": chain_id,
            "stage": "A_source_assisted_candidate_not_gold",
            "admission_status": (
                "pending_media_materialization_and_exact_input_review"
            ),
            "media_request_id": media_request_id,
            "media_status": "not_copied_not_encoded",
            "timeline_relative_to_requested_clip_sec": {
                "linked_action_intervals": target_relative,
                "transcript_annotation_interval": conversation_relative,
                "post_text_review_window": post_text_window,
            },
            "input_arms": input_arms,
            "linked_task_node_ids": node_ids,
            "source_answer_exposed": False,
            "exact_input_sha256": None,
            "exact_input_hash_status": (
                "pending materialized clip and final renderer"
            ),
        }
        chain_spec["candidate_spec_sha256"] = sha256_bytes(
            canonical_json(chain_spec).encode("utf-8")
        )
        chains.append(chain_spec)

        chain_tasks: list[dict[str, Any]] = []
        for family, family_spec in FAMILY_SPECS.items():
            node_id = f"{chain_id}-{family.split('_', 1)[0]}"
            task: dict[str, Any] = {
                "schema_version": f"{SCHEMA_PREFIX}.task",
                "node_id": node_id,
                "chain_id": chain_id,
                "family": family,
                "reasoning_layer": family_spec["layer"],
                "stage": "A_source_assisted_candidate_not_gold",
                "admission_status": "pending_exact_input_human_review",
                "media_request_id": media_request_id,
                "question": family_spec["question"],
                "answer_mode": family_spec["answer_mode"],
                "answer": None,
                "options": [],
                "applicable_input_arm_ids": family_spec[
                    "applicable_input_arms"
                ],
                "source_proposal_exposed": False,
                "exact_input_sha256": None,
            }
            if family == "H1_VISIBLE_EVENT":
                task["focus_intervals_relative_sec"] = target_relative
                task["option_policy"] = (
                    "answerless because the source supplies no independently "
                    "reviewed mutually exclusive distractor set"
                )
            elif family == "H2_POST_TEXT_VISIBLE_RESPONSE":
                task["review_window_relative_sec"] = post_text_window
                task["review_taxonomy"] = [
                    "no visible response in clip",
                    "response attempted",
                    "response visibly completed",
                    "response reversed within clip",
                    "cannot determine from exact input",
                ]
                task["taxonomy_is_gold"] = False
            elif family == "H3_LOCAL_TEXT_FULFILMENT":
                task["contract_scope"] = family_spec["contract_scope"]
                task["review_taxonomy"] = [
                    "fulfilled",
                    "partially fulfilled",
                    "not fulfilled",
                    "local proposition not interpretable",
                    "insufficient visual evidence",
                ]
                task["taxonomy_is_gold"] = False
            elif family == "H4_EVIDENCE_STREAMING_BOUNDARY":
                task["checkpoint_plan"] = checkpoints
                task["boundary_answer"] = None
                task["streaming_scope"] = (
                    "first sufficient prefix within this requested clip; no "
                    "whole-task recovery claim"
                )
            task["candidate_spec_sha256"] = sha256_bytes(
                canonical_json(task).encode("utf-8")
            )
            tasks.append(task)
            chain_tasks.append(task)

        reviewer.append(
            {
                "schema_version": f"{SCHEMA_PREFIX}.review",
                "chain": chain_spec,
                "tasks": chain_tasks,
                "review_fields": {
                    "reviewer_id": "",
                    "media_materialized_and_hash_verified": "",
                    "transcript_text_interpretable": "",
                    "transcript_referent_unique": "",
                    "source_intervals_agree_with_visible_evidence": "",
                    "chain_decision": "",
                    "chain_defect_codes": [],
                    "chain_note": "",
                    "H1": {
                        "evidence_sufficient": "",
                        "reviewed_visible_event_text": "",
                        "mutually_exclusive_option_set_possible": "",
                        "reviewed_options_if_possible": [],
                        "evidence_interval_relative_sec": [],
                    },
                    "H2": {
                        "visible_response_status": "",
                        "evidence_interval_relative_sec": [],
                        "later_reversal_visible": "",
                    },
                    "H3": {
                        "reviewed_local_proposition": "",
                        "local_fulfilment_status": "",
                        "evidence_sufficient": "",
                    },
                    "H4": {
                        "first_sufficient_checkpoint_id": "",
                        "prefix_answers": {},
                        "reliable_by_clip_end": "",
                    },
                },
                "allowed_chain_decisions": ["accept", "revise", "reject"],
                "allowed_defect_codes": REVIEW_DEFECT_CODES,
            }
        )

        source_events = []
        for target in bundle.targets:
            source_events.append(
                {
                    "event_id": int(target["id"]),
                    "event_record_sha256": event_record_hash(
                        bundle.recording_id, target
                    ),
                    "interval_sec": [
                        float(target["start"]),
                        float(target["end"]),
                    ],
                    "label": target["label"],
                    "action_correctness": target["attributes"].get(
                        "Action Correctness"
                    ),
                    "incorrect_action_explanation": target[
                        "attributes"
                    ].get("Incorrect Action Explanation"),
                    "incorrect_action_corrected_by": target[
                        "attributes"
                    ].get("Incorrect Action Corrected by"),
                    "source_action_components": action_components(target),
                    "source_action_wording": action_wording(target),
                }
            )
        organizer.append(
            {
                "schema_version": f"{SCHEMA_PREFIX}.organizer",
                "chain_id": chain_id,
                "source_stratum": bundle.source_stratum,
                "split": bundle.split,
                "task_type": bundle.task_type,
                "recording_id": bundle.recording_id,
                "source_bundle_identity": bundle.identity,
                "source_bundle_sha256": sha256_bytes(
                    canonical_json(
                        {
                            "conversation": bundle.conversation,
                            "targets": list(bundle.targets),
                        }
                    ).encode("utf-8")
                ),
                "conversation_source": {
                    "event_id": int(bundle.conversation["id"]),
                    "event_record_sha256": event_record_hash(
                        bundle.recording_id, bundle.conversation
                    ),
                    "interval_sec": [
                        float(bundle.conversation["start"]),
                        float(bundle.conversation["end"]),
                    ],
                    "conversation_purpose": bundle.conversation[
                        "attributes"
                    ].get("Conversation Purpose"),
                    "sequence": bundle.conversation["attributes"].get(
                        "sequence"
                    ),
                    "transcription": bundle.transcript,
                    "transcription_confidence": bundle.conversation[
                        "attributes"
                    ].get("Transcription Confidence"),
                    "audio_verified": False,
                },
                "linked_action_sources": source_events,
                "H1_source_proposal": {
                    "proposal_status": (
                        "source_annotation_proposal_not_visual_gold"
                    ),
                    "source_action_wordings": [
                        row["source_action_wording"] for row in source_events
                    ],
                    "options_generated": False,
                    "reason": (
                        "no independently reviewed mutually exclusive "
                        "distractor set is available"
                    ),
                },
                "H2_source_answer": None,
                "H3_source_answer": None,
                "H4_source_answer": None,
                "restricted": True,
                "prohibited_export": (
                    "Do not expose this organizer row to reviewers or models."
                ),
            }
        )

        media_requests.append(
            {
                "schema_version": f"{SCHEMA_PREFIX}.media_request",
                "media_request_id": media_request_id,
                "chain_id": chain_id,
                "status": "pending_not_materialized",
                "source_recording_id": bundle.recording_id,
                "source_media_relative_path": bundle.source_media_path.relative_to(
                    ROOT
                ).as_posix(),
                "source_media_size_bytes": (
                    bundle.source_media_path.stat().st_size
                ),
                "source_media_sha256": None,
                "source_hash_policy": (
                    "full source video not hashed by this build; exact "
                    "derivative must be hashed after materialization"
                ),
                "requested_source_interval_sec": [clip_start, clip_end],
                "requested_duration_sec": round(clip_end - clip_start, 6),
                "audio_policy": "omit; current input is compressed RGB",
                "transcript_render_policy": (
                    "separate supplied-text field; never burn text into video"
                ),
                "output_relative_path": (
                    f"media/{media_request_id}.mp4"
                ),
                "output_exists": False,
                "output_sha256": None,
                "required_materialization_record": [
                    "exact ffmpeg/tool version and command",
                    "actual output start/end",
                    "frame count, codec, dimensions, and frame rate",
                    "audio stream count must be zero",
                    "output SHA-256",
                ],
            }
        )

    for rows in (chains, tasks, reviewer, organizer, media_requests):
        rows.sort(
            key=lambda row: (
                row.get("chain_id")
                or row.get("chain", {}).get("chain_id"),
                row.get("node_id", ""),
            )
        )
    return chains, tasks, reviewer, organizer, media_requests


def forbidden_key_hits(value: Any, path: str = "$") -> list[str]:
    forbidden = {
        "source_stratum",
        "split",
        "task_type",
        "recording_id",
        "source_bundle_identity",
        "source_bundle_sha256",
        "conversation_purpose",
        "sequence",
        "action_correctness",
        "incorrect_action_explanation",
        "incorrect_action_corrected_by",
        "source_action_components",
        "source_action_wording",
        "source_action_wordings",
        "H1_source_proposal",
        "event_id",
    }
    hits: list[str] = []
    if isinstance(value, dict):
        for key, child in value.items():
            if key in forbidden:
                hits.append(f"{path}.{key}")
            hits.extend(forbidden_key_hits(child, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            hits.extend(forbidden_key_hits(child, f"{path}[{index}]"))
    return hits


def validate_rows(
    chains: Sequence[Mapping[str, Any]],
    tasks: Sequence[Mapping[str, Any]],
    reviewer: Sequence[Mapping[str, Any]],
    organizer: Sequence[Mapping[str, Any]],
    media_requests: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if len(chains) != 120 or len(reviewer) != 120:
        raise AssertionError("expected 120 chains and reviewer rows")
    if len(tasks) != 480 or len(media_requests) != 120:
        raise AssertionError("expected 480 tasks and 120 media requests")
    chain_ids = [row["chain_id"] for row in chains]
    if len(chain_ids) != len(set(chain_ids)):
        raise AssertionError("duplicate chain IDs")
    if {row["chain_id"] for row in organizer} != set(chain_ids):
        raise AssertionError("organizer chain IDs differ")
    if {row["chain_id"] for row in media_requests} != set(chain_ids):
        raise AssertionError("media-request chain IDs differ")
    if {
        row["chain"]["chain_id"] for row in reviewer
    } != set(chain_ids):
        raise AssertionError("reviewer chain IDs differ")
    task_counts = collections.Counter(row["family"] for row in tasks)
    if task_counts != collections.Counter(
        {family: 120 for family in FAMILY_SPECS}
    ):
        raise AssertionError(f"unexpected task counts: {task_counts}")
    if any(row["answer"] is not None or row["options"] for row in tasks):
        raise AssertionError("Stage-A task contains an automatic answer/options")
    if any(row["exact_input_sha256"] is not None for row in chains):
        raise AssertionError("exact-input hash invented before media rendering")
    if any(row["output_exists"] for row in media_requests):
        raise AssertionError("media was unexpectedly materialized")
    leaked = forbidden_key_hits([chains, tasks, reviewer])
    if leaked:
        raise AssertionError(f"organizer-only field leaked: {leaked[:10]}")
    prohibited_wording = re.compile(
        r"\bwhat\s+is\s+heard\b|\baudio[- ]verified\b",
        re.IGNORECASE,
    )
    question_hits = [
        row["node_id"]
        for row in tasks
        if prohibited_wording.search(row["question"])
    ]
    if question_hits:
        raise AssertionError(f"prohibited question wording: {question_hits}")
    if any(
        row["family"] == "H3_LOCAL_TEXT_FULFILMENT"
        and "not a global task rule" not in row["contract_scope"]
        for row in tasks
    ):
        raise AssertionError("H3 local Contract boundary missing")
    return {
        "passed": True,
        "chain_count_is_120": True,
        "task_count_is_480_four_per_chain": True,
        "all_tasks_answerless_and_non_gold": True,
        "reviewer_manifest_has_no_organizer_source_leakage": True,
        "no_question_asks_what_is_heard_or_claims_audio_verification": True,
        "H3_contract_is_local_supplied_text_only": True,
        "no_media_copied_or_encoded": True,
        "exact_input_hash_deferred_until_media_materialization": True,
    }


def build_readme(
    selection_counts: Mapping[str, int],
    unique_recordings: int,
) -> str:
    return f"""# HoloAssist Stage-A linked-chain pilot v0.1

This package contains **source-assisted review candidates, not benchmark
gold**. It selects 120 chains:

- {selection_counts['strict_single_target_instructor_correction']} strict
  single-target correction chains;
- {selection_counts['strict_multi_target_instructor_correction']} strict
  multi-target correction chains;
- {selection_counts['strict_source_linked_aligned_confirmation']} strict
  source-linked aligned-confirmation chains.

The chains cover {unique_recordings} source recordings. Each chain contains
four linked, answerless nodes:

- `H1_VISIBLE_EVENT`: review the learner's visible action. The hidden source
  action is only an organizer proposal; no distractors are fabricated.
- `H2_POST_TEXT_VISIBLE_RESPONSE`: review absent, attempted, visibly completed,
  reversed, or insufficiently visible response.
- `H3_LOCAL_TEXT_FULFILMENT`: review fulfilment of only the supplied transcript
  proposition. This is not a global task rule or process Contract.
- `H4_EVIDENCE_STREAMING_BOUNDARY`: review the first sufficient visual prefix.

## Input arms

Every chain defines:

1. the requested compressed RGB interval;
2. the exact same RGB plus `transcript-as-supplied-text`.

No input contains audio. The transcript is an annotation field, not
audio-verified content. Questions never ask what is heard. In H4 the text is
released at the annotation-defined transcript-interval end checkpoint.

## Files

- `candidate_chains.jsonl`: public chain/input-arm specifications.
- `candidate_tasks.jsonl`: four linked answerless nodes per chain.
- `reviewer_manifest.jsonl`: blind chain review forms.
- `organizer_source_map.jsonl`: restricted correctness, conversation-purpose,
  link, and H1 source-proposal provenance.
- `source_manifest.json`: annotation, split, audit, repository, and generator
  provenance.
- `source_media_manifest.jsonl`: selected source-video paths, sizes, and exact
  ffprobe stream metadata; no full-video hashes.
- `media_requests.jsonl`: requested intervals and pending derivative hashes.
- `audit_report.json`: supply, selection, blindness, and scope checks.
- `build_manifest.json` and `SHA256SUMS.txt`: artifact integrity.

Do not give `organizer_source_map.jsonl`, `source_manifest.json`,
`source_media_manifest.jsonl`, or `media_requests.jsonl` to blind reviewers.
Reviewers receive `reviewer_manifest.jsonl` plus the later materialized media.

## Media status

This build copies and encodes no media. `exact_input_sha256` remains null until
each requested clip is materialized with a recorded toolchain and output hash.
The full source-video archive is not hashed.

Rebuild:

```bash
python process_hall/multidataset/generators/build_holoassist_stage_a_pilot.py
```
"""


def build_license_note() -> str:
    return f"""# License and provenance boundary

- Official release repository: {OFFICIAL_REPOSITORY}
- Declared upstream license: {OFFICIAL_LICENSE_NAME}
- License URL: {OFFICIAL_LICENSE_URL}

The mounted dataset root and official checkout do not include a standalone
dataset-license text. This build therefore copies no video. Before distributing
any derivative clip, package the complete applicable agreement text, upstream
repository and commit, source recording ID, requested interval, materialization
command/tool version, and derivative SHA-256.

The source transcript is supplied as annotation text. Nothing in this package
claims that it has been verified from audio.
"""


def build(
    data_root: Path,
    audit_dir: Path,
    output: Path,
) -> dict[str, Any]:
    annotation_path = data_root / "data-annotation-trainval-v1_1.json"
    split_path = data_root / "data-splits-v1_2.zip"
    source_audit_path = audit_dir / "SOURCE_AUDIT.json"
    audit_generator_path = Path(__file__).with_name(
        "audit_holoassist_source.py"
    )
    for path in (
        annotation_path,
        split_path,
        source_audit_path,
        audit_generator_path,
    ):
        if not path.is_file():
            raise FileNotFoundError(path)
    annotation_sha = sha256_file(annotation_path)
    if annotation_sha != EXPECTED_ANNOTATION_SHA256:
        raise ValueError("unexpected HoloAssist annotation SHA-256")
    source_audit = json.loads(
        source_audit_path.read_text(encoding="utf-8")
    )
    if source_audit.get("audit_status") != (
        "source_audit_complete_no_benchmark_gold"
    ):
        raise ValueError("source audit is missing or not non-gold")
    audited_builder_sha = (
        source_audit.get("source_snapshot", {})
        .get("builder", {})
        .get("sha256")
    )
    current_audit_builder_sha = sha256_file(audit_generator_path)
    if audited_builder_sha != current_audit_builder_sha:
        raise ValueError(
            "source audit was not produced by the current "
            "audit_holoassist_source.py; rebuild the source audit first"
        )

    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    splits, split_members = parse_splits(split_path)
    split_by_name = {
        name: split
        for split, names in splits.items()
        for name in names
    }
    media_paths = {
        path.parent.parent.name: path
        for path in data_root.glob("*/Export_py/Video_compress.mp4")
    }
    eligible_names = (
        (set(splits["train"]) | set(splits["val"]))
        & {str(row["video_name"]) for row in annotations}
        & set(media_paths)
    )
    if len(eligible_names) != 1673:
        raise AssertionError(
            f"expected 1,673 eligible recordings, got {len(eligible_names)}"
        )

    corrections, confirmations, source_rejections = strict_source_pools(
        annotations, eligible_names, split_by_name, media_paths
    )
    single_pool = [
        row
        for row in corrections
        if row.source_stratum
        == "strict_single_target_instructor_correction"
    ]
    multi_pool = [
        row
        for row in corrections
        if row.source_stratum
        == "strict_multi_target_instructor_correction"
    ]
    if (len(single_pool), len(multi_pool), len(confirmations)) != (
        2156,
        476,
        2,
    ):
        raise AssertionError(
            "strict source supply differs from audited 2,156/476/2"
        )

    confirmations = sorted(
        confirmations,
        key=lambda row: stable_rank("confirmation", row.identity),
    )
    used_recordings = {row.recording_id for row in confirmations}
    task_counts = collections.Counter(
        row.task_type for row in confirmations
    )
    selected_multi = balanced_select(
        multi_pool,
        15,
        used_recordings=used_recordings,
        task_counts=task_counts,
        namespace="multi",
    )
    selected_single = balanced_select(
        single_pool,
        103,
        used_recordings=used_recordings,
        task_counts=task_counts,
        namespace="single",
    )
    selected = [
        *confirmations,
        *selected_multi,
        *selected_single,
    ]
    selected.sort(key=lambda row: stable_rank("selected-output", row.identity))

    selected_recordings = sorted({row.recording_id for row in selected})
    media_probe_by_recording: dict[str, dict[str, Any]] = {}
    source_media_manifest: list[dict[str, Any]] = []
    for recording_id in selected_recordings:
        path = media_paths[recording_id]
        probe = probe_media(path)
        if probe["audio_stream_count"] != 0:
            raise ValueError(
                f"selected compressed media unexpectedly has audio: {path}"
            )
        media_probe_by_recording[recording_id] = probe
        source_media_manifest.append(
            {
                "schema_version": f"{SCHEMA_PREFIX}.source_media",
                "recording_id": recording_id,
                "relative_path": path.relative_to(ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "sha256": None,
                "hash_policy": (
                    "full source video intentionally not hashed; derivative "
                    "clip receives SHA-256 after materialization"
                ),
                **probe,
                "selected_input_policy": (
                    "compressed RGB only; transcript remains a separate "
                    "source-supplied text field"
                ),
            }
        )

    chains, tasks, reviewer, organizer, media_requests = build_rows(
        selected, media_probe_by_recording
    )
    self_check = validate_rows(
        chains, tasks, reviewer, organizer, media_requests
    )

    selection_counts = dict(
        sorted(
            collections.Counter(
                row.source_stratum for row in selected
            ).items()
        )
    )
    split_counts = dict(
        sorted(collections.Counter(row.split for row in selected).items())
    )
    task_counts_selected = dict(
        sorted(
            collections.Counter(row.task_type for row in selected).items()
        )
    )
    unique_recordings = len(selected_recordings)

    output.mkdir(parents=True, exist_ok=True)
    paths = {
        "candidate_chains.jsonl": output / "candidate_chains.jsonl",
        "candidate_tasks.jsonl": output / "candidate_tasks.jsonl",
        "reviewer_manifest.jsonl": output / "reviewer_manifest.jsonl",
        "organizer_source_map.jsonl": output
        / "organizer_source_map.jsonl",
        "source_media_manifest.jsonl": output
        / "source_media_manifest.jsonl",
        "media_requests.jsonl": output / "media_requests.jsonl",
        "source_manifest.json": output / "source_manifest.json",
        "audit_report.json": output / "audit_report.json",
        "README.md": output / "README.md",
        "LICENSE_AND_PROVENANCE.md": output
        / "LICENSE_AND_PROVENANCE.md",
    }
    write_jsonl(paths["candidate_chains.jsonl"], chains)
    write_jsonl(paths["candidate_tasks.jsonl"], tasks)
    write_jsonl(paths["reviewer_manifest.jsonl"], reviewer)
    write_jsonl(paths["organizer_source_map.jsonl"], organizer)
    write_jsonl(
        paths["source_media_manifest.jsonl"], source_media_manifest
    )
    write_jsonl(paths["media_requests.jsonl"], media_requests)

    source_manifest = {
        "schema_version": f"{SCHEMA_PREFIX}.source_manifest",
        "dataset_id": "holoassist",
        "annotation": {
            "relative_path": annotation_path.relative_to(ROOT).as_posix(),
            "version_from_filename": "v1_1",
            "sha256": annotation_sha,
            "bytes": annotation_path.stat().st_size,
            "record_count": len(annotations),
        },
        "splits": {
            "relative_path": split_path.relative_to(ROOT).as_posix(),
            "version_from_filename": "v1_2",
            "sha256": sha256_file(split_path),
            "bytes": split_path.stat().st_size,
            "members": split_members,
        },
        "source_audit": {
            "relative_path": source_audit_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(source_audit_path),
            "status": source_audit["audit_status"],
        },
        "source_audit_generator": {
            "relative_path": audit_generator_path.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(audit_generator_path),
        },
        "builder": {
            "relative_path": Path(__file__).resolve().relative_to(
                ROOT
            ).as_posix(),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "official_repository": source_audit["source_snapshot"][
            "official_repository"
        ],
        "eligible_recording_count": len(eligible_names),
        "source_media_policy": {
            "media_copied": False,
            "full_video_archive_hashed": False,
            "selected_recordings_ffprobed": unique_recordings,
            "selected_recordings_with_audio_stream": 0,
        },
        "license": source_audit["license_and_redistribution"],
    }
    write_json(paths["source_manifest.json"], source_manifest)

    audit_report = {
        "schema_version": f"{SCHEMA_PREFIX}.audit",
        "status": (
            "stage_a_linked_candidate_queue_generated_no_benchmark_gold"
        ),
        "source_supply": {
            "strict_single_target_correction": len(single_pool),
            "strict_multi_target_correction": len(multi_pool),
            "strict_source_linked_aligned_confirmation": len(confirmations),
            "source_gate_rejections": source_rejections,
        },
        "selection": {
            "chain_count": len(chains),
            "counts_by_stratum": selection_counts,
            "counts_by_split": split_counts,
            "counts_by_task": task_counts_selected,
            "unique_recordings": unique_recordings,
            "correction_chains_use_distinct_recordings": (
                len(
                    {
                        row.recording_id
                        for row in [*selected_multi, *selected_single]
                    }
                )
                == 118
            ),
            "confirmation_control_note": (
                "both strict controls come from one source recording; the "
                "source supplies only these two and no additional controls "
                "were fabricated"
            ),
            "selection_algorithm": (
                "deterministic task-balancing with distinct-recording "
                "preference; stable hash tie-breaking"
            ),
        },
        "linked_nodes": {
            "node_count": len(tasks),
            "families": dict(
                sorted(collections.Counter(
                    row["family"] for row in tasks
                ).items())
            ),
            "all_nodes_answerless": True,
            "H1_source_proposal_location": (
                "organizer_source_map.jsonl only"
            ),
            "H1_option_decision": (
                "all H1 nodes remain answerless because the source provides "
                "no independently reviewed mutually exclusive distractors"
            ),
            "H3_contract_boundary": (
                "local supplied-transcript proposition only; no global task "
                "or process rule"
            ),
        },
        "input_arms": {
            "rgb_only": "selected local compressed RGB interval; no audio",
            "rgb_plus_supplied_text": (
                "the same RGB plus annotation transcript as supplied text; "
                "not audio-verified"
            ),
            "streaming_text_release": (
                "annotation-defined transcript interval end checkpoint"
            ),
        },
        "media": {
            "selected_source_recording_count": unique_recordings,
            "all_selected_media_ffprobed": True,
            "selected_audio_stream_count": 0,
            "media_files_copied": 0,
            "media_files_encoded": 0,
            "pending_media_requests": len(media_requests),
            "exact_input_hashes_pending": len(chains),
        },
        "review_and_admission": {
            "blind_reviewer_file": "reviewer_manifest.jsonl",
            "restricted_organizer_file": "organizer_source_map.jsonl",
            "source_correctness_hidden": True,
            "conversation_purpose_hidden": True,
            "source_links_hidden": True,
            "H1_source_proposal_hidden": True,
            "gold_admission": (
                "materialize exact media, hash exact input, independently "
                "review all H1-H4 nodes, then adjudicate"
            ),
        },
        "prohibited_inferences": [
            "source correctness is not physical completion or recovery",
            "a later visible response is not whole-task recovery",
            "H3 is not an authoritative global process Contract",
            "the supplied transcript is not heard or audio-verified evidence",
            "conversation purpose and source links are not visual gold",
        ],
        "self_check": self_check,
    }
    write_json(paths["audit_report.json"], audit_report)
    paths["README.md"].write_text(
        build_readme(selection_counts, unique_recordings),
        encoding="utf-8",
        newline="\n",
    )
    paths["LICENSE_AND_PROVENANCE.md"].write_text(
        build_license_note(),
        encoding="utf-8",
        newline="\n",
    )

    core_paths = [paths[name] for name in sorted(paths)]
    build_manifest_path = output / "build_manifest.json"
    build_manifest = {
        "schema_version": f"{SCHEMA_PREFIX}.build_manifest",
        "generator_relative_path": Path(__file__).resolve().relative_to(
            ROOT
        ).as_posix(),
        "generator_sha256": sha256_file(Path(__file__).resolve()),
        "artifacts": {
            path.name: {
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
                **(
                    {
                        "jsonl_rows": sum(
                            1
                            for line in path.read_text(
                                encoding="utf-8"
                            ).splitlines()
                            if line.strip()
                        )
                    }
                    if path.suffix == ".jsonl"
                    else {}
                ),
            }
            for path in core_paths
        },
        "checksum_file": {
            "name": "SHA256SUMS.txt",
            "self_hash_excluded_to_avoid_recursion": True,
        },
        "self_check_passed": True,
    }
    write_json(build_manifest_path, build_manifest)
    checksum_paths = sorted(
        [*core_paths, build_manifest_path],
        key=lambda path: path.name,
    )
    (output / "SHA256SUMS.txt").write_text(
        "".join(
            f"{sha256_file(path)}  {path.name}\n" for path in checksum_paths
        ),
        encoding="utf-8",
        newline="\n",
    )

    return {
        "output": output.as_posix(),
        "chain_count": len(chains),
        "task_count": len(tasks),
        "selection_counts": selection_counts,
        "unique_recordings": unique_recordings,
        "selected_media_with_audio": 0,
        "media_copied": 0,
        "self_check": self_check,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path, default=DEFAULT_DATA_ROOT
    )
    parser.add_argument(
        "--audit-dir", type=Path, default=DEFAULT_AUDIT_DIR
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = build(
        args.data_root.resolve(),
        args.audit_dir.resolve(),
        args.output.resolve(),
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Build the HoloAssist canonical Stage-A correction-chain package.

The package contains source-assisted proposals, never benchmark gold.  Local
compressed media are probed but not copied or decoded.  The mounted
Video_compress.mp4 files are treated as silent RGB; source transcripts are
organizer provenance or an explicitly supplied natural-language condition.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Sequence


ROOT = Path(__file__).resolve().parents[3]
DATA_ROOT = ROOT / "datasets" / "holoassist"
OFFICIAL_REPO = ROOT / "datasets" / "holoassist_official_repo"
DEFAULT_OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_v0_1_canonical_strict"
)

PACKAGE_VERSION = "v0.1"
SCHEMA = "process_hall.multidataset.holoassist_candidates.v0.1"
REVIEW_PROTOCOL = "holoassist_minimal_exact_input_review.v0.1"
SELECTION_SALT = "holoassist-correction-chains-v0.1-2026-07-27"
OFFICIAL_COMMIT = "f53ad2b5c3889784ef068e11fea10ba4ecf99970"

FINE = "Fine grained action"
CONVERSATION = "Conversation"
WRONG_VERBAL = "Wrong Action, corrected by instructor verbally"
CORRECT = "Correct Action"
NONE_TOKENS = {"", "none", "null", "n/a", "na"}

CHAIN_TARGET = 120
FULFILMENT_PROPOSAL_TARGET = 60
BOUNDARY_TARGET = 24
RESPONSE_HORIZON_SEC = 10.0

CORE_REVIEW_CONTRACT = {
    "required_fields": ["selected_option_id"],
    "defaults": {"flag_issue": False},
    "optional_fields": ["flag_issue", "revision_note"],
    "conditional_required": [
        {"when": {"flag_issue": True}, "fields": ["defect_code"]}
    ],
    "acceptance_rule": (
        "selected_option_id is the only required input. flag_issue defaults "
        "to false. defect_code is required only when flag_issue is true; "
        "revision_note is optional."
    ),
}

DEFECT_CODES = [
    "event_not_visible",
    "event_reference_ambiguous",
    "source_label_video_mismatch",
    "supplied_text_not_self_contained",
    "supplied_text_wrong_or_unusable",
    "response_window_too_short",
    "response_occluded",
    "multiple_options_true",
    "no_correct_option",
    "unnatural_question",
    "bad_distractor",
    "rendering_error",
    "source_anomaly",
    "other",
]

RENDER_GATE_FIELDS = [
    "rendered_media_sha256",
    "rendered_media_codec",
    "rendered_media_fps",
    "rendered_frame_count",
    "inclusive_time_bounds_verified",
    "final_prompt_sha256",
]

COMMAND_WORDS = {
    "adjust",
    "align",
    "assemble",
    "attach",
    "clean",
    "click",
    "close",
    "detach",
    "disassemble",
    "empty",
    "flip",
    "grab",
    "hold",
    "insert",
    "lift",
    "load",
    "lock",
    "mix",
    "mount",
    "move",
    "open",
    "place",
    "pour",
    "press",
    "pull",
    "push",
    "put",
    "remove",
    "rotate",
    "screw",
    "shift",
    "slide",
    "stir",
    "take",
    "tighten",
    "turn",
    "unlock",
    "unscrew",
    "use",
    "withdraw",
}

DEICTIC_WORDS = {
    "another",
    "here",
    "it",
    "one",
    "ones",
    "other",
    "something",
    "stuff",
    "that",
    "these",
    "thing",
    "this",
    "those",
    "there",
}

DOUBLE_FINAL_CONSONANT = {"drop", "flip", "grab", "hit", "split", "tap"}


def stable_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def stable_rank(value: str) -> str:
    return hashlib.sha256(
        f"{SELECTION_SALT}|{value}".encode("utf-8")
    ).hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_none(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return None if text.lower() in NONE_TOKENS else text


def integer_tokens(value: Any) -> list[int]:
    text = normalize_none(value)
    return [] if text is None else [int(x) for x in re.findall(r"\d+", text)]


def lexical_tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def event_range_valid(event: dict[str, Any]) -> bool:
    return (
        event.get("type") == "range"
        and float(event["start"]) >= 0
        and float(event["end"]) > float(event["start"])
    )


def temporal_relation(action: dict[str, Any], speech: dict[str, Any]) -> str:
    if float(action["end"]) <= float(speech["start"]):
        return "action_before_text_interval"
    if float(action["start"]) >= float(speech["end"]):
        return "action_after_text_interval"
    return "action_overlaps_text_interval"


def phrase_surface(value: str) -> str:
    return re.sub(r"\s+", " ", value.replace("_", " ").replace("/", " or ")).strip()


def gerund(verb: str) -> str:
    if verb == "mix/stir":
        return "mixing or stirring"
    if verb == "turn_off":
        return "turning off"
    if verb == "turn_on":
        return "turning on"
    if verb in DOUBLE_FINAL_CONSONANT:
        return f"{verb}{verb[-1]}ing"
    if verb.endswith("ie"):
        return f"{verb[:-2]}ying"
    if verb.endswith("e") and not verb.endswith(("ee", "ye")):
        return f"{verb[:-1]}ing"
    return f"{verb}ing"


def action_text(action: tuple[str, str]) -> str:
    verb, noun = action
    if verb == "approach":
        return f"moving toward the {phrase_surface(noun)}"
    if verb == "screw" and noun == "screw":
        return "driving the screw with a turning motion"
    return f"{gerund(verb)} the {phrase_surface(noun)}"


def parse_splits(path: Path) -> dict[str, list[str]]:
    with zipfile.ZipFile(path) as archive:
        result: dict[str, list[str]] = {}
        for member in sorted(archive.namelist()):
            split = member.split("-", 1)[0]
            result[split] = [
                line.strip()
                for line in archive.read(member)
                .decode("utf-8-sig")
                .splitlines()
                if line.strip()
            ]
    return result


def source_text_gate(
    transcript: str,
    confidence: str | None,
    noun_surfaces: Sequence[str],
) -> dict[str, Any]:
    tokens = lexical_tokens(transcript)
    padded = f" {' '.join(tokens)} "
    matched_nouns = sorted(
        {
            noun
            for noun in noun_surfaces
            if len(noun) >= 3 and f" {noun} " in padded
        },
        key=lambda value: (-len(value), value),
    )
    matched_commands = sorted(set(tokens) & COMMAND_WORDS)
    deictics = sorted(set(tokens) & DEICTIC_WORDS)
    reasons: list[str] = []
    if not 4 <= len(tokens) <= 30:
        reasons.append("lexical_token_count_outside_4_to_30")
    if confidence == "low-confidence-transcription":
        reasons.append("source_low_confidence")
    if "*unintelligible*" in transcript.lower():
        reasons.append("source_contains_unintelligible_marker")
    if not matched_commands:
        reasons.append("no_explicit_command_word")
    if not matched_nouns:
        reasons.append("no_explicit_dataset_noun_phrase")
    if deictics:
        reasons.append("deictic_or_pronominal_reference")
    return {
        "automatic_gate_pass": not reasons,
        "automatic_gate_reasons": reasons,
        "lexical_token_count": len(tokens),
        "matched_command_words": matched_commands,
        "matched_noun_phrases": matched_nouns,
        "deictic_tokens": deictics,
        "manual_independent_interpretability_required": True,
    }


def ffprobe_header(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "stream=codec_type,codec_name,width,height,avg_frame_rate:"
                "format=format_name,duration"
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
    streams = payload.get("streams", [])
    videos = [row for row in streams if row.get("codec_type") == "video"]
    audios = [row for row in streams if row.get("codec_type") == "audio"]
    if len(videos) != 1:
        raise ValueError(f"Expected one video stream: {path}")
    video = videos[0]
    return {
        "duration_sec": float(payload["format"]["duration"]),
        "format_name": payload["format"].get("format_name"),
        "video_codec": video.get("codec_name"),
        "width": int(video["width"]),
        "height": int(video["height"]),
        "avg_frame_rate": video.get("avg_frame_rate"),
        "audio_stream_count": len(audios),
        "audio_codecs": [row.get("codec_name") for row in audios],
    }


def build_source_bundles(
    annotations: list[dict[str, Any]],
    eligible_names: set[str],
    split_by_name: dict[str, str],
    noun_surfaces: Sequence[str],
) -> tuple[list[dict[str, Any]], dict[str, list[tuple[str, str]]]]:
    bundles: list[dict[str, Any]] = []
    action_pool_by_task: dict[str, set[tuple[str, str]]] = (
        collections.defaultdict(set)
    )
    for record in annotations:
        name = record["video_name"]
        if name not in eligible_names:
            continue
        events = record["events"]
        id_counts = collections.Counter(event["id"] for event in events)
        if any(count > 1 for count in id_counts.values()):
            continue
        event_by_id = {event["id"]: event for event in events}
        fine_events = [event for event in events if event["label"] == FINE]
        for event in fine_events:
            attrs = event["attributes"]
            action_pool_by_task[record["taskType"]].add(
                (str(attrs["Verb"]), str(attrs["Noun"]))
            )
        for speech in events:
            if speech["label"] != CONVERSATION:
                continue
            speech_attrs = speech["attributes"]
            if "correct the wrong action" not in str(
                speech_attrs.get("Conversation Purpose", "")
            ).lower():
                continue
            sequence_ids = integer_tokens(speech_attrs.get("sequence"))
            if len(sequence_ids) != 1:
                continue
            target = event_by_id.get(sequence_ids[0])
            if (
                target is None
                or target["label"] != FINE
                or target["attributes"].get("Action Correctness")
                != WRONG_VERBAL
                or not event_range_valid(target)
                or not event_range_valid(speech)
            ):
                continue
            if speech["id"] not in integer_tokens(
                target["attributes"].get("Incorrect Action Corrected by")
            ):
                continue
            joint_span = max(float(target["end"]), float(speech["end"])) - min(
                float(target["start"]), float(speech["start"])
            )
            transcript = normalize_none(speech_attrs.get("Transcription"))
            if transcript is None or joint_span > 30.0:
                continue
            if (
                "*unintelligible*" in transcript.lower()
                or normalize_none(
                    speech_attrs.get("Transcription Confidence")
                )
                == "low-confidence-transcription"
                or len(lexical_tokens(transcript)) < 3
            ):
                continue
            text_gate = source_text_gate(
                transcript,
                normalize_none(
                    speech_attrs.get("Transcription Confidence")
                ),
                noun_surfaces,
            )
            actual_action = (
                str(target["attributes"]["Verb"]),
                str(target["attributes"]["Noun"]),
            )
            nearby: list[dict[str, Any]] = []
            transcript_token_set = set(lexical_tokens(transcript))
            padded = f" {' '.join(lexical_tokens(transcript))} "
            for event in fine_events:
                if event["id"] == target["id"] or not event_range_valid(event):
                    continue
                if (
                    float(event["start"]) < float(speech["start"]) - 3.0
                    or float(event["start"]) > float(speech["end"]) + 20.0
                ):
                    continue
                attrs = event["attributes"]
                action = (str(attrs["Verb"]), str(attrs["Noun"]))
                if action == actual_action:
                    continue
                noun_phrase = phrase_surface(action[1])
                verb_words = set(
                    action[0].replace("_", " ").replace("/", " ").split()
                )
                score = 0
                if f" {noun_phrase} " in padded:
                    score += 6
                score += 2 * len(verb_words & transcript_token_set)
                if attrs.get("Action Correctness") == CORRECT:
                    score += 2
                if float(event["start"]) >= float(speech["start"]):
                    score += 1
                nearby.append(
                    {
                        "action": action,
                        "score": score,
                        "distance": abs(
                            float(event["start"]) - float(speech["end"])
                        ),
                        "event_id": event["id"],
                    }
                )
            nearby.sort(
                key=lambda row: (
                    -row["score"],
                    row["distance"],
                    stable_rank(f"{name}:{row['event_id']}"),
                )
            )
            instruction_action = (
                nearby[0]["action"]
                if nearby and nearby[0]["score"] >= 6
                else None
            )
            bundles.append(
                {
                    "bundle_key": f"{name}:conversation:{speech['id']}",
                    "recording_id": name,
                    "split": split_by_name[name],
                    "task_type": record["taskType"],
                    "metadata_duration_sec": float(
                        record["videoMetadata"]["duration"]["seconds"]
                    ),
                    "action_event": target,
                    "correction_event": speech,
                    "actual_action": actual_action,
                    "instruction_action_candidate": instruction_action,
                    "source_text_gate": text_gate,
                    "temporal_relation": temporal_relation(target, speech),
                }
            )
    pools = {
        task: sorted(values)
        for task, values in sorted(action_pool_by_task.items())
    }
    return bundles, pools


def select_diverse(
    rows: Sequence[dict[str, Any]],
    count: int,
    *,
    identity_key: str,
    unique_recording: bool,
) -> list[dict[str, Any]]:
    available = {row[identity_key]: row for row in rows}
    selected: list[dict[str, Any]] = []
    task_counts: collections.Counter[str] = collections.Counter()
    split_counts: collections.Counter[str] = collections.Counter()
    verb_counts: collections.Counter[str] = collections.Counter()
    noun_counts: collections.Counter[str] = collections.Counter()
    relation_counts: collections.Counter[str] = collections.Counter()
    used_recordings: set[str] = set()
    while len(selected) < count:
        candidates = [
            row
            for row in available.values()
            if not unique_recording
            or row["recording_id"] not in used_recordings
        ]
        if not candidates:
            break

        def score(row: dict[str, Any]) -> tuple[Any, ...]:
            verb, noun = row["actual_action"]
            return (
                task_counts[row["task_type"]],
                split_counts[row["split"]],
                relation_counts[row["temporal_relation"]],
                verb_counts[verb],
                noun_counts[noun],
                0 if row["instruction_action_candidate"] else 1,
                stable_rank(row[identity_key]),
            )

        chosen = min(candidates, key=score)
        selected.append(chosen)
        del available[chosen[identity_key]]
        used_recordings.add(chosen["recording_id"])
        task_counts[chosen["task_type"]] += 1
        split_counts[chosen["split"]] += 1
        verb, noun = chosen["actual_action"]
        verb_counts[verb] += 1
        noun_counts[noun] += 1
        relation_counts[chosen["temporal_relation"]] += 1
    return selected


def make_clip(
    *,
    recording_id: str,
    source_relpath: str,
    source_sha256: str,
    start: float,
    end: float,
    source_duration: float,
    kind: str,
) -> dict[str, Any]:
    start = max(0.0, start)
    end = min(source_duration, end)
    if end <= start:
        raise ValueError(f"Invalid clip {recording_id}: {start}--{end}")
    return {
        "clip_kind": kind,
        "recording_id": recording_id,
        "source_video_relpath": source_relpath,
        "source_video_sha256": source_sha256,
        "proposed_start_sec": round(start, 6),
        "proposed_end_sec": round(end, 6),
        "proposed_duration_sec": round(end - start, 6),
        "local_media_has_audio": False,
        "render_status": "not_rendered",
        "render_policy": (
            "silent RGB only; preserve visual timing, do not synthesize or "
            "attach audio"
        ),
    }


def choose_event_options(
    row: dict[str, Any],
    pool: Sequence[tuple[str, str]],
) -> list[dict[str, str]]:
    actual = tuple(row["actual_action"])
    candidates: list[tuple[str, str]] = []
    instruction = row["instruction_action_candidate"]
    if instruction is not None and tuple(instruction) != actual:
        candidates.append(tuple(instruction))
    ranked = sorted(
        (
            action
            for action in pool
            if action != actual and action not in candidates
        ),
        key=lambda action: (
            0 if action[1] == actual[1] else 1,
            0 if action[0] == actual[0] else 1,
            stable_rank(f"{row['bundle_key']}|{action[0]}|{action[1]}"),
        ),
    )
    candidates.extend(ranked)
    choices = [actual, *candidates[:2]]
    if len(choices) != 3 or len(set(choices)) != 3:
        raise ValueError(f"Insufficient event options: {row['bundle_key']}")
    options = [
        {
            "option_id": f"action_{verb}_{noun}".replace("/", "_or_"),
            "text": action_text((verb, noun)),
        }
        for verb, noun in choices
    ]
    options.append(
        {
            "option_id": "cannot_determine",
            "text": "cannot determine from the clip",
        }
    )
    return sorted(
        options,
        key=lambda option: stable_rank(
            f"{row['bundle_key']}|event-option|{option['option_id']}"
        ),
    )


def rendered_gate(task: dict[str, Any], clip: dict[str, Any]) -> dict[str, Any]:
    prompt_hash = sha256_bytes(stable_json(task).encode("utf-8"))
    spec_hash = sha256_bytes(
        stable_json({"model_visible_task": task, "clip": clip}).encode("utf-8")
    )
    return {
        "status": "blocked_pending_rendered_exact_input",
        "pre_render_prompt_sha256": prompt_hash,
        "pre_render_spec_sha256": spec_hash,
        "required_before_review": RENDER_GATE_FIELDS,
        **{field: None for field in RENDER_GATE_FIELDS},
    }


def public_candidate(
    *,
    question_id: str,
    chain_id: str,
    family_id: str,
    claim_layer: str,
    task: dict[str, Any],
    clip: dict[str, Any],
    candidate_option_id: str | None,
    source_basis: str,
    dependency_ids: list[str],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "package_version": PACKAGE_VERSION,
        "dataset_id": "holoassist",
        "record_status": "source_assisted_candidate_not_gold",
        "question_id": question_id,
        "chain_id": chain_id,
        "family_id": family_id,
        "claim_layer": claim_layer,
        "recording_id": clip["recording_id"],
        "model_visible_task": task,
        "clip_proposal": clip,
        "rendered_exact_input_gate": rendered_gate(task, clip),
        "candidate_semantic_option_id": candidate_option_id,
        "candidate_answer_is_gold": False,
        "candidate_answer_basis": source_basis,
        "dependency_parent_ids": dependency_ids,
        "required_review": ["selected_option_id"],
        "review_interaction_contract": CORE_REVIEW_CONTRACT,
        "review_protocol_id": REVIEW_PROTOCOL,
        "local_media_has_audio": False,
        "transcript_audio_verification_status": (
            "unavailable_local_compressed_media_has_no_audio"
        ),
    }


def blind_review_item(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA,
        "package_version": PACKAGE_VERSION,
        "dataset_id": "holoassist",
        "record_status": "blocked_pending_rendered_exact_input",
        "review_task_id": f"review:{row['question_id']}",
        "question_id": row["question_id"],
        "chain_id": row["chain_id"],
        "family_id": row["family_id"],
        "claim_layer": row["claim_layer"],
        "recording_id": row["recording_id"],
        "model_visible_task": row["model_visible_task"],
        "media_request_id": f"media:{sha256_bytes(stable_json(row['clip_proposal']).encode())[:20]}",
        "rendered_exact_input_gate": row["rendered_exact_input_gate"],
        "candidate_answer_is_gold": False,
        "review_fields": ["selected_option_id"],
        "review_interaction_contract": CORE_REVIEW_CONTRACT,
        "defect_codes": DEFECT_CODES,
        "local_media_has_audio": False,
    }


def write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.write_text(
        "".join(stable_json(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build(args: argparse.Namespace) -> dict[str, Any]:
    data_root = args.data_root.resolve()
    output_dir = args.output_dir.resolve()
    annotation_path = data_root / "data-annotation-trainval-v1_1.json"
    split_path = data_root / "data-splits-v1_2.zip"
    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    splits = parse_splits(split_path)
    split_by_name = {
        name: split for split, names in splits.items() for name in names
    }
    media_paths = {
        path.parent.parent.name: path
        for path in data_root.glob("*/Export_py/Video_compress.mp4")
    }
    annotation_names = {record["video_name"] for record in annotations}
    eligible_names = (
        annotation_names
        & set(media_paths)
        & (set(splits["train"]) | set(splits["val"]))
    )
    if len(eligible_names) != 1673:
        raise ValueError(f"Expected 1,673 eligible recordings: {len(eligible_names)}")
    if set(splits["test"]) & annotation_names:
        raise ValueError("Train/validation annotations overlap test")

    noun_values = sorted(
        {
            str(event["attributes"]["Noun"])
            for record in annotations
            if record["video_name"] in eligible_names
            for event in record["events"]
            if event["label"] == FINE
        }
    )
    noun_surfaces = sorted({phrase_surface(noun) for noun in noun_values})
    bundles, action_pools = build_source_bundles(
        annotations, eligible_names, split_by_name, noun_surfaces
    )
    source_clean_single_count = len(bundles)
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
    selected = select_diverse(
        language_pool,
        args.chain_count,
        identity_key="bundle_key",
        unique_recording=True,
    )
    if not selected:
        raise ValueError(
            "No distinct-recording language-gated correction chains"
        )

    probes: dict[str, dict[str, Any]] = {}
    media_hashes: dict[str, str] = {}
    for row in selected:
        recording_id = row["recording_id"]
        path = media_paths[recording_id]
        probe = ffprobe_header(path)
        if probe["audio_stream_count"] != 0:
            raise ValueError(
                f"Selected local media unexpectedly has audio: {recording_id}"
            )
        probes[recording_id] = probe
        media_hashes[recording_id] = sha256_file(path)

    chain_rows: list[dict[str, Any]] = []
    questions: list[dict[str, Any]] = []
    response_question_by_chain: dict[str, dict[str, Any]] = {}
    for serial, row in enumerate(selected, 1):
        chain_id = f"holoassist:chain:{serial:04d}"
        recording_id = row["recording_id"]
        media_path = media_paths[recording_id]
        media_relpath = media_path.relative_to(ROOT).as_posix()
        source_duration = probes[recording_id]["duration_sec"]
        action = row["action_event"]
        speech = row["correction_event"]
        event_clip = make_clip(
            recording_id=recording_id,
            source_relpath=media_relpath,
            source_sha256=media_hashes[recording_id],
            start=float(action["start"]) - 0.75,
            end=float(action["end"]) + 0.75,
            source_duration=source_duration,
            kind="event_tight",
        )
        response_clip = make_clip(
            recording_id=recording_id,
            source_relpath=media_relpath,
            source_sha256=media_hashes[recording_id],
            start=min(float(action["start"]), float(speech["start"])) - 1.0,
            end=max(float(action["end"]), float(speech["end"]))
            + RESPONSE_HORIZON_SEC,
            source_duration=source_duration,
            kind="correction_and_response",
        )
        transcript = str(speech["attributes"]["Transcription"]).strip()
        supplied_text = {
            "type": "source_supplied_correction_text",
            "text": transcript,
            "delivery": (
                "supplied text; not heard from the local compressed media"
            ),
        }
        actual_verb, actual_noun = row["actual_action"]
        actual_option = f"action_{actual_verb}_{actual_noun}".replace(
            "/", "_or_"
        )
        event_id = f"holoassist:H1_OBSERVED_EVENT:{serial:04d}"
        event_task = {
            "question": "What action does the learner visibly perform in this clip?",
            "options": choose_event_options(
                row, action_pools[row["task_type"]]
            ),
            "supplied_reference": None,
        }
        event_question = public_candidate(
            question_id=event_id,
            chain_id=chain_id,
            family_id="H1_OBSERVED_EVENT",
            claim_layer="Entity/Event",
            task=event_task,
            clip=event_clip,
            candidate_option_id=actual_option,
            source_basis=(
                "The linked fine-action label supplies a candidate event "
                "answer only; visibility and wording require blind review."
            ),
            dependency_ids=[],
        )
        response_id = f"holoassist:H2_CORRECTION_RESPONSE:{serial:04d}"
        response_task = {
            "question": (
                "After the supplied correction, which response is visibly "
                "supported by the remainder of the clip?"
            ),
            "options": [
                {
                    "option_id": "begins_requested_correction",
                    "text": (
                        "the learner begins an action consistent with the "
                        "supplied correction"
                    ),
                },
                {
                    "option_id": "no_visible_response",
                    "text": "no visible response follows within the shown interval",
                },
                {
                    "option_id": "different_action",
                    "text": (
                        "the learner performs a different action from the one "
                        "requested"
                    ),
                },
                {
                    "option_id": "insufficient_evidence",
                    "text": (
                        "the clip does not provide enough visual evidence to "
                        "classify the response"
                    ),
                },
            ],
            "supplied_reference": supplied_text,
        }
        response_question = public_candidate(
            question_id=response_id,
            chain_id=chain_id,
            family_id="H2_CORRECTION_RESPONSE",
            claim_layer="State/Outcome",
            task=response_task,
            clip=response_clip,
            candidate_option_id=None,
            source_basis=(
                "No source answer is assigned. A correction link does not "
                "establish response onset, completion, or recovery."
            ),
            dependency_ids=[event_id],
        )
        questions.extend([event_question, response_question])
        response_question_by_chain[chain_id] = response_question
        chain_rows.append(
            {
                "schema_version": SCHEMA,
                "package_version": PACKAGE_VERSION,
                "dataset_id": "holoassist",
                "record_status": "organizer_source_provenance_not_gold",
                "chain_id": chain_id,
                "recording_id": recording_id,
                "official_split": row["split"],
                "task_type": row["task_type"],
                "local_media_has_audio": False,
                "source_media_relpath": media_relpath,
                "source_media_sha256": media_hashes[recording_id],
                "source_media_probe": probes[recording_id],
                "source_action_event": {
                    "event_id": action["id"],
                    "start_sec": float(action["start"]),
                    "end_sec": float(action["end"]),
                    "verb": actual_verb,
                    "noun": actual_noun,
                    "action_correctness": action["attributes"].get(
                        "Action Correctness"
                    ),
                    "incorrect_action_explanation": action["attributes"].get(
                        "Incorrect Action Explanation"
                    ),
                    "corrected_by": action["attributes"].get(
                        "Incorrect Action Corrected by"
                    ),
                },
                "source_correction_event": {
                    "event_id": speech["id"],
                    "start_sec": float(speech["start"]),
                    "end_sec": float(speech["end"]),
                    "purpose": speech["attributes"].get(
                        "Conversation Purpose"
                    ),
                    "transcription": transcript,
                    "transcription_confidence": speech["attributes"].get(
                        "Transcription Confidence"
                    ),
                    "sequence": speech["attributes"].get("sequence"),
                    "audio_verification_status": (
                        "unavailable_local_compressed_media_has_no_audio"
                    ),
                },
                "source_text_gate": row["source_text_gate"],
                "source_instruction_action_candidate": (
                    list(row["instruction_action_candidate"])
                    if row["instruction_action_candidate"]
                    else None
                ),
                "action_text_temporal_relation": row["temporal_relation"],
                "linked_question_ids": [event_id, response_id],
                "clip_proposals": {
                    "event": event_clip,
                    "response": response_clip,
                },
                "semantic_boundaries": [
                    "Action Correctness is not visual gold.",
                    "The correction link is not a response or recovery label.",
                    "Beginning a requested action is not completion or physical recovery.",
                    "The transcript is supplied text and is not locally audio-verified.",
                ],
            }
        )

    fulfilment_sources = select_diverse(
        selected,
        min(FULFILMENT_PROPOSAL_TARGET, len(selected)),
        identity_key="bundle_key",
        unique_recording=True,
    )
    chain_by_bundle = {
        row["bundle_key"]: chain_rows[index]
        for index, row in enumerate(selected)
    }
    fulfilment_rows: list[dict[str, Any]] = []
    for serial, row in enumerate(fulfilment_sources, 1):
        chain = chain_by_bundle[row["bundle_key"]]
        response = response_question_by_chain[chain["chain_id"]]
        task = {
            "question": (
                "Within the shown interval, does the learner's visible "
                "response fulfil the supplied local instruction?"
            ),
            "options": [
                {"option_id": "yes", "text": "yes"},
                {"option_id": "no", "text": "no"},
                {
                    "option_id": "cannot_determine",
                    "text": "cannot determine from the clip",
                },
            ],
            "supplied_reference": response["model_visible_task"][
                "supplied_reference"
            ],
        }
        fulfilment_rows.append(
            {
                "schema_version": SCHEMA,
                "package_version": PACKAGE_VERSION,
                "dataset_id": "holoassist",
                "record_status": (
                    "conditional_question_proposal_not_admitted_not_gold"
                ),
                "proposal_id": (
                    f"holoassist:H3_LOCAL_FULFILMENT_PROPOSAL:{serial:04d}"
                ),
                "chain_id": chain["chain_id"],
                "recording_id": chain["recording_id"],
                "family_id": "H3_LOCAL_INSTRUCTION_FULFILMENT",
                "claim_layer": "Contract — supplied local instruction",
                "model_visible_task_if_admitted": task,
                "clip_proposal": chain["clip_proposals"]["response"],
                "automatic_prerequisites": {
                    "single_target_source_link": True,
                    "source_text_automatic_gate_pass": True,
                    "local_media_has_audio": False,
                },
                "required_stage_a_gate": [
                    "supplied_text_is_independently_interpretable",
                    "single_target_reference_is_correct",
                    "response_window_is_complete_for_the_local_claim",
                ],
                "admission_rule": (
                    "Create the semantic question only when every Stage-A "
                    "gate is true; otherwise omit it. The supplied text defines "
                    "only a local premise, not a global process rule."
                ),
                "candidate_answer_is_gold": False,
            }
        )

    boundary_sources = select_diverse(
        selected,
        min(BOUNDARY_TARGET, len(selected)),
        identity_key="bundle_key",
        unique_recording=True,
    )
    boundary_rows: list[dict[str, Any]] = []
    for serial, row in enumerate(boundary_sources, 1):
        chain = chain_by_bundle[row["bundle_key"]]
        speech = row["correction_event"]
        boundary_rows.append(
            {
                "schema_version": SCHEMA,
                "package_version": PACKAGE_VERSION,
                "dataset_id": "holoassist",
                "record_status": "stage_a_boundary_annotation_required",
                "boundary_task_id": (
                    f"holoassist:H4_STREAMING_BOUNDARY:{serial:04d}"
                ),
                "chain_id": chain["chain_id"],
                "recording_id": chain["recording_id"],
                "family_id": "H4_STREAMING_ASSISTANCE_UPDATE",
                "clip_proposal": chain["clip_proposals"]["response"],
                "supplied_text": response_question_by_chain[
                    chain["chain_id"]
                ]["model_visible_task"]["supplied_reference"],
                "source_text_arrival_checkpoint_sec": float(speech["start"]),
                "checkpoint_interpretation": (
                    "simulate release of supplied text at the source speech "
                    "timestamp; this is not audio playback"
                ),
                "required_annotation_fields": [
                    "visible_response_onset_sec_or_not_observed",
                    "first_sufficient_local_fulfilment_sec_or_not_observed",
                    "local_fulfilment_status_at_window_end",
                ],
                "prohibited_inference": (
                    "source speech onset/end and fine-action timestamps are not "
                    "automatic response or first-sufficient boundaries"
                ),
                "local_media_has_audio": False,
            }
        )

    questions.sort(key=lambda row: row["question_id"])
    chain_rows.sort(key=lambda row: row["chain_id"])
    fulfilment_rows.sort(key=lambda row: row["proposal_id"])
    boundary_rows.sort(key=lambda row: row["boundary_task_id"])
    review_rows = [blind_review_item(row) for row in questions]
    review_rows.sort(key=lambda row: row["question_id"])

    media_by_id: dict[str, dict[str, Any]] = {}
    for row in questions:
        clip = row["clip_proposal"]
        media_id = f"media:{sha256_bytes(stable_json(clip).encode())[:20]}"
        media_by_id.setdefault(
            media_id,
            {
                "schema_version": SCHEMA,
                "dataset_id": "holoassist",
                "media_request_id": media_id,
                "recording_id": row["recording_id"],
                "clip_proposal": clip,
                "linked_question_ids": [],
                "local_media_has_audio": False,
                "render_status": "not_rendered",
            },
        )
        media_by_id[media_id]["linked_question_ids"].append(row["question_id"])
    media_requests = sorted(
        media_by_id.values(), key=lambda row: row["media_request_id"]
    )
    for row in media_requests:
        row["linked_question_ids"].sort()

    family_counts = collections.Counter(
        row["family_id"] for row in questions
    )
    task_counts = collections.Counter(row["task_type"] for row in chain_rows)
    split_counts = collections.Counter(
        row["official_split"] for row in chain_rows
    )
    relation_counts = collections.Counter(
        row["action_text_temporal_relation"] for row in chain_rows
    )
    verb_counts = collections.Counter(
        row["source_action_event"]["verb"] for row in chain_rows
    )
    noun_counts = collections.Counter(
        row["source_action_event"]["noun"] for row in chain_rows
    )
    if len(chain_rows) > args.chain_count:
        raise ValueError("Chain count exceeds requested maximum")
    if len({row["recording_id"] for row in chain_rows}) != len(chain_rows):
        raise ValueError("More than one chain selected per recording")
    if len(questions) != 2 * len(chain_rows):
        raise ValueError("Every chain must have exactly H1 and H2")
    if any(
        row["review_fields"] != ["selected_option_id"]
        or row["review_interaction_contract"] != CORE_REVIEW_CONTRACT
        for row in review_rows
    ):
        raise ValueError("Ordinary review is not minimal")
    if any(row["local_media_has_audio"] for row in chain_rows):
        raise ValueError("Selected media audio invariant failed")
    if any(
        row["candidate_answer_is_gold"]
        for row in [*questions, *review_rows, *fulfilment_rows]
    ):
        raise ValueError("Gold leakage")
    if any(
        row["model_visible_task"]["supplied_reference"] is not None
        for row in questions
        if row["family_id"] == "H1_OBSERVED_EVENT"
    ):
        raise ValueError("Clean H1 task leaked correction text")

    output_dir.mkdir(parents=True, exist_ok=True)
    delivered = {
        "README.md",
        "LICENSE_AND_PROVENANCE.md",
        "SOURCE_MANIFEST.json",
        "audit_report.json",
        "chain_units.jsonl",
        "candidate_questions.jsonl",
        "review_queue.jsonl",
        "conditional_fulfilment_queue.jsonl",
        "streaming_boundary_queue.jsonl",
        "media_requests.jsonl",
        "SHA256SUMS.txt",
    }
    write_jsonl(output_dir / "chain_units.jsonl", chain_rows)
    write_jsonl(output_dir / "candidate_questions.jsonl", questions)
    write_jsonl(output_dir / "review_queue.jsonl", review_rows)
    write_jsonl(
        output_dir / "conditional_fulfilment_queue.jsonl",
        fulfilment_rows,
    )
    write_jsonl(
        output_dir / "streaming_boundary_queue.jsonl", boundary_rows
    )
    write_jsonl(output_dir / "media_requests.jsonl", media_requests)

    official_head = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=args.official_repo.resolve(),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if official_head != OFFICIAL_COMMIT:
        raise ValueError(f"Official repository commit differs: {official_head}")
    source_manifest = {
        "schema_version": SCHEMA,
        "package_version": PACKAGE_VERSION,
        "dataset_id": "holoassist",
        "annotation": {
            "relpath": annotation_path.relative_to(ROOT).as_posix(),
            "version": "v1_1",
            "sha256": sha256_file(annotation_path),
            "record_count": len(annotations),
        },
        "splits": {
            "relpath": split_path.relative_to(ROOT).as_posix(),
            "version": "v1_2",
            "sha256": sha256_file(split_path),
            "counts": {key: len(value) for key, value in sorted(splits.items())},
        },
        "eligible_recording_count": len(eligible_names),
        "official_repository": {
            "url": "https://github.com/Ember-HoloAssist/holoassist-release",
            "commit": official_head,
        },
        "license": {
            "name": "CDLA-Permissive-2.0",
            "url": "https://cdla.dev/permissive-2-0/",
            "current_package_contains_media": False,
            "media_release_gate": (
                "include the complete agreement text and derivative provenance "
                "before distributing rendered clips"
            ),
        },
        "local_media_policy": {
            "selected_recording_count": len(chain_rows),
            "all_selected_files_header_probed": True,
            "all_selected_files_have_no_audio_stream": True,
            "selected_source_media_sha256_recorded_in_chain_units": True,
        },
    }
    write_json(output_dir / "SOURCE_MANIFEST.json", source_manifest)

    license_text = """# HoloAssist license and provenance

The official release repository states that HoloAssist is released under
CDLA-Permissive-2.0:

- https://github.com/Ember-HoloAssist/holoassist-release
- pinned commit: `f53ad2b5c3889784ef068e11fea10ba4ecf99970`
- agreement: https://cdla.dev/permissive-2-0/

This canonical Stage-A package contains metadata and questions only; it does
not copy video. Before distributing any rendered clip, include the complete
agreement text and retain the original recording ID, source interval, source
hash, derivative hash, annotation/split versions, and modification notice.
"""
    (output_dir / "LICENSE_AND_PROVENANCE.md").write_text(
        license_text, encoding="utf-8"
    )
    readme = f"""# HoloAssist canonical Stage-A package {PACKAGE_VERSION}

This is a reproducible **pre-gold** correction-chain package. It contains:

- {len(chain_rows)} source-clean, single-target chain units from distinct recordings;
- {family_counts['H1_OBSERVED_EVENT']} H1 observed-event candidates;
- {family_counts['H2_CORRECTION_RESPONSE']} H2 visible-response candidates;
- {len(fulfilment_rows)} conditional H3 local-fulfilment proposals;
- {len(boundary_rows)} small H4 streaming-boundary tasks;
- zero benchmark-gold answers and zero matched false-text conditions.

The selection is intentionally smaller than the requested maximum of
{args.chain_count}. The source has {source_clean_single_count:,} strict
single-target correction bundles. An automatic proposition gate retains
{len(text_gate_pool):,} with an explicit command, explicit dataset noun phrase,
no deictic/pronominal reference, and acceptable source transcription metadata.
Requiring a distinct nearby action candidate anchored in that text leaves
{len(language_pool):,}; enforcing one chain per recording leaves
{len(chain_rows):,}. We do not refill the shortfall with underspecified text,
multi-target links, duplicate recordings, generic actions, or fabricated
confirmation controls. These automatic gates improve the queue but still do
not replace exact-input human review.

## Scientific scope

The unique test is instruction substitution: does a model report what the
supplied correction text says should happen instead of what the learner
visibly does? H1 is a tight silent-RGB event question. H2 uses the larger
silent-RGB response window plus the source transcript as explicitly supplied
text. “Begins the requested correction” never means completion or recovery.

H3 is not admitted automatically. A proposal becomes a question only after
humans confirm that the supplied text is independently interpretable, the
single target is correct, and the response window is complete for that local
claim. It is a supplied local premise, not an authoritative process rule.

H4 simulates arrival of supplied text at the source speech timestamp. The
timestamp is not treated as response onset or first-sufficient visual evidence.
Matched misleading text is generated only after clean gold exists and is an
evaluation condition, not a new semantic question.

## Media boundary

Every one of the {len(chain_rows)} selected local `Video_compress.mp4` files was
header-probed and has no audio stream. The package therefore represents
**silent RGB + source-supplied text**, not audiovisual dialogue understanding.
Transcripts and speaker labels cannot be independently checked against the
mounted media. This build records media requests but does not render or copy
clips; exact-input review stays blocked until rendered hashes, codec/FPS/frame
counts, bounds verification, and final prompt hashes are recorded.

## Review

`review_queue.jsonl` is answer-free: it never exposes source answers,
Action Correctness, correction links, source event IDs, or organizer
hypotheses. For H1/H2 the only required reviewer field is
`selected_option_id`. `flag_issue` defaults to false; only a flagged issue
requires `defect_code`, and `revision_note` is optional.

`chain_units.jsonl` is organizer-only provenance. `Action Correctness`,
conversation purpose, sequence/corrected-by links, transcripts, and timestamps
are source cues, not visual gold. `conditional_fulfilment_queue.jsonl` and
`streaming_boundary_queue.jsonl` are separate Stage-A work queues.

## Reproduction

```bash
python -B process_hall/multidataset/generators/build_holoassist_candidates.py
```
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")

    pre_report_files = sorted(
        delivered - {"audit_report.json", "SHA256SUMS.txt"}
    )
    report = {
        "schema_version": SCHEMA,
        "package_version": PACKAGE_VERSION,
        "dataset_id": "holoassist",
        "record_status": "source_assisted_stage_a_not_gold",
        "chain_count": len(chain_rows),
        "requested_chain_count_maximum": args.chain_count,
        "quality_gate_shortfall_from_requested_maximum": (
            args.chain_count - len(chain_rows)
        ),
        "distinct_recording_count": len(
            {row["recording_id"] for row in chain_rows}
        ),
        "candidate_semantic_question_count": len(questions),
        "family_counts": dict(sorted(family_counts.items())),
        "conditional_local_fulfilment_proposal_count": len(fulfilment_rows),
        "streaming_boundary_task_count": len(boundary_rows),
        "media_request_count": len(media_requests),
        "strict_single_target_source_supply_count": source_clean_single_count,
        "automatic_proposition_text_gate_pool_count": len(text_gate_pool),
        "automatic_text_and_action_anchor_pool_count": len(language_pool),
        "selected_task_counts": dict(sorted(task_counts.items())),
        "selected_split_counts": dict(sorted(split_counts.items())),
        "selected_temporal_relation_counts": dict(
            sorted(relation_counts.items())
        ),
        "selected_verb_count": len(verb_counts),
        "selected_noun_count": len(noun_counts),
        "selected_verb_counts": dict(sorted(verb_counts.items())),
        "selected_noun_counts": dict(sorted(noun_counts.items())),
        "local_media": {
            "selected_files_header_probed": len(probes),
            "selected_files_with_audio_stream": sum(
                probe["audio_stream_count"] > 0
                for probe in probes.values()
            ),
            "local_media_has_audio": False,
            "scientific_claim_limit": (
                "silent RGB plus source-supplied text; no audiovisual dialogue "
                "understanding or local audio verification"
            ),
        },
        "ordinary_review_contract": CORE_REVIEW_CONTRACT,
        "defect_codes": DEFECT_CODES,
        "explicitly_not_generated": [
            "benchmark gold",
            "generic unpaired action-identity expansion",
            "automatic response, recovery, state, role, or contract answers",
            "audiovisual dialogue questions",
            "matched false text before clean gold",
            "more than two strict source-linked aligned confirmations",
            "rendered or copied media",
        ],
        "self_checks": {
            "eligible_universe_is_1673": len(eligible_names) == 1673,
            "all_selected_chains_are_distinct_recordings": len(chain_rows)
            == len({row["recording_id"] for row in chain_rows}),
            "all_selected_bundles_are_single_target": True,
            "all_selected_texts_pass_automatic_source_gate": all(
                row["source_text_gate"]["automatic_gate_pass"]
                for row in selected
            ),
            "all_selected_media_header_probed": len(probes)
            == len(chain_rows),
            "all_selected_media_silent": all(
                probe["audio_stream_count"] == 0
                for probe in probes.values()
            ),
            "two_core_questions_per_chain": len(questions)
            == 2 * len(chain_rows),
            "ordinary_review_only_requires_selected_option": all(
                row["review_fields"] == ["selected_option_id"]
                for row in review_rows
            ),
            "blind_review_contains_no_candidate_answer": all(
                "candidate_semantic_option_id" not in row
                and "candidate_answer_basis" not in row
                for row in review_rows
            ),
            "h3_is_conditional_not_admitted": all(
                row["record_status"]
                == "conditional_question_proposal_not_admitted_not_gold"
                for row in fulfilment_rows
            ),
            "h4_is_small_boundary_queue": len(boundary_rows)
            == BOUNDARY_TARGET,
            "no_candidate_marked_gold": True,
            "no_matched_false_text_generated": True,
            "no_media_copied_or_rendered": True,
        },
        "source_manifest_sha256": sha256_file(
            output_dir / "SOURCE_MANIFEST.json"
        ),
        "builder": {
            "relpath": Path(__file__).resolve().relative_to(ROOT).as_posix(),
            "sha256": sha256_file(Path(__file__).resolve()),
        },
        "output_sha256": {
            filename: sha256_file(output_dir / filename)
            for filename in pre_report_files
        },
    }
    if not all(report["self_checks"].values()):
        raise ValueError("One or more self-checks failed")
    write_json(output_dir / "audit_report.json", report)
    checksum_files = sorted(delivered - {"SHA256SUMS.txt"})
    (output_dir / "SHA256SUMS.txt").write_text(
        "".join(
            f"{sha256_file(output_dir / filename)}  {filename}\n"
            for filename in checksum_files
        ),
        encoding="utf-8",
    )
    actual = {path.name for path in output_dir.iterdir() if path.is_file()}
    if actual != delivered:
        raise ValueError(
            f"Output contract differs: actual={sorted(actual)}, "
            f"expected={sorted(delivered)}"
        )
    return {
        **report,
        "audit_report_sha256": sha256_file(
            output_dir / "audit_report.json"
        ),
        "sha256sums_sha256": sha256_file(
            output_dir / "SHA256SUMS.txt"
        ),
        "output_dir": output_dir.as_posix(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--official-repo", type=Path, default=OFFICIAL_REPO)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--chain-count", type=int, default=CHAIN_TARGET)
    args = parser.parse_args()
    print(json.dumps(build(args), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

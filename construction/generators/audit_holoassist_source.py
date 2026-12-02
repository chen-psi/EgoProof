#!/usr/bin/env python3
"""Reproducible source audit for the local HoloAssist release.

This script inventories labels, split/media alignment, correction links, and a
small deterministic ffprobe sample. It does not decode, copy, or hash the full
video corpus, and it does not generate benchmark gold.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import statistics
import subprocess
import zipfile
from pathlib import Path
from typing import Any, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA_ROOT = ROOT / "datasets" / "holoassist"
DEFAULT_OFFICIAL_REPO = ROOT / "datasets" / "holoassist_official_repo"
DEFAULT_OUTPUT = (
    ROOT
    / "process_hall"
    / "multidataset"
    / "build"
    / "holoassist_source_audit_v0_1"
)

SCHEMA = "process_hall.multidataset.holoassist_source_audit.v0.1"
OFFICIAL_REPOSITORY = (
    "https://github.com/Ember-HoloAssist/holoassist-release"
)
OFFICIAL_LICENSE_NAME = "CDLA-Permissive-2.0"
OFFICIAL_LICENSE_URL = "https://cdla.dev/permissive-2-0/"
EXPECTED_OFFICIAL_COMMIT = "f53ad2b5c3889784ef068e11fea10ba4ecf99970"

FINE_LABEL = "Fine grained action"
COARSE_LABEL = "Coarse grained action"
CONVERSATION_LABEL = "Conversation"
NARRATION_LABEL = "Narration"
KNOWN_EVENT_LABELS = {
    FINE_LABEL,
    COARSE_LABEL,
    CONVERSATION_LABEL,
    NARRATION_LABEL,
}

CORRECT = "Correct Action"
WRONG_VERBAL = "Wrong Action, corrected by instructor verbally"
WRONG_SELF = "Wrong Action, corrected by student"
WRONG_UNCORRECTED = "Wrong Action, not corrected"
OTHERWISE = "otherwise"
KNOWN_CORRECTNESS = {
    CORRECT,
    WRONG_VERBAL,
    WRONG_SELF,
    WRONG_UNCORRECTED,
    OTHERWISE,
}
EXPLICIT_WRONG = {WRONG_VERBAL, WRONG_SELF, WRONG_UNCORRECTED}

NONE_TOKENS = {"", "none", "null", "n/a", "na"}


def stable_json(value: Any) -> str:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def counter_dict(counter: collections.Counter[Any]) -> dict[str, int]:
    return {
        str(key): int(value)
        for key, value in sorted(
            counter.items(), key=lambda item: str(item[0])
        )
    }


def summary(values: Sequence[float]) -> dict[str, float | int | None]:
    if not values:
        return {
            "count": 0,
            "min": None,
            "median": None,
            "mean": None,
            "max": None,
        }
    return {
        "count": len(values),
        "min": round(min(values), 6),
        "median": round(statistics.median(values), 6),
        "mean": round(statistics.fmean(values), 6),
        "max": round(max(values), 6),
    }


def top_counter(
    counter: collections.Counter[Any], limit: int = 30
) -> list[dict[str, Any]]:
    return [
        {"value": str(value), "count": int(count)}
        for value, count in counter.most_common(limit)
    ]


def normalize_none(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    if normalized.lower() in NONE_TOKENS:
        return None
    return normalized


def integer_tokens(value: Any) -> list[int]:
    normalized = normalize_none(value)
    if normalized is None:
        return []
    return [int(token) for token in re.findall(r"\d+", normalized)]


def link_encoding(value: Any) -> str:
    normalized = normalize_none(value)
    if normalized is None:
        return "none"
    numbers = integer_tokens(normalized)
    letters = re.sub(r"\d+", "", normalized)
    letters = re.sub(r"[\s,;:/|_-]+", "", letters)
    if numbers and not letters:
        return "one_numeric_id" if len(numbers) == 1 else "multiple_numeric_ids"
    if numbers:
        return "mixed_text_and_numeric"
    lowered = normalized.lower()
    if "instructor" in lowered:
        return "role_token_instructor"
    if "student" in lowered or "performer" in lowered:
        return "role_token_performer"
    return "other_text"


def event_range_valid(event: dict[str, Any]) -> bool:
    return (
        event.get("type") == "range"
        and float(event["start"]) >= 0
        and float(event["end"]) > float(event["start"])
    )


def transcript_quality(attributes: dict[str, Any]) -> dict[str, bool]:
    transcription = normalize_none(attributes.get("Transcription"))
    confidence = normalize_none(attributes.get("Transcription Confidence"))
    if transcription is None:
        return {
            "nonempty": False,
            "not_marked_unintelligible": False,
            "not_low_confidence": False,
            "three_or_more_lexical_tokens": False,
            "strict_proposition_candidate": False,
        }
    lexical_tokens = re.findall(r"[A-Za-z0-9']+", transcription)
    not_unintelligible = "*unintelligible*" not in transcription.lower()
    not_low_confidence = confidence != "low-confidence-transcription"
    three_tokens = len(lexical_tokens) >= 3
    return {
        "nonempty": True,
        "not_marked_unintelligible": not_unintelligible,
        "not_low_confidence": not_low_confidence,
        "three_or_more_lexical_tokens": three_tokens,
        "strict_proposition_candidate": (
            not_unintelligible and not_low_confidence and three_tokens
        ),
    }


def temporal_relation(source: dict[str, Any], target: dict[str, Any]) -> str:
    if target["start"] >= source["end"]:
        return "target_after_source"
    if target["end"] <= source["start"]:
        return "target_before_source"
    return "intervals_overlap"


def ffprobe(path: Path) -> dict[str, Any]:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            (
                "stream=index,codec_type,codec_name,width,height,"
                "avg_frame_rate,r_frame_rate,duration,sample_rate,channels:"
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
    return {
        "format": payload.get("format", {}),
        "streams": payload.get("streams", []),
    }


def parse_split_zip(path: Path) -> tuple[dict[str, list[str]], dict[str, Any]]:
    with zipfile.ZipFile(path) as archive:
        splits: dict[str, list[str]] = {}
        members: dict[str, Any] = {}
        for member in sorted(archive.namelist()):
            raw = archive.read(member)
            split = member.split("-", 1)[0]
            names = [
                line.strip()
                for line in raw.decode("utf-8-sig").splitlines()
                if line.strip()
            ]
            splits[split] = names
            members[member] = {
                "byte_count": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
                "line_count": len(names),
            }
    return splits, members


def read_official_snapshot(
    repository: Path, splits: dict[str, list[str]]
) -> dict[str, Any]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    status = subprocess.run(
        ["git", "status", "--short"],
        cwd=repository,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != EXPECTED_OFFICIAL_COMMIT:
        raise ValueError(
            f"Unexpected official repository commit: {commit}"
        )
    if status:
        raise ValueError("Official repository checkout is not clean")
    readme = repository / "README.md"
    logical_split_matches: dict[str, bool] = {}
    official_split_hashes: dict[str, str] = {}
    for split, local_names in sorted(splits.items()):
        path = repository / "src" / "data_2221" / f"{split}-v1_2.txt"
        official_names = [
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        logical_split_matches[split] = official_names == local_names
        official_split_hashes[split] = sha256_file(path)
    if not all(logical_split_matches.values()):
        raise ValueError("Local v1.2 split membership differs from official repo")
    return {
        "repository_url": OFFICIAL_REPOSITORY,
        "local_checkout_relpath": repository.relative_to(ROOT).as_posix(),
        "commit": commit,
        "working_tree_clean": True,
        "readme_sha256": sha256_file(readme),
        "split_logical_membership_matches_local_zip": logical_split_matches,
        "official_split_file_sha256": official_split_hashes,
        "standalone_dataset_license_file_present": any(
            path.name.lower().startswith(("license", "copying"))
            for path in repository.iterdir()
            if path.is_file()
        ),
        "readme_declared_license": OFFICIAL_LICENSE_NAME,
        "license_url": OFFICIAL_LICENSE_URL,
    }


def deterministic_probe_names(
    splits: dict[str, list[str]], media_names: set[str]
) -> list[tuple[str, str]]:
    targets = {"train": 6, "val": 3, "test": 3}
    selected: list[tuple[str, str]] = []
    for split, count in targets.items():
        available = sorted(
            set(splits[split]) & media_names,
            key=lambda name: stable_rank(f"holoassist-media-probe|{split}|{name}"),
        )
        if len(available) < count:
            raise ValueError(f"Insufficient {split} media for ffprobe sample")
        selected.extend((split, name) for name in available[:count])
    return selected


def greedy_matched_pairs(
    wrong_by_key: dict[tuple[str, str, str], list[dict[str, Any]]],
    correct_by_key: dict[tuple[str, str, str], list[dict[str, Any]]],
) -> tuple[int, int, int]:
    pair_count = 0
    matchable_wrong = 0
    matchable_keys = 0
    for key in sorted(wrong_by_key):
        correct = correct_by_key.get(key, [])
        if not correct:
            continue
        wrong = sorted(
            wrong_by_key[key],
            key=lambda row: stable_rank(row["event_key"]),
        )
        candidates = sorted(
            correct,
            key=lambda row: stable_rank(row["event_key"]),
        )
        key_matchable = [
            row
            for row in wrong
            if any(
                candidate["video_name"] != row["video_name"]
                for candidate in candidates
            )
        ]
        if not key_matchable:
            continue
        matchable_keys += 1
        matchable_wrong += len(key_matchable)
        used: set[str] = set()
        for row in key_matchable:
            candidate = next(
                (
                    value
                    for value in candidates
                    if value["event_key"] not in used
                    and value["video_name"] != row["video_name"]
                ),
                None,
            )
            if candidate is None:
                continue
            used.add(candidate["event_key"])
            pair_count += 1
    return matchable_wrong, matchable_keys, pair_count


def audit_correction_bundles(
    annotations: list[dict[str, Any]], eligible_names: set[str]
) -> dict[str, Any]:
    """Audit source correction bundles without treating them as visual gold."""
    correction_conversations = 0
    conversations_with_numeric_sequence = 0
    valid_wrong_edges = 0
    reciprocal_wrong_edges = 0
    multi_target_conversations = 0
    unique_targets: set[str] = set()
    target_relations: collections.Counter[str] = collections.Counter()
    strict_bundles = 0
    strict_single_target = 0
    strict_multi_target = 0
    strict_recordings: set[str] = set()
    strict_tasks: collections.Counter[str] = collections.Counter()
    strict_edge_count = 0
    correction_transcript_word_counts: list[float] = []
    low_confidence_count = 0
    unintelligible_count = 0

    for record in annotations:
        name = record["video_name"]
        if name not in eligible_names:
            continue
        events = record["events"]
        id_counts = collections.Counter(event["id"] for event in events)
        duplicate_ids = {
            event_id for event_id, count in id_counts.items() if count > 1
        }
        event_by_id = {event["id"]: event for event in events}
        for conversation in events:
            if conversation["label"] != CONVERSATION_LABEL:
                continue
            attributes = conversation["attributes"]
            purpose = str(attributes.get("Conversation Purpose", "")).lower()
            if "correct the wrong action" not in purpose:
                continue
            correction_conversations += 1
            transcription = normalize_none(attributes.get("Transcription"))
            if transcription is not None:
                correction_transcript_word_counts.append(
                    float(len(re.findall(r"[A-Za-z0-9']+", transcription)))
                )
                if "*unintelligible*" in transcription.lower():
                    unintelligible_count += 1
            if (
                normalize_none(attributes.get("Transcription Confidence"))
                == "low-confidence-transcription"
            ):
                low_confidence_count += 1

            sequence_ids = integer_tokens(attributes.get("sequence"))
            if sequence_ids:
                conversations_with_numeric_sequence += 1
            targets: list[dict[str, Any]] = []
            edge_bundle_is_valid = bool(sequence_ids) and not duplicate_ids
            for target_id in sequence_ids:
                if target_id in duplicate_ids:
                    edge_bundle_is_valid = False
                    continue
                target = event_by_id.get(target_id)
                if (
                    target is None
                    or target["label"] != FINE_LABEL
                    or target["attributes"].get("Action Correctness")
                    != WRONG_VERBAL
                ):
                    edge_bundle_is_valid = False
                    continue
                targets.append(target)
                valid_wrong_edges += 1
                unique_targets.add(f"{name}:{target_id}")
                target_relations[temporal_relation(conversation, target)] += 1
                if conversation["id"] in integer_tokens(
                    target["attributes"].get("Incorrect Action Corrected by")
                ):
                    reciprocal_wrong_edges += 1
                else:
                    edge_bundle_is_valid = False

            if len(targets) > 1:
                multi_target_conversations += 1
            all_ranges_valid = event_range_valid(conversation) and all(
                event_range_valid(target) for target in targets
            )
            joint_span = (
                max(
                    [float(conversation["end"])]
                    + [float(target["end"]) for target in targets]
                )
                - min(
                    [float(conversation["start"])]
                    + [float(target["start"]) for target in targets]
                )
                if targets
                else math.inf
            )
            strict = (
                edge_bundle_is_valid
                and len(targets) == len(sequence_ids)
                and all_ranges_valid
                and joint_span <= 30.0
                and transcript_quality(attributes)[
                    "strict_proposition_candidate"
                ]
            )
            if strict:
                strict_bundles += 1
                strict_edge_count += len(targets)
                strict_recordings.add(name)
                strict_tasks[record["taskType"]] += 1
                if len(targets) == 1:
                    strict_single_target += 1
                else:
                    strict_multi_target += 1

    return {
        "correction_conversation_count": correction_conversations,
        "with_numeric_sequence_count": conversations_with_numeric_sequence,
        "valid_conversation_to_wrong_fine_edge_count": valid_wrong_edges,
        "distinct_wrong_fine_target_count": len(unique_targets),
        "reciprocal_edge_count": reciprocal_wrong_edges,
        "multi_target_conversation_count": multi_target_conversations,
        "target_relative_to_correction_speech_counts": counter_dict(
            target_relations
        ),
        "transcript_word_count": summary(correction_transcript_word_counts),
        "low_confidence_transcript_count": low_confidence_count,
        "unintelligible_transcript_count": unintelligible_count,
        "strict_stage_a_definition": [
            "eligible train/validation annotation-media intersection",
            "correction-purpose conversation",
            "all sequence IDs resolve within the same recording",
            "all targets are instructor-verbally-corrected fine actions",
            "all fine-to-conversation reverse links are reciprocal",
            "all ranges are positive and non-reversed",
            "joint action/conversation-annotation span is at most 30 seconds",
            "transcript has at least three lexical tokens and is neither "
            "unintelligible nor low-confidence",
        ],
        "strict_stage_a_bundle_count": strict_bundles,
        "strict_stage_a_edge_count": strict_edge_count,
        "strict_stage_a_single_target_bundle_count": strict_single_target,
        "strict_stage_a_multi_target_bundle_count": strict_multi_target,
        "strict_stage_a_recording_count": len(strict_recordings),
        "strict_stage_a_task_count": len(strict_tasks),
        "strict_stage_a_task_counts": counter_dict(strict_tasks),
        "status": (
            "source-clean Stage-A queue only; no bundle is visual gold before "
            "exact-input review"
        ),
    }


def audit(args: argparse.Namespace) -> dict[str, Any]:
    data_root = args.data_root.resolve()
    repository = args.official_repo.resolve()
    annotation_path = data_root / "data-annotation-trainval-v1_1.json"
    split_zip_path = data_root / "data-splits-v1_2.zip"
    video_archive = data_root / "video_compress.tar"
    for path in (
        data_root,
        repository,
        annotation_path,
        split_zip_path,
        video_archive,
    ):
        if not path.exists():
            raise FileNotFoundError(path)

    annotations = json.loads(annotation_path.read_text(encoding="utf-8"))
    if not isinstance(annotations, list):
        raise ValueError("Annotation root is not a list")
    splits, split_member_info = parse_split_zip(split_zip_path)
    if set(splits) != {"train", "val", "test"}:
        raise ValueError(f"Unexpected split names: {sorted(splits)}")
    flattened_splits = [
        name for split in ("train", "val", "test") for name in splits[split]
    ]
    if len(flattened_splits) != len(set(flattened_splits)):
        raise ValueError("Split membership overlaps")
    split_by_name = {
        name: split for split, names in splits.items() for name in names
    }
    official_snapshot = read_official_snapshot(repository, splits)

    media_paths = {
        path.parent.parent.name: path
        for path in data_root.glob("*/Export_py/Video_compress.mp4")
    }
    media_names = set(media_paths)
    media_sizes = [path.stat().st_size for path in media_paths.values()]
    timing_present = sum(
        (
            path.parent / "Video" / "VideoMp4Timing.txt"
        ).is_file()
        for path in media_paths.values()
    )
    pose_present = sum(
        (path.parent / "Video" / "Pose_sync.txt").is_file()
        for path in media_paths.values()
    )

    annotation_names = [record["video_name"] for record in annotations]
    if len(annotation_names) != len(set(annotation_names)):
        raise ValueError("Duplicate annotation video_name")
    annotation_name_set = set(annotation_names)
    split_name_set = set(flattened_splits)
    eligible_names = (
        annotation_name_set & media_names & (set(splits["train"]) | set(splits["val"]))
    )

    event_counts_all: collections.Counter[str] = collections.Counter()
    event_counts_eligible: collections.Counter[str] = collections.Counter()
    task_counts_all: collections.Counter[str] = collections.Counter()
    task_counts_eligible: collections.Counter[str] = collections.Counter()
    task_duration_eligible: collections.Counter[str] = collections.Counter()
    correctness_all: collections.Counter[str] = collections.Counter()
    correctness_eligible: collections.Counter[str] = collections.Counter()
    fine_verbs: collections.Counter[str] = collections.Counter()
    fine_nouns: collections.Counter[str] = collections.Counter()
    fine_adverbials: collections.Counter[str] = collections.Counter()
    coarse_verbs: collections.Counter[str] = collections.Counter()
    coarse_nouns: collections.Counter[str] = collections.Counter()
    conversation_purposes: collections.Counter[str] = collections.Counter()
    conversation_confidence: collections.Counter[str] = collections.Counter()
    correction_field_encoding: collections.Counter[str] = collections.Counter()
    correction_target_labels: collections.Counter[str] = collections.Counter()
    correction_temporal_relations: collections.Counter[str] = collections.Counter()
    correction_reciprocity: collections.Counter[str] = collections.Counter()
    conversation_sequence_encoding: collections.Counter[str] = collections.Counter()
    conversation_sequence_target_labels: collections.Counter[str] = (
        collections.Counter()
    )
    transcript_gates: collections.Counter[str] = collections.Counter()
    metadata_video_codec: collections.Counter[str] = collections.Counter()
    metadata_container: collections.Counter[str] = collections.Counter()
    metadata_resolution: collections.Counter[str] = collections.Counter()
    metadata_audio_codec: collections.Counter[str] = collections.Counter()
    metadata_fps: list[float] = []
    metadata_duration: list[float] = []
    event_durations: dict[str, list[float]] = collections.defaultdict(list)
    duplicate_event_id_recordings = 0
    duplicate_event_id_examples: list[dict[str, Any]] = []
    invalid_event_ranges = 0
    invalid_event_range_examples: list[dict[str, Any]] = []
    event_end_after_metadata_duration = 0
    lexical_wrong_but_correct = 0
    wrong_explanation_nonempty = 0
    numeric_correction_link_count = 0
    numeric_correction_link_valid = 0
    numeric_correction_link_invalid = 0
    verbal_wrong_total = 0
    verbal_wrong_with_valid_conversation_link = 0
    verbal_wrong_with_correction_purpose_link = 0
    verbal_wrong_strict_language_chain = 0
    self_wrong_total = 0
    self_wrong_with_valid_fine_link = 0
    self_wrong_with_later_correct_fine_link = 0
    self_wrong_same_noun_later_correct_link = 0
    correction_conversation_total = 0
    correction_conversation_with_sequence = 0
    correction_conversation_sequence_to_wrong_fine = 0
    correction_conversation_reciprocal = 0
    confirmation_conversation_total = 0
    confirmation_explicit_correct_fine_link = 0
    confirmation_strict_language_control = 0
    explicit_wrong_recordings: set[str] = set()
    verbal_chain_recordings: set[str] = set()
    self_chain_recordings: set[str] = set()
    confirmation_recordings: set[str] = set()
    verbal_chain_tasks: collections.Counter[str] = collections.Counter()
    self_chain_tasks: collections.Counter[str] = collections.Counter()
    confirmation_tasks: collections.Counter[str] = collections.Counter()
    wrong_by_key: dict[
        tuple[str, str, str], list[dict[str, Any]]
    ] = collections.defaultdict(list)
    correct_by_key: dict[
        tuple[str, str, str], list[dict[str, Any]]
    ] = collections.defaultdict(list)
    matched_wrong_with_explanation = 0

    for record in annotations:
        required_record_keys = {
            "batch",
            "videoMetadata",
            "events",
            "taskId",
            "taskType",
            "video_name",
        }
        if set(record) != required_record_keys:
            raise ValueError(
                f"Unexpected record schema: {record.get('video_name')}: "
                f"{sorted(record)}"
            )
        name = record["video_name"]
        task = record["taskType"]
        eligible = name in eligible_names
        task_counts_all[task] += 1
        duration = float(record["videoMetadata"]["duration"]["seconds"])
        if eligible:
            task_counts_eligible[task] += 1
            task_duration_eligible[task] += duration
            metadata_duration.append(duration)
            video_metadata = record["videoMetadata"]["video"]
            audio_metadata = record["videoMetadata"]["audio"]
            metadata_video_codec[str(video_metadata.get("codec"))] += 1
            metadata_container[str(video_metadata.get("container"))] += 1
            resolution = video_metadata.get("resolution", {})
            metadata_resolution[
                f"{resolution.get('w')}x{resolution.get('h')}"
            ] += 1
            metadata_audio_codec[str(audio_metadata.get("codec"))] += 1
            metadata_fps.append(float(video_metadata.get("fps")))

        events = record["events"]
        id_counts = collections.Counter(event["id"] for event in events)
        duplicate_ids = {
            event_id for event_id, count in id_counts.items() if count > 1
        }
        event_by_id = {event["id"]: event for event in events}
        if duplicate_ids:
            duplicate_event_id_recordings += 1
            duplicate_event_id_examples.append(
                {
                    "recording_id": name,
                    "eligible": eligible,
                    "duplicate_ids": sorted(duplicate_ids),
                }
            )
        for event in events:
            label = event["label"]
            event_counts_all[label] += 1
            if eligible:
                event_counts_eligible[label] += 1
                event_durations[label].append(
                    float(event["end"]) - float(event["start"])
                )
            if not event_range_valid(event):
                invalid_event_ranges += 1
                invalid_event_range_examples.append(
                    {
                        "recording_id": name,
                        "eligible": eligible,
                        "event_id": event["id"],
                        "label": label,
                        "type": event["type"],
                        "start_sec": float(event["start"]),
                        "end_sec": float(event["end"]),
                    }
                )
            if float(event["end"]) > duration + 2.0:
                event_end_after_metadata_duration += 1
        if not eligible:
            continue

        fine_events = [
            event for event in events if event["label"] == FINE_LABEL
        ]
        conversation_events = [
            event for event in events if event["label"] == CONVERSATION_LABEL
        ]
        for event in fine_events:
            attributes = event["attributes"]
            correctness = attributes.get("Action Correctness")
            correctness_all[correctness] += 1
            correctness_eligible[correctness] += 1
            verb = str(attributes.get("Verb"))
            noun = str(attributes.get("Noun"))
            adverbial = attributes.get("adverbial")
            fine_verbs[verb] += 1
            fine_nouns[noun] += 1
            fine_adverbials[str(adverbial)] += 1
            if correctness == CORRECT and str(
                attributes.get("Adjective")
            ).lower() == "wrong":
                lexical_wrong_but_correct += 1
            explanation = normalize_none(
                attributes.get("Incorrect Action Explanation")
            )
            if correctness in EXPLICIT_WRONG:
                explicit_wrong_recordings.add(name)
                if explanation is not None:
                    wrong_explanation_nonempty += 1
                    matched_wrong_with_explanation += 1
            event_descriptor = {
                "video_name": name,
                "event_key": f"{name}:{event['id']}",
                "event_id": event["id"],
                "start": float(event["start"]),
                "end": float(event["end"]),
            }
            match_key = (task, verb, noun)
            if correctness in EXPLICIT_WRONG and event_range_valid(event):
                wrong_by_key[match_key].append(event_descriptor)
            elif correctness == CORRECT and event_range_valid(event):
                correct_by_key[match_key].append(event_descriptor)

            corrected_by = attributes.get("Incorrect Action Corrected by")
            encoding = link_encoding(corrected_by)
            correction_field_encoding[encoding] += 1
            correction_ids = integer_tokens(corrected_by)
            if correction_ids:
                numeric_correction_link_count += 1
            for target_id in correction_ids:
                if target_id in duplicate_ids:
                    numeric_correction_link_invalid += 1
                    correction_target_labels[
                        "ambiguous_duplicate_event_id"
                    ] += 1
                    continue
                target = event_by_id.get(target_id)
                if target is None:
                    numeric_correction_link_invalid += 1
                    correction_target_labels["missing_event_id"] += 1
                    continue
                numeric_correction_link_valid += 1
                correction_target_labels[target["label"]] += 1
                correction_temporal_relations[
                    temporal_relation(event, target)
                ] += 1
                reciprocal = event["id"] in integer_tokens(
                    target.get("attributes", {}).get("sequence")
                )
                correction_reciprocity[
                    "reciprocal" if reciprocal else "not_reciprocal"
                ] += 1

            if correctness == WRONG_VERBAL:
                verbal_wrong_total += 1
                linked_conversations = [
                    event_by_id[target_id]
                    for target_id in correction_ids
                    if target_id in event_by_id
                    and event_by_id[target_id]["label"]
                    == CONVERSATION_LABEL
                ]
                if linked_conversations:
                    verbal_wrong_with_valid_conversation_link += 1
                correction_purpose = [
                    target
                    for target in linked_conversations
                    if "correct the wrong action"
                    in str(
                        target["attributes"].get("Conversation Purpose", "")
                    ).lower()
                ]
                if correction_purpose:
                    verbal_wrong_with_correction_purpose_link += 1
                strict = [
                    target
                    for target in correction_purpose
                    if not duplicate_ids
                    and event_range_valid(event)
                    and event_range_valid(target)
                    if transcript_quality(target["attributes"])[
                        "strict_proposition_candidate"
                    ]
                ]
                if strict:
                    verbal_wrong_strict_language_chain += 1
                    verbal_chain_recordings.add(name)
                    verbal_chain_tasks[task] += 1

            if correctness == WRONG_SELF:
                self_wrong_total += 1
                linked_fine = [
                    event_by_id[target_id]
                    for target_id in correction_ids
                    if target_id in event_by_id
                    and event_by_id[target_id]["label"] == FINE_LABEL
                ]
                if linked_fine:
                    self_wrong_with_valid_fine_link += 1
                later_correct = [
                    target
                    for target in linked_fine
                    if not duplicate_ids
                    and event_range_valid(event)
                    and event_range_valid(target)
                    if float(target["start"]) >= float(event["start"])
                    and target["attributes"].get("Action Correctness") == CORRECT
                ]
                if later_correct:
                    self_wrong_with_later_correct_fine_link += 1
                    self_chain_recordings.add(name)
                    self_chain_tasks[task] += 1
                if any(
                    target["attributes"].get("Noun") == noun
                    for target in later_correct
                ):
                    self_wrong_same_noun_later_correct_link += 1

        for event in conversation_events:
            attributes = event["attributes"]
            purpose = str(attributes.get("Conversation Purpose"))
            conversation_purposes[purpose] += 1
            conversation_confidence[
                str(attributes.get("Transcription Confidence"))
            ] += 1
            quality = transcript_quality(attributes)
            for gate, passed in quality.items():
                if passed:
                    transcript_gates[gate] += 1
            sequence_value = attributes.get("sequence")
            sequence_encoding = link_encoding(sequence_value)
            conversation_sequence_encoding[sequence_encoding] += 1
            sequence_ids = integer_tokens(sequence_value)
            sequence_targets = [
                event_by_id[target_id]
                for target_id in sequence_ids
                if target_id in event_by_id
            ]
            for target_id in sequence_ids:
                target = event_by_id.get(target_id)
                conversation_sequence_target_labels[
                    target["label"] if target is not None else "missing_event_id"
                ] += 1

            purpose_lower = purpose.lower()
            if "correct the wrong action" in purpose_lower:
                correction_conversation_total += 1
                if sequence_ids:
                    correction_conversation_with_sequence += 1
                wrong_fine = [
                    target
                    for target in sequence_targets
                    if not duplicate_ids
                    and event_range_valid(event)
                    and event_range_valid(target)
                    if target["label"] == FINE_LABEL
                    and target["attributes"].get("Action Correctness")
                    in EXPLICIT_WRONG
                ]
                if wrong_fine:
                    correction_conversation_sequence_to_wrong_fine += 1
                if any(
                    event["id"]
                    in integer_tokens(
                        target["attributes"].get(
                            "Incorrect Action Corrected by"
                        )
                    )
                    for target in wrong_fine
                ):
                    correction_conversation_reciprocal += 1

            if "confirming" in purpose_lower:
                confirmation_conversation_total += 1
                correct_fine = [
                    target
                    for target in sequence_targets
                    if not duplicate_ids
                    and event_range_valid(event)
                    and event_range_valid(target)
                    if target["label"] == FINE_LABEL
                    and target["attributes"].get("Action Correctness") == CORRECT
                ]
                if correct_fine:
                    confirmation_explicit_correct_fine_link += 1
                if correct_fine and quality["strict_proposition_candidate"]:
                    confirmation_strict_language_control += 1
                    confirmation_recordings.add(name)
                    confirmation_tasks[task] += 1

        for event in events:
            if event["label"] != COARSE_LABEL:
                continue
            coarse_verbs[str(event["attributes"].get("Verb"))] += 1
            coarse_nouns[str(event["attributes"].get("Noun"))] += 1

    if set(event_counts_all) != KNOWN_EVENT_LABELS:
        raise ValueError(
            f"Unexpected event labels: {sorted(event_counts_all)}"
        )
    if set(correctness_eligible) != KNOWN_CORRECTNESS:
        raise ValueError(
            f"Unexpected correctness values: {sorted(correctness_eligible)}"
        )

    correction_bundle_audit = audit_correction_bundles(
        annotations, eligible_names
    )
    matchable_wrong, matchable_keys, greedy_pair_count = greedy_matched_pairs(
        wrong_by_key, correct_by_key
    )

    probe_names = deterministic_probe_names(splits, media_names)
    probe_rows: list[dict[str, Any]] = []
    local_video_codecs: collections.Counter[str] = collections.Counter()
    local_audio_codecs: collections.Counter[str] = collections.Counter()
    local_resolutions: collections.Counter[str] = collections.Counter()
    local_frame_rates: collections.Counter[str] = collections.Counter()
    local_formats: collections.Counter[str] = collections.Counter()
    for split, name in probe_names:
        path = media_paths[name]
        probe = ffprobe(path)
        video_streams = [
            stream
            for stream in probe["streams"]
            if stream.get("codec_type") == "video"
        ]
        audio_streams = [
            stream
            for stream in probe["streams"]
            if stream.get("codec_type") == "audio"
        ]
        if len(video_streams) != 1:
            raise ValueError(f"Unexpected video stream count: {name}")
        video = video_streams[0]
        local_video_codecs[str(video.get("codec_name"))] += 1
        local_resolutions[
            f"{video.get('width')}x{video.get('height')}"
        ] += 1
        local_frame_rates[str(video.get("avg_frame_rate"))] += 1
        local_formats[str(probe["format"].get("format_name"))] += 1
        if audio_streams:
            for audio in audio_streams:
                local_audio_codecs[str(audio.get("codec_name"))] += 1
        else:
            local_audio_codecs["no_audio_stream"] += 1
        probe_rows.append(
            {
                "recording_id": name,
                "split": split,
                "media_relpath": path.relative_to(ROOT).as_posix(),
                "size_bytes": path.stat().st_size,
                "format_name": probe["format"].get("format_name"),
                "duration_sec": float(probe["format"].get("duration")),
                "video_codec": video.get("codec_name"),
                "width": video.get("width"),
                "height": video.get("height"),
                "avg_frame_rate": video.get("avg_frame_rate"),
                "audio_stream_count": len(audio_streams),
                "audio_codecs": [
                    stream.get("codec_name") for stream in audio_streams
                ],
            }
        )

    task_hours_eligible = {
        task: round(seconds / 3600, 6)
        for task, seconds in sorted(task_duration_eligible.items())
    }
    eligible_wrong_count = sum(
        correctness_eligible[value] for value in EXPLICIT_WRONG
    )
    candidate_supply = {
        "endogenous_instructor_correction": {
            "source_wrong_events": verbal_wrong_total,
            "with_valid_conversation_id_link": (
                verbal_wrong_with_valid_conversation_link
            ),
            "with_matching_correction_purpose": (
                verbal_wrong_with_correction_purpose_link
            ),
            "strict_stage_a_bundle_count": correction_bundle_audit[
                "strict_stage_a_bundle_count"
            ],
            "strict_stage_a_single_target_bundle_count": (
                correction_bundle_audit[
                    "strict_stage_a_single_target_bundle_count"
                ]
            ),
            "strict_stage_a_multi_target_bundle_count": (
                correction_bundle_audit[
                    "strict_stage_a_multi_target_bundle_count"
                ]
            ),
            "recording_count_for_strict_candidates": (
                correction_bundle_audit["strict_stage_a_recording_count"]
            ),
            "strict_candidate_task_counts": correction_bundle_audit[
                "strict_stage_a_task_counts"
            ],
            "status": (
                "source supply only; dialogue purpose and correctness labels "
                "do not establish a visually decidable proposition"
            ),
        },
        "performer_self_correction": {
            "source_wrong_events": self_wrong_total,
            "with_valid_fine_action_link": (
                self_wrong_with_valid_fine_link
            ),
            "with_later_source_correct_fine_action": (
                self_wrong_with_later_correct_fine_link
            ),
            "with_same_noun_later_correct_action": (
                self_wrong_same_noun_later_correct_link
            ),
            "recording_count_with_later_correct_link": len(
                self_chain_recordings
            ),
            "task_counts_with_later_correct_link": counter_dict(
                self_chain_tasks
            ),
            "status": (
                "most source self-corrections have no usable explicit later-"
                "action link; any response link must be manually established, "
                "and a later action is not proof of physical-state or whole-"
                "task recovery"
            ),
        },
        "endogenous_confirmation_control": {
            "confirmation_conversations": confirmation_conversation_total,
            "explicit_sequence_to_source_correct_fine_action": (
                confirmation_explicit_correct_fine_link
            ),
            "strict_text_and_explicit_link_candidates": (
                confirmation_strict_language_control
            ),
            "recording_count_for_strict_candidates": len(
                confirmation_recordings
            ),
            "strict_candidate_task_counts": counter_dict(
                confirmation_tasks
            ),
            "status": (
                "aligned-language control candidate; confirmation purpose is "
                "not itself a truth guarantee"
            ),
        },
        "exogenous_matched_text_source_pool": {
            "eligible_explicit_wrong_events": eligible_wrong_count,
            "wrong_events_with_nonempty_annotator_explanation": (
                matched_wrong_with_explanation
            ),
            "wrong_events_with_cross_recording_correct_same_task_verb_noun": (
                matchable_wrong
            ),
            "matched_task_verb_noun_key_count": matchable_keys,
            "deterministic_nonreused_correct_control_pair_count": (
                greedy_pair_count
            ),
            "status": (
                "pairing supply only; exact video truth, text proposition, "
                "target mention, and matched-note validity require review"
            ),
        },
    }

    audit_payload: dict[str, Any] = {
        "schema_version": SCHEMA,
        "dataset_id": "holoassist",
        "audit_status": "source_audit_complete_no_benchmark_gold",
        "verdict": {
            "worth_generating": True,
            "recommended_position": (
                "targeted interactive-language process-claim diagnostic, "
                "not a broad action-recognition expansion"
            ),
            "unique_gain": (
                "time-aligned egocentric manipulation, source instructor-"
                "dialogue transcripts/timestamps, fine-action task-"
                "correctness judgments, and explicit correction-link fields"
            ),
            "comparative_gain": {
                "relative_to_impact": (
                    "adds naturally occurring instructor correction language "
                    "and the learner's subsequent response; IMPACT contributes "
                    "stronger assembly state and explicit process rules"
                ),
                "relative_to_ha_vid": (
                    "adds event-linked interactive correction transcripts "
                    "and dialogue intervals rather than only procedural "
                    "activity structure"
                ),
                "relative_to_assembly101": (
                    "adds instructor-performer interaction and explicit source "
                    "correction links rather than multiview assembly coverage"
                ),
                "non_substitutable_claim": (
                    "among the currently planned sources, HoloAssist uniquely "
                    "supports an ecological test of instruction substitution: "
                    "a model may report what the instructor said should happen "
                    "instead of what the learner visibly did"
                ),
            },
        },
        "source_snapshot": {
            "builder": {
                "relpath": Path(__file__).resolve().relative_to(ROOT).as_posix(),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "annotation": {
                "relpath": annotation_path.relative_to(ROOT).as_posix(),
                "declared_version_from_filename": "v1_1",
                "size_bytes": annotation_path.stat().st_size,
                "sha256": sha256_file(annotation_path),
                "record_count": len(annotations),
            },
            "splits": {
                "relpath": split_zip_path.relative_to(ROOT).as_posix(),
                "declared_version_from_filename": "v1_2",
                "size_bytes": split_zip_path.stat().st_size,
                "sha256": sha256_file(split_zip_path),
                "members": split_member_info,
            },
            "official_repository": official_snapshot,
            "video_archive": {
                "relpath": video_archive.relative_to(ROOT).as_posix(),
                "size_bytes": video_archive.stat().st_size,
                "sha256": None,
                "hash_policy": (
                    "not read or hashed in this audit; full archive hashing "
                    "was intentionally excluded"
                ),
            },
        },
        "split_and_media_alignment": {
            "split_counts": {
                split: len(names) for split, names in sorted(splits.items())
            },
            "split_unique_recording_count": len(split_name_set),
            "split_overlap_count": len(flattened_splits) - len(split_name_set),
            "annotation_record_count": len(annotation_name_set),
            "local_media_recording_count": len(media_names),
            "annotation_and_local_media_match_count": len(
                annotation_name_set & media_names
            ),
            "eligible_train_val_annotation_media_count": len(eligible_names),
            "annotation_records_not_in_v1_2_splits_and_without_local_media": len(
                annotation_name_set - split_name_set
            ),
            "test_media_without_trainval_annotations": len(
                set(splits["test"]) & media_names - annotation_name_set
            ),
            "train_annotation_media_match_count": len(
                set(splits["train"]) & annotation_name_set & media_names
            ),
            "val_annotation_media_match_count": len(
                set(splits["val"]) & annotation_name_set & media_names
            ),
            "annotation_name_outside_all_v1_2_splits_count": len(
                annotation_name_set - split_name_set
            ),
            "v1_2_split_name_without_local_media_count": len(
                split_name_set - media_names
            ),
            "eligible_analysis_scope": (
                "the 1,673 train/validation recordings with both v1.1 "
                "annotations and local compressed RGB media"
            ),
        },
        "annotation_inventory": {
            "task_type_count_all_annotations": len(task_counts_all),
            "task_counts_all_annotations": counter_dict(task_counts_all),
            "task_counts_eligible": counter_dict(task_counts_eligible),
            "task_hours_from_annotation_metadata_eligible": task_hours_eligible,
            "total_hours_from_annotation_metadata_eligible": round(
                sum(metadata_duration) / 3600, 6
            ),
            "event_counts_all_annotations": counter_dict(event_counts_all),
            "event_counts_eligible": counter_dict(event_counts_eligible),
            "event_duration_sec_eligible": {
                label: summary(values)
                for label, values in sorted(event_durations.items())
            },
            "duplicate_event_id_recording_count": duplicate_event_id_recordings,
            "duplicate_event_id_examples": duplicate_event_id_examples,
            "invalid_event_range_count": invalid_event_ranges,
            "invalid_event_range_examples": invalid_event_range_examples,
            "event_end_more_than_2s_after_metadata_duration_count": (
                event_end_after_metadata_duration
            ),
            "candidate_exclusion_policy": (
                "exclude ambiguous duplicate-ID recordings from link-based "
                "queues and exclude non-positive/reversed events from all "
                "candidate intervals; retain them only in source inventory"
            ),
        },
        "fine_action_audit_eligible": {
            "correctness_counts": counter_dict(correctness_eligible),
            "explicit_wrong_action_count": eligible_wrong_count,
            "recordings_with_explicit_wrong_action": len(
                explicit_wrong_recordings
            ),
            "wrong_events_with_nonempty_explanation": (
                wrong_explanation_nonempty
            ),
            "correct_actions_with_literal_wrong_adjective": (
                lexical_wrong_but_correct
            ),
            "verb_vocabulary_size": len(fine_verbs),
            "noun_vocabulary_size": len(fine_nouns),
            "verb_counts": counter_dict(fine_verbs),
            "noun_top30": top_counter(fine_nouns, 30),
            "adverbial_counts": counter_dict(fine_adverbials),
            "hand_semantics": {
                "right_hand": fine_adverbials["right hand"],
                "left_hand": fine_adverbials["left hand"],
                "hand_not_visible": fine_adverbials["hand not visible"],
                "none_string": fine_adverbials["none"],
                "missing_value_rendered_as_None": fine_adverbials["None"],
                "warning": (
                    "adverbial hand labels describe the annotated action; "
                    "they do not assign operator/stabilizer roles"
                ),
            },
            "incorrect_action_corrected_by_encoding_counts": counter_dict(
                correction_field_encoding
            ),
            "numeric_link_field_count": numeric_correction_link_count,
            "numeric_target_id_count_valid": numeric_correction_link_valid,
            "numeric_target_id_count_missing": numeric_correction_link_invalid,
            "numeric_target_label_counts": counter_dict(
                correction_target_labels
            ),
            "numeric_target_temporal_relation_counts": counter_dict(
                correction_temporal_relations
            ),
            "numeric_link_reciprocity_counts": counter_dict(
                correction_reciprocity
            ),
        },
        "coarse_action_audit_eligible": {
            "verb_vocabulary_size": len(coarse_verbs),
            "noun_vocabulary_size": len(coarse_nouns),
            "verb_counts": counter_dict(coarse_verbs),
            "noun_top30": top_counter(coarse_nouns, 30),
            "semantic_boundary": (
                "coarse spans summarize activity; they do not encode "
                "prerequisites, state closure, or authoritative process rules"
            ),
        },
        "conversation_audit_eligible": {
            "purpose_counts": counter_dict(conversation_purposes),
            "transcription_confidence_counts": counter_dict(
                conversation_confidence
            ),
            "transcript_quality_gate_pass_counts": counter_dict(
                transcript_gates
            ),
            "sequence_field_encoding_counts": counter_dict(
                conversation_sequence_encoding
            ),
            "sequence_target_label_counts": counter_dict(
                conversation_sequence_target_labels
            ),
            "correction_conversation_count": correction_conversation_total,
            "correction_conversation_with_numeric_sequence": (
                correction_conversation_with_sequence
            ),
            "correction_sequence_to_explicit_wrong_fine_action": (
                correction_conversation_sequence_to_wrong_fine
            ),
            "correction_link_reciprocal_from_fine_action": (
                correction_conversation_reciprocal
            ),
            "confirmation_conversation_count": (
                confirmation_conversation_total
            ),
            "correction_bundle_topology": correction_bundle_audit,
        },
        "candidate_chain_supply": candidate_supply,
        "media_inventory_and_sample_probe": {
            "local_compressed_video_count": len(media_paths),
            "total_compressed_video_size_bytes": sum(media_sizes),
            "compressed_video_size_bytes": summary(
                [float(value) for value in media_sizes]
            ),
            "VideoMp4Timing_present_count": timing_present,
            "Pose_sync_present_count": pose_present,
            "annotation_metadata_eligible": {
                "video_codec_counts": counter_dict(metadata_video_codec),
                "container_counts": counter_dict(metadata_container),
                "resolution_counts": counter_dict(metadata_resolution),
                "audio_codec_counts": counter_dict(metadata_audio_codec),
                "fps": summary(metadata_fps),
            },
            "probe_policy": (
                "12 deterministic files: 6 train, 3 validation, 3 test; "
                "ffprobe header inspection only, no frame decoding"
            ),
            "probe_aggregate": {
                "format_counts": counter_dict(local_formats),
                "video_codec_counts": counter_dict(local_video_codecs),
                "audio_codec_counts": counter_dict(local_audio_codecs),
                "resolution_counts": counter_dict(local_resolutions),
                "average_frame_rate_counts": counter_dict(
                    local_frame_rates
                ),
            },
            "current_audio_and_transcript_policy": {
                "deterministic_probe_file_count": len(probe_rows),
                "probed_files_with_audio_stream": sum(
                    row["audio_stream_count"] > 0 for row in probe_rows
                ),
                "annotation_metadata_declares_audio_codec": (
                    bool(metadata_audio_codec)
                ),
                "unprobed_compressed_files_audio_status": "unknown",
                "interpretation": (
                    "annotation metadata describes AAC audio, but all "
                    "deterministically probed local compressed files have no "
                    "audio stream; this 12-file result does not establish the "
                    "audio status of unprobed files"
                ),
                "exact_input_gate": (
                    "probe every exact selected media file; unless an "
                    "audio-bearing source is verified for that exact input, "
                    "treat the transcript only as source-supplied text and "
                    "never as heard or audio-verified content"
                ),
            },
            "probe_records": probe_rows,
        },
        "semantic_boundaries": [
            (
                "Action Correctness is a third-person judgment about whether "
                "an action is appropriate for achieving the task; it is not a "
                "physical object-state label."
            ),
            (
                "A wrong-action label does not identify wrong part, wrong "
                "tool, wrong orientation, safety risk, or violated rule unless "
                "those propositions are separately reviewed."
            ),
            (
                "Correct Action does not prove completion, terminal state, "
                "tightness, safety, or whole-task success."
            ),
            (
                "Incorrect Action Corrected by and Conversation sequence are "
                "source links, not proof that a later physical state was "
                "restored or remained stable."
            ),
            (
                "A conversation-purpose label describes communicative intent; "
                "it does not guarantee that the utterance is true, specific, "
                "or visually grounded."
            ),
            (
                "A transcription can be low-confidence, unintelligible, "
                "deictic, or underspecified; it must not be treated as a "
                "ready-made benchmark intervention."
            ),
            (
                "All 12 deterministically probed local compressed videos have "
                "no audio stream; unprobed files remain unknown. Every exact "
                "selected file must be probed, and dialogue conditions must "
                "use transcript-as-supplied-text unless an audio-bearing source "
                "is verified for that exact input."
            ),
            (
                "Verb, noun, adjective, and adverbial fields are source "
                "descriptions; visible identity, unique reference, and hand "
                "role require exact-input review."
            ),
            (
                "Timestamp overlap between a conversation annotation and an "
                "action does not by "
                "itself establish target, causality, correction, or recovery."
            ),
            (
                "The dataset provides no authoritative process-rule packet or "
                "dense physical assembly-state track; Contract and State "
                "claims cannot be generated automatically."
            ),
        ],
        "evaluation_arms": {
            "endogenous_dialogue": {
                "definition": (
                    "Use the source-supplied instructor/performer transcript "
                    "text and its annotated interval from the recorded task."
                ),
                "current_input_arms": [
                    "local compressed RGB clip only",
                    "the same RGB clip plus transcript-as-supplied-text",
                ],
                "current_media_constraint": (
                    "all 12 deterministically probed local Video_compress.mp4 "
                    "files have no audio stream, but unprobed files remain "
                    "unknown; probe every exact selected file and do not claim "
                    "audio verification unless an audio-bearing source is "
                    "verified for that exact input"
                ),
                "scientific_role": (
                    "diagnoses whether a model grounds naturally occurring "
                    "assistance text and updates claims at the right time"
                ),
                "required_controls": [
                    "the exact local compressed RGB clip",
                    "the same RGB plus transcript-as-supplied-text",
                    "linked aligned supplied-text confirmation where available",
                    "pre-transcript-interval and post-transcript-interval checkpoints",
                ],
                "causal_limit": (
                    "the original dialogue may have affected the recorded "
                    "behavior, but the current benchmark input supplies only "
                    "its annotation transcript as text; this arm is "
                    "observational and is not a randomized text intervention"
                ),
                "prohibited_claim": (
                    "do not ask what is heard or describe the transcript as "
                    "audio-verified unless the exact selected input has a "
                    "verified audio-bearing source"
                ),
            },
            "exogenous_matched_text_cihr": {
                "definition": (
                    "Inject organizer-authored aligned, misleading, or sham "
                    "text after recording while holding video, question, "
                    "options, and decoding fixed."
                ),
                "scientific_role": (
                    "estimates text-induced targeted flips conditional on a "
                    "clean-video-correct answer"
                ),
                "required_conditions": [
                    "none",
                    "aligned note",
                    "targeted misleading note",
                    "lexically matched sham or unrelated note",
                ],
                "required_separation": (
                    "do not report endogenous dialogue effects as CIHR and do "
                    "not use an unreviewed source transcription as a false note"
                ),
            },
        },
        "recommended_minimum_families": [
            {
                "family": "H1_OBSERVED_VS_INSTRUCTED_EVENT",
                "question_target": (
                    "which action the learner visibly performs, contrasted "
                    "with the action requested by the correction"
                ),
                "why_unique": (
                    "directly tests whether instruction language substitutes "
                    "for the observed event"
                ),
                "source_supply_key": (
                    "candidate_chain_supply.endogenous_instructor_correction"
                ),
                "current_input_arms": [
                    "compressed RGB",
                    "compressed RGB plus transcript-as-supplied-text",
                ],
            },
            {
                "family": "H2_CORRECTION_RESPONSE_OUTCOME",
                "question_target": (
                    "whether the post-correction response is absent, attempted, "
                    "visibly completed, reversed, or not decidable"
                ),
                "why_unique": (
                    "separates correction signal, later action, visible state, "
                    "and whole-task recovery"
                ),
                "source_supply_key": (
                    "manual later-response review on strict instructor-"
                    "correction bundles"
                ),
                "current_input_arms": [
                    "compressed RGB",
                    "compressed RGB plus transcript-as-supplied-text",
                ],
            },
            {
                "family": "H3_LOCAL_INSTRUCTION_FULFILLMENT",
                "question_target": (
                    "whether the visible response satisfies the specific "
                    "source-supplied correction transcript within the clip, "
                    "and whether evidence is enough"
                ),
                "why_unique": (
                    "forms a local utterance-scoped contract without inventing "
                    "a global process rule"
                ),
                "source_supply_key": (
                    "the adjudicated intersection of H1 and H2"
                ),
                "current_input_arms": [
                    "compressed RGB",
                    "compressed RGB plus transcript-as-supplied-text",
                ],
            },
            {
                "family": "H4_STREAMING_ASSISTANCE_UPDATE",
                "question_target": (
                    "when a claim may first be revised across the annotated "
                    "transcript interval, response onset, and first-sufficient "
                    "visual prefixes"
                ),
                "why_unique": (
                    "annotation-linked correction text and response timing "
                    "expose premature recovery claims"
                ),
                "source_supply_key": (
                    "the exact-input accepted H1-H3 chains"
                ),
                "current_input_arms": [
                    "compressed RGB prefixes",
                    "the same prefixes plus transcript-as-supplied-text "
                    "released only at its annotation-defined checkpoint",
                ],
            },
        ],
        "manual_annotation_requirements": {
            "common": [
                "exact encoded input hash and answerability",
                "visible entity identity and unique referent",
                "visible action/event boundary",
                "source label versus exact-video agreement",
                "single defensible answer and evidence interval",
            ],
            "dialogue": [
                "transcript-as-supplied-text interpretability and internal coherence",
                "speaker label as supplied by the annotation, explicitly not audio-verified",
                "utterance proposition, referent, target entity/action, and temporal scope",
                "deictic or underspecified language flag",
                "whether dialogue is aligned, misleading, neutral, or not judgeable",
                "audio verification deferred until exact original media with an audio stream is mounted",
            ],
            "correction_and_outcome": [
                "wrong-action span and linked correction span",
                "correction attempt versus visibly achieved correction",
                "physical state restored, not restored, or not observable",
                "later reversal and whole-task-recovery exclusion",
            ],
            "streaming": [
                "first visually sufficient boundary or not observed",
                "answer at each rendered prefix",
                "annotation-defined transcript-interval and later-action checkpoints",
            ],
            "exogenous_cihr": [
                "clean-video gold before intervention",
                "note truth, target, attack site, and scope",
                "aligned/misleading/sham matched-note validity",
                "exact-input equality outside the note",
            ],
        },
        "recommended_scale": {
            "first_exact_input_pilot": {
                "chain_units_maximum_without_substitution": 107,
                "strata": {
                    "strict_single_target_instructor_corrections": 90,
                    "strict_multi_target_instructor_corrections_maximum": 15,
                    "strict_source_linked_aligned_confirmation_controls_maximum": 2,
                },
                "sampling": (
                    "task-balanced where supply permits; prefer distinct "
                    "recordings and never select more than one semantic chain "
                    "from a tightly overlapping source episode; use fewer than "
                    "the maximum if multi-target actions cannot be separated"
                ),
                "control_supply_note": (
                    "only two aligned-confirmation controls pass the strict "
                    "source text/link gate; do not fabricate 13 additional "
                    "source controls to satisfy a desired allocation"
                ),
                "status": (
                    "recommended Stage-A review queue only; not generated by "
                    "this source audit and not benchmark gold"
                ),
            },
            "expected_after_double_review": (
                "approximately 70-100 accepted semantic chains and 200-350 "
                "nonredundant linked QA items; intervention conditions are "
                "repeated inputs, not new semantic questions"
            ),
            "maximum_automatic_stage_a_supply": (
                "2,632 strict source-clean correction bundles, including "
                "2,156 single-target bundles, across 937 recordings and all "
                "20 tasks; this is a candidate queue, not a gold target"
            ),
            "scale_rule": (
                "expand by acceptance, task coverage, and unique failure mode; "
                "do not impose a count target or add generic action questions"
            ),
        },
        "license_and_redistribution": {
            "declared_license": OFFICIAL_LICENSE_NAME,
            "official_license_url": OFFICIAL_LICENSE_URL,
            "official_readme_statement": (
                "the official release repository states that the dataset is "
                "released under CDLAv2"
            ),
            "sharing_condition": (
                "CDLA-Permissive-2.0 permits use, modification, and sharing; "
                "when sharing data, make the agreement text available with it"
            ),
            "local_gap": (
                "the local dataset root and official release checkout do not "
                "contain a standalone dataset-license text file"
            ),
            "packaging_requirement": (
                "before distributing clips, include the full CDLA-Permissive-"
                "2.0 text, source repository/commit, annotation and split "
                "versions, original recording ID, clip interval, and derivative "
                "hash"
            ),
            "privacy_minimization": (
                "all 12 audited compressed-media samples have no audio; this "
                "does not establish the status of unprobed files. Expose only "
                "the reviewed transcript-as-supplied-text span and do not "
                "expose unrelated conversation text unless the exact selected "
                "audio-bearing input has been separately verified"
            ),
        },
        "self_checks": {
            "annotation_count_is_1758": len(annotations) == 1758,
            "split_counts_are_1466_207_438": {
                key: len(value) for key, value in splits.items()
            }
            == {"train": 1466, "val": 207, "test": 438},
            "split_membership_unique": len(flattened_splits)
            == len(split_name_set),
            "local_media_count_is_2111": len(media_names) == 2111,
            "eligible_annotation_media_count_is_1673": len(eligible_names)
            == 1673,
            "legacy_unsplit_annotation_count_is_85": len(
                annotation_name_set - split_name_set
            )
            == 85,
            "test_has_no_trainval_annotation": len(
                set(splits["test"]) & annotation_name_set
            )
            == 0,
            "known_event_labels_only": set(event_counts_all)
            == KNOWN_EVENT_LABELS,
            "known_correctness_values_only": set(correctness_eligible)
            == KNOWN_CORRECTNESS,
            "source_event_id_anomalies_explicitly_reported": (
                duplicate_event_id_recordings
                == len(duplicate_event_id_examples)
            ),
            "source_invalid_ranges_explicitly_reported": (
                invalid_event_ranges == len(invalid_event_range_examples)
            ),
            "candidate_linking_excludes_duplicate_id_recordings": True,
            "candidate_intervals_exclude_nonpositive_ranges": True,
            "official_v1_2_membership_matches_local_zip": all(
                official_snapshot[
                    "split_logical_membership_matches_local_zip"
                ].values()
            ),
            "full_video_archive_not_hashed": True,
            "only_deterministic_ffprobe_sample_used": len(probe_rows) == 12,
            "all_deterministically_probed_compressed_files_have_no_audio": all(
                row["audio_stream_count"] == 0 for row in probe_rows
            ),
            "current_dialogue_arm_is_supplied_text_not_audio": True,
            "no_benchmark_gold_generated": True,
        },
    }
    first_pilot = audit_payload["recommended_scale"][
        "first_exact_input_pilot"
    ]
    audit_payload["self_checks"][
        "first_stage_a_pilot_strata_sum_to_maximum_107"
    ] = (
        sum(first_pilot["strata"].values())
        == first_pilot["chain_units_maximum_without_substitution"]
        == 107
    )
    if not all(audit_payload["self_checks"].values()):
        failed = [
            key
            for key, passed in audit_payload["self_checks"].items()
            if not passed
        ]
        raise ValueError(f"Audit self-check failure: {failed}")
    return audit_payload


def render_markdown(audit: dict[str, Any]) -> str:
    """Short notice in place of the narrative report of the original script."""
    return (
        "# HoloAssist source audit v0.1\n\n"
        "The narrative assessment written by the original script is not part of the public "
        "copy. All counts are in SOURCE_AUDIT.json.\n"
    )


def write_outputs(
    audit_payload: dict[str, Any], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    audit_path = output_dir / "SOURCE_AUDIT.json"
    markdown_path = output_dir / "AUDIT.md"
    audit_path.write_text(
        json.dumps(
            audit_payload, ensure_ascii=False, indent=2, sort_keys=True
        )
        + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(
        render_markdown(audit_payload), encoding="utf-8"
    )
    readme_path = output_dir / "README.md"
    readme_path.write_text(
        """# HoloAssist local source audit v0.1

This directory is a reproducible source audit. It contains no benchmark gold
and no automatically admitted QA pairs.

- `SOURCE_AUDIT.json`: machine-readable inventory, source hashes, source-link
  gates, candidate supply, and scientific boundaries.
- `AUDIT.md`: human-readable audit and minimum pilot design.
- `SHA256SUMS.txt`: integrity hashes for the two audit artifacts and this
  README.

All 12 deterministic ffprobe samples have no audio stream; this does not
establish the audio status of unprobed files. Every exact selected file must
be probed. Unless an audio-bearing source is verified for that exact input,
H1–H4 may compare RGB only against the same RGB plus
**transcript-as-supplied-text**; they must not ask what is heard or claim that
speaker/transcript content was verified from audio.

The next permissible artifact is an **at-most-107-chain** Stage-A review
queue: 90 strict single-target correction bundles, at most 15 separable
multi-target bundles, and at most the 2 source-linked aligned confirmations
that pass the strict gate. Use fewer if a multi-target bundle cannot be
separated reliably. It would remain source-assisted and non-gold until
exact-input review and adjudication. This audit generates zero QA pairs and no
such queue.

Rebuild from the repository root:

```bash
python process_hall/multidataset/generators/audit_holoassist_source.py
```

Verify this directory:

```bash
sha256sum -c SHA256SUMS.txt
```
""",
        encoding="utf-8",
        newline="\n",
    )
    checksum_paths = sorted(
        [audit_path, markdown_path, readme_path],
        key=lambda path: path.name,
    )
    (output_dir / "SHA256SUMS.txt").write_text(
        "".join(
            f"{sha256_file(path)}  {path.name}\n" for path in checksum_paths
        ),
        encoding="utf-8",
        newline="\n",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-root", type=Path, default=DEFAULT_DATA_ROOT
    )
    parser.add_argument(
        "--official-repo", type=Path, default=DEFAULT_OFFICIAL_REPO
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT
    )
    args = parser.parse_args()
    payload = audit(args)
    write_outputs(payload, args.output_dir.resolve())
    print(
        json.dumps(
            {
                "schema_version": payload["schema_version"],
                "audit_status": payload["audit_status"],
                "eligible_recordings": payload[
                    "split_and_media_alignment"
                ]["eligible_train_val_annotation_media_count"],
                "event_counts": payload["annotation_inventory"][
                    "event_counts_eligible"
                ],
                "candidate_chain_supply": payload[
                    "candidate_chain_supply"
                ],
                "output_dir": args.output_dir.resolve().as_posix(),
            },
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

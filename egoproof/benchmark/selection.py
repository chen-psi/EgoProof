"""Deterministic, gate-aware pilot selection."""

from __future__ import annotations

from collections import Counter, defaultdict
import errno
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Iterable

from egoproof.io import (
    atomic_write_json,
    atomic_write_jsonl,
    content_hash,
    read_json,
    read_jsonl,
)
from egoproof.models import EventRecord, QuestionRecord
from egoproof.validation import validate_artifact_dir

from .model_state import read_model_state

from .common import (
    QUALIFICATION_STATUS,
    REQUIRED_GATE_FIELDS,
    RUN_SCHEMA_VERSION,
    canonical_hash,
    discover_model_requests,
    question_hash,
    result_path_for,
    sha256_file,
    stable_rank,
)


def _eligible(question: QuestionRecord) -> bool:
    # "not_applicable" is a decided gate, not a missing one: a question with no
    # options has no distractors to judge, and blocking on it would exclude the
    # whole answer format.
    return question.main_score and all(
        question.gate_record.get(field) in {"pass", "not_applicable"}
        for field in REQUIRED_GATE_FIELDS
    )


def _near_groups(gate_records: Iterable[dict[str, Any]]) -> dict[str, str]:
    result: dict[str, str] = {}
    for record in gate_records:
        detail = (record.get("gates") or {}).get("balance_duplication") or {}
        group_id = detail.get("near_duplicate_group_id")
        if isinstance(group_id, str) and group_id:
            result[str(record.get("question_id"))] = group_id
    return result


def _select_units(
    candidates: list[dict[str, Any]], limit: int
) -> list[dict[str, Any]]:
    """Cover eligible templates, then balance whole units by task and video."""
    selected: list[dict[str, Any]] = []
    remaining = list(candidates)
    task_counts: Counter[str] = Counter()
    video_counts: Counter[str] = Counter()
    required_templates = {
        str(question["template_id"])
        for unit in candidates
        for question in unit.get("questions", [])
        if isinstance(question, dict) and question.get("template_id")
    }
    covered_templates: set[str] = set()
    while remaining and len(selected) < limit:
        uncovered_templates = required_templates - covered_templates
        unit = min(
            remaining,
            key=lambda row: (
                -len({
                    str(question["template_id"])
                    for question in row.get("questions", [])
                    if isinstance(question, dict)
                    and question.get("template_id") in uncovered_templates
                }),
                task_counts[row["task_id"]],
                video_counts[row["video_id"]],
                row["sampling_unit_selection_rank"],
            ),
        )
        remaining.remove(unit)
        selected.append(unit)
        task_counts[unit["task_id"]] += 1
        video_counts[unit["video_id"]] += 1
        covered_templates.update(
            str(question["template_id"])
            for question in unit.get("questions", [])
            if isinstance(question, dict) and question.get("template_id")
        )
    return selected


def _procedure_prior_match(
    question: QuestionRecord,
    event_index: dict[str, EventRecord],
) -> bool | None:
    """Can the documented step order alone produce this question's gold?

    True when the events, taken in the order they are observed, carry strictly
    ascending instruction indices -- the gold is then exactly what someone who
    knows the written procedure and never watches the clip would say. False for
    every other ordering question, including windows holding an unscheduled
    segment (index -1), where the procedure supplies no order at all. None when
    there is nothing to order: a single-event question.

    The False rows are the discriminating subset that ``benchmark score``
    reports separately, so a procedure-shaped prior cannot hide inside the
    headline accuracy. See docs/EgoOops_Order_Window_Design.md section 6.
    """
    if len(question.event_ids) < 2:
        return None
    events = sorted(
        (event_index[event_id] for event_id in question.event_ids),
        key=lambda event: (event.start_sec, event.end_sec, event.event_id),
    )
    indices = []
    for event in events:
        instruction = event.instruction
        index = instruction.get("index") if isinstance(instruction, dict) else None
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            return False
        indices.append(index)
    return indices == sorted(set(indices))


def _sampling_unit(
    question: QuestionRecord,
    event_index: dict[str, EventRecord],
    *,
    seed: int,
) -> dict[str, Any]:
    event_count = len(question.event_ids)
    if event_count < 1:
        raise ValueError(
            "pilot sampling requires questions to reference at least one event: "
            f"{question.question_id} references {event_count}"
        )
    try:
        events = [event_index[event_id] for event_id in question.event_ids]
    except KeyError as exc:
        raise ValueError(
            f"candidate references missing event: {question.question_id}: {exc.args[0]}"
        ) from None

    task_ids = {event.task_id for event in events}
    video_ids = {event.video_id for event in events}
    if len(task_ids) != 1 or len(video_ids) != 1:
        raise ValueError(
            "pilot sampling units must stay within one task and video: "
            f"{question.question_id}"
        )

    if event_count == 1:
        unit_type = "segment"
    elif event_count == 2:
        unit_type = "segment_pair"
    else:
        # Order windows reference three consecutive segments at once.
        unit_type = "step_window"
    event_ids = tuple(sorted(question.event_ids))
    unit_id = f"{unit_type}:{content_hash(list(event_ids))}"
    return {
        "sampling_unit_event_ids": list(event_ids),
        "sampling_unit_id": unit_id,
        "sampling_unit_selection_rank": stable_rank(seed, unit_id),
        "sampling_unit_type": unit_type,
        "task_id": next(iter(task_ids)),
        "video_id": next(iter(video_ids)),
    }


def _cache_path(root: Path, value: Any, *, label: str) -> Path:
    if not isinstance(value, str) or not value:
        raise ValueError(f"reuse run has invalid {label}")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"reuse run has unsafe {label}: {value}")
    return root / relative


def _link_or_copy(source: Path, destination: Path) -> str:
    if not source.is_file():
        raise ValueError(f"reuse cache file not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not destination.is_file() or sha256_file(destination) != sha256_file(source):
            raise ValueError(f"reuse cache destination conflict: {destination}")
        return "existing"
    try:
        os.link(source, destination)
        return "linked"
    except OSError as exc:
        if exc.errno not in {errno.EXDEV, errno.EPERM, errno.ENOTSUP}:
            raise
    descriptor, temporary_name = tempfile.mkstemp(
        dir=destination.parent,
        prefix=f".{destination.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        shutil.copy2(source, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return "copied"


def _request_identity(request: dict[str, Any]) -> dict[str, Any]:
    identity = {
        key: request.get(key)
        for key in (
            "condition",
            "decoding",
            "media_hash",
            "model",
            "prompt_hash",
            "prompt_mode",
            "question_content_hash",
        )
    }
    if request.get("media_sampling") is not None:
        identity["media_sampling"] = request["media_sampling"]
    # Mirrors benchmark.runner._build_requests: written only when it is not the
    # default, so option request hashes predate the field and stay valid. The
    # two conditions must agree or --reuse-run rejects legitimate requests.
    if request.get("answer_format", "option") != "option":
        identity["answer_format"] = request["answer_format"]
    return identity


def _seed_cache(
    source_run: str | Path,
    destination_run: Path,
    *,
    source_manifest_hash: Any,
) -> dict[str, Any]:
    source = Path(source_run).resolve()
    if source == destination_run.resolve():
        raise ValueError("reuse_run must differ from the output run")
    source_run_manifest_path = source / "run_manifest.json"
    if not source_run_manifest_path.is_file():
        raise ValueError(f"reuse run manifest not found: {source_run_manifest_path}")
    source_run_manifest = read_json(source_run_manifest_path)
    if source_run_manifest.get("source_manifest_hash") != source_manifest_hash:
        raise ValueError("reuse run source manifest does not match the target artifact")

    media_rows = read_jsonl(source / "media_manifest.jsonl")
    media_files: dict[Path, Path] = {}
    media_assets: set[str] = set()
    for row in media_rows:
        media_hash = row.get("media_hash")
        media_path = _cache_path(source, row.get("media_path"), label="media_path")
        sidecar_path = _cache_path(
            source, row.get("sidecar_path"), label="sidecar_path"
        )
        if not sidecar_path.is_file():
            raise ValueError(f"reuse media sidecar not found: {sidecar_path}")
        sidecar = read_json(sidecar_path)
        policy = sidecar.get("policy")
        if (
            not isinstance(media_hash, str)
            or not isinstance(policy, dict)
            or canonical_hash(policy) != media_hash
            or sidecar.get("media_hash") != media_hash
            or sidecar.get("output_path") != row.get("media_path")
            or sidecar.get("output_sha256") != sha256_file(media_path)
        ):
            raise ValueError(f"reuse media hash or policy mismatch: {media_path}")
        media_assets.add(media_hash)
        media_files[media_path] = destination_run / media_path.relative_to(source)
        media_files[sidecar_path] = destination_run / sidecar_path.relative_to(source)

    model_requests = discover_model_requests(source)
    result_files: dict[Path, Path] = {}
    for model, requests in sorted(model_requests.items()):
        model_run_entry = read_model_state(source, model, source_run_manifest)
        expected_request_manifest_hash = model_run_entry.get("request_manifest_hash")
        if expected_request_manifest_hash != canonical_hash(requests):
            raise ValueError("reuse run request manifest hash mismatch")
        for request in requests:
            request_hash = request.get("request_hash")
            if (
                not isinstance(request_hash, str)
                or canonical_hash(_request_identity(request)) != request_hash
            ):
                raise ValueError("reuse run contains an invalid request hash")
            result_path = result_path_for(source, model, request_hash)
            if not result_path.is_file():
                continue
            result = read_json(result_path)
            if (
                result.get("status") == "complete"
                and result.get("request_hash") == request_hash
            ):
                result_files[result_path] = (
                    destination_run / "results" / model / "raw" / result_path.name
                )

    transfer_counts: Counter[str] = Counter()
    for source_path, destination_path in [
        *sorted(media_files.items()),
        *sorted(result_files.items()),
    ]:
        transfer_counts[_link_or_copy(source_path, destination_path)] += 1
    source_report = next(
        (
            candidate
            for candidate in (
                *(
                    source / "report" / model / "report.md"
                    for model in sorted(model_requests)
                ),
                source / "report" / "report.md",
            )
            if candidate.is_file()
        ),
        None,
    )
    return {
        "complete_results": len(result_files),
        "files_copied": transfer_counts["copied"],
        "files_existing": transfer_counts["existing"],
        "files_linked": transfer_counts["linked"],
        "media_assets": len(media_assets),
        "source_report_sha256": (
            sha256_file(source_report) if source_report is not None else None
        ),
        "source_run": str(source),
        "source_selection_hash": (
            source_run_manifest.get("selection") or {}
        ).get("selection_hash"),
        "strategy": "hardlink_or_copy",
    }


def prepare_pilot(
    artifact_dir: str | Path,
    dataset_dir: str | Path,
    out_dir: str | Path,
    *,
    segments: int | None = None,
    segment_pairs: int | None = None,
    step_windows: int | None = None,
    seed: int = 42,
    all_main_score: bool = False,
    reuse_run: str | Path | None = None,
) -> dict[str, Any]:
    if all_main_score and (
        segments is not None
        or segment_pairs is not None
        or step_windows is not None
    ):
        raise ValueError(
            "all_main_score cannot be combined with segments, segment_pairs, "
            "or step_windows"
        )
    if not all_main_score:
        segments = 50 if segments is None else segments
        segment_pairs = 50 if segment_pairs is None else segment_pairs
        step_windows = 50 if step_windows is None else step_windows
        if segments <= 0:
            raise ValueError("segments must be positive")
        if segment_pairs <= 0:
            raise ValueError("segment_pairs must be positive")
        if step_windows <= 0:
            raise ValueError("step_windows must be positive")
    artifact = Path(artifact_dir).resolve()
    dataset = Path(dataset_dir).resolve()
    out = Path(out_dir)
    validation = validate_artifact_dir(artifact, write_report=False)
    if not validation.get("schema_valid"):
        raise ValueError(
            "source artifact validation failed: "
            + "; ".join(validation.get("errors", [])[:5])
        )
    questions = read_jsonl(artifact / "candidate_questions.jsonl", QuestionRecord)
    events = read_jsonl(artifact / "events.jsonl", EventRecord)
    gate_records = read_jsonl(artifact / "gate_records.jsonl")
    source_manifest = read_json(artifact / "dataset_manifest.json")
    event_index = {event.event_id: event for event in events}
    near_index = _near_groups(gate_records)

    units: dict[tuple[str, str], dict[str, Any]] = {}
    question_index = {question.question_id: question for question in questions}
    for question in questions:
        if not _eligible(question):
            continue
        unit_fields = _sampling_unit(question, event_index, seed=seed)
        unit_key = (
            unit_fields["sampling_unit_type"],
            unit_fields["sampling_unit_id"],
        )
        unit = units.setdefault(unit_key, {**unit_fields, "questions": []})
        unit["questions"].append({
            "gold_answer": question.gold_answer,
            "near_duplicate_group_id": near_index.get(question.question_id, ""),
            "procedure_prior_match": _procedure_prior_match(question, event_index),
            "question_id": question.question_id,
            "selection_rank": stable_rank(seed, question.question_id),
            "task_id": unit_fields["task_id"],
            "template_id": question.template_id,
            "video_id": unit_fields["video_id"],
        })

    unit_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for unit in units.values():
        unit_pools[unit["sampling_unit_type"]].append(unit)
    eligible_unit_counts = Counter({
        unit_type: len(members) for unit_type, members in unit_pools.items()
    })
    if all_main_score:
        segments = eligible_unit_counts["segment"]
        segment_pairs = eligible_unit_counts["segment_pair"]
        step_windows = eligible_unit_counts["step_window"]
        selected_units = list(units.values())
    else:
        selected_units = (
            _select_units(unit_pools["segment"], segments)
            + _select_units(unit_pools["segment_pair"], segment_pairs)
            + _select_units(unit_pools["step_window"], step_windows)
        )
    selected_rows: list[dict[str, Any]] = []
    for unit in selected_units:
        unit_fields = {
            key: unit[key]
            for key in (
                "sampling_unit_event_ids",
                "sampling_unit_id",
                "sampling_unit_selection_rank",
                "sampling_unit_type",
            )
        }
        selected_rows.extend(
            {**row, **unit_fields}
            for row in unit["questions"]
        )
    selected_rows.sort(key=lambda row: (
        row["sampling_unit_type"],
        row["sampling_unit_selection_rank"],
        row["template_id"],
        row["selection_rank"],
    ))
    selected_questions = [question_index[row["question_id"]] for row in selected_rows]
    eligible_templates = {
        question.template_id for question in questions if _eligible(question)
    }
    selected_templates = {question.template_id for question in selected_questions}
    missing_templates = sorted(eligible_templates - selected_templates)
    for row in selected_rows:
        row["question_content_hash"] = question_hash(question_index[row["question_id"]])
        row["selection_seed"] = seed
        row["conditions"] = ["video", "text"]

    selection_hash = content_hash(selected_rows)
    selected_unit_counts = Counter(
        unit["sampling_unit_type"] for unit in selected_units
    )
    eligible_question_count = sum(_eligible(question) for question in questions)
    full_coverage = (
        len(selected_questions) == eligible_question_count
        and selected_unit_counts == eligible_unit_counts
    )
    try:
        code_version = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        code_version = "unknown"
    cache_seed = (
        _seed_cache(
            reuse_run, out,
            source_manifest_hash=source_manifest.get("manifest_hash"),
        )
        if reuse_run is not None else None
    )
    run_manifest = {
        "artifact_dir": str(artifact),
        "benchmark": source_manifest.get("benchmark"),
        "benchmark_version": source_manifest.get("benchmark_version"),
        "dataset": source_manifest.get("dataset"),
        "dataset_dir": str(dataset),
        "code_version": code_version,
        "outputs": {
            "pilot_manifest": "pilot_manifest.jsonl",
            "pilot_questions": "pilot_questions.jsonl",
        },
        "qualification_status": QUALIFICATION_STATUS,
        "run_schema_version": RUN_SCHEMA_VERSION,
        "selection": {
            "eligible_gate_fields": list(REQUIRED_GATE_FIELDS),
            "eligible_questions": eligible_question_count,
            "eligible_segment_pairs": eligible_unit_counts["segment_pair"],
            "eligible_segments": eligible_unit_counts["segment"],
            "eligible_step_windows": eligible_unit_counts["step_window"],
            "full_coverage": full_coverage,
            "procedure_prior_counts": {
                str(match): count
                for match, count in sorted(
                    Counter(
                        row["procedure_prior_match"] for row in selected_rows
                    ).items(),
                    key=lambda item: str(item[0]),
                )
            },
            "main_score_only": True,
            "missing_eligible_templates": missing_templates,
            "mode": "all_main_score" if all_main_score else "pilot",
            "policy_version": (
                "all_eligible_main_score_v1" if all_main_score
                else "template_coverage_task_video_balanced_v2"
            ),
            "segment_pairs": segment_pairs,
            "segments": segments,
            "seed": seed,
            "selected_questions": len(selected_questions),
            "selected_segment_pairs": selected_unit_counts["segment_pair"],
            "selected_segments": selected_unit_counts["segment"],
            "selected_step_windows": selected_unit_counts["step_window"],
            "step_windows": step_windows,
            "selection_hash": selection_hash,
        },
        "source_manifest_hash": source_manifest.get("manifest_hash"),
        "status": {"prepared": True, "materialized": False},
    }
    if cache_seed is not None:
        run_manifest["cache_seed"] = cache_seed
    atomic_write_jsonl(out / "pilot_manifest.jsonl", selected_rows)
    atomic_write_jsonl(out / "pilot_questions.jsonl", selected_questions)
    atomic_write_json(out / "run_manifest.json", run_manifest)
    return {
        "output": str(out),
        "questions": len(selected_questions),
        "sampling_unit_counts": {
            "segment": selected_unit_counts["segment"],
            "segment_pair": selected_unit_counts["segment_pair"],
            "step_window": selected_unit_counts["step_window"],
        },
        "selection_hash": selection_hash,
        "cache_seed": cache_seed,
        "eligible_questions": eligible_question_count,
        "full_coverage": full_coverage,
        "missing_eligible_templates": missing_templates,
        "template_counts": dict(sorted(Counter(
            item.template_id for item in selected_questions
        ).items())),
    }

"""Shared helpers and frozen constants for EgoProof benchmark runs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from egoproof.io import canonical_json, read_json, read_jsonl
from egoproof.models import QuestionRecord


# 1.1 added "procedure_prior_match" to every pilot manifest row; scoring reads
# it to report the discriminating subset, so 1.0 runs must be re-prepared.
RUN_SCHEMA_VERSION = "1.1"
QUALIFICATION_STATUS = "candidate_qualification"
REQUIRED_GATE_FIELDS = (
    "semantic_validity",
    "distractor_quality",
    "structural_leakage",
    "balance_duplication",
)


def sha256_file(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def stable_rank(seed: int, question_id: str) -> str:
    return hashlib.sha256(f"{seed}:{question_id}".encode("utf-8")).hexdigest()


# Fields added after a run directory was written. Dropping them while they hold
# their default keeps the content hash of an option question identical to the
# one stored in older pilot manifests, so those runs still load.
_DEFAULTED_QUESTION_FIELDS = {"answer_format": "option", "gold_interval": None}


def question_hash(question: QuestionRecord | dict[str, Any]) -> str:
    value = question.to_dict() if hasattr(question, "to_dict") else question
    value = {
        key: item
        for key, item in value.items()
        if _DEFAULTED_QUESTION_FIELDS.get(key, object()) != item
    }
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def discover_model_requests(root: Path, model: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Find per-model request sets under a run dir.

    Prefers requests/<model>.jsonl (one file per model); falls back to a
    legacy flat requests.jsonl (grouped by each row's "model" field) so old,
    single-model run dirs keep working without any migration.
    """
    requests_dir = root / "requests"
    if requests_dir.is_dir():
        return {
            path.stem: read_jsonl(path) for path in sorted(requests_dir.glob("*.jsonl"))
            if model is None or path.stem == model
        }
    legacy_path = root / "requests.jsonl"
    if not legacy_path.exists():
        return {}
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in read_jsonl(legacy_path):
        if model is not None and row["model"] != model:
            continue
        grouped.setdefault(row["model"], []).append(row)
    return grouped


def result_path_for(root: Path, model: str, request_hash: str) -> Path:
    """Resolve a result file's path, preferring the per-model layout and
    falling back to the legacy flat results/raw/ layout."""
    new_path = root / "results" / model / "raw" / f"{request_hash}.json"
    if new_path.exists():
        return new_path
    return root / "results" / "raw" / f"{request_hash}.json"


def load_run(run_dir: str | Path) -> tuple[dict[str, Any], list[QuestionRecord], list[dict[str, Any]]]:
    root = Path(run_dir)
    manifest = read_json(root / "run_manifest.json")
    if manifest.get("run_schema_version") != RUN_SCHEMA_VERSION:
        raise ValueError("unsupported benchmark run schema")
    questions = read_jsonl(root / "pilot_questions.jsonl", QuestionRecord)
    selection = read_jsonl(root / "pilot_manifest.jsonl")
    if {item.question_id for item in questions} != {
        item.get("question_id") for item in selection
    }:
        raise ValueError("pilot manifest and question snapshot do not match")
    for question in questions:
        row = next(item for item in selection if item["question_id"] == question.question_id)
        if row.get("question_content_hash") != question_hash(question):
            raise ValueError(f"pilot question content hash mismatch: {question.question_id}")
    return manifest, questions, selection


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def json_object(raw: str) -> dict[str, Any] | None:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None

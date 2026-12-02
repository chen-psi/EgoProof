"""Explicit, non-destructive artifact migrations."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from egoproof.adapters import get_adapter
from egoproof.generator import materialize_question_dependencies
from egoproof.io import content_hash, read_json, read_jsonl, write_json, write_jsonl
from egoproof.models import QuestionRecord, SCHEMA_VERSION, default_gate_record
from egoproof.validation import validate_artifact_dir
from egoproof.workflow import _schema_hash


LEGACY_SCHEMA_VERSION = "4.5"
MIGRATION_POLICY_VERSION = "process_hall_4_5_to_4_9_v3"
REMOVED_CONTRADICTION_TEMPLATE = "egooops_s_contradiction_v1"
CONTRADICTION_REPLACEMENT_TEMPLATE = "egooops_s_mistake_detection_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _upgrade_rows(rows: list[dict[str, Any]], *, questions: bool = False) -> list[dict[str, Any]]:
    upgraded = []
    for raw in rows:
        if raw.get("schema_version") != LEGACY_SCHEMA_VERSION:
            raise ValueError("migration source contains a non-4.5 record")
        value = dict(raw)
        value["schema_version"] = SCHEMA_VERSION
        if questions:
            value["gate_record"] = default_gate_record()
        upgraded.append(value)
    return upgraded


def migrate_artifact(
    artifact_dir: str | Path,
    out_dir: str | Path,
    *,
    benchmark_version: str,
) -> dict[str, Any]:
    """Migrate schema 4.5 into a new current-schema directory, source untouched."""
    source = Path(artifact_dir).resolve()
    destination = Path(out_dir).resolve()
    if source == destination:
        raise ValueError("migration must use a different output directory")
    if destination.exists():
        raise ValueError("migration output already exists")
    if not benchmark_version.strip():
        raise ValueError("benchmark version is required")
    manifest_path = source / "dataset_manifest.json"
    manifest = read_json(manifest_path)
    if manifest.get("schema_version") != LEGACY_SCHEMA_VERSION:
        raise ValueError("migration requires a schema 4.5 manifest")
    if manifest.get("dataset") != "egooops":
        raise ValueError("this migration currently supports EgoOops only")

    candidate_name = (
        "candidate_questions.jsonl"
        if (source / "candidate_questions.jsonl").exists()
        else "candidates.jsonl"
    )
    required = [
        "events.jsonl", candidate_name, "question_templates.json",
        "dependency_templates.json", "dataset_manifest.json",
    ]
    missing = [name for name in required if not (source / name).is_file()]
    if missing:
        raise ValueError("migration source is incomplete: " + ", ".join(missing))

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(
        prefix=f".{destination.name}.migrate-", dir=destination.parent
    ))
    try:
        events = _upgrade_rows(read_jsonl(source / "events.jsonl"))
        raw_questions = read_jsonl(source / candidate_name)
        removed_questions = [
            value for value in raw_questions
            if value.get("template_id") == REMOVED_CONTRADICTION_TEMPLATE
        ]
        retained_questions = [
            value for value in raw_questions
            if value.get("template_id") != REMOVED_CONTRADICTION_TEMPLATE
        ]
        questions = _upgrade_rows(retained_questions, questions=True)
        # Both manifests are static adapter output, so they are rebuilt rather
        # than rewritten field by field, and the dependency links are recomputed
        # with the same routine the generator uses.
        adapter = get_adapter(manifest["dataset"])
        dependency_templates = list(adapter.dependency_templates())
        template_definitions = [
            template.definition for template in adapter.question_templates()
        ]
        dependencies = [item.to_dict() for item in dependency_templates]
        templates = [item.to_dict() for item in template_definitions]
        question_records = [QuestionRecord.from_dict(value) for value in questions]
        materialize_question_dependencies(question_records, dependency_templates)
        questions = [record.to_dict() for record in question_records]

        write_jsonl(temporary / "events.jsonl", events)
        write_jsonl(temporary / "candidate_questions.jsonl", questions)
        write_json(temporary / "dependency_templates.json", dependencies)
        write_json(temporary / "question_templates.json", templates)

        copied_optional = []
        converter_audit_path = source / "converter_audit_report.json"
        if converter_audit_path.is_file():
            shutil.copy2(converter_audit_path, temporary / converter_audit_path.name)
            copied_optional.append(converter_audit_path.name)
        omissions_path = source / "generation_omissions.jsonl"
        raw_omissions = read_jsonl(omissions_path) if omissions_path.is_file() else []
        removed_omissions = [
            value for value in raw_omissions
            if value.get("template_id") == REMOVED_CONTRADICTION_TEMPLATE
        ]
        omissions = [
            value for value in raw_omissions
            if value.get("template_id") != REMOVED_CONTRADICTION_TEMPLATE
        ]
        if omissions_path.is_file():
            write_jsonl(temporary / omissions_path.name, omissions)
            copied_optional.append(omissions_path.name)

        excluded_legacy = [
            name for name in (
                "gate_records.jsonl", "gate_report.json",
                "preflight_records.jsonl", "preflight_report.json",
            )
            if (source / name).is_file()
        ]
        source_hashes = {
            path.name: _sha256(path)
            for path in sorted(source.iterdir()) if path.is_file()
        }
        migration_report = {
            "benchmark_version": benchmark_version,
            "excluded_legacy_gate_outputs": excluded_legacy,
            "migration_policy_version": MIGRATION_POLICY_VERSION,
            "removed_templates": [{
                "candidate_questions_removed": len(removed_questions),
                "generation_omissions_removed": len(removed_omissions),
                "reason": "superseded_by_future_matched_targeted_misleading",
                "replacement_template_id": CONTRADICTION_REPLACEMENT_TEMPLATE,
                "template_id": REMOVED_CONTRADICTION_TEMPLATE,
            }],
            "source_artifact": str(source),
            "source_file_sha256": source_hashes,
            "source_schema_version": LEGACY_SCHEMA_VERSION,
            "status": "complete",
            "target_artifact": str(destination),
            "target_schema_version": SCHEMA_VERSION,
        }
        write_json(temporary / "migration_report.json", migration_report)

        outputs = {
            "events": str(destination / "events.jsonl"),
            "candidate_questions": str(destination / "candidate_questions.jsonl"),
            "dependency_templates": str(destination / "dependency_templates.json"),
            "question_templates": str(destination / "question_templates.json"),
            "migration_report": str(destination / "migration_report.json"),
            "validation_report": str(destination / "validation_report.json"),
        }
        for name in copied_optional:
            outputs[name.removesuffix(".json").removesuffix(".jsonl")] = str(
                destination / name
            )
        counts = dict(manifest.get("counts", {}))
        for key in ("gate_records", "gate_e_cells", "preflight_records"):
            counts.pop(key, None)
        counts["candidate_questions"] = len(questions)
        counts["generation_omissions"] = len(omissions)
        counts["question_templates"] = len(templates)
        counts["question_templates_blocked"] = sum(
            value.get("status", "active") == "blocked" for value in templates
        )
        generation_parameters = dict(manifest.get("generation_parameters", {}))
        generation_parameters.pop("gate_a", None)
        generation_parameters.pop("preflight", None)
        generation_parameters.pop("admission_gates", None)
        generation_parameters["migration"] = {
            "policy_version": MIGRATION_POLICY_VERSION,
            "source_manifest_sha256": source_hashes["dataset_manifest.json"],
        }
        capabilities = dict(manifest.get("capabilities", {}))
        capabilities["qa_families"] = [
            family for family in capabilities.get("qa_families", [])
            if family != "contradiction"
        ]
        capabilities["schema_version"] = SCHEMA_VERSION
        versioning = dict(manifest.get("versioning", {}))
        versioning["shared_schema_version"] = SCHEMA_VERSION
        migrated_manifest = {
            **manifest,
            "active_portfolio": False,
            "benchmark_version": benchmark_version,
            "capabilities": capabilities,
            "counts": counts,
            "generation_parameters": generation_parameters,
            "governance": "collaborator_owned_external",
            "headline_eligible": False,
            "manifest_hash": "",
            "officially_admitted": False,
            "outputs": outputs,
            "schema_hash": _schema_hash(),
            "schema_version": SCHEMA_VERSION,
            "versioning": versioning,
        }
        migrated_manifest["manifest_hash"] = content_hash(migrated_manifest)
        write_json(temporary / "dataset_manifest.json", migrated_manifest)

        validation = validate_artifact_dir(temporary)
        if not validation["schema_valid"]:
            raise ValueError(
                "migrated artifact validation failed: "
                + "; ".join(validation["errors"][:5])
            )
        os.replace(temporary, destination)
        return migration_report
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)

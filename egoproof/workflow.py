"""Conversion, generation, manifest, and build orchestration."""

from __future__ import annotations

import hashlib
import math
import subprocess
from pathlib import Path
from typing import Any, Optional

from egoproof.adapters import get_adapter
from egoproof.adapters.egooops.localization import LOCALIZATION_CLIP_POLICY
from egoproof.generator import OPTION_ORDER_POLICY, generate_candidates
from egoproof.io import content_hash, read_json, read_jsonl, write_json, write_jsonl
from egoproof.models import (
    SCHEMA_VERSION,
    DatasetManifest,
    DependencyTemplate,
    EventRecord,
    QuestionTemplateDefinition,
)
from egoproof.validation import validate_artifact_dir


BENCHMARK_NAME = "process_claim_hallucination"
BENCHMARK_VERSION = "2.4"
MEDIA_CHECKSUM_POLICIES = ("none", "stat", "sha256")


def _schema_hash() -> str:
    return content_hash({
        "schema_version": SCHEMA_VERSION,
        "records": [
            "EventRecord", "QuestionTemplateDefinition",
            "QuestionRecord", "DependencyTemplate", "DatasetManifest",
        ],
        "gate_statuses": ["pass", "fail", "pending", "not_applicable"],
        "gate_taxonomy": "whitepaper_2026_07_acde_v1",
    })


def _git_commit(path: Path, *, require_repo_root: bool = False) -> Optional[str]:
    # git -C walks up to enclosing repositories; require_repo_root prevents
    # recording an unrelated parent repository's commit for a plain data copy.
    if require_repo_root and not (path / ".git").exists():
        return None
    try:
        result = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    commit = result.stdout.strip()
    return commit if result.returncode == 0 and commit else None


def _media_checksums(source: Path, events: list[EventRecord], policy: str) -> dict[str, Any]:
    if policy == "none":
        return {}
    checksums: dict[str, Any] = {}
    videos_dir = source / "videos"
    if not videos_dir.is_dir():
        return {}
    for video_id in sorted({event.video_id for event in events}):
        matches = sorted(videos_dir.glob(f"**/{video_id}.*"))
        if not matches:
            continue
        video_path = matches[0]
        stat = video_path.stat()
        entry: dict[str, Any] = {
            "path": str(video_path.relative_to(source)),
            "size_bytes": stat.st_size,
        }
        if policy == "sha256":
            digest = hashlib.sha256()
            with video_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            entry["sha256"] = digest.hexdigest()
        checksums[video_id] = entry
    return checksums


def _versioning_block(
    source: Path,
    events: list[EventRecord],
    *,
    download_date: Optional[str],
    media_checksum_policy: str,
) -> dict[str, Any]:
    """Release-metadata block required by label audit section 2.2."""
    annotation_repo = source / "EgoOops-annotations"
    if not annotation_repo.is_dir():
        annotation_repo = source
    return {
        "annotation_repo_commit": _git_commit(annotation_repo, require_repo_root=True),
        "converter_commit": _git_commit(Path(__file__).resolve().parent),
        "dataset_download_date": download_date,
        "shared_schema_version": SCHEMA_VERSION,
        "audit_signoff": {"date": None, "reviewer": None},
        "media_checksum_policy": media_checksum_policy,
        "media_checksums": _media_checksums(source, events, media_checksum_policy),
    }


def _save_manifest(path: Path, manifest: DatasetManifest) -> None:
    value = manifest.to_dict()
    value["manifest_hash"] = ""
    manifest.manifest_hash = content_hash(value)
    write_json(path, manifest.to_dict())


def _media_durations_from_audit(audit: dict[str, Any]) -> dict[str, float]:
    media_check = audit.get("checks", {}).get("media_duration", {})
    if not isinstance(media_check, dict):
        return {}
    measured = media_check.get("measured", {})
    if not isinstance(measured, dict):
        return {}
    durations: dict[str, float] = {}
    for video_id, values in measured.items():
        if not isinstance(values, dict):
            continue
        duration = values.get("media_duration")
        if (
            isinstance(duration, (int, float))
            and not isinstance(duration, bool)
            and math.isfinite(duration)
            and duration > 0
        ):
            durations[str(video_id)] = float(duration)
    return durations


def convert_dataset(
    dataset: str,
    source: str | Path,
    split: str,
    out_dir: str | Path,
    *,
    download_date: Optional[str] = None,
    media_checksums: str = "none",
) -> DatasetManifest:
    if media_checksums not in MEDIA_CHECKSUM_POLICIES:
        raise ValueError(f"invalid media checksum policy: {media_checksums}")
    out_dir = Path(out_dir)
    source = Path(source)
    adapter = get_adapter(dataset)
    capabilities = adapter.capabilities()
    capabilities.validate()
    dependencies = list(adapter.dependency_templates())
    question_templates = tuple(adapter.question_templates())
    template_definitions = [template.definition for template in question_templates]
    events = list(adapter.iter_events(source, split))
    event_ids = [event.event_id for event in events]
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("adapter emitted duplicate event IDs")

    events_path = write_jsonl(out_dir / "events.jsonl", events)
    dependency_path = write_json(
        out_dir / "dependency_templates.json",
        [item.to_dict() for item in dependencies],
    )
    question_template_path = write_json(
        out_dir / "question_templates.json",
        [item.to_dict() for item in template_definitions],
    )
    outputs = {
        "events": str(events_path),
        "candidate_questions": str(out_dir / "candidate_questions.jsonl"),
        "generation_omissions": str(out_dir / "generation_omissions.jsonl"),
        "dependency_templates": str(dependency_path),
        "question_templates": str(question_template_path),
        "validation_report": str(out_dir / "validation_report.json"),
    }
    prompt_context = adapter.prompt_context(source, split)
    if prompt_context is not None:
        adapter.validate_prompt_context(prompt_context)
        prompt_context_path = write_json(out_dir / "prompt_context.json", prompt_context)
        outputs["prompt_context"] = str(prompt_context_path)
    audit_report = adapter.audit_events(events, source_dir=source)
    if audit_report is not None:
        audit_path = write_json(out_dir / "converter_audit_report.json", audit_report)
        outputs["converter_audit_report"] = str(audit_path)
        if audit_report.get("errors"):
            raise ValueError(
                "converter audit failed: " + "; ".join(audit_report["errors"][:5])
            )
    blocked = sum(1 for item in template_definitions if item.status == "blocked")
    generation_parameters: dict[str, Any] = {}
    if prompt_context is not None:
        generation_parameters = {
            "prompt_context_hash": prompt_context.get("content_hash"),
            "prompt_context_policy": prompt_context.get("policy_version"),
        }
    manifest = DatasetManifest(
        benchmark=BENCHMARK_NAME,
        benchmark_version=BENCHMARK_VERSION,
        dataset=dataset,
        split=split,
        capabilities=capabilities.to_dict(),
        input_source=str(source),
        outputs=outputs,
        generation_parameters=generation_parameters,
        counts={
            "events": len(events),
            "candidate_questions": 0,
            "generation_omissions": 0,
            "dependency_templates": len(dependencies),
            "question_templates": len(template_definitions),
            "question_templates_blocked": blocked,
        },
        schema_hash=_schema_hash(),
        versioning=_versioning_block(
            source, events,
            download_date=download_date,
            media_checksum_policy=media_checksums,
        ),
    )
    _save_manifest(out_dir / "dataset_manifest.json", manifest)
    return manifest


def generate_from_events(
    events_path: str | Path,
    out_path: str | Path,
    *,
    seed: int = 42,
    include_blocked: bool = False,
) -> list:
    events = read_jsonl(events_path, EventRecord)
    omissions_path = Path(events_path).parent / "generation_omissions.jsonl"
    if not events:
        write_jsonl(out_path, [])
        write_jsonl(omissions_path, [])
        return []
    datasets = {event.dataset_id for event in events}
    if len(datasets) != 1:
        raise ValueError("one events file may contain only one dataset")
    adapter = get_adapter(next(iter(datasets)))
    dependencies_path = Path(events_path).parent / "dependency_templates.json"
    if dependencies_path.exists():
        dependencies = [
            DependencyTemplate.from_dict(value) for value in read_json(dependencies_path)
        ]
    else:
        dependencies = list(adapter.dependency_templates())
    question_templates_path = Path(events_path).parent / "question_templates.json"
    if question_templates_path.exists():
        definitions = [
            QuestionTemplateDefinition.from_dict(value)
            for value in read_json(question_templates_path)
        ]
        question_templates = adapter.question_templates(definitions)
    else:
        question_templates = adapter.question_templates()
    if not include_blocked:
        question_templates = tuple(
            template for template in question_templates
            if getattr(getattr(template, "definition", None), "status", "active")
            != "blocked"
        )
    converter_audit_path = Path(events_path).parent / "converter_audit_report.json"
    media_durations = (
        _media_durations_from_audit(read_json(converter_audit_path))
        if converter_audit_path.exists()
        else {}
    )
    omissions: list[dict[str, Any]] = []
    prompt_context_path = Path(events_path).parent / "prompt_context.json"
    if prompt_context_path.exists():
        prompt_context = read_json(prompt_context_path)
        adapter.validate_prompt_context(prompt_context)
    elif adapter.requires_prompt_context:
        raise ValueError("dataset requires prompt_context.json for candidate generation")
    else:
        prompt_context = {}
    questions = generate_candidates(
        events,
        adapter.capabilities(),
        dependencies,
        question_templates,
        seed=seed,
        media_durations=media_durations,
        prompt_context=prompt_context,
        omissions=omissions,
    )
    write_jsonl(out_path, questions)
    write_jsonl(omissions_path, omissions)

    manifest_path = Path(events_path).parent / "dataset_manifest.json"
    if manifest_path.exists():
        manifest = DatasetManifest.from_dict(read_json(manifest_path))
        manifest.counts["candidate_questions"] = len(questions)
        manifest.counts["generation_omissions"] = len(omissions)
        manifest.generation_parameters = {
            "seed": seed,
            "include_blocked": include_blocked,
            "option_order_policy": OPTION_ORDER_POLICY,
        }
        if manifest.dataset == "egooops":
            manifest.generation_parameters["prompt_context_policy"] = (
                prompt_context.get("policy_version")
            )
            manifest.generation_parameters["prompt_context_hash"] = (
                prompt_context.get("content_hash")
            )
            manifest.generation_parameters["clip_policy"] = "egooops_template_clip_v1"
            # Localization clips are placed randomly rather than derived from
            # the event, so they are recorded under their own policy version.
            manifest.generation_parameters["localization_clip_policy"] = (
                LOCALIZATION_CLIP_POLICY
            )
            manifest.generation_parameters["membership_balance_policy"] = (
                "same_task_video_duration_matched_v1"
            )
        manifest.outputs["candidate_questions"] = str(Path(out_path))
        manifest.outputs["generation_omissions"] = str(omissions_path)
        _save_manifest(manifest_path, manifest)
    return questions


def build_dataset(
    dataset: str,
    source: str | Path,
    split: str,
    out_dir: str | Path,
    *,
    seed: int = 42,
    include_blocked: bool = False,
    download_date: Optional[str] = None,
    media_checksums: str = "none",
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    for stale_path in (
        out_dir / "candidates.jsonl",
        out_dir / "gate_records.jsonl",
        out_dir / "gate_report.json",
        out_dir / "gate_e_cells.jsonl",
        out_dir / "preflight_records.jsonl",
        out_dir / "preflight_report.json",
    ):
        if stale_path.exists():
            stale_path.unlink()
    convert_dataset(
        dataset, source, split, out_dir,
        download_date=download_date,
        media_checksums=media_checksums,
    )
    generate_from_events(
        out_dir / "events.jsonl", out_dir / "candidate_questions.jsonl",
        seed=seed, include_blocked=include_blocked,
    )
    report = validate_artifact_dir(out_dir)
    if not report["schema_valid"]:
        raise ValueError("artifact validation failed: " + "; ".join(report["errors"][:5]))
    return report

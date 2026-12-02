"""Cross-record validation and audit report generation."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from egoproof.io import read_json, read_jsonl, write_json
from egoproof.models import (
    DatasetManifest,
    DependencyTemplate,
    EventRecord,
    QuestionRecord,
    QuestionTemplateDefinition,
)


# Clip policy follows what a question is built on, not what it is called, so
# these are keyed by implementation the way the gates are.
WINDOW_CLIP_IMPLEMENTATIONS = {"window_action_sequence", "window_order_consistency"}
DURATION_CLIP_IMPLEMENTATIONS = {"duration_value", "duration_compare"}
# Randomly placed fixed-length windows: the span is not derivable from the
# event alone, so it is checked against the recorded placement instead.
LOCALIZATION_CLIP_IMPLEMENTATIONS = {"temporal_localization"}


def validate_records(
    events: Sequence[EventRecord],
    questions: Sequence[QuestionRecord],
    dependencies: Sequence[DependencyTemplate],
    templates: Sequence[QuestionTemplateDefinition],
    *,
    media_durations: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    errors: list[str] = []

    def check(record, label: str) -> None:
        try:
            record.validate()
        except (TypeError, ValueError) as exc:
            errors.append(f"{label}: {exc}")

    for event in events:
        check(event, f"event {event.event_id}")
    for question in questions:
        check(question, f"question {question.question_id}")
    for dependency in dependencies:
        check(dependency, f"dependency {dependency.template_id}")
    for template in templates:
        check(template, f"question template {template.template_id}")

    event_ids = [event.event_id for event in events]
    if len(event_ids) != len(set(event_ids)):
        errors.append("duplicate event_id")
    events_by_video = defaultdict(list)
    for event in events:
        events_by_video[event.video_id].append(event)
    for video_id, video_events in events_by_video.items():
        ordered = sorted(video_events, key=lambda item: (item.start_sec, item.end_sec))
        for previous, current in zip(ordered, ordered[1:]):
            if current.start_sec < previous.end_sec:
                errors.append(
                    f"overlapping events in {video_id}: "
                    f"{previous.event_id} / {current.event_id}"
                )
    question_ids = [question.question_id for question in questions]
    if len(question_ids) != len(set(question_ids)):
        errors.append("duplicate question_id")
    dependency_ids = [item.template_id for item in dependencies]
    if len(dependency_ids) != len(set(dependency_ids)):
        errors.append("duplicate dependency template_id")
    template_ids = [item.template_id for item in templates]
    if len(template_ids) != len(set(template_ids)):
        errors.append("duplicate question template_id")

    events_by_id = {event.event_id: event for event in events}
    media_durations = media_durations or {}
    evidence_by_video = defaultdict(set)
    for event in events:
        evidence_by_video[event.video_id].update(event.evidence_ids)
    dependency_set = set(dependency_ids)
    dependency_index = {item.template_id: item for item in dependencies}
    template_index = {item.template_id: item for item in templates}
    for template in templates:
        dependency = dependency_index.get(template.dependency_template_id)
        if dependency is None:
            errors.append(
                f"question template {template.template_id}: dangling dependency template"
            )
        elif template.chain_layer not in dependency.supported_nodes:
            errors.append(
                f"question template {template.template_id}: dependency does not support chain layer"
            )
    for dependency in dependencies:
        layer_edges = {
            (edge["source"], edge["target"])
            for edge in dependency.dependency_edges
        }
        for edge in dependency.question_template_edges:
            source = template_index.get(edge["source_template_id"])
            target = template_index.get(edge["target_template_id"])
            if source is None:
                errors.append(
                    f"dependency {dependency.template_id}: dangling source question template "
                    f"{edge['source_template_id']}"
                )
                continue
            if target is None:
                errors.append(
                    f"dependency {dependency.template_id}: dangling target question template "
                    f"{edge['target_template_id']}"
                )
                continue
            if (
                source.dependency_template_id != dependency.template_id
                or target.dependency_template_id != dependency.template_id
            ):
                errors.append(
                    f"dependency {dependency.template_id}: question-template edge crosses manifests"
                )
            # Only scored dependencies are claim-layer dependencies; a
            # presupposition or supplied reference must not have to invent one.
            if (
                edge["relation_kind"] == "scored_dependency"
                and (source.chain_layer, target.chain_layer) not in layer_edges
            ):
                errors.append(
                    f"dependency {dependency.template_id}: question-template edge lacks "
                    f"layer edge {source.chain_layer} -> {target.chain_layer}"
                )
        declared_facts = {
            (edge["target_template_id"], edge["upstream_fact"])
            for edge in dependency.question_template_edges
        }
        for entry in dependency.unlinked_upstream_facts:
            template = template_index.get(entry["template_id"])
            if template is None:
                errors.append(
                    f"dependency {dependency.template_id}: dangling unlinked-fact question "
                    f"template {entry['template_id']}"
                )
                continue
            if template.dependency_template_id != dependency.template_id:
                errors.append(
                    f"dependency {dependency.template_id}: unlinked upstream fact crosses manifests"
                )
            if (entry["template_id"], entry["upstream_fact"]) in declared_facts:
                errors.append(
                    f"dependency {dependency.template_id}: upstream fact "
                    f"{entry['upstream_fact']} is declared both as an edge and as unlinked"
                )
    emitting_template_ids = {question.template_id for question in questions}
    for template in templates:
        if template.internal_only and template.template_id in emitting_template_ids:
            errors.append(
                f"question template {template.template_id}: internal-only template "
                "emitted question records"
            )
    for question in questions:
        template = template_index.get(question.template_id)
        if template is None:
            errors.append(f"question {question.question_id}: dangling question template")
        else:
            expected = (
                template.dependency_template_id,
                template.chain_layer,
                template.chain_position,
                template.family,
            )
            actual = (
                question.dependency_template_id,
                question.chain_layer,
                question.chain_position,
                question.family,
            )
            if actual != expected:
                errors.append(f"question {question.question_id}: template metadata mismatch")
        if question.dependency_template_id not in dependency_set:
            errors.append(f"question {question.question_id}: dangling dependency template")
        for event_id in question.event_ids:
            event = events_by_id.get(event_id)
            if event is None:
                errors.append(f"question {question.question_id}: dangling event {event_id}")
            elif event.video_id != question.video_id:
                errors.append(f"question {question.question_id}: cross-video event {event_id}")
            else:
                clip_spans = (
                    question.reference_clip_spans
                    if isinstance(question.reference_clip_spans, dict)
                    else {}
                )
                clip_span = clip_spans.get(event_id)
                valid_clip_span = (
                    isinstance(clip_span, list)
                    and len(clip_span) == 2
                    and all(
                        isinstance(value, (int, float))
                        and not isinstance(value, bool)
                        and math.isfinite(value)
                        for value in clip_span
                    )
                )
                media_duration = media_durations.get(question.video_id)
                if (
                    media_duration is not None
                    and event.end_sec > media_duration
                ):
                    errors.append(
                        f"question {question.question_id}: references annotation "
                        f"beyond media duration {event_id}"
                    )
                if (
                    valid_clip_span
                    and (
                        clip_span[0] > event.start_sec
                        or clip_span[1] < event.end_sec
                    )
                ):
                    errors.append(
                        f"question {question.question_id}: clip does not contain event "
                        f"{event_id}"
                    )
                implementation = getattr(template, "implementation", None)
                if (
                    question.dataset == "egooops"
                    and implementation in WINDOW_CLIP_IMPLEMENTATIONS
                    and valid_clip_span
                ):
                    from egoproof.adapters.egooops.templates import (
                        build_window_clip_span,
                    )

                    # One contiguous span covering the whole window, repeated
                    # across its events (docs/EgoOops_Order_Window_Design.md §5).
                    expected_clip = build_window_clip_span(
                        [events_by_id[item] for item in question.event_ids]
                    )
                    if clip_span != expected_clip:
                        errors.append(
                            f"question {question.question_id}: window clip policy "
                            f"mismatch {event_id}"
                        )
                elif (
                    question.dataset == "egooops"
                    and implementation in LOCALIZATION_CLIP_IMPLEMENTATIONS
                    and valid_clip_span
                ):
                    from egoproof.adapters.egooops.localization import (
                        LOCALIZATION_WINDOW_SEC,
                    )

                    if abs(
                        clip_span[1] - clip_span[0] - LOCALIZATION_WINDOW_SEC
                    ) > 1e-6:
                        errors.append(
                            f"question {question.question_id}: localization clip "
                            f"is not one fixed window {event_id}"
                        )
                    expected_interval = [
                        round(event.start_sec - clip_span[0], 6),
                        round(event.end_sec - clip_span[0], 6),
                    ]
                    if question.gold_interval != expected_interval:
                        errors.append(
                            f"question {question.question_id}: localization gold "
                            f"interval does not match the placement {event_id}"
                        )
                elif (
                    question.dataset == "egooops"
                    and implementation not in DURATION_CLIP_IMPLEMENTATIONS
                    and valid_clip_span
                    and clip_span != [event.start_sec, event.end_sec]
                ):
                    errors.append(
                        f"question {question.question_id}: non-duration clip must "
                        f"equal event span {event_id}"
                    )
                if (
                    question.dataset == "egooops"
                    and implementation in DURATION_CLIP_IMPLEMENTATIONS
                    and valid_clip_span
                ):
                    from egoproof.adapters.egooops.templates import (
                        build_duration_clip_span,
                    )

                    expected_clip = build_duration_clip_span(
                        event,
                        events_by_video[question.video_id],
                        media_durations.get(question.video_id),
                    )
                    if expected_clip is None or clip_span != expected_clip:
                        errors.append(
                            f"question {question.question_id}: duration clip policy "
                            f"mismatch {event_id}"
                        )
        for evidence_id in question.reference_evidence_scope:
            if evidence_id not in evidence_by_video[question.video_id]:
                errors.append(f"question {question.question_id}: dangling evidence {evidence_id}")

    question_index = {question.question_id: question for question in questions}
    questions_by_identity: dict[tuple[str, str, str], list[QuestionRecord]] = (
        defaultdict(list)
    )
    for question in questions:
        if not question.dependency_eligible:
            if question.upstream_question_ids or question.downstream_question_ids:
                errors.append(
                    f"question {question.question_id}: dependency-ineligible "
                    "question carries dependency links"
                )
            continue
        questions_by_identity[
            (
                question.dependency_template_id,
                question.template_id,
                question.video_id,
            )
        ].append(question)
    expected_upstream: dict[str, set[str]] = defaultdict(set)
    expected_downstream: dict[str, set[str]] = defaultdict(set)
    for dependency in dependencies:
        for edge in dependency.question_template_edges:
            if edge["relation_kind"] != "scored_dependency":
                continue
            target_groups = [
                (key, values)
                for key, values in questions_by_identity.items()
                if key[0] == dependency.template_id
                and key[1] == edge["target_template_id"]
            ]
            for target_key, target_questions in target_groups:
                _, _, video_id = target_key
                source_questions = questions_by_identity.get(
                    (
                        dependency.template_id,
                        edge["source_template_id"],
                        video_id,
                    ),
                    [],
                )
                for target in target_questions:
                    target_events = set(target.event_ids)
                    for source in source_questions:
                        if set(source.event_ids) <= target_events:
                            expected_upstream[target.question_id].add(source.question_id)
                            expected_downstream[source.question_id].add(target.question_id)

    for question in questions:
        actual_upstream = set(question.upstream_question_ids)
        actual_downstream = set(question.downstream_question_ids)
        if actual_upstream != expected_upstream.get(question.question_id, set()):
            errors.append(f"question {question.question_id}: upstream dependency links mismatch")
        if actual_downstream != expected_downstream.get(question.question_id, set()):
            errors.append(f"question {question.question_id}: downstream dependency links mismatch")
        for linked_id in actual_upstream | actual_downstream:
            linked = question_index.get(linked_id)
            if linked is None:
                errors.append(f"question {question.question_id}: dangling linked question {linked_id}")
                continue
            if linked.video_id != question.video_id:
                errors.append(f"question {question.question_id}: cross-video dependency link")
        for upstream_id in actual_upstream:
            upstream = question_index.get(upstream_id)
            if upstream is not None and question.question_id not in upstream.downstream_question_ids:
                errors.append(f"question {question.question_id}: non-reciprocal upstream link")
        for downstream_id in actual_downstream:
            downstream = question_index.get(downstream_id)
            if downstream is not None and question.question_id not in downstream.upstream_question_ids:
                errors.append(f"question {question.question_id}: non-reciprocal downstream link")
    gate_counts: dict[str, int] = defaultdict(int)
    for question in questions:
        for gate, status in question.gate_record.items():
            gate_counts[f"{gate}:{status}"] += 1

    gate_admitted = not errors and bool(questions) and all(
        status in {"pass", "not_applicable"}
        for question in questions
        for status in question.gate_record.values()
    )
    return {
        "schema_valid": not errors,
        "gate_admitted": gate_admitted,
        "officially_admitted": False,
        "errors": errors,
        "counts": {
            "events": len(events),
            "candidate_questions": len(questions),
            "dependency_templates": len(dependencies),
            "question_templates": len(templates),
            "question_templates_blocked": sum(
                1 for item in templates if item.status == "blocked"
            ),
        },
        "gate_status_counts": dict(sorted(gate_counts.items())),
        "note": (
            "Schema validity covers candidate structure only. Gate admission "
            "requires every applicable gate to pass in a later stage."
        ),
    }


def validate_artifact_dir(artifact_dir: str | Path, *, write_report: bool = True) -> dict[str, Any]:
    artifact_dir = Path(artifact_dir)
    events = read_jsonl(artifact_dir / "events.jsonl", EventRecord)
    questions = read_jsonl(
        artifact_dir / "candidate_questions.jsonl", QuestionRecord
    )
    gate_records_path = artifact_dir / "gate_records.jsonl"
    gate_records = (
        read_jsonl(gate_records_path) if gate_records_path.exists() else None
    )
    preflight_records_path = artifact_dir / "preflight_records.jsonl"
    preflight_records = (
        read_jsonl(preflight_records_path) if preflight_records_path.exists() else None
    )
    dependencies = [
        DependencyTemplate.from_dict(value)
        for value in read_json(artifact_dir / "dependency_templates.json")
    ]
    template_errors: list[str] = []
    try:
        raw_templates = read_json(artifact_dir / "question_templates.json")
        if not isinstance(raw_templates, list):
            raise ValueError("question_templates.json must contain an array")
        templates = [QuestionTemplateDefinition.from_dict(value) for value in raw_templates]
        datasets = {event.dataset_id for event in events}
        if len(datasets) == 1:
            from egoproof.adapters import get_adapter

            get_adapter(next(iter(datasets))).question_templates(templates)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        templates = []
        template_errors.append(f"question templates: {exc}")
    prompt_context_path = artifact_dir / "prompt_context.json"
    prompt_context: dict[str, Any] | None = None
    prompt_context_errors: list[str] = []
    datasets = {event.dataset_id for event in events}
    if prompt_context_path.exists():
        try:
            prompt_context = read_json(prompt_context_path)
            if len(datasets) != 1:
                raise ValueError("prompt context requires exactly one dataset")
            from egoproof.adapters import get_adapter

            get_adapter(next(iter(datasets))).validate_prompt_context(prompt_context)
        except (KeyError, TypeError, ValueError) as exc:
            prompt_context_errors.append(f"prompt context: {exc}")
    elif datasets == {"egooops"}:
        manifest_path = artifact_dir / "dataset_manifest.json"
        artifact_version = (
            read_json(manifest_path).get("benchmark_version")
            if manifest_path.exists() else None
        )
        if artifact_version == "1.6":
            prompt_context_errors.append("prompt context: missing prompt_context.json")

    converter_audit_path = artifact_dir / "converter_audit_report.json"
    converter_audit = (
        read_json(converter_audit_path) if converter_audit_path.exists() else None
    )
    media_durations: dict[str, float] = {}
    if isinstance(converter_audit, dict):
        media_check = converter_audit.get("checks", {}).get("media_duration", {})
        measured = media_check.get("measured", {}) if isinstance(media_check, dict) else {}
        if isinstance(measured, dict):
            for video_id, values in measured.items():
                if isinstance(values, dict):
                    duration = values.get("media_duration")
                    if (
                        isinstance(duration, (int, float))
                        and not isinstance(duration, bool)
                        and math.isfinite(duration)
                        and duration > 0
                    ):
                        media_durations[video_id] = float(duration)
    report = validate_records(
        events,
        questions,
        dependencies,
        templates,
        media_durations=media_durations,
    )
    report["errors"] = template_errors + prompt_context_errors + report["errors"]
    if gate_records is not None:
        from egoproof.gates import validate_admission_gate_records

        gate_errors = validate_admission_gate_records(gate_records, questions)
        report["errors"].extend(gate_errors)
        report["admission_gates"] = {
            "records": len(gate_records),
        }
    if preflight_records is not None:
        from egoproof.gates import validate_preflight_records

        report["errors"].extend(
            validate_preflight_records(preflight_records, questions)
        )
        report["preflight"] = {
            "records": len(preflight_records),
            "status_counts": dict(sorted(Counter(
                record.get("status")
                for record in preflight_records
                if isinstance(record, dict)
            ).items())),
        }

    datasets = {event.dataset_id for event in events}
    if len(datasets) == 1:
        from egoproof.adapters import get_adapter

        try:
            audit = get_adapter(next(iter(datasets))).audit_events(events, source_dir=None)
        except KeyError:
            audit = None
        if audit is not None:
            report["audit"] = audit
            report["errors"].extend(
                f"audit: {message}" for message in audit.get("errors", [])
            )
    if converter_audit is not None:
        report["converter_audit"] = converter_audit

    manifest_path = artifact_dir / "dataset_manifest.json"
    manifest = None
    if manifest_path.exists():
        try:
            manifest = DatasetManifest.from_dict(read_json(manifest_path))
            manifest.validate()
            if manifest.counts.get("events") != len(events):
                report["errors"].append("manifest event count mismatch")
            if manifest.counts.get("candidate_questions") != len(questions):
                report["errors"].append(
                    "manifest candidate question count mismatch"
                )
            if prompt_context is not None:
                recorded_prompt_context = manifest.outputs.get("prompt_context")
                if (
                    not isinstance(recorded_prompt_context, str)
                    or Path(recorded_prompt_context).resolve()
                    != prompt_context_path.resolve()
                ):
                    report["errors"].append("manifest prompt context output mismatch")
                if manifest.generation_parameters.get("prompt_context_hash") != (
                    prompt_context.get("content_hash")
                ):
                    report["errors"].append("manifest prompt context hash mismatch")
            manifest_gate_records = manifest.counts.get("gate_records")
            if manifest_gate_records is not None:
                if gate_records is None:
                    report["errors"].append(
                        "manifest gate records output is missing"
                    )
                elif manifest_gate_records != len(gate_records):
                    report["errors"].append(
                        "manifest gate record count mismatch"
                    )
            manifest_preflight_records = manifest.counts.get("preflight_records")
            if manifest_preflight_records is not None:
                if preflight_records is None:
                    report["errors"].append(
                        "manifest preflight records output is missing"
                    )
                elif manifest_preflight_records != len(preflight_records):
                    report["errors"].append(
                        "manifest preflight record count mismatch"
                    )
            omissions_path = artifact_dir / "generation_omissions.jsonl"
            omissions = read_jsonl(omissions_path) if omissions_path.exists() else []
            omission_template_ids = {item.template_id for item in templates}
            omission_events_by_id = {item.event_id: item for item in events}
            if manifest.counts.get("generation_omissions") != len(omissions):
                report["errors"].append("manifest generation omission count mismatch")
            valid_omission_reasons = {
                "missing_media_duration",
                "annotation_exceeds_media_duration",
                "balance_downsampled_correct",
                "insufficient_nonoverlapping_step_negative",
                "insufficient_same_task_distractors",
                "no_same_instruction_negative",
                "not_selected_negative",
                "no_matching_fulfilment_question",
                "window_clip_exceeds_max_seconds",
                "action_below_frame_floor",
                "action_exceeds_window",
                "window_infeasible",
            }
            for index, omission in enumerate(omissions):
                if (
                    not isinstance(omission, dict)
                    or set(omission) != {
                        "template_id", "video_id", "event_ids", "reason",
                    }
                    or omission.get("reason") not in valid_omission_reasons
                    or not isinstance(omission.get("event_ids"), list)
                    or not omission["event_ids"]
                ):
                    report["errors"].append(
                        f"invalid generation omission at index {index}"
                    )
                    continue
                if (
                    not isinstance(omission["template_id"], str)
                    or omission["template_id"] not in omission_template_ids
                    or not isinstance(omission["video_id"], str)
                    or not all(
                        isinstance(event_id, str)
                        and event_id in omission_events_by_id
                        and omission_events_by_id[event_id].video_id
                        == omission["video_id"]
                        for event_id in omission["event_ids"]
                    )
                    or len(omission["event_ids"]) != len(set(omission["event_ids"]))
                ):
                    report["errors"].append(
                        f"invalid generation omission references at index {index}"
                    )
            if manifest.counts.get("question_templates") != len(templates):
                report["errors"].append("manifest question template count mismatch")
        except (TypeError, ValueError) as exc:
            manifest = None
            report["errors"].append(f"manifest: {exc}")

    blocked_ids = {item.template_id for item in templates if item.status == "blocked"}
    if blocked_ids:
        include_blocked = bool(
            manifest is not None
            and manifest.generation_parameters.get("include_blocked") is True
        )
        if not include_blocked:
            offending = sorted({
                question.template_id for question in questions
                if question.template_id in blocked_ids
            })
            for template_id in offending:
                report["errors"].append(
                    f"blocked template {template_id} has candidates but manifest "
                    "does not record include_blocked"
                )

    report["schema_valid"] = not report["errors"]
    if write_report:
        write_json(artifact_dir / "validation_report.json", report)
    return report

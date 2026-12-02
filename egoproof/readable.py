"""Human-readable, read-only views over canonical egoproof records."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from egoproof.models import EventRecord, QuestionRecord


READABLE_FORMATS = {"json", "text", "markdown"}


def _format_seconds(value: float) -> str:
    text = f"{value:.3f}".rstrip("0").rstrip(".")
    return text or "0"


def _time_range(start: float, end: float) -> str:
    return f"{_format_seconds(start)}–{_format_seconds(end)} s"


def _display_value(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return _format_seconds(value)
    if isinstance(value, list):
        return ", ".join(_display_value(item) for item in value)
    return str(value).replace("_", " ")


def _markdown_escape(value: Any) -> str:
    text = str(value)
    for char in ("\\", "`", "*", "_", "[", "]", "<", ">", "|"):
        text = text.replace(char, f"\\{char}")
    return text


def _json_block(value: Any, *, markdown: bool) -> list[str]:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2)
    if markdown:
        return ["```json", payload, "```"]
    return [f"    {line}" for line in payload.splitlines()]


def build_event_index(records: Sequence[EventRecord]) -> dict[str, EventRecord]:
    """Return an event_id lookup without modifying the input records."""
    return {record.event_id: record for record in records}


def _event_step(record: EventRecord) -> str:
    block = record.instruction or {}
    text = block.get("text")
    if isinstance(text, str) and text:
        return text
    if block.get("membership") == "unscheduled":
        return "unscheduled"
    return "unknown"


def _event_fields(record: EventRecord) -> dict[str, list[tuple[str, Any]]]:
    """Shared field selection for the text and markdown event views."""
    instruction = record.instruction or {}
    mistake = record.mistake or {}
    duration = record.event.get("duration_sec")
    return {
        "instruction": [
            ("Membership", instruction.get("membership")),
            ("Index", instruction.get("index")),
        ] if instruction else [],
        "mistake": [
            ("Is mistake", mistake.get("is_mistake")),
            ("Classes", ", ".join(mistake.get("label_names") or []) or None),
            ("Description", mistake.get("description")),
        ] if mistake else [],
        "duration": [("Duration", f"{_display_value(float(duration))} s")] if duration is not None else [],
    }


def _event_verbose_provenance(record: EventRecord) -> dict[str, Any]:
    return {"provenance": record.provenance}


def _event_text(record: EventRecord, number: int, *, verbose: bool) -> str:
    fields = _event_fields(record)
    evidence = record.evidence or {}
    lines = [
        f"Event {number}",
        f"Video: {record.video_id}",
        f"Time: {_time_range(record.start_sec, record.end_sec)}",
        f"Step: {_event_step(record)}",
    ]
    lines.extend(f"{label}: {value}" for label, value in fields["duration"])
    if fields["instruction"]:
        lines.append("Instruction:")
        lines.extend(
            f"  {label}: {_display_value(value)}"
            for label, value in fields["instruction"] if value is not None
        )
    if fields["mistake"]:
        lines.append("Mistake:")
        lines.extend(
            f"  {label}: {_display_value(value)}"
            for label, value in fields["mistake"] if value is not None
        )
    lines.append("Evidence:")
    event_span = evidence.get("event_span")
    if isinstance(event_span, list) and len(event_span) == 2:
        lines.append(f"  - {_time_range(event_span[0], event_span[1])} (event span)")
    else:
        lines.append("  - unavailable")
    if record.source_annotation_ids:
        lines.append("Source: " + ", ".join(record.source_annotation_ids))
    if verbose:
        lines.extend([
            "Technical details:",
            f"  Event ID: {record.event_id}",
            f"  Task ID: {record.task_id}",
            f"  Segment index: {record.source_segment_index}",
            f"  Dataset: {record.dataset_id}",
            f"  Schema version: {record.schema_version}",
            "  Evidence IDs: " + ", ".join(record.evidence_ids),
            "Provenance:",
            *_json_block(_event_verbose_provenance(record), markdown=False),
        ])
    return "\n".join(lines)


def _event_markdown(record: EventRecord, number: int, *, verbose: bool) -> str:
    fields = _event_fields(record)
    evidence = record.evidence or {}
    lines = [
        f"## Event {number}",
        "",
        f"- **Video:** {_markdown_escape(record.video_id)}",
        f"- **Time:** {_time_range(record.start_sec, record.end_sec)}",
        f"- **Step:** {_markdown_escape(_event_step(record))}",
    ]
    lines.extend(
        f"- **{label}:** {_markdown_escape(value)}" for label, value in fields["duration"]
    )
    if fields["instruction"]:
        lines.append("- **Instruction:**")
        lines.extend(
            f"  - **{label}:** {_markdown_escape(_display_value(value))}"
            for label, value in fields["instruction"] if value is not None
        )
    if fields["mistake"]:
        lines.append("- **Mistake:**")
        lines.extend(
            f"  - **{label}:** {_markdown_escape(_display_value(value))}"
            for label, value in fields["mistake"] if value is not None
        )
    lines.append("- **Evidence:**")
    event_span = evidence.get("event_span")
    if isinstance(event_span, list) and len(event_span) == 2:
        lines.append(f"  - {_time_range(event_span[0], event_span[1])} (event span)")
    else:
        lines.append("  - unavailable")
    if record.source_annotation_ids:
        lines.append(
            "- **Source:** "
            + ", ".join(_markdown_escape(item) for item in record.source_annotation_ids)
        )
    if verbose:
        lines.extend([
            "- **Event ID:** " + _markdown_escape(record.event_id),
            "- **Task ID:** " + _markdown_escape(record.task_id),
            f"- **Segment index:** {record.source_segment_index}",
            f"- **Dataset:** {_markdown_escape(record.dataset_id)}",
            f"- **Schema version:** {_markdown_escape(record.schema_version)}",
            "",
            "### Provenance",
            "",
            *_json_block(_event_verbose_provenance(record), markdown=True),
        ])
    return "\n".join(lines)


def render_events(
    records: Sequence[EventRecord],
    *,
    verbose: bool = False,
    format: str = "json",
) -> str:
    """Render complete event records without changing canonical artifacts."""
    if format not in READABLE_FORMATS:
        raise ValueError(f"Unsupported readable format: {format}")
    payloads = [record.to_dict() for record in records]
    if format == "json":
        return json.dumps(payloads, ensure_ascii=False, indent=2) + "\n"
    if format == "markdown":
        body = ["# Events"]
        for index, payload in enumerate(payloads, 1):
            body.append(
                f"## Event {index}\n\n"
                + "\n".join(_json_block(payload, markdown=True))
            )
        return "\n\n".join(body).rstrip() + "\n"
    body = [f"Events ({len(records)})\n" + "=" * 12]
    for index, payload in enumerate(payloads, 1):
        body.append(
            f"Event {index}\n" + "\n".join(_json_block(payload, markdown=False))
        )
    return "\n\n".join(body).rstrip() + "\n"


def _question_evidence(record: QuestionRecord, event_index: Mapping[str, EventRecord]) -> list[str]:
    ranges = []
    for event_id in record.event_ids:
        event = event_index.get(event_id)
        if event is None:
            continue
        value = f"{event.video_id} {_time_range(event.start_sec, event.end_sec)}"
        clip_span = record.reference_clip_spans.get(event_id)
        if clip_span is not None:
            value += f" (clip {_time_range(clip_span[0], clip_span[1])})"
        if value not in ranges:
            ranges.append(value)
    return ranges


def _gate_summary(gates: Mapping[str, str]) -> str:
    groups: dict[str, list[str]] = {}
    for gate, status in gates.items():
        groups.setdefault(status, []).append(gate.replace("_", " "))
    parts = []
    for status in ("pass", "fail", "pending", "not_applicable"):
        if status in groups:
            label = "n/a" if status == "not_applicable" else status
            parts.append(f"{label}: {', '.join(groups[status])}")
    return "; ".join(parts)


def _candidate_text(
    record: QuestionRecord,
    number: int,
    event_index: Mapping[str, EventRecord],
    *,
    verbose: bool,
) -> str:
    lines = [
        f"Candidate {number}",
        f"Video: {record.video_id}",
        f"Question: {record.question}",
        "Options:",
    ]
    for option in record.options:
        marker = "[gold]" if option == record.gold_answer else "      "
        lines.append(f"  {marker} {option}")
    lines.append(
        f"Classification: {record.chain_layer} / {_display_value(record.family)}"
    )
    evidence = _question_evidence(record, event_index)
    lines.append("Evidence: " + (", ".join(evidence) if evidence else "unavailable"))
    lines.append("Gates: " + _gate_summary(record.gate_record))
    if verbose:
        lines.extend([
            "Technical details:",
            f"  Question ID: {record.question_id}",
            f"  Template ID: {record.template_id}",
            f"  Dependency template ID: {record.dependency_template_id}",
            f"  Bundle ID: {record.bundle_id}",
            f"  Event IDs: {', '.join(record.event_ids)}",
            f"  Evidence IDs: {', '.join(record.reference_evidence_scope)}",
            "  Reference clip spans:",
            *_json_block(record.reference_clip_spans, markdown=False),
            f"  Answerability: {record.answerability}",
            f"  Schema version: {record.schema_version}",
            "Authoritative specification:",
            *_json_block(record.authoritative_spec, markdown=False),
            "Gate record:",
            *_json_block(record.gate_record, markdown=False),
        ])
    return "\n".join(lines)


def _candidate_markdown(
    record: QuestionRecord,
    number: int,
    event_index: Mapping[str, EventRecord],
    *,
    verbose: bool,
) -> str:
    lines = [
        f"## Candidate {number}",
        "",
        f"- **Video:** {_markdown_escape(record.video_id)}",
        f"- **Question:** {_markdown_escape(record.question)}",
        "- **Options:**",
    ]
    for option in record.options:
        marker = "✅" if option == record.gold_answer else "○"
        suffix = " **(gold)**" if option == record.gold_answer else ""
        lines.append(f"  - {marker} {_markdown_escape(option)}{suffix}")
    lines.append(
        f"- **Classification:** {_markdown_escape(record.chain_layer)} / "
        f"{_markdown_escape(_display_value(record.family))}"
    )
    evidence = _question_evidence(record, event_index)
    lines.append("- **Evidence:** " + (
        ", ".join(_markdown_escape(item) for item in evidence) if evidence else "unavailable"
    ))
    lines.append(f"- **Gates:** {_markdown_escape(_gate_summary(record.gate_record))}")
    if verbose:
        lines.extend([
            f"- **Question ID:** {_markdown_escape(record.question_id)}",
            f"- **Template ID:** {_markdown_escape(record.template_id)}",
            f"- **Dependency template ID:** {_markdown_escape(record.dependency_template_id)}",
            f"- **Bundle ID:** {_markdown_escape(record.bundle_id)}",
            "",
            "### Reference clip spans",
            "",
            *_json_block(record.reference_clip_spans, markdown=True),
            "",
            "### Authoritative specification",
            "",
            *_json_block(record.authoritative_spec, markdown=True),
            "",
            "### Gate record",
            "",
            *_json_block(record.gate_record, markdown=True),
        ])
    return "\n".join(lines)


def render_candidates(
    records: Sequence[QuestionRecord],
    event_index: Mapping[str, EventRecord],
    *,
    verbose: bool = False,
    format: str = "json",
) -> str:
    """Render complete question records without changing canonical artifacts."""
    if format not in READABLE_FORMATS:
        raise ValueError(f"Unsupported readable format: {format}")
    payloads = [record.to_dict() for record in records]
    if format == "json":
        return json.dumps(payloads, ensure_ascii=False, indent=2) + "\n"
    if format == "markdown":
        body = ["# Candidate Questions"]
        for index, payload in enumerate(payloads, 1):
            body.append(
                f"## Candidate {index}\n\n"
                + "\n".join(_json_block(payload, markdown=True))
            )
        return "\n\n".join(body).rstrip() + "\n"
    body = [f"Candidate Questions ({len(records)})\n" + "=" * 24]
    for index, payload in enumerate(payloads, 1):
        body.append(
            f"Candidate {index}\n" + "\n".join(_json_block(payload, markdown=False))
        )
    return "\n\n".join(body).rstrip() + "\n"

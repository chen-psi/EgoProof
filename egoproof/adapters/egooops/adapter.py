"""EgoOops adapter reading the official annotation repository directly."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence, Set

from egoproof.adapters.base import DatasetAdapter, register_adapter
from egoproof.adapters.egooops.audit import build_audit_report
from egoproof.adapters.egooops.source import load_official_source
from egoproof.adapters.egooops.prompt_context import (
    build_prompt_context,
    validate_prompt_context,
)
from egoproof.adapters.egooops.templates import build_question_templates
from egoproof.models import (
    DatasetCapabilities,
    DependencyTemplate,
    EventRecord,
    QuestionTemplateDefinition,
    ValidationError,
)
from egoproof.templates import QuestionTemplate


# Only non-source fields are listed; unlisted fields default to source
# (label audit section 5).
EGOOOPS_EVENT_PROVENANCE = {
    "event.duration_sec": "deterministic_derived",
    "instruction.text": "deterministic_derived",
    "instruction.membership": "deterministic_derived",
    "mistake.label_names": "deterministic_derived",
    "mistake.is_mistake": "deterministic_derived",
    "mistake.is_correct": "deterministic_derived",
    "evidence.event_fully_observed": "protocol_derived",
    "evidence.sampled_timestamps": "protocol_derived",
}


def _split_video_ids(source_dir: Path, split: str) -> Optional[Set[str]]:
    candidates = [source_dir / "splits" / f"{split}.txt", source_dir / f"{split}.txt"]
    for path in candidates:
        if not path.exists():
            continue
        values = set()
        for line in path.read_text(encoding="utf-8").splitlines():
            value = line.strip().split()[0] if line.strip() else ""
            if value:
                values.add(Path(value).stem.replace(".avi", ""))
        return values
    return None


@register_adapter
class EgoOopsAdapter(DatasetAdapter):
    name = "egooops"
    requires_prompt_context = True

    def capabilities(self) -> DatasetCapabilities:
        return DatasetCapabilities(
            dataset=self.name,
            claim_layers=["Entity/Event", "State/Outcome", "Contract"],
            state_outcome_subtypes=["action-execution"],
            contract_subtypes=[
                "C0_membership",
                "C1_descriptive_order",
                "C1_window_order",
                "C3_execution_fulfilment",
            ],
            answerability_reasons=[],
            qa_families=[
                "positive_factual",
                "temporal_negative",
            ],
        )

    def question_templates(
        self,
        definitions: Sequence[QuestionTemplateDefinition] | None = None,
    ) -> Sequence[QuestionTemplate]:
        return build_question_templates(definitions)

    def dependency_templates(self) -> Iterable[DependencyTemplate]:
        yield DependencyTemplate(
            template_id="egooops_dependency_manifest_v1",
            dataset=self.name,
            supported_nodes=["Entity/Event", "State/Outcome", "Contract"],
            dependency_edges=[
                {
                    "source": "Entity/Event",
                    "target": "State/Outcome",
                    "type": "required",
                    "basis": "Execution-outcome claims refer to an identified step event.",
                },
                {
                    "source": "Entity/Event",
                    "target": "Entity/Event",
                    "type": "required",
                    "basis": (
                        "Order and duration claims refer to the identified step "
                        "occurrences they are measured on."
                    ),
                },
                {
                    "source": "Entity/Event",
                    "target": "Contract",
                    "type": "required",
                    "basis": "Instruction membership and descriptive order refer to identified events.",
                },
                {
                    "source": "Contract",
                    "target": "Contract",
                    "type": "required",
                    "basis": "Order consistency compares documented and observed order claims.",
                },
            ],
            # True because the manifest declares at least one scored dependency;
            # the demoted relations below stay out of propagation analysis.
            eligible_for_propagation_analysis=True,
            question_template_edges=[
                {
                    "source_template_id": "egooops_e_step_existence_v1",
                    "target_template_id": "egooops_s_mistake_detection_v1",
                    "upstream_fact": "segment_step_identity",
                    "upstream_fact_status": "must_infer_from_video",
                    "relation_kind": "scored_dependency",
                    "basis": (
                        "Judging execution requires knowing which procedure step the "
                        "segment is; the background lists the procedure but never names "
                        "the shown segment."
                    ),
                },
                {
                    "source_template_id": "egooops_e_step_existence_v1",
                    "target_template_id": "egooops_c3_execution_fulfilment_v1",
                    "upstream_fact": "segment_step_identity",
                    "upstream_fact_status": "must_infer_from_video",
                    "relation_kind": "scored_dependency",
                    "basis": (
                        "Fulfilment is judged against the standard procedure for the "
                        "step the segment shows, which the question does not name."
                    ),
                },
                {
                    "source_template_id": "egooops_e_step_existence_v1",
                    "target_template_id": "egooops_c0_membership_v1",
                    "upstream_fact": "segment_step_identity",
                    "upstream_fact_status": "must_infer_from_video",
                    "relation_kind": "scored_dependency",
                    "basis": (
                        "Membership is decided by matching the inferred action against "
                        "the listed procedure steps."
                    ),
                },
                {
                    "source_template_id": "egooops_e_window_order_v1",
                    "target_template_id": "egooops_c1_window_order_consistency_v1",
                    "upstream_fact": "observed_step_sequence",
                    "upstream_fact_status": "must_infer_from_video",
                    "relation_kind": "scored_dependency",
                    "basis": "The window verdict judges the observed sequence it builds on.",
                },
                {
                    "source_template_id": "egooops_e_step_existence_v1",
                    "target_template_id": "egooops_e_duration_value_v1",
                    "upstream_fact": "segment_step_identity",
                    "upstream_fact_status": "supplied_by_reference",
                    "relation_kind": "supplied_reference",
                    "basis": (
                        "The duration background names the target procedure step and its "
                        "text, so the model never has to infer that identity."
                    ),
                },
                {
                    "source_template_id": "egooops_e_duration_value_v1",
                    "target_template_id": "egooops_e_duration_compare_v1",
                    "upstream_fact": "per_step_duration",
                    "upstream_fact_status": "must_infer_from_video",
                    "relation_kind": "provenance_link",
                    "demotion_reason": (
                        "The parent answer is a six-bin quantization: two steps in the "
                        "same bin still do not determine longer, shorter or about the "
                        "same, so parent correctness is neither necessary nor sufficient."
                    ),
                    "basis": "Both questions measure the same visual quantity.",
                },
                {
                    "source_template_id": "egooops_c3_execution_fulfilment_v1",
                    "target_template_id": "egooops_c3_fulfilment_taxonomy_v1",
                    "upstream_fact": "execution_non_fulfilment",
                    "upstream_fact_status": "presupposed_in_question",
                    "relation_kind": "presupposition_link",
                    "basis": (
                        "The taxonomy question already asserts that a deviation "
                        "occurred, so non-fulfilment is not an independent answer."
                    ),
                },
                {
                    "source_template_id": "egooops_c1_expected_order_v1",
                    "target_template_id": "egooops_c1_window_order_consistency_v1",
                    "upstream_fact": "documented_step_order",
                    "upstream_fact_status": "supplied_by_reference",
                    "relation_kind": "supplied_reference",
                    "basis": (
                        "The consistency background prints the documented procedure, so "
                        "the expected order is read off the reference, not inferred."
                    ),
                },
            ],
            unlinked_upstream_facts=[
                {
                    "template_id": "egooops_e_observed_order_v1",
                    "upstream_fact": "compared_step_identity",
                    "upstream_fact_status": "presupposed_in_question",
                    "basis": "The question names both compared steps.",
                },
                {
                    "template_id": "egooops_e_duration_compare_v1",
                    "upstream_fact": "compared_step_identity",
                    "upstream_fact_status": "organizer_only",
                    "basis": "The two clips are indicated by the organizer, not named.",
                },
                {
                    "template_id": "egooops_e_window_order_v1",
                    "upstream_fact": "candidate_action_inventory",
                    "upstream_fact_status": "organizer_only",
                    "basis": "The candidate orders are supplied as answer options.",
                },
                {
                    "template_id": "egooops_c3_fulfilment_taxonomy_v1",
                    "upstream_fact": "deviation_category_set",
                    "upstream_fact_status": "supplied_by_reference",
                    "basis": "The background lists the three deviation categories.",
                },
            ],
        )

    def prompt_context(
        self,
        source_dir: str | Path,
        split: str,
    ) -> dict[str, Any]:
        del split
        return build_prompt_context(source_dir)

    def validate_prompt_context(self, value: Mapping[str, Any]) -> None:
        validate_prompt_context(value)

    def audit_events(
        self,
        events: Sequence[EventRecord],
        source_dir: str | Path | None = None,
    ) -> dict:
        return build_audit_report(events, source_dir=source_dir)

    def iter_events(self, source_dir: str | Path, split: str) -> Iterable[EventRecord]:
        source_dir = Path(source_dir)
        source = load_official_source(source_dir)
        allowed = _split_video_ids(source_dir, split)
        segments_by_video: dict[str, list[SourceSegment]] = defaultdict(list)
        for segment in source.segments:
            if allowed is None or segment.video_id in allowed:
                segments_by_video[segment.video_id].append(segment)

        for video_id in sorted(segments_by_video):
            segments = sorted(
                segments_by_video[video_id],
                key=lambda item: (item.start, item.end, item.segment_index),
            )
            for segment in segments:
                instruction_idx = segment.instruction_index
                if instruction_idx < -1:
                    raise ValidationError(
                        f"instruction index below -1 in {video_id}: {instruction_idx}"
                    )
                task_id = segment.task_id
                task_instructions = source.instructions[task_id]
                instruction_text = (
                    task_instructions[instruction_idx]
                    if 0 <= instruction_idx < len(task_instructions) else None
                )
                if instruction_idx == -1:
                    membership = "unscheduled"
                elif instruction_text is not None:
                    membership = "aligned"
                else:
                    membership = "unresolved"
                # Ordered, exact per-index lookup (label audit section 6:
                # mistake.label_names). Invalid indices are rejected, never
                # silently dropped.
                label_names: list[str] = []
                for index in segment.mistake_class_indices:
                    if not 0 <= index < len(source.mistake_classes):
                        raise ValidationError(
                            f"invalid mistake-class index {index} in {video_id}"
                            f" segment {segment.segment_index}"
                        )
                    label_names.append(source.mistake_classes[index])
                event_id = (
                    f"egooops:{task_id}:{video_id}"
                    f":segment-{segment.segment_index:04d}"
                )
                record = EventRecord(
                    dataset_id=self.name,
                    task_id=task_id,
                    video_id=video_id,
                    source_segment_index=segment.segment_index,
                    event_id=event_id,
                    event={
                        "start_sec": segment.start,
                        "end_sec": segment.end,
                        "duration_sec": segment.end - segment.start,
                    },
                    instruction={
                        "index": instruction_idx,
                        "text": instruction_text,
                        "membership": membership,
                    },
                    mistake={
                        "is_mistake": bool(label_names),
                        "is_correct": not label_names,
                        "label_indices": list(segment.mistake_class_indices),
                        "label_names": label_names,
                        "description": segment.caption or None,
                    },
                    evidence={
                        "event_span": [segment.start, segment.end],
                        "event_fully_observed": None,
                        "sampled_timestamps": None,
                    },
                    source_annotation_ids=[
                        f"meta/metadata.json::{video_id}"
                        f"::segments[{segment.segment_index}]"
                    ],
                    provenance=EGOOOPS_EVENT_PROVENANCE,
                )
                record.validate()
                yield record

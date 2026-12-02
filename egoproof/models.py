"""Versioned storage models for the unified process-claim benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Dict, List, Optional


SCHEMA_VERSION = "5.0"
CLAIM_LAYERS = {"Entity/Event", "Role", "State/Outcome", "Contract"}
GATE_STATUSES = {"pass", "fail", "pending", "not_applicable"}
# Label-audit provenance classes; every emitted field must be classifiable
# as one of these. Paths not listed in a record's provenance map default
# to "source".
PROVENANCE_CLASSES = {
    "source", "deterministic_derived", "semantic_derived",
    "protocol_derived", "new_annotation",
}
INSTRUCTION_MEMBERSHIP = {"aligned", "unscheduled", "unresolved"}
TEMPLATE_STATUSES = {"active", "blocked"}
ANSWER_FORMATS = {"option", "interval"}
# Provenance of a potential upstream fact (whitepaper section 3.4). Only a fact
# the model has to infer from the video may back a scored dependency edge.
UPSTREAM_FACT_STATUSES = {
    "must_infer_from_video",
    "presupposed_in_question",
    "supplied_by_reference",
    "supplied_by_rule",
    "organizer_only",
    "irrelevant",
}
# How a recorded relation is read. Only scored dependencies materialize item
# links and only they may enter parent-conditioned accuracy, propagation
# analysis and BundleExact.
DEPENDENCY_RELATION_KINDS = {
    "scored_dependency",
    "presupposition_link",
    "supplied_reference",
    "provenance_link",
}


class ValidationError(ValueError):
    """Raised when an artifact violates the public schema contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


# Derived evidence-reference convention: one reference per event pointing at
# its official source segment interval (label audit section 6,
# `evidence.event_span`).
EVENT_SPAN_EVIDENCE_SUFFIX = "::event_span"


@dataclass
class EventRecord:
    """One converted source segment, shaped as label audit section 6/6.1.

    Field names and nesting follow the audit document's shared event/evidence
    mapping table and example record. Dataset split is manifest-level metadata,
    not repeated in each Event.
    """

    dataset_id: str
    task_id: str
    video_id: str
    source_segment_index: int
    event_id: str
    # {"start_sec": float, "end_sec": float, "duration_sec": float | None}
    event: Dict[str, Any]
    # {"event_span": [s, e], "event_fully_observed": bool | None,
    #  "sampled_timestamps": list | None}. Template-specific clip spans belong
    # to QuestionRecord, not this shared event.
    evidence: Dict[str, Any]
    source_annotation_ids: List[str]
    # Instruction alignment block (label audit section 6):
    # index/text/membership. None for datasets without instruction alignment.
    instruction: Optional[Dict[str, Any]] = None
    # {"is_mistake", "is_correct", "label_indices", "label_names",
    #  "description"} per section 6; None for datasets without mistake labels.
    mistake: Optional[Dict[str, Any]] = None
    # Dotted field path -> provenance class. Unlisted paths default to "source".
    provenance: Dict[str, str] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    @property
    def start_sec(self) -> float:
        return float(self.event["start_sec"])

    @property
    def end_sec(self) -> float:
        return float(self.event["end_sec"])

    @property
    def evidence_ids(self) -> List[str]:
        return [f"{self.event_id}{EVENT_SPAN_EVIDENCE_SUFFIX}"]

    def validate(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION, "unsupported event schema_version")
        for name in (self.dataset_id, self.task_id, self.video_id, self.event_id):
            _require(bool(name), "event identity fields may not be empty")
        _require(
            isinstance(self.source_segment_index, int)
            and not isinstance(self.source_segment_index, bool)
            and self.source_segment_index >= 0,
            f"source_segment_index must be a non-negative integer: {self.event_id}",
        )
        self._validate_event_block()
        self._validate_evidence_block()
        _require(
            isinstance(self.source_annotation_ids, list)
            and bool(self.source_annotation_ids)
            and all(isinstance(item, str) and bool(item) for item in self.source_annotation_ids),
            f"source_annotation_ids must be non-empty strings: {self.event_id}",
        )
        _require(
            len(self.source_annotation_ids) == len(set(self.source_annotation_ids)),
            f"duplicate source_annotation_ids: {self.event_id}",
        )
        if self.instruction is not None:
            self._validate_instruction()
        if self.mistake is not None:
            self._validate_mistake()
        for path, provenance_class in self.provenance.items():
            _require(
                isinstance(path, str) and bool(path),
                f"empty provenance path: {self.event_id}",
            )
            _require(
                provenance_class in PROVENANCE_CLASSES,
                f"invalid provenance class {provenance_class!r}: {self.event_id}",
            )
            _require(
                provenance_class != "source",
                f"source provenance must be omitted (it is the default): {path}",
            )

    def _validate_event_block(self) -> None:
        _require(isinstance(self.event, dict), f"event must be an object: {self.event_id}")
        _require(
            set(self.event) == {"start_sec", "end_sec", "duration_sec"},
            f"event has unexpected fields: {self.event_id}",
        )
        for key in ("start_sec", "end_sec"):
            value = self.event.get(key)
            _require(
                isinstance(value, (int, float)) and not isinstance(value, bool),
                f"event.{key} must be numeric: {self.event_id}",
            )
        _require(
            0 <= self.event["start_sec"] < self.event["end_sec"],
            f"invalid event range: {self.event_id}",
        )
        duration = self.event.get("duration_sec")
        if duration is not None:
            _require(
                isinstance(duration, (int, float)) and not isinstance(duration, bool)
                and abs(duration - (self.event["end_sec"] - self.event["start_sec"])) < 1e-6,
                f"event.duration_sec must equal end_sec - start_sec: {self.event_id}",
            )

    def _validate_evidence_block(self) -> None:
        _require(isinstance(self.evidence, dict), f"evidence must be an object: {self.event_id}")
        _require(
            set(self.evidence) == {
                "event_span", "event_fully_observed", "sampled_timestamps",
            },
            f"evidence has unexpected fields: {self.event_id}",
        )
        event_span = self.evidence.get("event_span")
        _require(
            isinstance(event_span, list) and len(event_span) == 2,
            f"evidence.event_span must be [start, end]: {self.event_id}",
        )
        _require(
            event_span[0] == self.event.get("start_sec")
            and event_span[1] == self.event.get("end_sec"),
            f"evidence.event_span must equal the official segment interval: {self.event_id}",
        )
        fully_observed = self.evidence.get("event_fully_observed")
        _require(
            fully_observed is None or isinstance(fully_observed, bool),
            f"evidence.event_fully_observed must be a bool or None: {self.event_id}",
        )
        sampled = self.evidence.get("sampled_timestamps")
        _require(
            sampled is None or (
                isinstance(sampled, list)
                and all(
                    isinstance(item, (int, float)) and not isinstance(item, bool)
                    for item in sampled
                )
            ),
            f"evidence.sampled_timestamps must be numeric or None: {self.event_id}",
        )
    def _validate_mistake(self) -> None:
        block = self.mistake
        _require(isinstance(block, dict), f"mistake must be an object: {self.event_id}")
        _require(
            set(block) == {
                "is_mistake", "is_correct", "label_indices", "label_names", "description",
            },
            f"mistake has unexpected fields: {self.event_id}",
        )
        indices = block.get("label_indices")
        names = block.get("label_names")
        _require(
            isinstance(indices, list)
            and all(
                isinstance(item, int) and not isinstance(item, bool) and item >= 0
                for item in indices
            ),
            f"mistake.label_indices must be non-negative integers: {self.event_id}",
        )
        _require(
            isinstance(names, list)
            and all(isinstance(item, str) and bool(item) for item in names),
            f"mistake.label_names must be non-empty strings: {self.event_id}",
        )
        _require(
            len(indices) == len(names),
            f"mistake.label_names must pair with label_indices: {self.event_id}",
        )
        _require(
            block.get("is_mistake") == bool(indices)
            and block.get("is_correct") == (not indices),
            f"mistake.is_mistake/is_correct must follow label_indices: {self.event_id}",
        )
        description = block.get("description")
        _require(
            description is None or (isinstance(description, str) and bool(description)),
            f"mistake.description must be a non-empty string or None: {self.event_id}",
        )

    def _validate_instruction(self) -> None:
        block = self.instruction
        _require(isinstance(block, dict), f"instruction must be an object: {self.event_id}")
        _require(
            set(block) == {"index", "text", "membership"},
            f"instruction has unexpected fields: {self.event_id}",
        )
        index = block.get("index")
        _require(
            isinstance(index, int) and not isinstance(index, bool) and index >= -1,
            f"instruction index must be an integer >= -1: {self.event_id}",
        )
        membership = block.get("membership")
        _require(
            membership in INSTRUCTION_MEMBERSHIP,
            f"invalid instruction membership: {self.event_id}",
        )
        text = block.get("text")
        if membership == "aligned":
            _require(
                index >= 0 and isinstance(text, str) and bool(text.strip()),
                f"aligned instruction requires a non-negative index and text: {self.event_id}",
            )
        elif membership == "unscheduled":
            _require(
                index == -1 and text is None,
                f"unscheduled instruction requires index -1 and no text: {self.event_id}",
            )
        else:
            _require(
                index >= 0 and text is None,
                f"unresolved instruction requires a non-negative index and no text: {self.event_id}",
            )
    def to_dict(self) -> Dict[str, Any]:
        value = asdict(self)
        return value

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "EventRecord":
        _require(
            value.get("schema_version") == SCHEMA_VERSION,
            "unsupported event schema_version",
        )
        return cls(**value)


@dataclass
class DependencyTemplate:
    template_id: str
    dataset: str
    supported_nodes: List[str]
    dependency_edges: List[Dict[str, str]]
    eligible_for_propagation_analysis: bool
    question_template_edges: List[Dict[str, str]] = field(default_factory=list)
    # Potential upstream facts with no producing question template. A template's
    # own target fact is an answer, not an upstream fact, and is never listed.
    unlinked_upstream_facts: List[Dict[str, str]] = field(default_factory=list)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        _require(
            self.schema_version == SCHEMA_VERSION,
            "unsupported dependency template schema_version",
        )
        _require(bool(self.template_id), "dependency template_id is required")
        _require(set(self.supported_nodes) <= CLAIM_LAYERS, "unsupported dependency node")
        for edge in self.dependency_edges:
            _require(
                set(edge) == {"source", "target", "type", "basis"},
                "dependency edge has unexpected fields",
            )
            _require(edge.get("source") in self.supported_nodes, "unknown dependency source")
            _require(edge.get("target") in self.supported_nodes, "unknown dependency target")
            _require(edge.get("type") in {"required", "optional"}, "invalid dependency type")
            _require(bool(edge.get("basis")), "dependency basis is required")
        seen_template_edges = set()
        for edge in self.question_template_edges:
            _require(
                set(edge) - {"demotion_reason"} == {
                    "source_template_id", "target_template_id", "upstream_fact",
                    "upstream_fact_status", "relation_kind", "basis",
                },
                "question-template dependency edge has unexpected fields",
            )
            source = edge.get("source_template_id")
            target = edge.get("target_template_id")
            fact = edge.get("upstream_fact")
            status = edge.get("upstream_fact_status")
            relation_kind = edge.get("relation_kind")
            _require(
                isinstance(source, str) and bool(source),
                "question-template dependency source is required",
            )
            _require(
                isinstance(target, str) and bool(target),
                "question-template dependency target is required",
            )
            _require(source != target, "question-template dependency may not self-reference")
            _require(
                isinstance(fact, str) and bool(fact),
                "question-template dependency upstream_fact is required",
            )
            _require(
                status in UPSTREAM_FACT_STATUSES,
                "invalid question-template dependency upstream_fact_status",
            )
            _require(
                relation_kind in DEPENDENCY_RELATION_KINDS,
                "invalid question-template dependency relation_kind",
            )
            # Section 3.4: only a fact the model must infer from the video can
            # be scored, and a fact that is inferred but not scored has to say
            # why it was demoted.
            _require(
                relation_kind != "scored_dependency" or status == "must_infer_from_video",
                "scored dependency requires a must_infer_from_video upstream fact",
            )
            _require(
                status != "must_infer_from_video"
                or relation_kind == "scored_dependency"
                or bool(edge.get("demotion_reason")),
                "demoted must_infer_from_video dependency requires a demotion_reason",
            )
            _require(
                "demotion_reason" not in edge or bool(edge.get("demotion_reason")),
                "question-template dependency demotion_reason may not be empty",
            )
            _require(bool(edge.get("basis")), "question-template dependency basis is required")
            identity = (source, target, fact)
            _require(identity not in seen_template_edges, "duplicate question-template dependency")
            seen_template_edges.add(identity)
        seen_unlinked_facts = set()
        for entry in self.unlinked_upstream_facts:
            _require(
                set(entry) == {
                    "template_id", "upstream_fact", "upstream_fact_status", "basis",
                },
                "unlinked upstream fact has unexpected fields",
            )
            template_id = entry.get("template_id")
            fact = entry.get("upstream_fact")
            _require(
                isinstance(template_id, str) and bool(template_id),
                "unlinked upstream fact template_id is required",
            )
            _require(
                isinstance(fact, str) and bool(fact),
                "unlinked upstream fact upstream_fact is required",
            )
            _require(
                entry.get("upstream_fact_status") in UPSTREAM_FACT_STATUSES,
                "invalid unlinked upstream fact status",
            )
            # A fact the model must infer either has a producing template, and
            # is therefore an edge, or it is the template's own target fact,
            # which is an answer rather than an upstream fact and is not
            # registered here at all.
            _require(
                entry.get("upstream_fact_status") != "must_infer_from_video",
                "unlinked upstream fact may not be must_infer_from_video",
            )
            _require(bool(entry.get("basis")), "unlinked upstream fact basis is required")
            identity = (template_id, fact)
            _require(identity not in seen_unlinked_facts, "duplicate unlinked upstream fact")
            seen_unlinked_facts.add(identity)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "DependencyTemplate":
        return cls(**value)


@dataclass
class QuestionTemplateDefinition:
    """Serializable metadata and wording for one question generator."""

    template_id: str
    dataset: str
    implementation: str
    dependency_template_id: str
    chain_layer: str
    chain_position: int
    family: str
    question_template: str
    option_templates: List[str]
    gold_answer_template: str
    false_answer_template: str
    false_claim_template: str
    gold_claim_template: str
    perturbed_slot: str
    # "option" renders a multiple-choice item; "interval" asks for a
    # clip-relative [start, end] pair and carries no answer options.
    answer_format: str = "option"
    authoritative_spec: Dict[str, Any] = field(
        default_factory=lambda: {"required": False, "source_id": None, "text": None}
    )
    admission_policy: Dict[str, Any] = field(default_factory=dict)
    distractor_required: bool = False
    answerability: str = "answerable"
    main_score: bool = True
    diagnostic_chain: bool = False
    # Internal-gold templates describe a claim the graph reasons about but never
    # ask a model about it, so they may not emit question records.
    internal_only: bool = False
    status: str = "active"
    blocked_reason: Optional[str] = None
    hedge_option_template: Optional[str] = None
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION, "unsupported question template schema_version")
        _require(self.status in TEMPLATE_STATUSES, f"invalid template status: {self.status}")
        if self.status == "blocked":
            _require(
                isinstance(self.blocked_reason, str) and bool(self.blocked_reason.strip()),
                f"blocked template requires blocked_reason: {self.template_id}",
            )
        else:
            _require(
                self.blocked_reason is None,
                f"active template may not carry blocked_reason: {self.template_id}",
            )
        _require(
            self.answer_format in ANSWER_FORMATS,
            f"invalid template answer_format: {self.answer_format}",
        )
        required_wording = [
            (self.template_id, "template_id"),
            (self.dataset, "dataset"),
            (self.implementation, "implementation"),
            (self.dependency_template_id, "dependency_template_id"),
            (self.family, "family"),
            (self.question_template, "question_template"),
            (self.false_claim_template, "false_claim_template"),
            (self.gold_claim_template, "gold_claim_template"),
            (self.perturbed_slot, "perturbed_slot"),
        ]
        if self.answer_format == "option":
            required_wording.extend([
                (self.gold_answer_template, "gold_answer_template"),
                (self.false_answer_template, "false_answer_template"),
            ])
        for value, label in required_wording:
            _require(isinstance(value, str) and bool(value.strip()), f"question template {label} is required")
        _require(self.chain_layer in CLAIM_LAYERS, f"invalid template chain layer: {self.chain_layer}")
        _require(self.chain_position >= 1, "template chain_position must be positive")
        if self.answer_format == "option":
            _require(
                bool(self.option_templates)
                and all(
                    isinstance(value, str) and bool(value)
                    for value in self.option_templates
                ),
                "question template options must be non-empty strings",
            )
        else:
            _require(
                self.option_templates == [],
                "interval question templates may not declare options",
            )
            _require(
                not self.gold_answer_template.strip()
                and not self.false_answer_template.strip(),
                "interval question templates may not declare answer wording",
            )
        _require(
            self.answerability in {"answerable", "unanswerable"},
            "invalid template answerability",
        )
        _require(
            isinstance(self.internal_only, bool),
            "template internal_only must be boolean",
        )
        _require(isinstance(self.authoritative_spec, dict), "template authoritative_spec must be an object")
        _require(isinstance(self.admission_policy, dict), "template admission_policy must be an object")
        _require(
            self.hedge_option_template is None or self.hedge_option_template in self.option_templates,
            "hedge_option_template must be one of option_templates",
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "QuestionTemplateDefinition":
        return cls(**value)


NEW_GATE_KEYS = {
    "semantic_validity",
    "exact_input_decidability",
    "distractor_quality",
    "structural_leakage",
    "balance_duplication",
    "human_validation",
}


def default_gate_record(*, distractor_required: bool = False) -> Dict[str, str]:
    return {
        "semantic_validity": "pending",
        "exact_input_decidability": "pending",
        "distractor_quality": "pending",
        "structural_leakage": "pending",
        "balance_duplication": "pending",
        "human_validation": "pending",
    }


@dataclass
class QuestionRecord:
    question_id: str
    template_id: str
    dependency_template_id: str
    bundle_id: str
    chain_layer: str
    chain_position: int
    family: str
    answerability: str
    reference_evidence_scope: List[str]
    question: str
    options: List[str]
    gold_answer: str
    authoritative_spec: Dict[str, Any]
    gate_record: Dict[str, str]
    dataset: str
    video_id: str
    event_ids: List[str]
    reference_clip_spans: Dict[str, List[float]]
    false_claim: str
    gold_claim: str
    false_answer: str
    upstream_question_ids: List[str] = field(default_factory=list)
    downstream_question_ids: List[str] = field(default_factory=list)
    main_score: bool = True
    diagnostic_chain: bool = False
    dependency_eligible: bool = True
    hedge_option: Optional[str] = None
    # Temporal localization answers a clip-relative [start, end] pair instead of
    # picking an option, so options/gold_answer/false_answer stay empty there
    # and gold_interval carries the truth. See
    # docs/temporal_localization_clip_protocol_README_ZH_v2.md section 1.
    answer_format: str = "option"
    gold_interval: Optional[List[float]] = None
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION, "unsupported question schema_version")
        for name in (
            self.question_id, self.template_id,
            self.dependency_template_id, self.bundle_id, self.dataset, self.video_id,
        ):
            _require(bool(name), "question identity fields may not be empty")
        _require(self.chain_layer in CLAIM_LAYERS, f"invalid chain layer: {self.chain_layer}")
        _require(self.chain_position >= 1, "chain_position must be positive")
        _require(self.answerability in {"answerable", "unanswerable"}, "invalid answerability")
        _require(bool(self.reference_evidence_scope), "reference evidence scope is required")
        _require(
            isinstance(self.event_ids, list)
            and bool(self.event_ids)
            and all(isinstance(event_id, str) and event_id for event_id in self.event_ids)
            and len(self.event_ids) == len(set(self.event_ids)),
            "question event_ids must be unique non-empty strings",
        )
        _require(
            isinstance(self.reference_clip_spans, dict)
            and set(self.reference_clip_spans) == set(self.event_ids),
            "reference_clip_spans keys must exactly match event_ids",
        )
        for event_id, span in self.reference_clip_spans.items():
            _require(
                isinstance(span, list)
                and len(span) == 2
                and all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    and math.isfinite(value)
                    for value in span
                ),
                f"reference clip span must contain two finite numbers: {event_id}",
            )
            _require(
                0 <= span[0] < span[1],
                f"invalid reference clip span: {event_id}",
            )
        for links, label in (
            (self.upstream_question_ids, "upstream_question_ids"),
            (self.downstream_question_ids, "downstream_question_ids"),
        ):
            _require(
                isinstance(links, list)
                and all(isinstance(item, str) and bool(item) for item in links),
                f"{label} must contain non-empty strings",
            )
            _require(len(links) == len(set(links)), f"duplicate {label}")
            _require(links == sorted(links), f"{label} must be sorted")
            _require(self.question_id not in links, f"{label} may not self-reference")
        _require(self.answer_format in ANSWER_FORMATS, f"invalid answer_format: {self.answer_format}")
        if self.answer_format == "option":
            self._validate_option_answer()
        else:
            self._validate_interval_answer()
        _require(
            isinstance(self.false_claim, str) and bool(self.false_claim.strip()),
            "false_claim must be a non-empty string",
        )
        _require(
            isinstance(self.gold_claim, str) and bool(self.gold_claim.strip()),
            "gold_claim must be a non-empty string",
        )
        _require(
            isinstance(self.dependency_eligible, bool),
            "question dependency_eligible must be boolean",
        )
        if not self.dependency_eligible:
            _require(
                not self.upstream_question_ids and not self.downstream_question_ids,
                "dependency-ineligible question may not carry dependency links",
            )
        _require(set(self.gate_record) == NEW_GATE_KEYS, "incomplete gate_record")
        for status in self.gate_record.values():
            _require(status in GATE_STATUSES, f"invalid gate status: {status}")

    def _validate_option_answer(self) -> None:
        _require(bool(self.options) and self.gold_answer in self.options, "gold must be one option")
        _require(len(self.options) == len(set(self.options)), "question options must be unique")
        _require(self.false_answer in self.options, "false_answer must be one option")
        _require(self.false_answer != self.gold_answer, "false_answer must differ from gold_answer")
        _require(
            self.hedge_option is None or self.hedge_option in self.options,
            "hedge_option must be one of options",
        )
        _require(self.gold_interval is None, "option questions may not carry a gold_interval")

    def _validate_interval_answer(self) -> None:
        _require(self.options == [], "interval questions may not carry options")
        for value, label in (
            (self.gold_answer, "gold_answer"),
            (self.false_answer, "false_answer"),
        ):
            _require(value == "", f"interval questions may not carry {label}")
        _require(self.hedge_option is None, "interval questions may not carry a hedge option")
        _require(
            isinstance(self.gold_interval, list)
            and len(self.gold_interval) == 2
            and all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and math.isfinite(value)
                for value in self.gold_interval
            ),
            "gold_interval must contain two finite numbers",
        )
        _require(
            0 <= self.gold_interval[0] < self.gold_interval[1],
            "invalid gold_interval",
        )
        span = next(iter(self.reference_clip_spans.values()), None)
        _require(
            isinstance(span, list) and len(span) == 2,
            "interval questions require a reference clip span",
        )
        _require(
            self.gold_interval[1] <= span[1] - span[0] + 1e-6,
            "gold_interval must fall inside the reference clip",
        )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "QuestionRecord":
        return cls(**value)


@dataclass
class DatasetCapabilities:
    dataset: str
    claim_layers: List[str]
    state_outcome_subtypes: List[str]
    contract_subtypes: List[str]
    answerability_reasons: List[str]
    qa_families: List[str]
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        _require(set(self.claim_layers) <= CLAIM_LAYERS, "invalid capability claim layer")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DatasetManifest:
    benchmark: str
    benchmark_version: str
    dataset: str
    split: str
    capabilities: Dict[str, Any]
    input_source: str
    outputs: Dict[str, str]
    generation_parameters: Dict[str, Any]
    counts: Dict[str, int]
    schema_hash: str
    manifest_hash: str = ""
    officially_admitted: bool = False
    governance: str = "collaborator_owned_external"
    active_portfolio: bool = False
    headline_eligible: bool = False
    # Release-metadata block (label audit section 2.2): annotation-repo commit,
    # converter commit, download date, audit sign-off, media checksum policy.
    versioning: Dict[str, Any] = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    def validate(self) -> None:
        _require(self.schema_version == SCHEMA_VERSION, "unsupported manifest schema_version")
        _require(bool(self.benchmark and self.benchmark_version and self.dataset), "manifest identity is required")
        _require(bool(self.schema_hash), "manifest schema_hash is required")
        _require(self.officially_admitted is False, "candidate manifest cannot be officially admitted")
        _require(
            self.governance == "collaborator_owned_external",
            "unsupported dataset governance",
        )
        _require(self.active_portfolio is False, "external module cannot be active portfolio")
        _require(self.headline_eligible is False, "external module cannot be headline eligible")
        _require(isinstance(self.versioning, dict), "manifest versioning must be an object")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Dict[str, Any]) -> "DatasetManifest":
        return cls(**value)

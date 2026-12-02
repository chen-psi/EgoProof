"""Dataset-agnostic orchestration from question seeds to candidate questions."""

from __future__ import annotations

import copy
import math
import random
from collections import defaultdict
from types import MappingProxyType
from typing import Mapping, Sequence

from egoproof.io import stable_id
from egoproof.models import (
    DatasetCapabilities,
    DependencyTemplate,
    EventRecord,
    QuestionRecord,
    default_gate_record,
)
from egoproof.templates import QuestionSeed, QuestionTemplate, TemplateContext


OPTION_ORDER_POLICY = "balanced_deterministic_v2"


def _validate_templates(question_templates: Sequence[QuestionTemplate]) -> None:
    template_ids = []
    for template in question_templates:
        template_id = getattr(template, "template_id", None)
        if not isinstance(template_id, str) or not template_id.strip():
            raise ValueError("question template_id may not be empty")
        if not callable(getattr(template, "generate", None)):
            raise TypeError(f"question template has no generate method: {template_id}")
        template_ids.append(template_id)
    if len(template_ids) != len(set(template_ids)):
        raise ValueError("duplicate question template ID")


def _validate_seed(
    seed: QuestionSeed,
    *,
    expected_template_id: str,
    context: TemplateContext,
) -> None:
    if not isinstance(seed, QuestionSeed):
        raise TypeError(f"template {expected_template_id} emitted a non-QuestionSeed value")
    if seed.template_id != expected_template_id:
        raise ValueError(
            f"template {expected_template_id} emitted unknown template ID: {seed.template_id}"
        )
    if seed.chain_layer not in context.capabilities.claim_layers:
        raise ValueError(f"unsupported claim layer: {seed.chain_layer}")
    if seed.family not in context.capabilities.qa_families:
        raise ValueError(f"unsupported QA family: {seed.family}")
    if seed.dependency_template_id not in context.dependency_index:
        raise ValueError(
            f"dangling dependency template: {seed.dependency_template_id}"
        )
    dependency = context.dependency_index[seed.dependency_template_id]
    if seed.chain_layer not in dependency.supported_nodes:
        raise ValueError(
            f"dependency template {dependency.template_id} does not support {seed.chain_layer}"
        )
    if seed.answerability not in {"answerable", "unanswerable"}:
        raise ValueError(f"invalid seed answerability: {seed.answerability}")
    if not isinstance(seed.dependency_eligible, bool):
        raise ValueError("seed dependency_eligible must be boolean")
    if not isinstance(seed.question, str) or not seed.question.strip():
        raise ValueError("seed question may not be empty")

    if seed.answer_format not in {"option", "interval"}:
        raise ValueError(f"invalid seed answer_format: {seed.answer_format}")
    if seed.answer_format == "option":
        options = list(seed.options)
        if not options or any(not isinstance(option, str) for option in options):
            raise ValueError("seed options must be non-empty strings")
        if len(options) != len(set(options)):
            raise ValueError("seed options must be unique")
        if seed.gold_answer not in options:
            raise ValueError("seed gold answer must be one option")
        if seed.false_answer not in options or seed.false_answer == seed.gold_answer:
            raise ValueError("seed false answer must be a non-gold option")
        if seed.gold_interval is not None:
            raise ValueError("option seeds may not carry a gold_interval")
    else:
        if list(seed.options) or seed.gold_answer or seed.false_answer:
            raise ValueError("interval seeds may not carry answer options")
        if seed.hedge_option is not None:
            raise ValueError("interval seeds may not carry a hedge option")
        interval = list(seed.gold_interval or ())
        if (
            len(interval) != 2
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in interval
            )
            or not 0 <= interval[0] < interval[1]
        ):
            raise ValueError("invalid seed gold_interval")
    if not seed.false_claim or not seed.perturbed_slot:
        raise ValueError("seed targeted perturbation fields may not be empty")
    if not seed.gold_claim:
        raise ValueError("seed gold_claim may not be empty")

    event_index = {event.event_id: event for event in context.events}
    event_ids = list(seed.event_ids)
    if not event_ids or len(event_ids) != len(set(event_ids)):
        raise ValueError("seed event references must be non-empty and unique")
    dangling_events = [event_id for event_id in event_ids if event_id not in event_index]
    if dangling_events:
        raise ValueError(f"dangling event reference: {dangling_events[0]}")

    allowed_evidence = {
        evidence_id
        for event_id in event_ids
        for evidence_id in event_index[event_id].evidence_ids
    }
    evidence_ids = list(seed.evidence_ids)
    if not evidence_ids or len(evidence_ids) != len(set(evidence_ids)):
        raise ValueError("seed evidence references must be non-empty and unique")
    dangling_evidence = [
        evidence_id for evidence_id in evidence_ids if evidence_id not in allowed_evidence
    ]
    if dangling_evidence:
        raise ValueError(f"dangling evidence reference: {dangling_evidence[0]}")
    if set(seed.reference_clip_spans) != set(event_ids):
        raise ValueError("seed reference_clip_spans keys must exactly match event_ids")
    for event_id, raw_span in seed.reference_clip_spans.items():
        span = list(raw_span)
        event_span = event_index[event_id].evidence["event_span"]
        if (
            len(span) != 2
            or any(
                not isinstance(value, (int, float))
                or isinstance(value, bool)
                or not math.isfinite(value)
                for value in span
            )
            or not 0 <= span[0] < span[1]
        ):
            raise ValueError(f"invalid seed reference clip span: {event_id}")
        if span[0] > event_span[0] or span[1] < event_span[1]:
            raise ValueError(f"seed reference clip does not contain event: {event_id}")


def materialize_question_dependencies(
    questions: Sequence[QuestionRecord],
    dependencies: Sequence[DependencyTemplate],
) -> None:
    """Populate reciprocal item links for scored dependency edges only."""
    by_identity: dict[tuple[str, str, str], list[QuestionRecord]] = defaultdict(list)
    for question in questions:
        if not question.dependency_eligible:
            continue
        by_identity[
            (
                question.dependency_template_id,
                question.template_id,
                question.video_id,
            )
        ].append(question)

    upstream: dict[str, set[str]] = defaultdict(set)
    downstream: dict[str, set[str]] = defaultdict(set)
    for dependency in dependencies:
        for edge in dependency.question_template_edges:
            if edge["relation_kind"] != "scored_dependency":
                continue
            source_template_id = edge["source_template_id"]
            target_template_id = edge["target_template_id"]
            target_keys = [
                key for key in by_identity
                if key[0] == dependency.template_id and key[1] == target_template_id
            ]
            for target_key in target_keys:
                _, _, video_id = target_key
                sources = by_identity.get(
                    (
                        dependency.template_id,
                        source_template_id,
                        video_id,
                    ),
                    [],
                )
                for target in by_identity[target_key]:
                    target_events = set(target.event_ids)
                    for source in sources:
                        if set(source.event_ids) <= target_events:
                            upstream[target.question_id].add(source.question_id)
                            downstream[source.question_id].add(target.question_id)

    for question in questions:
        question.upstream_question_ids = sorted(upstream.get(question.question_id, set()))
        question.downstream_question_ids = sorted(
            downstream.get(question.question_id, set())
        )


def _balance_option_positions(
    questions: Sequence[QuestionRecord],
    *,
    seed: int,
) -> None:
    """Deterministically balance gold positions within static benchmark cells."""
    cells: dict[
        tuple[str, str, str, str, bool, int],
        list[QuestionRecord],
    ] = defaultdict(list)
    for question in questions:
        cells[(
            question.dataset,
            question.chain_layer,
            question.family,
            question.template_id,
            question.main_score,
            len(question.options),
        )].append(question)

    for cell, records in sorted(cells.items()):
        option_count = cell[-1]
        if option_count < 1:
            continue
        cell_token = stable_id(OPTION_ORDER_POLICY, seed, *cell)
        offset = int(cell_token, 16) % option_count
        ordered = sorted(
            records,
            key=lambda record: stable_id(
                OPTION_ORDER_POLICY,
                seed,
                "question",
                record.question_id,
            ),
        )
        for index, record in enumerate(ordered):
            target_position = (index + offset) % option_count
            non_gold = [
                option for option in record.options
                if option != record.gold_answer
            ]
            non_gold.sort(key=lambda option: stable_id(
                OPTION_ORDER_POLICY,
                seed,
                "option",
                record.question_id,
                option,
            ))
            record.options = [
                *non_gold[:target_position],
                record.gold_answer,
                *non_gold[target_position:],
            ]
            record.validate()


def generate_candidates(
    events: Sequence[EventRecord],
    capabilities: DatasetCapabilities,
    dependency_templates: Sequence[DependencyTemplate],
    question_templates: Sequence[QuestionTemplate] | None = None,
    *,
    seed: int = 42,
    media_durations: Mapping[str, float] | None = None,
    prompt_context: Mapping[str, object] | None = None,
    omissions: list[dict] | None = None,
) -> list[QuestionRecord]:
    """Run dataset templates and deterministically expand their logical seeds."""
    capabilities.validate()
    sorted_events = sorted(
        events,
        key=lambda item: (item.video_id, item.start_sec, item.end_sec, item.event_id),
    )
    event_ids = []
    for event in sorted_events:
        event.validate()
        if event.dataset_id != capabilities.dataset:
            raise ValueError("event dataset does not match capabilities")
        event_ids.append(event.event_id)
    if len(event_ids) != len(set(event_ids)):
        raise ValueError("candidate generation received duplicate event IDs")

    dependency_index: dict[str, DependencyTemplate] = {}
    for dependency in dependency_templates:
        dependency.validate()
        if dependency.dataset != capabilities.dataset:
            raise ValueError("dependency template dataset does not match capabilities")
        if dependency.template_id in dependency_index:
            raise ValueError("duplicate dependency template ID")
        dependency_index[dependency.template_id] = dependency

    if question_templates is None:
        if not sorted_events:
            return []
        from egoproof.adapters import get_adapter

        adapter = get_adapter(capabilities.dataset)
        question_templates = adapter.question_templates()
    templates = tuple(question_templates)
    _validate_templates(templates)
    if not sorted_events or not templates:
        return []

    by_video: dict[str, list[EventRecord]] = defaultdict(list)
    for event in sorted_events:
        by_video[event.video_id].append(event)

    rng = random.Random(seed)
    output: list[QuestionRecord] = []
    media_durations = media_durations or {}
    omission_output = omissions if omissions is not None else []
    readonly_dependencies = MappingProxyType(dependency_index)
    readonly_prompt_context = MappingProxyType(copy.deepcopy(dict(prompt_context or {})))
    readonly_events_by_video = MappingProxyType({
        video_id: tuple(video_events)
        for video_id, video_events in sorted(by_video.items())
    })
    for template in templates:
        template.prepare(
            readonly_events_by_video,
            seed=seed,
            media_durations=media_durations,
        )
    for video_id, video_events in sorted(by_video.items()):
        raw_media_duration = media_durations.get(video_id)
        media_duration = (
            float(raw_media_duration)
            if isinstance(raw_media_duration, (int, float))
            and not isinstance(raw_media_duration, bool)
            and math.isfinite(raw_media_duration)
            and raw_media_duration > 0
            else None
        )
        video_event_index = {event.event_id: event for event in video_events}
        context = TemplateContext(
            dataset=capabilities.dataset,
            video_id=video_id,
            events=tuple(video_events),
            capabilities=capabilities,
            dependency_index=readonly_dependencies,
            prompt_context=readonly_prompt_context,
            rng=rng,
            media_duration_sec=media_duration,
            omissions=omission_output,
        )
        for template in templates:
            for logical_seed in template.generate(context):
                overrun_events = [
                    event_id
                    for event_id in logical_seed.event_ids
                    if context.media_duration_sec is not None
                    and event_id in video_event_index
                    and video_event_index[event_id].end_sec
                    > context.media_duration_sec
                ]
                if overrun_events:
                    omission_output.append({
                        "template_id": template.template_id,
                        "video_id": video_id,
                        "event_ids": list(logical_seed.event_ids),
                        "reason": "annotation_exceeds_media_duration",
                    })
                    continue
                _validate_seed(
                    logical_seed,
                    expected_template_id=template.template_id,
                    context=context,
                )
                question_suffix = stable_id(
                    context.dataset,
                    context.video_id,
                    logical_seed.template_id,
                    *logical_seed.event_ids,
                    logical_seed.question,
                )
                question_id = f"{context.dataset}_{question_suffix}"
                record = QuestionRecord(
                    question_id=question_id,
                    template_id=logical_seed.template_id,
                    dependency_template_id=logical_seed.dependency_template_id,
                    bundle_id=context.bundle_id,
                    chain_layer=logical_seed.chain_layer,
                    chain_position=logical_seed.chain_position,
                    family=logical_seed.family,
                    answerability=logical_seed.answerability,
                    reference_evidence_scope=list(logical_seed.evidence_ids),
                    question=logical_seed.question,
                    options=list(logical_seed.options),
                    gold_answer=logical_seed.gold_answer,
                    authoritative_spec=dict(logical_seed.authoritative_spec),
                    gate_record=default_gate_record(
                        distractor_required=logical_seed.distractor_required
                    ),
                    dataset=context.dataset,
                    video_id=context.video_id,
                    event_ids=list(logical_seed.event_ids),
                    reference_clip_spans={
                        event_id: list(span)
                        for event_id, span in logical_seed.reference_clip_spans.items()
                    },
                    false_claim=logical_seed.false_claim,
                    gold_claim=logical_seed.gold_claim,
                    false_answer=logical_seed.false_answer,
                    hedge_option=logical_seed.hedge_option,
                    main_score=logical_seed.main_score,
                    diagnostic_chain=logical_seed.diagnostic_chain,
                    dependency_eligible=logical_seed.dependency_eligible,
                    answer_format=logical_seed.answer_format,
                    gold_interval=(
                        [float(value) for value in logical_seed.gold_interval]
                        if logical_seed.gold_interval is not None
                        else None
                    ),
                )
                record.validate()
                output.append(record)

    _balance_option_positions(output, seed=seed)
    materialize_question_dependencies(output, dependency_templates)
    output.sort(key=lambda item: item.question_id)
    question_ids = [record.question_id for record in output]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("candidate generation produced duplicate question IDs")
    return output

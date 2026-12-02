"""Tests for the gate's independent recomputation of the C3 execution probes.

The generator matches each defined-step mistake to a correct execution of the
same instruction under a seeded tie-break, but the gold answer never depends on
that seed: it follows from the event's own mistake block. These tests pin that
property down for ``egoproof.gates._template_expectation``.
"""

import unittest

from egoproof.adapters.egooops.prompt_context import (
    EXECUTION_FULFILMENT_LABELS,
    MISTAKE_CLASSES,
    assemble_prompt_context,
)
from egoproof.adapters.egooops.templates import (
    load_question_template_definitions,
)
from egoproof.gates import _template_expectation
from egoproof.models import EventRecord, QuestionRecord


FULFILMENT_TEMPLATE = "egooops_c3_execution_fulfilment_v1"
TAXONOMY_TEMPLATE = "egooops_c3_fulfilment_taxonomy_v1"
FULFILS = "fulfils the standard procedure"
DOES_NOT_FULFIL = "does not fulfil the standard procedure"

PROMPT_CONTEXT = assemble_prompt_context(
    {"ion": ["First step.", "Second step."]}, MISTAKE_CLASSES
)


def _event(
    index: int,
    *,
    video_id: str = "V001",
    instruction_index: int = 0,
    membership: str = "aligned",
    label_names: list[str] | None = None,
) -> EventRecord:
    start = float(index * 10)
    labels = label_names or []
    return EventRecord(
        dataset_id="egooops",
        task_id="ion",
        video_id=video_id,
        source_segment_index=index,
        event_id=f"egooops:ion:{video_id}:segment-{index:04d}",
        event={"start_sec": start, "end_sec": start + 5.0, "duration_sec": 5.0},
        evidence={
            "event_span": [start, start + 5.0],
            "event_fully_observed": None,
            "sampled_timestamps": None,
        },
        source_annotation_ids=[f"meta/metadata.json::{video_id}::segments[{index}]"],
        instruction={
            "index": instruction_index,
            "text": None if membership != "aligned" else f"step {instruction_index}",
            "membership": membership,
        },
        mistake={
            "is_mistake": bool(labels),
            "is_correct": not labels,
            "label_ids": list(range(len(labels))),
            "label_names": labels,
        },
    )


def _deviation(index: int, **kwargs) -> EventRecord:
    kwargs.setdefault("label_names", [EXECUTION_FULFILMENT_LABELS[0]])
    return _event(index, **kwargs)


class ExecutionGateExpectationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.definitions = {
            definition.template_id: definition
            for definition in load_question_template_definitions()
        }

    def expectation(self, template_id: str, event: EventRecord, events):
        events_by_video = {}
        for item in events:
            events_by_video.setdefault(item.video_id, []).append(item)
        definition = self.definitions[template_id]
        question = QuestionRecord(
            dataset="egooops",
            video_id=event.video_id,
            question_id=f"q-{event.event_id}",
            template_id=template_id,
            dependency_template_id=definition.dependency_template_id,
            bundle_id=f"bundle-{event.event_id}",
            chain_layer=definition.chain_layer,
            chain_position=definition.chain_position,
            family=definition.family,
            answerability="answerable",
            reference_evidence_scope=list(event.evidence_ids),
            event_ids=[event.event_id],
            question="",
            options=[],
            gold_answer="",
            authoritative_spec={},
            gate_record={},
            reference_clip_spans={},
            false_claim="",
            gold_claim="",
            false_answer="",
        )
        return _template_expectation(
            question,
            self.definitions[template_id],
            {item.event_id: item for item in events},
            events_by_video,
            PROMPT_CONTEXT,
        )

    def test_deviation_and_negative_get_opposite_gold_and_equal_options(self):
        deviation = _deviation(0)
        negative = _event(1)
        events = [deviation, negative]

        expected_deviation, reasons = self.expectation(
            FULFILMENT_TEMPLATE, deviation, events
        )
        self.assertEqual(reasons, [])
        self.assertEqual(expected_deviation["gold_answer"], DOES_NOT_FULFIL)

        expected_negative, reasons = self.expectation(
            FULFILMENT_TEMPLATE, negative, events
        )
        self.assertEqual(reasons, [])
        self.assertEqual(expected_negative["gold_answer"], FULFILS)

        # Only the gold moves; the rendered option set is the same either way.
        self.assertEqual(
            sorted(expected_deviation["options"]), sorted(expected_negative["options"])
        )
        self.assertEqual(
            sorted(expected_deviation["options"]),
            sorted([FULFILS, DOES_NOT_FULFIL, "cannot determine"]),
        )

    def test_counterpart_may_live_in_another_video(self):
        deviation = _deviation(0)
        negative = _event(0, video_id="V002")
        expected, reasons = self.expectation(
            FULFILMENT_TEMPLATE, deviation, [deviation, negative]
        )
        self.assertEqual(reasons, [])
        self.assertEqual(expected["gold_answer"], DOES_NOT_FULFIL)

    def test_missing_same_instruction_counterpart_is_rejected(self):
        deviation = _deviation(0)
        # Correct, but on a different step, so it cannot anchor this pair.
        elsewhere = _event(1, instruction_index=1)
        expected, reasons = self.expectation(
            FULFILMENT_TEMPLATE, deviation, [deviation, elsewhere]
        )
        self.assertIsNone(expected)
        self.assertEqual(reasons, ["fulfilment_missing_same_instruction_counterpart"])

    def test_unresolved_event_is_neither_deviation_nor_negative(self):
        unscheduled = _event(
            0,
            membership="unscheduled",
            instruction_index=-1,
            label_names=[EXECUTION_FULFILMENT_LABELS[0]],
        )
        expected, reasons = self.expectation(
            FULFILMENT_TEMPLATE, unscheduled, [unscheduled, _event(1)]
        )
        self.assertIsNone(expected)
        self.assertEqual(reasons, ["fulfilment_requires_one_matched_execution_event"])

    def test_taxonomy_gold_is_the_reported_label(self):
        deviation = _deviation(0, label_names=[EXECUTION_FULFILMENT_LABELS[2]])
        expected, reasons = self.expectation(
            TAXONOMY_TEMPLATE, deviation, [deviation, _event(1)]
        )
        self.assertEqual(reasons, [])
        self.assertEqual(expected["gold_answer"], EXECUTION_FULFILMENT_LABELS[2])
        self.assertEqual(
            sorted(expected["options"]),
            sorted([*EXECUTION_FULFILMENT_LABELS, "cannot determine"]),
        )

    def test_taxonomy_rejects_events_without_an_execution_class_label(self):
        correct = _event(0)
        expected, reasons = self.expectation(
            TAXONOMY_TEMPLATE, correct, [correct, _deviation(1)]
        )
        self.assertIsNone(expected)
        self.assertEqual(reasons, ["taxonomy_requires_one_defined_step_mistake_event"])


if __name__ == "__main__":
    unittest.main()

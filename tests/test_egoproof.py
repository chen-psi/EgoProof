import json
import copy
import io
import random
import subprocess
import sys
import tempfile
import unittest
from collections import defaultdict
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
from pathlib import Path

from egoproof.cli import main as cli_main
from egoproof.cli import build_parser
from egoproof.io import read_json, read_jsonl, stable_id
from egoproof.adapters import get_adapter
from egoproof.adapters.egooops.templates import (
    EGOOOPS_QUESTION_TEMPLATES,
    MIN_ORDER_PAIR_SEGMENT_GAP,
    load_question_template_definitions,
    segment_positions,
)
from egoproof.adapters.egooops.prompt_context import (
    MISTAKE_CLASSES,
    assemble_prompt_context,
)
from egoproof.generator import (
    OPTION_ORDER_POLICY,
    _balance_option_positions,
    generate_candidates,
)
from egoproof.models import (
    DatasetCapabilities,
    DependencyTemplate,
    EventRecord,
    QuestionRecord,
    ValidationError,
)
from egoproof.readable import build_event_index, render_candidates, render_events
from egoproof.templates import QuestionSeed, QuestionTemplate, TemplateContext
from egoproof.validation import validate_artifact_dir
from egoproof.workflow import BENCHMARK_VERSION, build_dataset


INSTRUCTIONS = [
    "Put a microplate on a grid of a worksheet.",
    "Take a pair of tweezers out of a bag.",
    "Fill in a table in the worksheet with results, and then write down names "
    "of metals in the worksheet frorm the most reactive one.",
]

SEGMENTS = [
    {"startTime": 0.0, "endTime": 2.0, "instruction": 0, "labels": [], "caption": ""},
    {"startTime": 2.5, "endTime": 4.5, "instruction": 1, "labels": [], "caption": ""},
    {"startTime": 5.0, "endTime": 6.0, "instruction": 1, "labels": [], "caption": ""},
    {"startTime": 6.5, "endTime": 7.5, "instruction": -1, "labels": [3],
     "caption": "touch an unrelated object"},
    {"startTime": 8.0, "endTime": 10.0, "instruction": 2, "labels": [], "caption": ""},
]


def fixture_prompt_context(
    task_id: str = "ion",
    instructions: list[str] | None = None,
) -> dict:
    return assemble_prompt_context(
        {task_id: instructions or INSTRUCTIONS},
        MISTAKE_CLASSES,
    )


class EgoProofTest(unittest.TestCase):
    def make_source(self, root: Path) -> Path:
        source = root / "dataset"
        meta = source / "EgoOops-annotations" / "meta"
        meta.mkdir(parents=True)
        (meta / "metadata.json").write_text(json.dumps({
            "videos": [{"task_id": "ion", "video_id": "V001", "segments": SEGMENTS}],
            "instructions": {"ion": INSTRUCTIONS},
        }), encoding="utf-8")
        (meta / "mistake_classes.json").write_text(
            json.dumps(MISTAKE_CLASSES),
            encoding="utf-8",
        )
        return source

    def test_cli_defaults_to_all_split(self):
        parser = build_parser()
        for command in ("convert", "build"):
            args = parser.parse_args([
                command,
                "--dataset", "egooops",
                "--source", "dataset",
                "--out", "out",
            ])
            self.assertEqual(args.split, "all")
        inspect_args = parser.parse_args([
            "inspect",
            "--artifact-dir", "out",
            "--kind", "events",
        ])
        self.assertEqual(inspect_args.format, "json")
        benchmark_args = parser.parse_args([
            "benchmark", "run", "--run-dir", "run",
        ])
        self.assertIsNone(benchmark_args.video_sampling_fps)
        self.assertEqual(benchmark_args.video_max_frames, 32)
        prepare_args = parser.parse_args([
            "benchmark", "prepare",
            "--artifact-dir", "artifact",
            "--dataset-dir", "dataset",
            "--out", "full-main",
            "--all-main-score",
            "--reuse-run", "pilot",
        ])
        self.assertTrue(prepare_args.all_main_score)
        self.assertEqual(prepare_args.reuse_run, "pilot")
        self.assertIsNone(prepare_args.segments)
        self.assertIsNone(prepare_args.segment_pairs)

    def test_schema_rejects_invalid_evidence(self):
        _, _, event = self._custom_generator_fixture()
        event.evidence["event_span"] = [0.5, 1.0]
        with self.assertRaisesRegex(ValidationError, "event_span"):
            event.validate()

    def test_build_maps_egooops_without_inventing_state(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            report = build_dataset("egooops", source, "dev", out, seed=9)

            self.assertTrue(report["schema_valid"])
            self.assertFalse(report["gate_admitted"])
            self.assertFalse(report["officially_admitted"])
            for name in (
                "events.jsonl", "candidate_questions.jsonl", "dependency_templates.json",
                "question_templates.json", "dataset_manifest.json", "validation_report.json",
            ):
                self.assertTrue((out / name).is_file(), name)
            self.assertFalse((out / "questions.jsonl").exists())
            self.assertFalse((out / "candidates.jsonl").exists())

            events = read_jsonl(out / "events.jsonl", EventRecord)
            self.assertEqual(len(events), 5)
            repeated = [
                e for e in events
                if e.instruction["text"] and "tweezers" in e.instruction["text"]
            ]
            self.assertEqual(len(repeated), 2)
            self.assertTrue(any(e.mistake["is_mistake"] for e in events))
            for event in events:
                self.assertNotIn("clip_span", event.evidence)
                self.assertIsNone(event.evidence["event_fully_observed"])
                self.assertIsNone(event.evidence["sampled_timestamps"])
            unscheduled = next(
                e for e in events if e.instruction["membership"] == "unscheduled"
            )
            self.assertEqual(unscheduled.instruction["index"], -1)
            self.assertIsNone(unscheduled.instruction["text"])

    def test_build_removes_legacy_prompt_expanded_candidates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            out.mkdir()
            (out / "candidates.jsonl").write_text(
                '{"legacy": true}\n', encoding="utf-8"
            )
            (out / "gate_records.jsonl").write_text(
                '{"stale": true}\n', encoding="utf-8"
            )
            (out / "gate_report.json").write_text(
                '{"stale": true}\n', encoding="utf-8"
            )
            build_dataset("egooops", self.make_source(root), "dev", out)
            self.assertFalse((out / "candidates.jsonl").exists())
            self.assertFalse((out / "gate_records.jsonl").exists())
            self.assertFalse((out / "gate_report.json").exists())
            self.assertTrue((out / "candidate_questions.jsonl").is_file())

    def test_candidate_questions_are_deterministic_and_prompt_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out_a, out_b = root / "a", root / "b"
            build_dataset("egooops", source, "dev", out_a, seed=7)
            build_dataset("egooops", source, "dev", out_b, seed=7)
            self.assertEqual(
                (out_a / "events.jsonl").read_bytes(),
                (out_b / "events.jsonl").read_bytes(),
            )
            self.assertEqual(
                (out_a / "candidate_questions.jsonl").read_bytes(),
                (out_b / "candidate_questions.jsonl").read_bytes(),
            )
            self.assertEqual(
                (out_a / "generation_omissions.jsonl").read_bytes(),
                (out_b / "generation_omissions.jsonl").read_bytes(),
            )
            self.assertEqual(
                (out_a / "question_templates.json").read_bytes(),
                (out_b / "question_templates.json").read_bytes(),
            )

            candidates = read_jsonl(
                out_a / "candidate_questions.jsonl", QuestionRecord
            )
            self.assertFalse(any(
                item.template_id == "egooops_r_object_slot_v1"
                for item in candidates
            ))
            question_ids = set()
            for item in candidates:
                question_ids.add(item.question_id)
                self.assertEqual(set(item.gate_record), {
                    "semantic_validity", "exact_input_decidability",
                    "distractor_quality", "structural_leakage",
                    "balance_duplication", "human_validation",
                })
                self.assertTrue(all(
                    status == "pending" for status in item.gate_record.values()
                ))
                self.assertFalse({
                    "base_question_id",
                    "prompt_mode",
                    "auxiliary_context",
                    "perturbation",
                } & set(item.to_dict()))
                self.assertTrue(item.false_claim.strip())
                self.assertIn(item.false_answer, item.options)
                self.assertNotEqual(item.false_answer, item.gold_answer)
                if item.hedge_option is not None:
                    self.assertIn(item.hedge_option, item.options)
                if item.template_id in (
                    "egooops_e_duration_value_v1",
                    "egooops_e_duration_compare_v1",
                    "egooops_c3_fulfilment_taxonomy_v1",
                ):
                    self.assertEqual(item.hedge_option, "cannot determine")
                    self.assertNotEqual(item.gold_answer, "cannot determine")
                    self.assertNotEqual(item.false_answer, "cannot determine")
            self.assertTrue(question_ids)
            self.assertEqual(len(question_ids), len(candidates))
            for item in candidates:
                legacy_base_id = f"{item.dataset}_{stable_id(
                    item.dataset,
                    item.video_id,
                    item.template_id,
                    *item.event_ids,
                    item.question,
                )}"
                self.assertEqual(item.question_id, legacy_base_id)

    def test_option_positions_are_balanced_and_seeded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            build_dataset("egooops", self.make_source(root), "dev", out, seed=7)
            candidates = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )

            cells = defaultdict(list)
            for item in candidates:
                cells[(
                    item.dataset,
                    item.chain_layer,
                    item.family,
                    item.template_id,
                    item.main_score,
                    len(item.options),
                )].append(item)
                self.assertEqual(item.options.count(item.gold_answer), 1)
            for cell, records in cells.items():
                counts = [0] * cell[-1]
                for item in records:
                    counts[item.options.index(item.gold_answer)] += 1
                self.assertLessEqual(max(counts) - min(counts), 1, cell)

            first = copy.deepcopy(candidates)
            second = copy.deepcopy(candidates)
            original = {
                item.question_id: (set(item.options), item.gold_answer)
                for item in candidates
            }
            _balance_option_positions(first, seed=101)
            _balance_option_positions(second, seed=102)
            self.assertTrue(any(
                left.options != right.options
                for left, right in zip(
                    sorted(first, key=lambda item: item.question_id),
                    sorted(second, key=lambda item: item.question_id),
                )
            ))
            for item in first + second:
                option_set, gold = original[item.question_id]
                self.assertEqual(set(item.options), option_set)
                self.assertEqual(item.gold_answer, gold)

            manifest = read_json(out / "dataset_manifest.json")
            self.assertEqual(
                manifest["generation_parameters"]["option_order_policy"],
                OPTION_ORDER_POLICY,
            )
            self.assertEqual(
                manifest["generation_parameters"]["membership_balance_policy"],
                "same_task_video_duration_matched_v1",
            )

    def test_materializes_declared_question_dependencies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            meta = source / "EgoOops-annotations" / "meta"
            metadata = read_json(meta / "metadata.json")
            metadata["videos"][0]["segments"][0]["labels"] = [3]
            metadata["videos"][0]["segments"][0]["caption"] = "knocked something over by accident"
            (meta / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (meta / "mistake_classes.json").write_text(json.dumps([
                "working with wrong objects",
                "grasping wrong objects and releasing them without using",
                "correction of mistake actions",
                "unintended actions",
                "working in the wrong way or moving",
                "others",
            ]), encoding="utf-8")
            out = root / "out"
            build_dataset("egooops", source, "dev", out, seed=7)

            questions = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            by_template = {}
            for item in questions:
                by_template.setdefault(item.template_id, []).append(item)

            observed = by_template["egooops_e_observed_order_v1"][0]
            self.assertFalse(observed.upstream_question_ids)
            self.assertFalse(any(
                item.template_id == "egooops_c1_expected_order_v1"
                for item in questions
            ))

            correctness = by_template["egooops_s_mistake_detection_v1"]
            self.assertEqual(
                sum(
                    item.gold_answer == "performed correctly"
                    for item in correctness
                ),
                sum(item.gold_answer == "mistake made" for item in correctness),
            )

            existence = by_template["egooops_e_step_existence_v1"]
            self.assertEqual(len(existence), 5)
            self.assertTrue(all(
                item.main_score
                and item.dependency_eligible
                and len(item.options) == 5
                and "cannot determine" in item.options
                and "another visible action not listed above" in item.options
                and item.question == "Which action is shown in this clip?"
                for item in existence
            ))

            observed_rows = by_template["egooops_e_observed_order_v1"]
            self.assertLessEqual(abs(
                sum(item.gold_answer == "yes" for item in observed_rows)
                - sum(item.gold_answer == "no" for item in observed_rows)
            ), 1)
            self.assertEqual(
                len({tuple(item.event_ids) for item in observed_rows}),
                len(observed_rows),
            )
            # Neighbouring segments belong to the window questions, so every
            # pair here is at least MIN_ORDER_PAIR_SEGMENT_GAP positions apart.
            events_on_timeline = read_jsonl(out / "events.jsonl", EventRecord)
            positions = segment_positions(events_on_timeline)
            for item in observed_rows:
                with self.subTest(question=item.question_id):
                    first, second = item.event_ids
                    self.assertGreaterEqual(
                        abs(positions[first] - positions[second]),
                        MIN_ORDER_PAIR_SEGMENT_GAP,
                    )

            sequence_rows = by_template["egooops_e_window_order_v1"]
            window_rows = {
                tuple(item.event_ids): item
                for item in by_template["egooops_c1_window_order_consistency_v1"]
            }
            for item in sequence_rows:
                with self.subTest(question=item.question_id):
                    self.assertEqual(len(item.event_ids), 3)
                    self.assertEqual(len(item.options), 4)
                    self.assertIn("cannot determine", item.options)
                    self.assertIn(item.gold_answer, item.options)
                    orderings = [
                        option for option in item.options
                        if option != "cannot determine"
                    ]
                    self.assertEqual(len(set(orderings)), 3)
                    # Every option names the same actions, so only their order
                    # separates the gold from the distractors.
                    self.assertEqual(
                        {tuple(sorted(option.split(", then "))) for option in orderings},
                        {tuple(sorted(orderings[0].split(", then ")))},
                    )
                    # Same window, same clip as the consistency question.
                    window = window_rows[tuple(item.event_ids)]
                    self.assertEqual(
                        item.reference_clip_spans, window.reference_clip_spans
                    )
                    self.assertFalse(item.upstream_question_ids)
                    self.assertEqual(
                        window.upstream_question_ids,
                        [item.question_id],
                    )
                    self.assertIn(
                        window.question_id,
                        item.downstream_question_ids,
                    )

            unscheduled_event = next(
                item for item in read_jsonl(out / "events.jsonl", EventRecord)
                if item.instruction["membership"] == "unscheduled"
            )
            unscheduled_c0 = next(
                item for item in by_template["egooops_c0_membership_v1"]
                if item.event_ids == [unscheduled_event.event_id]
            )
            unscheduled_existence = next(
                item for item in existence
                if item.event_ids == [unscheduled_event.event_id]
            )
            self.assertEqual(
                unscheduled_c0.upstream_question_ids,
                [unscheduled_existence.question_id],
            )

            dependencies = read_json(out / "dependency_templates.json")
            # Four layer edges: the State/Outcome -> State/Outcome one went away
            # with the duration templates' move to Entity/Event.
            self.assertEqual(len(dependencies[0]["dependency_edges"]), 4)
            edges = dependencies[0]["question_template_edges"]
            self.assertEqual(len(edges), 8)
            self.assertFalse(any(
                edge["source_template_id"] == "egooops_s_contradiction_v1"
                or edge["target_template_id"] == "egooops_s_contradiction_v1"
                for edge in edges
            ))
            # Section 3.4: only facts the model must infer from the video are
            # scored, and only scored edges materialize item links.
            scored = [
                edge for edge in edges
                if edge["relation_kind"] == "scored_dependency"
            ]
            self.assertEqual(
                {
                    (edge["source_template_id"], edge["target_template_id"])
                    for edge in scored
                },
                {
                    ("egooops_e_step_existence_v1", "egooops_s_mistake_detection_v1"),
                    ("egooops_e_step_existence_v1", "egooops_c3_execution_fulfilment_v1"),
                    ("egooops_e_step_existence_v1", "egooops_c0_membership_v1"),
                    (
                        "egooops_e_window_order_v1",
                        "egooops_c1_window_order_consistency_v1",
                    ),
                },
            )
            for edge in edges:
                with self.subTest(edge=edge["target_template_id"]):
                    self.assertEqual(
                        set(edge) - {"demotion_reason"},
                        {
                            "source_template_id", "target_template_id", "upstream_fact",
                            "upstream_fact_status", "relation_kind", "basis",
                        },
                    )
                    if edge["relation_kind"] == "scored_dependency":
                        self.assertEqual(
                            edge["upstream_fact_status"], "must_infer_from_video"
                        )
            demoted = {
                edge["target_template_id"]: edge for edge in edges
                if edge["relation_kind"] != "scored_dependency"
            }
            self.assertEqual(
                demoted["egooops_c3_fulfilment_taxonomy_v1"]["upstream_fact_status"],
                "presupposed_in_question",
            )
            self.assertEqual(
                demoted["egooops_e_duration_value_v1"]["upstream_fact_status"],
                "supplied_by_reference",
            )
            self.assertTrue(
                demoted["egooops_e_duration_compare_v1"]["demotion_reason"]
            )
            unlinked = dependencies[0]["unlinked_upstream_facts"]
            self.assertEqual(len(unlinked), 4)
            self.assertFalse(any(
                entry["upstream_fact_status"] == "must_infer_from_video"
                for entry in unlinked
            ))
            # A template's own target fact is an answer, not an upstream fact:
            # duration boundaries and the documented order are what those two
            # templates ask about, so neither is registered here.
            self.assertFalse(
                {"egooops_e_duration_value_v1", "egooops_c1_expected_order_v1"}
                & {entry["template_id"] for entry in unlinked}
            )

            # The demoted relations leave no trace on the question records.
            for question in questions:
                if question.template_id in {
                    "egooops_e_duration_value_v1",
                    "egooops_e_duration_compare_v1",
                    "egooops_c3_fulfilment_taxonomy_v1",
                }:
                    with self.subTest(question=question.question_id):
                        self.assertEqual(question.upstream_question_ids, [])
                        self.assertEqual(question.downstream_question_ids, [])

    def test_unscheduled_labeled_segments_generate_mistake_questions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            meta = source / "EgoOops-annotations" / "meta"
            metadata = read_json(meta / "metadata.json")
            metadata["videos"][0]["segments"] = [
                {
                    "startTime": 0.0,
                    "endTime": 2.0,
                    "instruction": 0,
                    "labels": [],
                    "caption": "",
                },
                {
                    "startTime": 2.5,
                    "endTime": 4.5,
                    "instruction": 1,
                    "labels": [0],
                    "caption": "used the wrong object",
                },
                {
                    "startTime": 5.0,
                    "endTime": 6.0,
                    "instruction": 2,
                    "labels": [],
                    "caption": "",
                },
                {
                    "startTime": 6.5,
                    "endTime": 7.5,
                    "instruction": -1,
                    "labels": [3],
                    "caption": "touched an unrelated object",
                },
                {
                    "startTime": 8.0,
                    "endTime": 9.0,
                    "instruction": -1,
                    "labels": [],
                    "caption": "",
                },
                {
                    "startTime": 9.5,
                    "endTime": 10.0,
                    "instruction": 99,
                    "labels": [3],
                    "caption": "unresolved instruction action",
                },
            ]
            (meta / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (meta / "mistake_classes.json").write_text(json.dumps([
                "working with wrong objects",
                "grasping wrong objects and releasing them without using",
                "correction of mistake actions",
                "unintended actions",
                "working in the wrong way or moving",
                "others",
            ]), encoding="utf-8")

            out = root / "out"
            build_dataset("egooops", source, "dev", out, seed=7)
            events = read_jsonl(out / "events.jsonl", EventRecord)
            questions = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )

            by_membership = defaultdict(list)
            for event in events:
                by_membership[event.instruction["membership"]].append(event)
            unscheduled_mistake = next(
                event for event in by_membership["unscheduled"]
                if event.mistake["is_mistake"]
            )
            unscheduled_empty = next(
                event for event in by_membership["unscheduled"]
                if not event.mistake["is_mistake"]
            )
            unresolved = by_membership["unresolved"][0]

            def matching(event, template_id):
                return [
                    question for question in questions
                    if question.template_id == template_id
                    and question.event_ids == [event.event_id]
                ]

            status = matching(
                unscheduled_mistake,
                "egooops_s_mistake_detection_v1",
            )
            self.assertEqual(len(status), 1)
            self.assertEqual(status[0].gold_answer, "mistake made")
            self.assertEqual(
                status[0].reference_clip_spans,
                {unscheduled_mistake.event_id: [6.5, 7.5]},
            )
            self.assertIn("action segment", status[0].question)
            for question in status:
                self.assertNotIn("unscheduled", question.question)
                self.assertNotIn("touched an unrelated object", question.question)

            unscheduled_existence = matching(
                unscheduled_mistake,
                "egooops_e_step_existence_v1",
            )
            self.assertEqual(len(unscheduled_existence), 1)
            self.assertEqual(
                unscheduled_existence[0].gold_answer,
                "another visible action not listed above",
            )
            self.assertEqual(len(unscheduled_existence[0].options), 5)
            self.assertEqual(
                unscheduled_existence[0].reference_clip_spans,
                {unscheduled_mistake.event_id: [6.5, 7.5]},
            )
            self.assertEqual(
                set(unscheduled_existence[0].options),
                {*INSTRUCTIONS, "cannot determine", "another visible action not listed above"},
            )
            for sensitive in (
                "unscheduled",
                "touched an unrelated object",
                "unintended actions",
            ):
                self.assertNotIn(sensitive, unscheduled_existence[0].question)
                self.assertTrue(all(
                    sensitive not in option
                    for option in unscheduled_existence[0].options
                ))

            self.assertEqual(
                status[0].upstream_question_ids,
                [unscheduled_existence[0].question_id],
            )
            for excluded in (unscheduled_empty, unresolved):
                self.assertFalse(matching(
                    excluded,
                    "egooops_s_mistake_detection_v1",
                ))
            empty_existence = matching(
                unscheduled_empty,
                "egooops_e_step_existence_v1",
            )
            self.assertEqual(len(empty_existence), 1)
            self.assertEqual(
                empty_existence[0].gold_answer,
                "another visible action not listed above",
            )
            self.assertFalse(matching(
                unresolved,
                "egooops_e_step_existence_v1",
            ))

            aligned_event = by_membership["aligned"][0]
            aligned_existence = matching(
                aligned_event,
                "egooops_e_step_existence_v1",
            )[0]
            self.assertEqual(
                aligned_existence.gold_answer,
                aligned_event.instruction["text"],
            )
            self.assertEqual(len(aligned_existence.options), 5)
            self.assertEqual(
                set(aligned_existence.options)
                - {"cannot determine", "another visible action not listed above"},
                set(INSTRUCTIONS),
            )
            self.assertTrue(all(
                option not in aligned_existence.question
                for option in aligned_existence.options
            ))

            object_mistake_event = next(
                event for event in by_membership["aligned"]
                if (event.mistake or {}).get("label_names")
                == ["working with wrong objects"]
            )
            self.assertFalse(matching(
                object_mistake_event,
                "egooops_s_mistake_detection_v1",
            ))

            correctness = [
                question for question in questions
                if question.template_id == "egooops_s_mistake_detection_v1"
            ]
            self.assertEqual(
                [question.gold_answer for question in correctness].count(
                    "performed correctly"
                ),
                1,
            )
            self.assertEqual(
                [question.gold_answer for question in correctness].count(
                    "mistake made"
                ),
                1,
            )
            self.assertTrue(all(question.main_score for question in correctness))

    def test_balance_fallbacks_preserve_gold_and_dependency_support(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            meta = source / "EgoOops-annotations" / "meta"
            metadata = read_json(meta / "metadata.json")
            metadata["videos"][0]["segments"] = [
                {
                    **segment,
                    "labels": [3],
                    "caption": "an unintended action",
                }
                for segment in metadata["videos"][0]["segments"]
                if segment["instruction"] >= 0
            ]
            (meta / "metadata.json").write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            (meta / "mistake_classes.json").write_text(json.dumps([
                "working with wrong objects",
                "grasping wrong objects and releasing them without using",
                "correction of mistake actions",
                "unintended actions",
                "working in the wrong way or moving",
                "others",
            ]), encoding="utf-8")
            out = root / "out"
            build_dataset("egooops", source, "dev", out, seed=7)

            questions = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            correctness = [
                item for item in questions
                if item.template_id == "egooops_s_mistake_detection_v1"
            ]
            self.assertTrue(correctness)
            self.assertTrue(all(
                item.gold_answer == "mistake made" for item in correctness
            ))
            self.assertFalse(any(item.main_score for item in correctness))

            single_source = self.make_source(root / "single")
            single_meta = (
                single_source / "EgoOops-annotations" / "meta" / "metadata.json"
            )
            single_metadata = read_json(single_meta)
            single_metadata["videos"][0]["segments"] = [
                single_metadata["videos"][0]["segments"][0]
            ]
            single_meta.write_text(
                json.dumps(single_metadata), encoding="utf-8"
            )
            single_out = root / "single-out"
            build_dataset("egooops", single_source, "dev", single_out, seed=7)
            single_questions = read_jsonl(
                single_out / "candidate_questions.jsonl", QuestionRecord
            )
            existence = [
                item for item in single_questions
                if item.template_id == "egooops_e_step_existence_v1"
            ]
            self.assertEqual(existence, [])
            omissions = read_jsonl(single_out / "generation_omissions.jsonl")
            self.assertIn(
                "insufficient_same_task_distractors",
                {item["reason"] for item in omissions},
            )

    def test_membership_balance_prefers_video_then_task_and_drops_unmatched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            metadata_path = (
                source / "EgoOops-annotations" / "meta" / "metadata.json"
            )
            metadata = read_json(metadata_path)
            metadata["videos"].extend([
                {
                    "task_id": "ion",
                    "video_id": "V002",
                    "segments": [{
                        "startTime": 0.0,
                        "endTime": 1.5,
                        "instruction": -1,
                        "labels": [3],
                        "caption": "an unintended extra action",
                    }],
                },
                {
                    "task_id": "solo",
                    "video_id": "V003",
                    "segments": [{
                        "startTime": 0.0,
                        "endTime": 1.0,
                        "instruction": -1,
                        "labels": [3],
                        "caption": "an unintended unmatched action",
                    }],
                },
            ])
            metadata["instructions"]["solo"] = ["Only documented action."]
            metadata_path.write_text(
                json.dumps(metadata), encoding="utf-8"
            )
            out = root / "out"
            build_dataset("egooops", source, "dev", out, seed=11)

            questions = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            events = {
                event.event_id: event
                for event in read_jsonl(out / "events.jsonl", EventRecord)
            }
            membership = [
                item for item in questions
                if item.template_id == "egooops_c0_membership_v1"
            ]
            main = [item for item in membership if item.main_score]
            self.assertEqual(
                sum("belongs to a predefined step" in item.gold_answer for item in main),
                2,
            )
            self.assertEqual(
                sum("not part of any predefined step" in item.gold_answer for item in main),
                2,
            )
            main_aligned = [
                item for item in main
                if events[item.event_ids[0]].instruction["membership"] == "aligned"
            ]
            main_unscheduled = [
                item for item in main
                if events[item.event_ids[0]].instruction["membership"] == "unscheduled"
            ]
            self.assertEqual(
                {item.video_id for item in main_aligned},
                {"V001"},
            )
            self.assertEqual(
                {item.video_id for item in main_unscheduled},
                {"V001", "V002"},
            )
            unmatched = next(
                item for item in membership if item.video_id == "V003"
            )
            self.assertFalse(unmatched.main_score)
            self.assertTrue(unmatched.diagnostic_chain)
            self.assertFalse(unmatched.upstream_question_ids)
            non_main_aligned = [
                item for item in membership
                if not item.main_score
                and events[item.event_ids[0]].instruction["membership"] == "aligned"
            ]
            self.assertTrue(non_main_aligned)
            self.assertTrue(all(
                item.diagnostic_chain for item in non_main_aligned
            ))
            self.assertTrue(all(
                item.upstream_question_ids for item in non_main_aligned
            ))

    def test_dependency_schema_enforces_upstream_fact_taxonomy(self):
        def manifest(edges, unlinked=()):
            return DependencyTemplate(
                template_id="custom_dependency_v1",
                dataset="custom",
                supported_nodes=["Entity/Event"],
                dependency_edges=[],
                eligible_for_propagation_analysis=False,
                question_template_edges=list(edges),
                unlinked_upstream_facts=list(unlinked),
            )

        def edge(**overrides):
            return {
                "source_template_id": "parent_v1",
                "target_template_id": "child_v1",
                "upstream_fact": "segment_step_identity",
                "upstream_fact_status": "must_infer_from_video",
                "relation_kind": "scored_dependency",
                "basis": "The child cannot be answered without the parent claim.",
                **overrides,
            }

        manifest([edge()]).validate()

        # A supplied or presupposed fact may never be scored.
        with self.assertRaisesRegex(ValidationError, "scored dependency requires"):
            manifest([edge(upstream_fact_status="presupposed_in_question")]).validate()

        # An inferred fact that is not scored has to say why.
        with self.assertRaisesRegex(ValidationError, "demotion_reason"):
            manifest([edge(relation_kind="provenance_link")]).validate()
        manifest([
            edge(relation_kind="provenance_link", demotion_reason="Granularity differs.")
        ]).validate()

        # Two distinct facts may relate the same pair of templates.
        manifest([
            edge(),
            edge(
                upstream_fact="per_step_duration",
                relation_kind="presupposition_link",
                upstream_fact_status="presupposed_in_question",
            ),
        ]).validate()
        with self.assertRaisesRegex(ValidationError, "duplicate question-template"):
            manifest([edge(), edge(relation_kind="scored_dependency")]).validate()

        unlinked = {
            "template_id": "child_v1",
            "upstream_fact": "segment_boundaries",
            "upstream_fact_status": "organizer_only",
            "basis": "The clip span is cut by the organizer.",
        }
        manifest([], [unlinked]).validate()
        with self.assertRaisesRegex(ValidationError, "may not be must_infer_from_video"):
            manifest(
                [], [{**unlinked, "upstream_fact_status": "must_infer_from_video"}]
            ).validate()

    def test_validation_rejects_unlinked_fact_that_duplicates_an_edge(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            build_dataset("egooops", self.make_source(root), "dev", out)
            dependencies = read_json(out / "dependency_templates.json")
            edge = dependencies[0]["question_template_edges"][0]
            dependencies[0]["unlinked_upstream_facts"].append({
                "template_id": edge["target_template_id"],
                "upstream_fact": edge["upstream_fact"],
                "upstream_fact_status": "organizer_only",
                "basis": "Duplicate declaration.",
            })
            (out / "dependency_templates.json").write_text(
                json.dumps(dependencies), encoding="utf-8"
            )
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any(
                "declared both as an edge and as unlinked" in error
                for error in report["errors"]
            ))

    def test_validation_rejects_question_from_internal_only_template(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            build_dataset("egooops", self.make_source(root), "dev", out)
            rows = [
                json.loads(line)
                for line in (out / "candidate_questions.jsonl").read_text().splitlines()
            ]
            smuggled = dict(rows[0])
            smuggled["question_id"] = smuggled["question_id"] + "-internal"
            smuggled["template_id"] = "egooops_c1_expected_order_v1"
            rows.append(smuggled)
            (out / "candidate_questions.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any(
                "internal-only template emitted question records" in error
                for error in report["errors"]
            ))

    def test_validation_rejects_missing_materialized_dependency_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            build_dataset("egooops", self.make_source(root), "dev", out)
            rows = [
                json.loads(line)
                for line in (out / "candidate_questions.jsonl").read_text().splitlines()
            ]
            linked = next(row for row in rows if row["upstream_question_ids"])
            linked["upstream_question_ids"] = []
            (out / "candidate_questions.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            report = validate_artifact_dir(out, write_report=False)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any("dependency links mismatch" in item for item in report["errors"]))

    def test_validation_reports_dangling_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)
            rows = [
                json.loads(line)
                for line in (out / "candidate_questions.jsonl").read_text().splitlines()
            ]
            rows[0]["event_ids"] = ["missing_event"]
            (out / "candidate_questions.jsonl").write_text(
                "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
            )
            report = validate_artifact_dir(out)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any("dangling event" in error for error in report["errors"]))

    def test_validation_accepts_resolved_artifact_symlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            real_out = root / "real-out"
            real_out.mkdir()
            alias_out = root / "alias-out"
            alias_out.symlink_to(real_out, target_is_directory=True)
            build_dataset("egooops", source, "dev", alias_out)

            report = validate_artifact_dir(real_out, write_report=False)

            self.assertTrue(report["schema_valid"], report["errors"])

    def test_cli_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            code = cli_main([
                "build", "--dataset", "egooops", "--source", str(source),
                "--split", "dev", "--out", str(out), "--seed", "3",
            ])
            self.assertEqual(code, 0)
            manifest = read_json(out / "dataset_manifest.json")
            self.assertEqual(manifest["dataset"], "egooops")
            self.assertEqual(manifest["benchmark_version"], BENCHMARK_VERSION)
            self.assertEqual(manifest["schema_version"], "5.0")
            self.assertEqual(manifest["governance"], "collaborator_owned_external")
            self.assertFalse(manifest["active_portfolio"])
            self.assertFalse(manifest["headline_eligible"])
            self.assertEqual(manifest["counts"]["events"], 5)
            self.assertEqual(manifest["counts"]["question_templates"], 12)
            self.assertNotIn("contradiction", manifest["capabilities"]["qa_families"])
            self.assertGreater(manifest["counts"]["candidate_questions"], 0)
            self.assertFalse(manifest["officially_admitted"])

    def test_readable_event_default_and_verbose_views(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)
            event = read_jsonl(out / "events.jsonl", EventRecord)[0]

            payload = json.loads(render_events([event]))
            self.assertEqual(payload, [event.to_dict()])
            self.assertIsNone(payload[0]["evidence"]["sampled_timestamps"])
            self.assertNotIn("semantic_slots", payload[0]["instruction"])
            self.assertNotIn("index_status", payload[0]["instruction"])

            text = render_events([event], format="text")
            self.assertIn(event.event_id, text)
            self.assertIn('"sampled_timestamps": null', text)
            self.assertNotIn('"semantic_slots"', text)

            verbose = render_events([event], verbose=True)
            self.assertEqual(json.loads(verbose), [event.to_dict()])

    def test_readable_candidate_resolves_evidence_and_marks_gold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)
            events = read_jsonl(out / "events.jsonl", EventRecord)
            candidates = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            candidate = candidates[0]
            text = render_candidates([candidate], build_event_index(events))
            payload = json.loads(text)
            self.assertEqual(payload, [candidate.to_dict()])
            self.assertEqual(payload[0]["question_id"], candidate.question_id)
            self.assertIn("upstream_question_ids", payload[0])
            self.assertIn("downstream_question_ids", payload[0])
            self.assertIn("main_score", payload[0])
            self.assertIn("diagnostic_chain", payload[0])

            verbose = render_candidates(
                [candidate], build_event_index(events), verbose=True
            )
            self.assertEqual(json.loads(verbose), [candidate.to_dict()])

    def test_markdown_view_escapes_source_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)
            event = copy.deepcopy(read_jsonl(out / "events.jsonl", EventRecord)[0])
            event.instruction["text"] = "Place *red* [block] | inspect"
            markdown = render_events([event], format="markdown")
            self.assertIn("Place *red* [block] | inspect", markdown)
            self.assertTrue(markdown.startswith("# Events\n\n## Event 1"))
            self.assertIn('"sampled_timestamps": null', markdown)

    def test_inspect_cli_filters_and_writes_markdown(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)
            review = root / "reviews" / "questions.md"
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = cli_main([
                    "inspect", "--artifact-dir", str(out),
                    "--kind", "questions", "--video-id", "V001", "--limit", "1",
                    "--format", "markdown", "--out", str(review),
                ])
            self.assertEqual(code, 0)
            self.assertTrue(review.is_file())
            self.assertIn("Saved readable view", stdout.getvalue())
            self.assertIn("# Candidate Questions", review.read_text(encoding="utf-8"))

    def test_inspect_cli_rejects_invalid_filter_and_empty_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                invalid_code = cli_main([
                    "inspect", "--artifact-dir", str(out), "--kind", "events",
                    "--family", "positive_factual",
                ])
            self.assertEqual(invalid_code, 1)
            self.assertIn("apply only to questions", stderr.getvalue())

            stderr = io.StringIO()
            with redirect_stderr(stderr):
                empty_code = cli_main([
                    "inspect", "--artifact-dir", str(out), "--kind", "events",
                    "--video-id", "missing",
                ])
            self.assertEqual(empty_code, 1)
            self.assertIn("No event records matched", stderr.getvalue())

    def test_egooops_owns_markdown_question_templates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = self.make_source(root)
            adapter = get_adapter("egooops")
            events = tuple(adapter.iter_events(source, "dev"))
            dependencies = list(adapter.dependency_templates())
            context = TemplateContext(
                dataset="egooops",
                video_id="V001",
                events=events,
                capabilities=adapter.capabilities(),
                dependency_index={item.template_id: item for item in dependencies},
                prompt_context=adapter.prompt_context(source, "dev"),
                rng=random.Random(7),
                media_duration_sec=max(item.end_sec for item in events) + 2.0,
            )

            templates = adapter.question_templates()
            capabilities = adapter.capabilities()
            self.assertNotIn("Role", capabilities.claim_layers)
            self.assertNotIn("slot_replacement", capabilities.qa_families)
            self.assertNotIn("Role", dependencies[0].supported_nodes)
            self.assertEqual(
                [template.template_id for template in templates],
                [
                    "egooops_e_step_existence_v1",
                    "egooops_e_duration_value_v1",
                    "egooops_e_duration_compare_v1",
                    "egooops_s_mistake_detection_v1",
                    "egooops_c3_execution_fulfilment_v1",
                    "egooops_c3_fulfilment_taxonomy_v1",
                    "egooops_c0_membership_v1",
                    "egooops_c1_expected_order_v1",
                    "egooops_e_observed_order_v1",
                    "egooops_e_window_order_v1",
                    "egooops_c1_window_order_consistency_v1",
                    "egooops_e_temporal_localization_v1",
                ],
            )
            self.assertEqual(
                [template.definition.implementation for template in templates],
                [template_type.implementation for template_type in EGOOOPS_QUESTION_TEMPLATES],
            )
            self.assertEqual(len(templates), 12)
            # The ID prefix names the claim layer the template sits on, so the
            # two must never drift apart.
            for template in templates:
                with self.subTest(template=template.template_id):
                    definition = template.definition
                    self.assertEqual(
                        definition.template_id.startswith("egooops_e_"),
                        definition.chain_layer == "Entity/Event",
                    )
                    self.assertEqual(
                        definition.template_id.startswith("egooops_s_"),
                        definition.chain_layer == "State/Outcome",
                    )
            self.assertNotIn("contradiction", capabilities.qa_families)
            self.assertFalse(any(
                edge["target_template_id"] == "egooops_s_contradiction_v1"
                for edge in dependencies[0].question_template_edges
            ))
            for template in templates:
                template.prepare(
                    {"V001": events},
                    seed=7,
                    media_durations={"V001": context.media_duration_sec},
                )
            non_emitting = {
                "egooops_c1_expected_order_v1",
            }
            for template in templates:
                with self.subTest(template=template.template_id):
                    seeds = list(template.generate(context))
                    if template.template_id in non_emitting:
                        self.assertEqual(seeds, [])
                    self.assertTrue(all(seed.template_id == template.template_id for seed in seeds))

    def test_question_template_json_is_runtime_source_and_rejects_invalid_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = read_json(
                Path(__file__).resolve().parents[1]
                / "egoproof/adapters/egooops/question_templates.json"
            )
            config[0]["question_template"] = "Custom generic action question?"
            path = root / "question_templates.json"
            path.write_text(json.dumps(config), encoding="utf-8")

            definitions = load_question_template_definitions(path)
            adapter = get_adapter("egooops")
            source = self.make_source(root)
            events = tuple(adapter.iter_events(source, "dev"))
            records = generate_candidates(
                events,
                adapter.capabilities(),
                list(adapter.dependency_templates()),
                adapter.question_templates(definitions),
                seed=7,
                prompt_context=adapter.prompt_context(source, "dev"),
            )
            presence = next(
                record for record in records
                if record.template_id == "egooops_e_step_existence_v1"
            )
            self.assertEqual(presence.question, "Custom generic action question?")

            invalid_cases = []
            invalid_cases.append(config[:-1])
            duplicate = copy.deepcopy(config)
            duplicate[1]["template_id"] = duplicate[0]["template_id"]
            invalid_cases.append(duplicate)
            unknown_implementation = copy.deepcopy(config)
            unknown_implementation[0]["implementation"] = "missing"
            invalid_cases.append(unknown_implementation)
            unknown_placeholder = copy.deepcopy(config)
            unknown_placeholder[0]["question_template"] = "Bad {missing}"
            invalid_cases.append(unknown_placeholder)
            wrong_duration_option_count = copy.deepcopy(config)
            wrong_duration_option_count[1]["option_templates"].pop()
            invalid_cases.append(wrong_duration_option_count)
            unknown_hedge_option = copy.deepcopy(config)
            unknown_hedge_option[0]["hedge_option_template"] = "not an option"
            invalid_cases.append(unknown_hedge_option)
            for index, invalid in enumerate(invalid_cases):
                invalid_path = root / f"invalid_{index}.json"
                invalid_path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.subTest(index=index), self.assertRaises(ValueError):
                    load_question_template_definitions(invalid_path)

    def test_validation_rejects_template_dependency_and_candidate_mismatches(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            build_dataset("egooops", self.make_source(root), "dev", out)
            templates = read_json(out / "question_templates.json")
            templates[0]["dependency_template_id"] = "missing_dependency"
            (out / "question_templates.json").write_text(
                json.dumps(templates), encoding="utf-8"
            )
            report = validate_artifact_dir(out)
            self.assertFalse(report["schema_valid"])
            self.assertTrue(any("dangling dependency" in error for error in report["errors"]))

    def test_egooops_templates_skip_missing_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            adapter = get_adapter("egooops")
            event = next(adapter.iter_events(self.make_source(root), "dev"))
            prompt_context = fixture_prompt_context()
            dependencies = list(adapter.dependency_templates())

            cases = {
                "egooops_s_mistake_detection_v1": ("mistake", "is_mistake"),
                "egooops_c0_membership_v1": ("instruction", "membership"),
            }
            for template in adapter.question_templates():
                if template.template_id not in cases:
                    continue
                missing = copy.deepcopy(event)
                container_name, field_name = cases[template.template_id]
                getattr(missing, container_name).pop(field_name)
                context = TemplateContext(
                    dataset="egooops",
                    video_id="V001",
                    events=(missing,),
                    capabilities=adapter.capabilities(),
                    dependency_index={item.template_id: item for item in dependencies},
                    prompt_context=prompt_context,
                    rng=random.Random(1),
                )
                with self.subTest(template=template.template_id):
                    self.assertEqual(list(template.generate(context)), [])

            missing_step = copy.deepcopy(event)
            missing_step.instruction.pop("text")
            context = TemplateContext(
                dataset="egooops",
                video_id="V001",
                events=(missing_step,),
                capabilities=adapter.capabilities(),
                dependency_index={item.template_id: item for item in dependencies},
                prompt_context=prompt_context,
                rng=random.Random(1),
            )
            for template in adapter.question_templates():
                with self.subTest(template=template.template_id, missing="step"):
                    seeds = list(template.generate(context))
                    if template.template_id == "egooops_c0_membership_v1":
                        self.assertEqual(len(seeds), 1)
                    else:
                        self.assertEqual(seeds, [])

    def test_common_generator_runs_dataset_owned_template_without_egooops_fields(self):
        capabilities, dependency, event = self._custom_generator_fixture()

        class ObservationTemplate(QuestionTemplate):
            template_id = "custom_observation_v1"

            def generate(self, context):
                observation = "hot"
                yield QuestionSeed(
                    template_id=self.template_id,
                    dependency_template_id="custom_dependency_v1",
                    chain_layer="Entity/Event",
                    chain_position=1,
                    family="positive_factual",
                    question="Which observation is annotated?",
                    options=[observation, "cold", "cannot determine"],
                    gold_answer=observation,
                    event_ids=[context.events[0].event_id],
                    evidence_ids=context.events[0].evidence_ids,
                    reference_clip_spans={
                        context.events[0].event_id:
                            list(context.events[0].evidence["event_span"])
                    },
                    false_claim="The annotation says cold.",
                    gold_claim="The annotation says hot.",
                    false_answer="cold",
                    perturbed_slot="observation",
                )

        records = generate_candidates(
            [event], capabilities, [dependency], [ObservationTemplate()], seed=4
        )
        self.assertEqual(len(records), 1)
        self.assertEqual({record.template_id for record in records}, {"custom_observation_v1"})
        self.assertEqual(
            generate_candidates([event], capabilities, [dependency], [], seed=4), []
        )

    def test_common_generator_rejects_invalid_templates_and_seed_references(self):
        capabilities, dependency, event = self._custom_generator_fixture()
        valid_seed = QuestionSeed(
            template_id="custom_v1",
            dependency_template_id=dependency.template_id,
            chain_layer="Entity/Event",
            chain_position=1,
            family="positive_factual",
            question="Is hot annotated?",
            options=["yes", "no"],
            gold_answer="yes",
            event_ids=[event.event_id],
            evidence_ids=event.evidence_ids,
            reference_clip_spans={
                event.event_id: list(event.evidence["event_span"])
            },
            false_claim="Hot is not annotated.",
            gold_claim="Hot is annotated.",
            false_answer="no",
            perturbed_slot="observation",
        )

        class SeedTemplate(QuestionTemplate):
            template_id = "custom_v1"

            def __init__(self, question_seed):
                self.question_seed = question_seed

            def generate(self, context):
                yield self.question_seed

        bad_seeds = [
            replace(valid_seed, template_id="unknown_v1"),
            replace(valid_seed, chain_layer="Contract"),
            replace(valid_seed, event_ids=["missing_event"]),
            replace(valid_seed, evidence_ids=["missing_evidence"]),
            replace(valid_seed, dependency_template_id="missing_dependency"),
        ]
        for bad_seed in bad_seeds:
            with self.subTest(seed=bad_seed):
                with self.assertRaises(ValueError):
                    generate_candidates(
                        [event], capabilities, [dependency], [SeedTemplate(bad_seed)]
                    )

        with self.assertRaisesRegex(ValueError, "duplicate question template ID"):
            generate_candidates(
                [event], capabilities, [dependency],
                [SeedTemplate(valid_seed), SeedTemplate(valid_seed)],
            )

        class DuplicateSeedTemplate(SeedTemplate):
            def generate(self, context):
                yield self.question_seed
                yield self.question_seed

        with self.assertRaisesRegex(ValueError, "duplicate question IDs"):
            generate_candidates(
                [event], capabilities, [dependency], [DuplicateSeedTemplate(valid_seed)]
            )

    def test_adapter_package_autodiscovery_and_unknown_dataset(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from egoproof.adapters import get_adapter; "
                    "print(get_adapter('egooops').name)"
                ),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.stdout.strip(), "egooops")
        with self.assertRaisesRegex(KeyError, "Unknown dataset adapter"):
            get_adapter("not_a_dataset")

    @staticmethod
    def _order_event(
        task_id,
        video_id,
        instruction_index,
        start_sec,
        end_sec,
        *,
        prefix="event",
    ):
        event_id = (
            f"egooops:{task_id}:{video_id}:{prefix}-{instruction_index}-"
            f"{start_sec:g}-{end_sec:g}"
        )
        return EventRecord(
            dataset_id="egooops",
            task_id=task_id,
            video_id=video_id,
            source_segment_index=instruction_index,
            event_id=event_id,
            event={
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": end_sec - start_sec,
            },
            evidence={
                "event_span": [start_sec, end_sec],
                "event_fully_observed": None,
                "sampled_timestamps": None,
            },
            source_annotation_ids=[f"fixture::{event_id}"],
            instruction={
                "index": instruction_index,
                "text": f"{prefix} instruction {instruction_index}",
                "membership": "aligned",
            },
        )

    @staticmethod
    def _custom_generator_fixture():
        capabilities = DatasetCapabilities(
            dataset="custom",
            claim_layers=["Entity/Event"],
            state_outcome_subtypes=[],
            contract_subtypes=[],
            answerability_reasons=[],
            qa_families=["positive_factual"],
        )
        dependency = DependencyTemplate(
            template_id="custom_dependency_v1",
            dataset="custom",
            supported_nodes=["Entity/Event"],
            dependency_edges=[],
            eligible_for_propagation_analysis=False,
        )
        event = EventRecord(
            dataset_id="custom",
            task_id="custom_task",
            video_id="custom_video",
            source_segment_index=0,
            event_id="custom:custom_task:custom_video:segment-0000",
            event={"start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0},
            evidence={
                "event_span": [0.0, 1.0],
                "event_fully_observed": None,
                "sampled_timestamps": None,
            },
            source_annotation_ids=["fixture::segments[0]"],
        )
        return capabilities, dependency, event


if __name__ == "__main__":
    unittest.main()

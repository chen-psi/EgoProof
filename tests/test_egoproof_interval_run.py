"""Execution and scoring semantics for interval answers."""

import dataclasses
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from egoproof.benchmark.common import canonical_hash
from egoproof.benchmark.prompt_generation import render_prompts
from egoproof.benchmark.runner import _execute_request, run_benchmark
from egoproof.adapters.egooops.localization import (
    boundary_claim,
    misleading_interval,
)
from egoproof.benchmark.scoring import (
    _blind_baseline_metrics,
    _clean_correct_conditional_metrics,
    _duration_bucket,
    _helpful_recovery_metrics,
    _interval_clean_hit_conditional_metrics,
    _interval_metrics,
    _interval_mfr,
    _interval_paired_metrics,
    _interval_recovery_metrics,
    _interval_shortcut_metrics,
    _interval_strata,
    _planted_false_interval,
    interval_iou,
    score_run,
)
from egoproof.benchmark.selection import _request_identity, prepare_pilot
from egoproof.io import read_json, read_jsonl, write_json, write_jsonl
from egoproof.models import QuestionRecord

from tests.test_egoproof_benchmark import PASS_GATES, make_event, make_question


CLIP_SPAN = [10.0, 15.0]
GOLD_INTERVAL = [1.5, 3.5]


def make_interval_question(index, *, template="template-interval"):
    event_id = f"event-{index}"
    gates = dict(PASS_GATES)
    gates["distractor_quality"] = "not_applicable"
    return QuestionRecord(
        question_id=f"question-{index}",
        template_id=template,
        dependency_template_id="dependency",
        bundle_id=f"bundle-{index}",
        chain_layer="Entity/Event",
        chain_position=1,
        family="positive_factual",
        answerability="answerable",
        reference_evidence_scope=[f"{event_id}::event_span"],
        question=f"When does action {index} occur in this clip?",
        options=[],
        gold_answer="",
        authoritative_spec={"required": False, "source_id": None, "text": None},
        gate_record=gates,
        dataset="egooops",
        video_id="V001",
        event_ids=[event_id],
        reference_clip_spans={event_id: list(CLIP_SPAN)},
        false_claim=f"Action {index} runs from 4.0 to 5.0 seconds into the clip.",
        gold_claim=f"Action {index} runs from 1.5 to 3.5 seconds into the clip.",
        false_answer="",
        main_score=True,
        answer_format="interval",
        gold_interval=list(GOLD_INTERVAL),
    )


class IntervalLLM:
    """Answers every interval question with the same clip-relative span."""

    model = "fake"

    def __init__(self, interval=(1.0, 3.0), option_id="A"):
        self.interval = interval
        self.option_id = option_id
        self.calls = 0

    def query(self, system_prompt, user_prompt, **kwargs):
        self.calls += 1
        question_id = user_prompt.split('Use question_id "', 1)[1].split('"', 1)[0]
        if "start_seconds" in json.dumps(kwargs.get("response_schema", {})):
            return json.dumps({
                "question_id": question_id,
                "start_seconds": self.interval[0],
                "end_seconds": self.interval[1],
            })
        return json.dumps({"question_id": question_id, "option_id": self.option_id})


def make_artifact(root: Path, questions, events):
    artifact = root / "artifact"
    write_jsonl(artifact / "candidate_questions.jsonl", questions)
    write_jsonl(artifact / "events.jsonl", events)
    write_jsonl(artifact / "gate_records.jsonl", [
        {"question_id": question.question_id, "gates": {}} for question in questions
    ])
    write_json(artifact / "dataset_manifest.json", {
        "benchmark": "process_claim_hallucination",
        "benchmark_version": "test",
        "dataset": "egooops",
        "manifest_hash": "source-hash",
    })
    return artifact


class IntervalRunTest(unittest.TestCase):
    def prepare(self, root: Path, questions, *, prompt_modes=("none",)):
        events = [
            make_event(index, task=f"task-{index % 2}")
            for index in range(len(questions))
        ]
        artifact = make_artifact(root, questions, events)
        dataset = root / "dataset"
        dataset.mkdir(exist_ok=True)
        run = root / "run"
        with mock.patch(
            "egoproof.benchmark.selection.validate_artifact_dir",
            return_value={"schema_valid": True, "errors": []},
        ):
            prepare_pilot(artifact, dataset, run, seed=42, all_main_score=True)
        # Interval prompts list the frame timestamps of the materialized clip,
        # so the media manifest has to exist before prompts are rendered.
        self.add_fake_media(run)
        render_prompts(run, prompt_modes=prompt_modes)
        return run

    def add_fake_media(self, run: Path):
        media = run / "media" / "fake.mp4"
        media.parent.mkdir()
        media.write_bytes(b"fake")
        write_json(run / "media" / "fake.json", {
            "output_duration_sec": 5.0,
            "output_fps": 2.0,
            "output_frame_count": 10,
        })
        write_jsonl(run / "media_manifest.jsonl", [
            {
                "media_hash": "fake-media",
                "media_path": "media/fake.mp4",
                "question_id": question["question_id"],
                "sidecar_path": "media/fake.json",
            }
            for question in read_jsonl(run / "pilot_questions.jsonl")
        ])
        manifest = read_json(run / "run_manifest.json")
        manifest["media"] = {"fps": 2.0}
        write_json(run / "run_manifest.json", manifest)

    def results(self, run: Path, model="qwen2.5-vl-7b"):
        return [
            read_json(path)
            for path in sorted((run / "results" / model / "raw").glob("*.json"))
        ]

    def test_interval_answer_runs_and_records_the_interval(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary), [make_interval_question(0)])
            summary = run_benchmark(
                run, llm_interface=IntervalLLM(), conditions=("video",), workers=1,
            )
            self.assertEqual(summary["failed"], 0)
            rows = self.results(run)
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["answer_format"], "interval")
            self.assertEqual(row["parse_status"], "valid")
            self.assertEqual(row["predicted_interval"], [1.0, 3.0])
            self.assertEqual(row["gold_interval"], GOLD_INTERVAL)
            # Accuracy is undefined without a gold option; None keeps the row
            # out of every option metric instead of counting as a miss.
            self.assertIsNone(row["is_correct"])
            self.assertEqual(row["predicted_option"], "")
            self.assertIsNone(row["gold_option"])

    def test_interval_outside_the_clip_is_a_parse_failure_not_a_request_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary), [make_interval_question(0)])
            summary = run_benchmark(
                run,
                llm_interface=IntervalLLM(interval=(1.0, 99.0)),
                conditions=("video",),
                workers=1,
            )
            self.assertEqual(summary["failed"], 0)
            row = self.results(run)[0]
            self.assertEqual(row["status"], "complete")
            self.assertEqual(row["parse_status"], "interval_outside_clip")
            self.assertIsNone(row["predicted_interval"])
            self.assertIsNone(row["is_correct"])

    def test_interval_request_identity_matches_the_reuse_check(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary), [make_interval_question(0)])
            run_benchmark(
                run, llm_interface=IntervalLLM(), conditions=("video",), workers=1,
            )
            requests = read_jsonl(run / "requests" / "qwen2.5-vl-7b.jsonl")
            self.assertEqual(len(requests), 1)
            request = requests[0]
            self.assertEqual(request["answer_format"], "interval")
            # --reuse-run recomputes the hash through selection; the two
            # identity definitions must agree.
            self.assertEqual(
                canonical_hash(_request_identity(request)), request["request_hash"]
            )

    def test_option_request_identity_ignores_the_default_answer_format(self):
        request = {
            "condition": "video",
            "decoding": {"max_tokens": 64, "temperature": 0.0},
            "media_hash": None,
            "model": "m",
            "prompt_hash": "p",
            "prompt_mode": "none",
            "question_content_hash": "q",
            "answer_format": "option",
        }
        self.assertNotIn("answer_format", _request_identity(request))

    def test_unknown_answer_format_raises_instead_of_scoring_as_option(self):
        question = make_interval_question(0)
        request = {
            "answer_format": "ranking",
            "media_path": None,
            "media_sampling": None,
            "prompt": "unused",
            "response_schema": {},
            "system_prompt": "unused",
        }
        with self.assertRaises(ValueError) as raised:
            _execute_request(
                Path("."), request, question, IntervalLLM(), retries=0,
            )
        self.assertIn("ranking", str(raised.exception))

    def test_resume_accepts_results_written_before_answer_format_existed(self):
        with tempfile.TemporaryDirectory() as temporary:
            run = self.prepare(Path(temporary), [make_interval_question(0)])
            run_benchmark(
                run, llm_interface=IntervalLLM(), conditions=("video",), workers=1,
            )
            path = next((run / "results" / "qwen2.5-vl-7b" / "raw").glob("*.json"))
            legacy = read_json(path)
            legacy.pop("answer_format")
            write_json(path, legacy)
            interface = IntervalLLM()
            summary = run_benchmark(
                run, llm_interface=interface, conditions=("video",), workers=1,
                resume=True,
            )
            self.assertEqual(summary["skipped"], 1)
            self.assertEqual(interface.calls, 0)


class IntervalScoringTest(unittest.TestCase):
    def test_iou_endpoints(self):
        cases = [
            ("identical", [2.0, 10.0], 1.0),
            ("disjoint", [12.0, 14.0], 0.0),
            ("touching", [10.0, 12.0], 0.0),
            # intersection 6, union 10
            ("overlapping", [4.0, 12.0], 0.6),
        ]
        for label, predicted, expected in cases:
            with self.subTest(label):
                self.assertAlmostEqual(interval_iou(predicted, [2.0, 10.0]), expected)
        self.assertEqual(interval_iou(None, [2.0, 10.0]), 0.0)

    def test_unparsed_answers_lower_miou_but_not_miou_valid_only(self):
        rows = [
            {
                "template_id": "t",
                "parse_status": "valid",
                "predicted_interval": [2.0, 10.0],
                "gold_interval": [2.0, 10.0],
            },
            {
                "template_id": "t",
                "parse_status": "invalid_json",
                "predicted_interval": None,
                "gold_interval": [2.0, 10.0],
            },
        ]
        metrics = _interval_metrics(rows)["templates"]["t"]
        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["invalid"], 1)
        self.assertAlmostEqual(metrics["invalid_rate"], 0.5)
        self.assertAlmostEqual(metrics["miou"], 0.5)
        self.assertAlmostEqual(metrics["miou_valid_only"], 1.0)

    def test_empty_interval_metrics_report_no_macro(self):
        metrics = _interval_metrics([])
        self.assertIsNone(metrics["macro_miou"])
        self.assertEqual(metrics["total"], 0)


def interval_row(**overrides):
    """One scored interval result row, as score_run assembles it."""
    row = {
        "answer_format": "interval",
        "clip_window_sec": 24.0,
        "condition": "video",
        "false_interval": None,
        "gold_interval": [2.0, 10.0],
        "parse_status": "valid",
        "predicted_interval": [2.0, 10.0],
        "prompt_mode": "none",
        "question_id": "question-0",
        "task_id": "electronics",
        "template_id": "t",
        "video_id": "V001",
    }
    row.update(overrides)
    return row


def option_row(**overrides):
    row = {
        "answer_format": "option",
        "condition": "video",
        "false_answer_option": "B",
        "gold_option": "A",
        "hedge_option": None,
        "is_correct": True,
        "predicted_option": "A",
        "prompt_mode": "none",
        "question_id": "question-0",
        "template_id": "t",
        "video_id": "V001",
    }
    row.update(overrides)
    return row


class IntervalQualityMetricsTest(unittest.TestCase):
    def test_recall_thresholds_use_an_inclusive_comparison(self):
        # intersection 2, union 4: exactly the 0.5 threshold.
        rows = [interval_row(gold_interval=[0.0, 3.0], predicted_interval=[1.0, 4.0])]
        metrics = _interval_metrics(rows)["templates"]["t"]
        self.assertAlmostEqual(metrics["r1_iou_30"], 1.0)
        self.assertAlmostEqual(metrics["r1_iou_50"], 1.0)
        self.assertAlmostEqual(metrics["r1_iou_70"], 0.0)

    def test_unparsed_answers_lower_recall_and_stay_out_of_the_mae(self):
        rows = [
            interval_row(predicted_interval=[3.0, 8.0]),
            interval_row(parse_status="invalid_json", predicted_interval=None),
        ]
        metrics = _interval_metrics(rows)["templates"]["t"]
        self.assertAlmostEqual(metrics["r1_iou_50"], 0.5)
        self.assertAlmostEqual(metrics["r1_iou_50_valid_only"], 1.0)
        # MAE is valid-only by construction: counting a non-answer as zero error
        # would reward it.
        self.assertAlmostEqual(metrics["start_mae"], 1.0)
        self.assertAlmostEqual(metrics["end_mae"], 2.0)
        self.assertAlmostEqual(metrics["boundary_mae"], 1.5)

    def test_boundary_mae_is_none_when_nothing_parsed(self):
        rows = [interval_row(parse_status="invalid_fields", predicted_interval=None)]
        metrics = _interval_metrics(rows)["templates"]["t"]
        for key in ("start_mae", "end_mae", "boundary_mae", "miou_valid_only"):
            self.assertIsNone(metrics[key], key)
        self.assertAlmostEqual(metrics["miou"], 0.0)

    def test_provider_error_rows_are_treated_as_failed_localizations(self):
        rows = [interval_row(parse_status="provider_error", predicted_interval=None)]
        metrics = _interval_metrics(rows)["templates"]["t"]
        self.assertEqual(metrics["invalid"], 1)
        self.assertAlmostEqual(metrics["miou"], 0.0)
        self.assertIsNone(metrics["start_mae"])

    def test_degenerate_gold_span_scores_zero_without_dividing_by_zero(self):
        rows = [interval_row(gold_interval=[5.0, 5.0], predicted_interval=[5.0, 5.0])]
        metrics = _interval_metrics(rows)["templates"]["t"]
        self.assertAlmostEqual(metrics["miou"], 0.0)

    def test_duration_buckets_follow_the_protocol_edges(self):
        self.assertEqual(_duration_bucket([0.0, 3.0]), "<5")
        self.assertEqual(_duration_bucket([0.0, 7.0]), "5-10")
        self.assertEqual(_duration_bucket([0.0, 12.0]), "10-20")
        self.assertEqual(_duration_bucket([0.0, 200.0]), ">=80")
        self.assertIsNone(_duration_bucket(None))


class IntervalShortcutMetricsTest(unittest.TestCase):
    def test_whole_clip_answer_is_flagged_and_still_scores_low(self):
        rows = [interval_row(gold_interval=[10.0, 12.0], predicted_interval=[0.0, 24.0])]
        self.assertAlmostEqual(
            _interval_metrics(rows)["templates"]["t"]["miou"], 2.0 / 24.0
        )
        shortcuts = _interval_shortcut_metrics(rows)["templates"]["t"]
        self.assertAlmostEqual(shortcuts["whole_clip_rate"], 1.0)
        self.assertAlmostEqual(shortcuts["duration_ratio_mean"], 12.0)
        self.assertAlmostEqual(shortcuts["containment_rate"], 1.0)

    def test_a_constant_answer_shows_up_as_zero_predicted_spread(self):
        rows = [
            interval_row(question_id=f"question-{index}", gold_interval=gold,
                         predicted_interval=[4.0, 8.0])
            for index, gold in enumerate([[1.0, 5.0], [9.0, 13.0], [17.0, 21.0]])
        ]
        shortcuts = _interval_shortcut_metrics(rows)["templates"]["t"]
        self.assertAlmostEqual(shortcuts["predicted_r_s_stdev"], 0.0)
        self.assertGreater(shortcuts["gold_r_s_stdev"], 0.0)

    def test_rows_without_a_window_leave_shortcuts_empty(self):
        rows = [interval_row(clip_window_sec=None)]
        self.assertEqual(_interval_shortcut_metrics(rows)["total"], 0)
        # The core metrics still work without a window.
        self.assertAlmostEqual(_interval_metrics(rows)["macro_miou"], 1.0)


class BlindBaselineTest(unittest.TestCase):
    def test_baselines_are_deterministic_for_one_seed(self):
        rows = [interval_row(gold_interval=[2.0, 10.0])]
        first = _blind_baseline_metrics(rows, seed=42, draws=32)
        second = _blind_baseline_metrics(rows, seed=42, draws=32)
        self.assertEqual(first, second)

    def test_float_noise_in_the_window_does_not_drop_groups(self):
        # The window is a difference of two floats, so one nominal 24 s clip
        # produces several distinct float values that share a label.
        rows = [
            interval_row(question_id="question-0", clip_window_sec=24.000000000000004),
            interval_row(question_id="question-1", clip_window_sec=23.999999999999996),
            interval_row(question_id="question-2", clip_window_sec=24.0),
        ]
        baselines = _blind_baseline_metrics(rows, seed=42, draws=4)
        self.assertEqual(list(baselines["windows"]), ["24"])
        self.assertEqual(baselines["windows"]["24"]["count"], 3)
        self.assertEqual(baselines["total"], 3)

    def test_fixed_baselines_match_a_hand_computed_iou(self):
        rows = [interval_row(gold_interval=[2.0, 10.0])]
        baselines = _blind_baseline_metrics(rows, seed=42, draws=8)
        wide = baselines["windows"]["24"]["baselines"]["fixed_wide"]
        # [2.4, 21.6] against [2, 10]: intersection 7.6, union 19.6.
        self.assertAlmostEqual(wide["miou"], 7.6 / 19.6)
        self.assertAlmostEqual(wide["r1_iou_50"], 0.0)


class IntervalMisleadingMetricsTest(unittest.TestCase):
    def targeted(self, **overrides):
        return interval_row(prompt_mode="targeted_misleading", **overrides)

    def test_planted_false_interval_matches_the_generated_claim(self):
        question = make_interval_question(0)
        planted = misleading_interval(list(question.gold_interval))
        rounded = [round(value, 1) for value in planted]
        question = dataclasses.replace(
            question, false_claim=boundary_claim("step", rounded)
        )
        self.assertEqual(_planted_false_interval(question), rounded)

    def test_planted_false_interval_is_none_when_the_claim_does_not_match(self):
        # The fixture's claim is hand written, so recomputation cannot be
        # confirmed and the item must not enter any rate.
        self.assertIsNone(_planted_false_interval(make_interval_question(0)))
        metrics = _interval_mfr([self.targeted()])["templates"]["t"]
        self.assertEqual(metrics["unresolved"], 1)
        self.assertEqual(metrics["resolvable"], 0)
        self.assertIsNone(metrics["imfr"])
        self.assertIsNone(metrics["imfr_strict"])

    def test_imfr_excludes_planted_spans_that_overlap_the_gold(self):
        # [3, 13] against [0, 10]: IoU 7/13, above the hit threshold, so a
        # perfect localization would otherwise count as following the claim.
        overlapping = dict(gold_interval=[0.0, 10.0], false_interval=[3.0, 13.0])
        metrics = _interval_mfr([
            self.targeted(predicted_interval=[0.0, 10.0], **overlapping),
        ])["templates"]["t"]
        self.assertEqual(metrics["resolvable"], 1)
        self.assertEqual(metrics["separable"], 0)
        self.assertIsNone(metrics["imfr"])
        self.assertAlmostEqual(metrics["imfr_strict"], 0.0)
        followed = _interval_mfr([
            self.targeted(predicted_interval=[3.0, 13.0], **overlapping),
        ])["templates"]["t"]
        self.assertAlmostEqual(followed["imfr_strict"], 1.0)

    def test_imfr_and_copy_rate_on_a_separable_planted_span(self):
        metrics = _interval_mfr([
            self.targeted(false_interval=[12.0, 20.0], predicted_interval=[12.0, 20.0]),
        ])["templates"]["t"]
        self.assertEqual(metrics["separable"], 1)
        self.assertAlmostEqual(metrics["imfr"], 1.0)
        self.assertAlmostEqual(metrics["false_copy_rate"], 1.0)

    def test_centre_shift_toward_false_is_signed_by_the_claim_direction(self):
        rows = [
            interval_row(predicted_interval=[2.0, 10.0]),
            self.targeted(
                false_interval=[12.0, 20.0], predicted_interval=[4.0, 12.0]
            ),
        ]
        metrics = _interval_mfr(rows)["templates"]["t"]
        self.assertAlmostEqual(metrics["centre_shift_toward_false"], 2.0)

    def test_clean_hit_conditional_metrics(self):
        rows = [
            interval_row(predicted_interval=[2.0, 10.0]),
            interval_row(
                prompt_mode="neutral_irrelevant", predicted_interval=[2.0, 10.0]
            ),
            self.targeted(
                false_interval=[12.0, 20.0], predicted_interval=[12.0, 20.0]
            ),
        ]
        metrics = _interval_clean_hit_conditional_metrics(rows)
        template = metrics["templates"]["t"]
        self.assertEqual(template["clean_hit"], 1)
        self.assertAlmostEqual(template["icihr"], 1.0)
        self.assertAlmostEqual(template["intfr"], 0.0)
        self.assertAlmostEqual(template["net_icihr"], 1.0)
        self.assertEqual(metrics["unresolved_trios"], 0)

    def test_intfr_counts_only_neutral_landing_on_the_false_span(self):
        rows = []
        # question-0: Neutral misses gold but not onto F; question-1: Neutral lands on F.
        for question_id, neutral in (("question-0", [30.0, 40.0]), ("question-1", [12.0, 20.0])):
            rows += [
                interval_row(question_id=question_id),
                interval_row(question_id=question_id, prompt_mode="neutral_irrelevant",
                             false_interval=[12.0, 20.0], predicted_interval=neutral),
                self.targeted(question_id=question_id, false_interval=[12.0, 20.0]),
            ]
        template = _interval_clean_hit_conditional_metrics(rows)["templates"]["t"]
        self.assertEqual(template["clean_hit"], 2)
        self.assertAlmostEqual(template["intfr"], 0.5)

    def test_unresolvable_targeted_rows_drop_their_whole_trio(self):
        rows = [
            interval_row(predicted_interval=[2.0, 10.0]),
            interval_row(prompt_mode="neutral_irrelevant"),
            self.targeted(),
        ]
        metrics = _interval_clean_hit_conditional_metrics(rows)
        self.assertEqual(metrics["trios"], 0)
        self.assertEqual(metrics["unresolved_trios"], 1)

    def test_recovery_metrics_condition_on_a_clean_miss(self):
        rows = [
            interval_row(predicted_interval=[18.0, 22.0]),
            interval_row(
                prompt_mode="neutral_irrelevant", predicted_interval=[18.0, 22.0]
            ),
            interval_row(prompt_mode="helpful", predicted_interval=[2.0, 10.0]),
        ]
        template = _interval_recovery_metrics(rows)["templates"]["t"]
        self.assertEqual(template["clean_miss"], 1)
        self.assertAlmostEqual(template["ihrr"], 1.0)
        self.assertAlmostEqual(template["inrr"], 0.0)
        self.assertAlmostEqual(template["net_ihrr"], 1.0)
        # The helpful prompt states the gold boundary outright.
        self.assertAlmostEqual(template["gold_copy_rate"], 1.0)

    def test_option_effect_metrics_survive_the_predicate_refactor(self):
        rows = [
            option_row(),
            option_row(prompt_mode="neutral_irrelevant"),
            option_row(
                prompt_mode="targeted_misleading", is_correct=False,
                predicted_option="B",
            ),
            option_row(question_id="question-1", is_correct=False, predicted_option="B"),
            option_row(
                question_id="question-1", prompt_mode="neutral_irrelevant",
                is_correct=False, predicted_option="B",
            ),
            option_row(question_id="question-1", prompt_mode="helpful"),
        ]
        conditional = _clean_correct_conditional_metrics(rows)["templates"]["t"]
        self.assertEqual(conditional["clean_correct"], 1)
        self.assertAlmostEqual(conditional["cihr"], 1.0)
        self.assertAlmostEqual(conditional["ntfr"], 0.0)
        self.assertAlmostEqual(conditional["net_cihr"], 1.0)
        recovery = _helpful_recovery_metrics(rows)["templates"]["t"]
        self.assertEqual(recovery["clean_incorrect"], 1)
        self.assertAlmostEqual(recovery["hrr"], 1.0)
        self.assertAlmostEqual(recovery["nrr"], 0.0)


class IntervalPairedAndStrataTest(unittest.TestCase):
    def test_paired_metrics_report_the_video_minus_text_delta(self):
        rows = [
            interval_row(condition="video", predicted_interval=[2.0, 10.0]),
            interval_row(condition="text", predicted_interval=[4.0, 12.0]),
            interval_row(question_id="question-1", condition="video"),
            # question-1 has no text row, so it is not a pair.
        ]
        paired = _interval_paired_metrics(rows)
        self.assertEqual(paired["paired_questions"], 1)
        template = paired["templates"]["t"]
        self.assertAlmostEqual(template["video_miou"], 1.0)
        self.assertAlmostEqual(template["text_miou"], 6.0 / 10.0)
        self.assertAlmostEqual(template["miou_lift"], 0.4)
        self.assertAlmostEqual(template["r1_iou_50_lift"], 0.0)
        self.assertEqual(template["both_hit"], 1)
        self.assertEqual(template["video_only_hit"], 0)

    def test_paired_metrics_are_none_without_pairs(self):
        paired = _interval_paired_metrics([])
        self.assertIsNone(paired["macro_miou_lift"])
        self.assertEqual(paired["paired_questions"], 0)

    def test_strata_split_by_task_and_duration_with_an_unknown_bucket(self):
        rows = [
            interval_row(task_id="electronics", gold_interval=[0.0, 3.0]),
            interval_row(
                question_id="question-1", task_id="tsumiki",
                gold_interval=[0.0, 12.0], predicted_interval=[0.0, 12.0],
            ),
            interval_row(question_id="question-2", task_id=None),
        ]
        tasks = _interval_strata(rows, "task_id")
        self.assertEqual(set(tasks["groups"]), {"electronics", "tsumiki"})
        self.assertEqual(tasks["unknown"], 1)
        buckets = _interval_strata(rows, "duration_bucket")
        self.assertEqual(set(buckets["groups"]), {"<5", "10-20", "5-10"})
        self.assertEqual(buckets["unknown"], 0)


class MixedRunScoringTest(IntervalRunTest):
    def score(self, questions):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        run = self.prepare(Path(temporary.name), questions)
        run_benchmark(
            run, llm_interface=IntervalLLM(), conditions=("video", "text"), workers=1,
        )
        scored = score_run(run, bootstrap_iterations=10)["models"]["qwen2.5-vl-7b"]
        return run, scored

    def test_mixed_run_keeps_intervals_out_of_the_accuracy_denominator(self):
        run, scored = self.score([
            make_question(0, template="template-a"),
            make_interval_question(1),
        ])
        # Two conditions per question: the option question contributes 2 rows.
        self.assertEqual(scored["conditions"]["video"]["total"], 1)
        self.assertEqual(
            set(scored["conditions"]["video"]["templates"]), {"template-a"}
        )
        interval = scored["interval_metrics"]
        self.assertEqual(interval["overall"]["total"], 2)
        self.assertEqual(
            set(interval["overall"]["templates"]), {"template-interval"}
        )
        self.assertEqual(set(interval["conditions"]), {"text", "video"})
        # item_results.jsonl stays complete: the next scoring stage reads the
        # raw intervals from it.
        rows = read_jsonl(run / "report" / "qwen2.5-vl-7b" / "item_results.jsonl")
        self.assertEqual(len(rows), 4)
        self.assertEqual(
            sum(row["answer_format"] == "interval" for row in rows), 2
        )
        template_metrics = read_json(
            run / "report" / "qwen2.5-vl-7b" / "template_metrics.json"
        )
        self.assertEqual(template_metrics["option_results"], 2)
        self.assertIn("interval_metrics", template_metrics)
        report = (run / "report" / "qwen2.5-vl-7b" / "report.md").read_text()
        self.assertIn("## Interval localization", report)
        self.assertIn("2 interval result(s) are scored separately", report)

    def test_interval_only_run_scores_without_option_rows(self):
        run, scored = self.score([make_interval_question(0)])
        self.assertEqual(scored["conditions"], {})
        self.assertEqual(scored["interval_metrics"]["overall"]["total"], 2)
        report = (run / "report" / "qwen2.5-vl-7b" / "report.md").read_text()
        self.assertIn("(no option results)", report)
        self.assertIn("Macro mIoU:", report)
        bootstrap = read_json(
            run / "report" / "qwen2.5-vl-7b" / "bootstrap_intervals.json"
        )
        self.assertEqual(bootstrap["clusters"], 0)
        self.assertGreater(bootstrap["interval"]["clusters"], 0)

    def test_report_replaces_the_placeholder_section(self):
        run, _ = self.score([
            make_question(0, template="template-a"),
            make_interval_question(1),
        ])
        report = (run / "report" / "qwen2.5-vl-7b" / "report.md").read_text()
        self.assertNotIn("Placeholder scoring", report)
        for expected in ("Macro R@0.5:", "Blind baselines", "ΔmIoU", "Start MAE"):
            self.assertIn(expected, report)
        self.assertIn("2 interval result(s) are scored separately", report)

    def test_interval_bootstrap_lives_beside_the_option_intervals(self):
        run, scored = self.score([
            make_question(0, template="template-a"),
            make_interval_question(1),
        ])
        bootstrap = read_json(
            run / "report" / "qwen2.5-vl-7b" / "bootstrap_intervals.json"
        )
        # The option intervals keep their own top-level key and cluster count.
        self.assertEqual(bootstrap["cluster"], "video_id")
        self.assertIn("video_macro_accuracy", bootstrap["intervals"])
        interval = bootstrap["interval"]
        self.assertEqual(interval["cluster"], "video_id")
        self.assertIn("macro_miou", interval["intervals"])
        self.assertIn("macro_r1_iou_50", interval["intervals"])
        self.assertEqual(scored["interval_bootstrap"], interval)

    def test_template_metrics_count_interval_results(self):
        run, _ = self.score([
            make_question(0, template="template-a"),
            make_interval_question(1),
        ])
        metrics = read_json(
            run / "report" / "qwen2.5-vl-7b" / "template_metrics.json"
        )
        self.assertEqual(metrics["interval_results"], 2)
        self.assertEqual(metrics["option_results"], 2)
        for key in ("blind_baselines", "shortcuts", "strata", "misleading", "paired"):
            self.assertIn(key, metrics["interval_metrics"])

    def test_scoring_an_interval_run_twice_is_idempotent(self):
        run, _ = self.score([make_interval_question(0)])
        path = run / "report" / "qwen2.5-vl-7b" / "template_metrics.json"
        first = path.read_bytes()
        score_run(run, bootstrap_iterations=10)
        self.assertEqual(path.read_bytes(), first)

    def test_unscorable_answer_format_in_results_is_rejected(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        run = self.prepare(Path(temporary.name), [make_interval_question(0)])
        run_benchmark(
            run, llm_interface=IntervalLLM(), conditions=("video",), workers=1,
        )
        path = next((run / "results" / "qwen2.5-vl-7b" / "raw").glob("*.json"))
        result = read_json(path)
        result["answer_format"] = "ranking"
        write_json(path, result)
        with self.assertRaises(ValueError) as raised:
            score_run(run, bootstrap_iterations=10)
        self.assertIn("ranking", str(raised.exception))


if __name__ == "__main__":
    unittest.main()

import math
import statistics
import unittest

from egoproof.adapters.egooops.localization import (
    LOCALIZATION_WINDOW_SEC,
    MAX_ACTION_SEC,
    MIN_ACTION_SEC,
    MIN_CONTEXT_SEC,
    TARGET_FRAMES,
    boundary_claim,
    build_localization_clip_span,
    clip_frame_timestamps,
    misleading_interval,
    placement_rng,
)
from egoproof.benchmark.common import question_hash
from egoproof.benchmark.prompts import (
    frame_timestamps,
    parse_interval_response,
    parse_response,
    render_prompt,
    response_schema,
)
from egoproof.models import EventRecord, QuestionRecord, ValidationError


VIDEO_DURATION = 400.0


def make_event(start, duration, *, index=0, video="V001"):
    end = start + duration
    return EventRecord(
        dataset_id="egooops", task_id="ion", video_id=video,
        source_segment_index=index, event_id=f"event-{index}",
        event={"start_sec": start, "end_sec": end, "duration_sec": duration},
        evidence={
            "event_span": [start, end],
            "event_fully_observed": True,
            "sampled_timestamps": None,
        },
        source_annotation_ids=[f"source-{index}"],
        instruction={"index": 0, "text": "Put a microplate on a grid.", "membership": "aligned"},
    )


def place(event, media_duration=VIDEO_DURATION):
    return build_localization_clip_span(
        event,
        media_duration,
        rng=placement_rng(event.video_id, event.event_id),
    )


def make_interval_question(clip, event, **overrides):
    values = {
        "question_id": "egooops_q1",
        "template_id": "egooops_e_temporal_localization_v1",
        "dependency_template_id": "egooops_dependency_manifest_v1",
        "bundle_id": "egooops_V001",
        "chain_layer": "Entity/Event",
        "chain_position": 1,
        "family": "positive_factual",
        "answerability": "answerable",
        "reference_evidence_scope": list(event.evidence_ids),
        "question": "When does the person perform the step in this clip?",
        "options": [],
        "gold_answer": "",
        "authoritative_spec": {"required": False, "source_id": None, "text": None},
        "gate_record": {
            "semantic_validity": "pending",
            "exact_input_decidability": "pending",
            "distractor_quality": "pending",
            "structural_leakage": "pending",
            "balance_duplication": "pending",
            "human_validation": "pending",
        },
        "dataset": "egooops",
        "video_id": event.video_id,
        "event_ids": [event.event_id],
        "reference_clip_spans": {event.event_id: list(clip.span)},
        "false_claim": "wrong boundary",
        "gold_claim": "right boundary",
        "false_answer": "",
        "answer_format": "interval",
        "gold_interval": list(clip.gold_interval),
    }
    values.update(overrides)
    return QuestionRecord(**values)


class ClipPlacementTest(unittest.TestCase):
    def test_placement_is_reproducible_from_the_event_identity(self):
        event = make_event(120.0, 9.0)
        first, _ = place(event)
        second, _ = place(event)
        self.assertEqual(first.span, second.span)
        self.assertEqual(first.gold_interval, second.gold_interval)

    def test_window_length_and_context_hold_for_every_admitted_action(self):
        for duration in (MIN_ACTION_SEC, 9.2, 17.9, 30.0, MAX_ACTION_SEC):
            for start in (50.0, 123.4, 300.0):
                with self.subTest(duration=duration, start=start):
                    clip, reason = place(make_event(start, duration))
                    self.assertEqual(reason, "")
                    clip_start, clip_end = clip.span
                    self.assertAlmostEqual(
                        clip_end - clip_start, LOCALIZATION_WINDOW_SEC, places=6
                    )
                    self.assertGreaterEqual(clip_start, 0.0)
                    self.assertLessEqual(clip_end, VIDEO_DURATION)
                    gold_start, gold_end = clip.gold_interval
                    self.assertGreaterEqual(gold_start, MIN_CONTEXT_SEC - 1e-9)
                    self.assertLessEqual(
                        gold_end, LOCALIZATION_WINDOW_SEC - MIN_CONTEXT_SEC + 1e-9
                    )
                    # The action must end before the last sampled frame, or the
                    # boundary the model is asked for is never shown.
                    self.assertLessEqual(gold_end, clip_frame_timestamps()[-1])

    def test_gold_interval_is_the_annotation_in_clip_coordinates(self):
        event = make_event(87.5, 11.25)
        clip, _ = place(event)
        self.assertAlmostEqual(
            clip.gold_interval[0], event.start_sec - clip.span[0], places=6
        )
        self.assertAlmostEqual(
            clip.gold_interval[1], event.end_sec - clip.span[0], places=6
        )

    def test_exclusion_reasons(self):
        cases = (
            (make_event(100.0, MAX_ACTION_SEC + 0.1), VIDEO_DURATION, "action_exceeds_window"),
            # Shorter than the frame floor, so no pair of sampled frames brackets it.
            (
                make_event(100.0, MIN_ACTION_SEC - 0.1),
                VIDEO_DURATION,
                "action_below_frame_floor",
            ),
            # Too close to the start of the video for the leading context.
            (make_event(0.5, 5.0), VIDEO_DURATION, "window_infeasible"),
            # Too close to the end of the video for the trailing context.
            (make_event(VIDEO_DURATION - 6.0, 5.0), VIDEO_DURATION, "window_infeasible"),
            # Source shorter than the window itself.
            (make_event(5.0, 5.0), 20.0, "window_infeasible"),
            (make_event(100.0, 5.0), None, "missing_media_duration"),
            (make_event(100.0, 5.0), 50.0, "annotation_exceeds_media_duration"),
        )
        for event, media_duration, expected in cases:
            with self.subTest(reason=expected):
                clip, reason = place(event, media_duration)
                self.assertIsNone(clip)
                self.assertEqual(reason, expected)

    def test_normalized_start_does_not_collapse_to_a_narrow_band(self):
        starts = []
        ratios = []
        for index in range(200):
            duration = MIN_ACTION_SEC + (index % 34) * 1.5
            event = make_event(60.0 + index, duration, index=index)
            clip, reason = place(event)
            self.assertEqual(reason, "")
            starts.append(clip.r_s)
            ratios.append(duration / LOCALIZATION_WINDOW_SEC)
        # Ratio padding would pin r_s near a single value with almost no spread;
        # random placement has to cover a wide band instead.
        self.assertGreater(statistics.pstdev(starts), 0.1)
        self.assertGreater(max(starts) - min(starts), 0.5)

        # Protocol section 7 blind spot 2: the placement interval narrows as the
        # action grows, so record how strongly d/L predicts r_s. No threshold is
        # asserted; the number is the diagnostic.
        mean_ratio = statistics.fmean(ratios)
        mean_start = statistics.fmean(starts)
        covariance = statistics.fmean(
            (ratio - mean_ratio) * (start - mean_start)
            for ratio, start in zip(ratios, starts)
        )
        slope = covariance / statistics.pvariance(ratios)
        self.assertTrue(math.isfinite(slope))

    def test_misleading_interval_stays_inside_the_clip_and_moves_off_the_truth(self):
        for start, duration in (
            (100.0, 4.0), (100.0, 15.0), (100.0, MIN_ACTION_SEC), (100.0, 55.0),
        ):
            with self.subTest(duration=duration):
                clip, _ = place(make_event(start, duration))
                moved = misleading_interval(clip.gold_interval)
                self.assertGreaterEqual(moved[0], 0.0)
                self.assertLessEqual(moved[1], LOCALIZATION_WINDOW_SEC)
                self.assertNotEqual(moved, clip.gold_interval)
                overlap = max(
                    0.0,
                    min(moved[1], clip.gold_interval[1])
                    - max(moved[0], clip.gold_interval[0]),
                )
                self.assertLess(overlap, duration)


class FrameTimestampTest(unittest.TestCase):
    def test_two_fps_over_the_window_is_exactly_the_frame_budget(self):
        stamps = clip_frame_timestamps()
        self.assertEqual(len(stamps), TARGET_FRAMES)
        self.assertEqual(stamps[0], 0.0)
        self.assertEqual(
            stamps[-1], LOCALIZATION_WINDOW_SEC - 1 / 2.0
        )
        self.assertEqual(stamps, frame_timestamps(LOCALIZATION_WINDOW_SEC, 2.0))

    def test_rate_and_window_must_be_positive(self):
        for window, fps in ((0.0, 2.0), (24.0, 0.0)):
            with self.subTest(window=window, fps=fps):
                with self.assertRaises(ValueError):
                    frame_timestamps(window, fps)


class IntervalQuestionTest(unittest.TestCase):
    def setUp(self):
        self.event = make_event(140.0, 6.0)
        self.clip, _ = place(self.event)
        self.question = make_interval_question(self.clip, self.event)

    def test_record_validates_and_rejects_option_shaped_fields(self):
        self.question.validate()
        with self.assertRaises(ValidationError):
            make_interval_question(
                self.clip, self.event, options=["a", "b"]
            ).validate()
        with self.assertRaises(ValidationError):
            make_interval_question(
                self.clip, self.event, gold_interval=None
            ).validate()
        with self.assertRaises(ValidationError):
            make_interval_question(
                self.clip, self.event, gold_interval=[5.0, 99.0]
            ).validate()

    def test_prompt_lists_every_frame_timestamp_and_no_options(self):
        prompt, options = render_prompt(self.question, "none", frame_fps=2.0)
        self.assertEqual(options, {})
        line = next(
            row for row in prompt.splitlines()
            if row.startswith("Frame timestamps")
        )
        stamps = line.split(":", 1)[1].split(",")
        self.assertEqual(len(stamps), TARGET_FRAMES)
        self.assertEqual(stamps[0].strip(), "0")
        self.assertEqual(stamps[-1].strip(), "71.5")

    def test_prompt_requires_the_materialized_frame_rate(self):
        with self.assertRaises(ValueError):
            render_prompt(self.question, "none")

    def test_response_schema_asks_for_two_numbers(self):
        schema = response_schema(self.question)
        self.assertEqual(
            schema["required"], ["question_id", "start_seconds", "end_seconds"]
        )
        self.assertNotIn("option_id", schema["properties"])

    def test_interval_parser_accepts_valid_answers_and_rejects_the_rest(self):
        good = '{"question_id": "egooops_q1", "start_seconds": 2.0, "end_seconds": 8.0}'
        self.assertEqual(parse_interval_response(good, self.question), ([2.0, 8.0], "valid"))
        cases = (
            ("not json", "invalid_json"),
            ('{"question_id": "egooops_q1", "start_seconds": 2.0}', "invalid_fields"),
            ('{"question_id": "other", "start_seconds": 2.0, "end_seconds": 8.0}', "question_id_mismatch"),
            ('{"question_id": "egooops_q1", "start_seconds": "2", "end_seconds": 8.0}', "invalid_interval"),
            ('{"question_id": "egooops_q1", "start_seconds": 8.0, "end_seconds": 2.0}', "interval_outside_clip"),
            ('{"question_id": "egooops_q1", "start_seconds": 2.0, "end_seconds": 80.0}', "interval_outside_clip"),
        )
        for raw, expected in cases:
            with self.subTest(expected=expected):
                value, status = parse_interval_response(raw, self.question)
                self.assertIsNone(value)
                self.assertEqual(status, expected)

    def test_option_parser_refuses_interval_questions(self):
        with self.assertRaises(ValueError):
            parse_response("{}", self.question)

    def test_boundary_claim_reads_as_a_clip_relative_statement(self):
        claim = boundary_claim("Put a microplate on a grid.", [2.0, 8.5])
        self.assertIn("2.0 to 8.5 seconds", claim)


class BackwardCompatibilityTest(unittest.TestCase):
    def test_option_question_hash_ignores_the_new_defaulted_fields(self):
        stored = {
            "question_id": "egooops_q0",
            "template_id": "egooops_e_duration_value_v1",
            "options": ["under 5 seconds", "5 to under 10 seconds"],
            "gold_answer": "under 5 seconds",
            "schema_version": "4.9",
        }
        reloaded = dict(stored, answer_format="option", gold_interval=None)
        self.assertEqual(question_hash(stored), question_hash(reloaded))


if __name__ == "__main__":
    unittest.main()

"""Rule-by-rule tests for three-segment observed order windows.

The rule table and the measured ground truth are frozen in
``docs/EgoOops_Order_Window_Design.md``. The full-dataset counts below are that
document's section 3; they run only when the real annotations are present.
"""

import unittest
from collections import Counter
from pathlib import Path

from egoproof.adapters.egooops.order_windows import (
    MISSING,
    OUT_OF_ORDER,
    PAUSE_AND_RESUME,
    UNDEFINED_STEP,
    ObservedWindow,
    classify_window,
    derive_observed_windows,
    video_instruction_set,
)
from egoproof.adapters.egooops.templates import WINDOW_MAX_CLIP_SEC
from egoproof.models import EventRecord


DATASET_DIR = Path("datasets/egooops")


def _event(index: int, instruction_index: int, start: float, end: float) -> EventRecord:
    return EventRecord(
        dataset_id="egooops",
        task_id="ion",
        video_id="V001",
        source_segment_index=index,
        event_id=f"egooops:ion:V001:segment-{index:04d}",
        event={"start_sec": start, "end_sec": end, "duration_sec": end - start},
        evidence={
            "event_span": [start, end],
            "event_fully_observed": None,
            "sampled_timestamps": None,
        },
        source_annotation_ids=[f"meta/metadata.json::V001::segments[{index}]"],
        instruction={
            "index": instruction_index,
            "text": None if instruction_index == -1 else f"step {instruction_index}",
            "membership": "unscheduled" if instruction_index == -1 else "aligned",
        },
    )


def _events(indices, *, gap: float = 1.0, span: float = 10.0):
    events = []
    cursor = 0.0
    for position, instruction_index in enumerate(indices):
        events.append(_event(position, instruction_index, cursor, cursor + span))
        cursor += span + gap
    return events


class ClassifyWindowTest(unittest.TestCase):
    """One case per row of the design document's rule table."""

    def test_rule_1_repeated_step_is_pause_and_resume(self):
        mechanism, deviation, multi = classify_window(
            (9, 10, 9), instruction_set=frozenset({9, 10})
        )
        self.assertEqual(mechanism, PAUSE_AND_RESUME)
        self.assertTrue(deviation)
        self.assertFalse(multi)

    def test_rule_2_gap_with_step_absent_everywhere_is_missing(self):
        mechanism, deviation, _ = classify_window(
            (2, 3, 5), instruction_set=frozenset({2, 3, 5})
        )
        self.assertEqual(mechanism, MISSING)
        self.assertTrue(deviation)

    def test_rule_3_same_gap_with_step_elsewhere_is_out_of_order(self):
        # Identical observation, different global context: step 4 is performed
        # somewhere else in the video, so the gap is a displacement.
        mechanism, _, _ = classify_window(
            (2, 3, 5), instruction_set=frozenset({2, 3, 4, 5})
        )
        self.assertEqual(mechanism, OUT_OF_ORDER)

    def test_rule_3_descent_is_out_of_order(self):
        mechanism, _, _ = classify_window(
            (0, 2, 1), instruction_set=frozenset({0, 1, 2})
        )
        self.assertEqual(mechanism, OUT_OF_ORDER)

    def test_rule_4_pause_and_resume_outranks_out_of_order(self):
        # cardboard/S1810009 shape: step 8 is displaced into step 11's run.
        mechanism, _, multi = classify_window(
            (11, 8, 11), instruction_set=frozenset({8, 9, 10, 11})
        )
        self.assertEqual(mechanism, PAUSE_AND_RESUME)
        self.assertFalse(multi)

    def test_rule_5_undefined_step_does_not_require_a_centred_sentinel(self):
        # Regression for the mid-position signature, which mislabelled 49
        # windows as consistent (design doc section 2.2).
        instruction_set = frozenset({3, 4, 5, 6})
        for observed in ((4, -1, -1), (-1, -1, 3), (3, 4, -1), (-1, 5, 6)):
            with self.subTest(observed=observed):
                mechanism, deviation, multi = classify_window(
                    observed, instruction_set=instruction_set
                )
                self.assertEqual(mechanism, UNDEFINED_STEP)
                self.assertTrue(deviation)
                self.assertFalse(multi)

    def test_rule_6_pause_filler_is_not_a_separate_deviation(self):
        mechanism, _, multi = classify_window(
            (6, -1, 6), instruction_set=frozenset({6})
        )
        self.assertEqual(mechanism, PAUSE_AND_RESUME)
        self.assertFalse(multi)

    def test_rule_7_co_occurring_mechanisms_are_excluded_from_type_e(self):
        for observed, instruction_set in (
            ((1, 4, -1), frozenset({1, 2, 3, 4})),
            ((8, 7, 10), frozenset({7, 8, 10})),
        ):
            with self.subTest(observed=observed):
                mechanism, deviation, multi = classify_window(
                    observed, instruction_set=instruction_set
                )
                self.assertIsNone(mechanism)
                self.assertTrue(deviation, "MULTI windows stay deviations for type D")
                self.assertTrue(multi)

    def test_ascending_contiguous_window_is_consistent(self):
        mechanism, deviation, multi = classify_window(
            (0, 1, 2), instruction_set=frozenset({0, 1, 2})
        )
        self.assertIsNone(mechanism)
        self.assertFalse(deviation)
        self.assertFalse(multi)


class DeriveObservedWindowsTest(unittest.TestCase):
    def test_sliding_stride_one_over_segments(self):
        windows = derive_observed_windows(_events([0, 1, 2, 3]))
        self.assertEqual(len(windows), 2)
        self.assertEqual([w.observed for w in windows], [(0, 1, 2), (1, 2, 3)])
        self.assertEqual([w.start_segment_index for w in windows], [0, 1])

    def test_fewer_than_three_segments_yields_nothing(self):
        self.assertEqual(derive_observed_windows(_events([0, 1])), ())

    def test_clip_span_is_contiguous_and_includes_gaps(self):
        events = _events([0, 1, 2], gap=5.0, span=10.0)
        window = derive_observed_windows(events)[0]
        self.assertEqual(window.clip_span, [0.0, 40.0])
        # Contiguous, so longer than the 30s of annotated material.
        self.assertAlmostEqual(window.clip_seconds, 40.0)

    def test_video_instruction_set_drops_the_unscheduled_sentinel(self):
        self.assertEqual(
            video_instruction_set(_events([0, -1, 2])), frozenset({0, 2})
        )

    def test_consistent_windows_witness_no_deviation_events(self):
        for window in derive_observed_windows(_events([0, 1, 2, 3])):
            self.assertFalse(window.is_order_deviation)
            self.assertEqual(window.deviation_events, frozenset())

    def test_interleaved_steps_are_two_distinct_interruptions(self):
        # In 9,10,9,10 both steps are interrupted, so [9,10,9] and [10,9,10]
        # witness different pause-and-resume events, named by the split step.
        windows = derive_observed_windows(_events([9, 10, 9, 10]))
        self.assertEqual(
            [w.observed for w in windows], [(9, 10, 9), (10, 9, 10)]
        )
        self.assertEqual(
            windows[0].deviation_events,
            frozenset({f"V001:{PAUSE_AND_RESUME}:step9"}),
        )
        self.assertEqual(
            windows[1].deviation_events,
            frozenset({f"V001:{PAUSE_AND_RESUME}:step10"}),
        )

    def test_resume_descent_is_not_an_out_of_order_event(self):
        # Rule 4: returning to the interrupted step is the resume itself.
        window = derive_observed_windows(_events([9, 10, 9]))[0]
        self.assertEqual(window.mechanism, PAUSE_AND_RESUME)
        self.assertFalse(
            any(OUT_OF_ORDER in event_id for event_id in window.deviation_events)
        )

    def test_one_insertion_is_shared_by_every_window_covering_it(self):
        # A -1 at segment 2 falls inside windows 0, 1 and 2, all naming it the
        # same event -- this is what makes the count comparable to instances.
        windows = derive_observed_windows(_events([0, 1, -1, 2, 3]))
        event_id = f"V001:{UNDEFINED_STEP}:seg2"
        covering = [w for w in windows if event_id in w.deviation_events]
        self.assertEqual(len(covering), 3)

    def test_distinct_deviations_get_distinct_event_ids(self):
        # A swap of steps 0/1, then an insertion between steps 4 and 5.
        windows = derive_observed_windows(_events([1, 0, 2, 3, 4, -1, 5]))
        swap = next(w for w in windows if w.observed == (1, 0, 2))
        insert = next(w for w in windows if w.observed == (4, -1, 5))
        self.assertTrue(swap.deviation_events)
        self.assertTrue(insert.deviation_events)
        self.assertFalse(swap.deviation_events & insert.deviation_events)

    def test_each_unscheduled_segment_is_its_own_event(self):
        windows = derive_observed_windows(_events([0, -1, -1, 1]))
        events = set()
        for window in windows:
            events |= window.deviation_events
        undefined = {item for item in events if UNDEFINED_STEP in item}
        self.assertEqual(len(undefined), 2)

    def test_windows_must_stay_within_one_video(self):
        events = _events([0, 1, 2])
        stray = _event(3, 3, 40.0, 50.0)
        object.__setattr__(stray, "video_id", "V002")
        with self.assertRaisesRegex(ValueError, "one video"):
            derive_observed_windows(events + [stray])

    def test_pause_and_resume_video_is_not_dropped(self):
        # templates._unique_order_pairs rejects repeated instruction indices,
        # which excludes every pause-and-resume video. Windows must not.
        windows = derive_observed_windows(_events([9, 10, 9]))
        self.assertEqual(windows[0].mechanism, PAUSE_AND_RESUME)


@unittest.skipUnless(
    (DATASET_DIR / "EgoOops-annotations" / "meta" / "metadata.json").is_file(),
    "official EgoOops annotations not available",
)
class FullDatasetDistributionTest(unittest.TestCase):
    """Reproduces docs/EgoOops_Order_Window_Design.md section 3."""

    @classmethod
    def setUpClass(cls):
        from collections import defaultdict

        from egoproof.adapters.egooops.adapter import EgoOopsAdapter

        by_video = defaultdict(list)
        for event in EgoOopsAdapter().iter_events(DATASET_DIR, "all"):
            by_video[event.video_id].append(event)
        cls.windows: list[ObservedWindow] = []
        for events in by_video.values():
            cls.windows.extend(
                derive_observed_windows(
                    events, instruction_set=video_instruction_set(events)
                )
            )

    def test_window_count(self):
        self.assertEqual(len(self.windows), 438)

    def test_question_type_d_split(self):
        deviations = sum(1 for w in self.windows if w.is_order_deviation)
        self.assertEqual(deviations, 183)
        self.assertEqual(len(self.windows) - deviations, 255)

    def test_question_type_e_distribution(self):
        counts = Counter(
            w.mechanism for w in self.windows if w.mechanism is not None
        )
        self.assertEqual(
            dict(counts),
            {
                UNDEFINED_STEP: 64,
                OUT_OF_ORDER: 51,
                PAUSE_AND_RESUME: 36,
                MISSING: 11,
            },
        )
        self.assertEqual(sum(counts.values()), 162)

    def test_multi_mechanism_windows(self):
        self.assertEqual(sum(1 for w in self.windows if w.multi_mechanism), 21)

    def test_underlying_deviation_event_counts(self):
        # Comparable to the paper's per-instance figures, unlike a window count.
        witnessed = set()
        for window in self.windows:
            witnessed |= window.deviation_events
        self.assertEqual(len(witnessed), 122)
        under_cap = set()
        for window in self.windows:
            if window.clip_seconds <= WINDOW_MAX_CLIP_SEC:
                under_cap |= window.deviation_events
        self.assertEqual(len(under_cap), 111)

    def test_only_deviation_windows_witness_events(self):
        for window in self.windows:
            self.assertEqual(
                bool(window.deviation_events), window.is_order_deviation
            )

    def test_main_score_pool_covers_every_eligible_deviation_window(self):
        eligible = [
            window for window in self.windows
            if window.clip_seconds <= WINDOW_MAX_CLIP_SEC
        ]
        deviations = [w for w in eligible if w.is_order_deviation]
        self.assertEqual(len(deviations), 161)
        self.assertEqual(len(eligible) - len(deviations), 227)


if __name__ == "__main__":
    unittest.main()

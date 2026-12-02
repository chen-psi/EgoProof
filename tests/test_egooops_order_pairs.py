"""Tests for the segment-gap admission rule of the pairwise order question.

The W=3 observed window covers any two segments lying one or two positions
apart, so ``egooops_e_observed_order_v1`` keeps only the longer-range pairs.
See ``docs/EgoOops_Order_Window_Design.md``.
"""

import unittest

from egoproof.adapters.egooops.templates import (
    MIN_ORDER_PAIR_SEGMENT_GAP,
    _unique_order_pairs,
    segment_positions,
)
from egoproof.models import EventRecord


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


def _timeline(instruction_indices, *, gap: float = 1.0, span: float = 5.0):
    events = []
    cursor = 0.0
    for position, instruction_index in enumerate(instruction_indices):
        events.append(_event(position, instruction_index, cursor, cursor + span))
        cursor += span + gap
    return events


class OrderPairSegmentGapTest(unittest.TestCase):
    def test_window_sized_gap_is_the_admission_threshold(self):
        self.assertEqual(MIN_ORDER_PAIR_SEGMENT_GAP, 3)

    def test_only_pairs_beyond_window_reach_are_admitted(self):
        events = _timeline([0, 1, 2, 3, 4, 5])
        positions = segment_positions(events)
        pairs = _unique_order_pairs(events)
        gaps = {
            abs(positions[first.event_id] - positions[second.event_id])
            for first, second, _ in pairs
        }
        self.assertEqual(gaps, {3, 4, 5})
        # Six segments admit exactly the pairs three or more apart.
        self.assertEqual(len(pairs), 6)
        self.assertTrue(all(matches for _, _, matches in pairs))

    def test_gap_counts_unscheduled_segments(self):
        # Only three named steps, but the unscheduled segment between the
        # second and the third pushes that pair out to a gap of three.
        events = _timeline([0, 1, -1, 2])
        positions = segment_positions(events)
        pairs = {
            (
                first.instruction["index"],
                second.instruction["index"],
                abs(positions[first.event_id] - positions[second.event_id]),
            )
            for first, second, _ in _unique_order_pairs(events)
        }
        self.assertEqual(pairs, {(0, 2, 3)})

    def test_positions_follow_the_timeline_not_the_input_order(self):
        events = _timeline([0, 1, 2, 3])
        shuffled = [events[2], events[0], events[3], events[1]]
        self.assertEqual(
            segment_positions(shuffled), segment_positions(events)
        )
        self.assertEqual(
            {
                (first.event_id, second.event_id)
                for first, second, _ in _unique_order_pairs(shuffled)
            },
            {(events[0].event_id, events[3].event_id)},
        )

    def test_repeated_step_label_stays_excluded(self):
        # Label uniqueness is checked independently of the gap: step 1 occurs
        # twice, so neither occurrence may anchor a pair. Of what remains, only
        # steps 0 and 3 are far enough apart.
        events = _timeline([0, 1, 2, 1, 3])
        labelled = {
            (first.instruction["index"], second.instruction["index"])
            for first, second, _ in _unique_order_pairs(events)
        }
        self.assertEqual(labelled, {(0, 3)})


if __name__ == "__main__":
    unittest.main()

"""Tests for the observed action-sequence question over order windows.

The rule table for the windows themselves lives in
``docs/EgoOops_Order_Window_Design.md``; this file covers only how a window is
turned into one ordering question. The full-dataset counts are that document's
window-sequence section and run only when the real annotations are present.
"""

import unittest
from collections import Counter
from itertools import permutations
from pathlib import Path
from typing import Sequence

from egoproof.adapters.egooops.order_windows import (
    derive_observed_windows,
    video_instruction_set,
)
from egoproof.adapters.egooops.templates import (
    UNDEFINED_ACTION_LABEL,
    WINDOW_MAX_CLIP_SEC,
    window_action_labels,
    window_sequence_options,
)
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


def _window(indices, *, gap: float = 1.0, span: float = 10.0):
    events = []
    cursor = 0.0
    for position, instruction_index in enumerate(indices):
        events.append(_event(position, instruction_index, cursor, cursor + span))
        cursor += span + gap
    return derive_observed_windows(events)[0]


class WindowActionLabelsTest(unittest.TestCase):
    def test_defined_steps_are_named_in_observed_order(self):
        self.assertEqual(
            window_action_labels(_window([2, 0, 1])),
            ("step 2", "step 0", "step 1"),
        )

    def test_unscheduled_segment_is_named_rather_than_dropped(self):
        # Dropping it would remove every window showing an inserted action,
        # which is roughly a fifth of the pool.
        self.assertEqual(
            window_action_labels(_window([4, -1, 5])),
            ("step 4", UNDEFINED_ACTION_LABEL, "step 5"),
        )

    def test_overlapping_segments_have_no_defined_order(self):
        events = [
            _event(0, 0, 0.0, 10.0),
            _event(1, 1, 5.0, 15.0),
            _event(2, 2, 20.0, 30.0),
        ]
        window = derive_observed_windows(events)[0]
        self.assertIsNone(window_action_labels(window))


def _arrangement(option: str) -> tuple[str, ...]:
    return tuple(part.strip('"') for part in option.split(", then "))


def _rotations(arrangement: tuple[str, ...]) -> set[tuple[str, ...]]:
    return {arrangement[shift:] + arrangement[:shift] for shift in range(3)}


def _consensus_scores(options: Sequence[str]) -> list[int]:
    """Pairwise-order agreement of each option with the other two.

    This is the text-only attack the rotation distractors exist to defeat: with
    adjacent-swap distractors the gold was the unique maximum, so an option set
    alone identified the answer.
    """

    def pairs(arrangement: tuple[str, ...]) -> set[tuple[str, str]]:
        return {
            (first, second)
            for position, first in enumerate(arrangement)
            for second in arrangement[position + 1:]
        }

    arrangements = [_arrangement(option) for option in options]
    return [
        sum(
            len(pairs(arrangement) & pairs(other))
            for position, other in enumerate(arrangements)
            if position != index
        )
        for index, arrangement in enumerate(arrangements)
    ]


class WindowSequenceOptionsTest(unittest.TestCase):
    def test_distinct_labels_yield_the_two_rotations(self):
        gold, first, second = window_sequence_options(("a", "b", "c"))
        self.assertEqual(gold, '"a", then "b", then "c"')
        self.assertEqual(
            {first, second},
            {'"b", then "c", then "a"', '"c", then "a", then "b"'},
        )

    def test_repeated_step_still_rotates_into_three_arrangements(self):
        gold, first, second = window_sequence_options(("a", "b", "a"))
        self.assertEqual(gold, '"a", then "b", then "a"')
        self.assertEqual(
            {first, second},
            {'"b", then "a", then "a"', '"a", then "a", then "b"'},
        )

    def test_adjacent_duplicate_needs_no_fill_in(self):
        # "a, a, b" collapsed one of the old adjacent swaps back onto the gold;
        # its rotations are three distinct arrangements with no special case.
        options = window_sequence_options(("a", "a", "b"))
        self.assertEqual(len(set(options)), 3)
        self.assertEqual(options[0], '"a", then "a", then "b"')
        self.assertEqual(
            set(options[1:]),
            {'"a", then "b", then "a"', '"b", then "a", then "a"'},
        )

    def test_option_set_is_closed_under_rotation(self):
        # The anti-leak invariant: rotating any option reproduces the same set,
        # so no property of the set can single the gold out.
        for labels in (("a", "b", "c"), ("a", "b", "a"), ("a", "a", "b")):
            with self.subTest(labels=labels):
                options = window_sequence_options(labels)
                arrangements = {_arrangement(option) for option in options}
                for arrangement in arrangements:
                    self.assertEqual(_rotations(arrangement), arrangements)

    def test_distinct_labels_leave_no_consensus_signal(self):
        # Every option agrees with the other two on the same number of ordered
        # pairs, so the majority-vote attack has nothing to latch onto.
        scores = _consensus_scores(window_sequence_options(("a", "b", "c")))
        self.assertEqual(len(set(scores)), 1)

    def test_every_option_names_the_same_action_multiset(self):
        for labels in (("a", "b", "c"), ("a", "b", "a"), ("a", "a", "b")):
            with self.subTest(labels=labels):
                options = window_sequence_options(labels)
                for option in options:
                    self.assertEqual(
                        sorted(option.split(", then ")),
                        sorted(f'"{label}"' for label in labels),
                    )

    def test_three_identical_labels_have_no_alternatives(self):
        self.assertIsNone(window_sequence_options(("a", "a", "a")))


@unittest.skipUnless(
    (DATASET_DIR / "EgoOops-annotations" / "meta" / "metadata.json").is_file(),
    "official EgoOops annotations not available",
)
class FullDatasetSequencePoolTest(unittest.TestCase):
    """Reproduces the window-sequence section of the design document."""

    @classmethod
    def setUpClass(cls):
        from collections import defaultdict

        from egoproof.adapters.egooops.adapter import EgoOopsAdapter

        by_video = defaultdict(list)
        for event in EgoOopsAdapter().iter_events(DATASET_DIR, "all"):
            by_video[event.video_id].append(event)
        cls.windows = []
        for events in by_video.values():
            cls.windows.extend(
                derive_observed_windows(
                    events, instruction_set=video_instruction_set(events)
                )
            )
        cls.usable = [
            window for window in cls.windows
            if window.clip_seconds <= WINDOW_MAX_CLIP_SEC
            and window_action_labels(window) is not None
        ]

    def test_every_window_under_the_clip_cap_can_be_asked(self):
        # No window is lost to overlapping segments or to a label multiset with
        # fewer than two alternative arrangements.
        under_cap = [
            window for window in self.windows
            if window.clip_seconds <= WINDOW_MAX_CLIP_SEC
        ]
        self.assertEqual(len(under_cap), 388)
        self.assertEqual(len(self.usable), 388)
        for window in self.usable:
            self.assertIsNotNone(
                window_sequence_options(window_action_labels(window))
            )

    def test_window_shape_distribution(self):
        shapes = Counter()
        for window in self.usable:
            labels = window_action_labels(window)
            shapes[(labels.count(UNDEFINED_ACTION_LABEL), len(set(labels)))] += 1
        self.assertEqual(
            dict(shapes),
            {(0, 3): 279, (0, 2): 25, (1, 3): 72, (2, 2): 7, (1, 2): 5},
        )

    def test_undefined_action_windows_are_retained(self):
        with_undefined = [
            window for window in self.usable
            if UNDEFINED_ACTION_LABEL in window_action_labels(window)
        ]
        self.assertEqual(len(with_undefined), 84)

    def test_discriminating_subset_size(self):
        # Windows whose gold is *not* simply the documented ascending order.
        # These are the ones a procedure-shaped prior cannot answer.
        discriminating = 0
        for window in self.usable:
            labels = window_action_labels(window)
            indices = [event.instruction["index"] for event in window.events]
            if (
                UNDEFINED_ACTION_LABEL in labels
                or indices != sorted(indices)
                or len(set(indices)) < 3
            ):
                discriminating += 1
        self.assertEqual(discriminating, 133)
        self.assertEqual(len(self.usable) - discriminating, 255)

    def test_repeated_label_windows_are_counted(self):
        # These windows admit exactly three distinct arrangements, so the option
        # set is fixed by the data and the observed gold is not evenly spread
        # over it: the consensus attack still recovers roughly five in six of
        # them. They stay in the pool -- repeated labels are retries and
        # corrections, the interesting part of EgoOops -- so the residue is
        # pinned here instead of growing unnoticed. See
        # docs/EgoOops_Order_Window_Design.md section 6.
        repeated = [
            window for window in self.usable
            if len(set(window_action_labels(window))) < 3
        ]
        self.assertEqual(len(repeated), 37)

    def test_distinct_label_windows_leak_no_consensus_signal(self):
        for window in self.usable:
            labels = window_action_labels(window)
            if len(set(labels)) < 3:
                continue
            options = window_sequence_options(labels)
            with self.subTest(window=window.window_id):
                self.assertEqual(len(set(_consensus_scores(options))), 1)

    def test_options_are_permutations_of_one_action_multiset(self):
        for window in self.usable:
            labels = window_action_labels(window)
            options = window_sequence_options(labels)
            with self.subTest(window=window.window_id):
                self.assertEqual(len(set(options)), 3)
                self.assertIn(
                    tuple(options[0].split(", then ")),
                    {
                        tuple(f'"{label}"' for label in arrangement)
                        for arrangement in permutations(labels)
                    },
                )


if __name__ == "__main__":
    unittest.main()

"""Tests for instruction alignment, audits, templates, and manifest versioning."""

import copy
import json
import random
import re
import tempfile
import unittest
from collections import Counter
from unittest.mock import patch
from pathlib import Path

from egoproof.adapters import get_adapter
from egoproof.adapters.egooops.audit import build_audit_report
from egoproof.adapters.egooops.localization import LOCALIZATION_WINDOW_SEC
from egoproof.adapters.egooops.templates import (
    DURATION_LONGER,
    DURATION_SAME,
    DURATION_SHORTER,
    build_duration_clip_span,
    duration_comparison_relation,
)
from egoproof.adapters.egooops.prompt_context import (
    MISTAKE_CLASSES,
    assemble_prompt_context,
)
from egoproof.generator import generate_candidates
from egoproof.io import read_json, read_jsonl
from egoproof.models import (
    EventRecord,
    PROVENANCE_CLASSES,
    QuestionRecord,
    ValidationError,
)
from egoproof.templates import TemplateContext
from egoproof.validation import validate_artifact_dir, validate_records
from egoproof.workflow import (
    BENCHMARK_VERSION,
    build_dataset,
    convert_dataset,
    generate_from_events,
)

EGOOOPS_METADATA = (Path(__file__).resolve().parents[1]
                    / "datasets/egooops/EgoOops-annotations/meta/metadata.json")

INSTRUCTIONS = [
    "Put a microplate on a grid of a worksheet.",
    "Take a pair of tweezers out of a bag.",
    "Fill in a table in the worksheet with results, and then write down names "
    "of metals in the worksheet frorm the most reactive one.",
]

BODY = """0.0-2.0   0
2.5-4.5   1
5.0-6.0   1
6.5-7.5   -1  mistakes=3  caption="touch an unrelated object"
8.0-10.0   2
"""

BODY_PATTERN = re.compile(
    r"(\d+(?:\.\d+)?)\s*-\s*(\d+(?:\.\d+)?)\s+(-?\d+)"
    r"(?:\s+mistakes=([\d,]+))?(?:\s+caption=(.+))?"
)


def segments_from_body(body: str) -> list[dict]:
    segments = []
    for line in body.splitlines():
        match = BODY_PATTERN.fullmatch(line.strip())
        if not match:
            raise ValueError(f"bad fixture segment: {line!r}")
        labels = [int(value) for value in match.group(4).split(",")] if match.group(4) else []
        caption = json.loads(match.group(5)) if match.group(5) else ""
        segments.append({
            "startTime": float(match.group(1)),
            "endTime": float(match.group(2)),
            "instruction": int(match.group(3)),
            "labels": labels,
            "caption": caption,
        })
    return segments


def make_source(
    root: Path,
    body: str = BODY,
    *,
    video_id: str = "V001",
) -> Path:
    source = root / "dataset"
    meta = source / "EgoOops-annotations" / "meta"
    meta.mkdir(parents=True)
    (meta / "metadata.json").write_text(json.dumps({
        "videos": [{
            "task_id": "ion",
            "video_id": video_id,
            "segments": segments_from_body(body),
        }],
        "instructions": {"ion": INSTRUCTIONS},
    }), encoding="utf-8")
    (meta / "mistake_classes.json").write_text(
        json.dumps(MISTAKE_CLASSES),
        encoding="utf-8",
    )
    return source


def iter_fixture_events(root: Path, body: str = BODY, **kwargs):
    source = make_source(root, body, **kwargs)
    return list(get_adapter("egooops").iter_events(source, "dev")), source


def fixture_prompt_context(task_id: str = "ion") -> dict:
    return assemble_prompt_context({task_id: INSTRUCTIONS}, MISTAKE_CLASSES)


class DirectSourceTest(unittest.TestCase):
    def test_converter_requires_neither_legacy_labels_nor_microqr(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = make_source(Path(tmp))
            self.assertFalse((source / "labels").exists())
            self.assertFalse(
                (source / "EgoOops-annotations" / "meta" / "microqr").exists()
            )
            events = list(get_adapter("egooops").iter_events(source, "dev"))
        self.assertEqual(len(events), 5)
        self.assertTrue(all(event.source_annotation_ids for event in events))


class InstructionBlockTest(unittest.TestCase):
    def test_aligned_and_unscheduled_instruction_shape(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
        by_index = {event.instruction["index"]: event for event in events}
        resolved = by_index[0].instruction
        self.assertEqual(resolved["text"], "Put a microplate on a grid of a worksheet.")
        self.assertEqual(resolved["membership"], "aligned")
        self.assertEqual(set(resolved), {"index", "text", "membership"})

        unscheduled = by_index[-1].instruction
        self.assertIsNone(unscheduled["text"])
        self.assertEqual(unscheduled["membership"], "unscheduled")

    def test_out_of_range_retained_and_excluded_from_questions(self):
        body = BODY + "10.5-12.0   5\n"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = make_source(root, body)
            out = root / "out"
            build_dataset("egooops", source, "dev", out)
            events = read_jsonl(out / "events.jsonl", EventRecord)
            candidates = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            audit = read_json(out / "converter_audit_report.json")

        out_of_range = [
            event for event in events
            if event.instruction["membership"] == "unresolved"
        ]
        self.assertEqual(len(out_of_range), 1)
        self.assertEqual(out_of_range[0].instruction["index"], 5)
        self.assertIsNone(out_of_range[0].instruction["text"])
        self.assertEqual(out_of_range[0].instruction["membership"], "unresolved")
        excluded_ids = {event.event_id for event in out_of_range}
        for candidate in candidates:
            self.assertFalse(excluded_ids & set(candidate.event_ids))
        self.assertEqual(
            audit["summary"]["out_of_range_instruction_events"],
            sorted(excluded_ids),
        )
        self.assertEqual(audit["summary"]["excluded_from_question_gold"], 1)

    def test_index_below_minus_one_rejected(self):
        body = BODY + "10.5-12.0   -2\n"
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValidationError, "below -1"):
                iter_fixture_events(Path(tmp), body)

class AuditChecksTest(unittest.TestCase):
    def test_fixture_passes_all_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
            report = build_audit_report(events, source_dir=source)
        self.assertEqual(report["errors"], [])
        for name in (
            "source_integrity", "instruction_alignment",
            "temporal_integrity", "mistake_integrity",
        ):
            self.assertEqual(report["checks"][name], "pass", name)
        summary = report["summary"]
        self.assertEqual(summary["events"], 5)
        self.assertEqual(summary["aligned_segments"], 4)
        self.assertEqual(summary["unscheduled_segments"], 1)
        self.assertEqual(summary["unresolved_segments"], 0)
        self.assertEqual(summary["mistake_segments"], 1)
        self.assertEqual(summary["mistake_class_counts"], {"unintended actions": 1})
        self.assertNotIn("microqr_matched_objects", summary)
        self.assertNotIn("microqr_unresolved_mentions", summary)

    def test_mistake_without_caption_fails(self):
        body = BODY.replace(
            '6.5-7.5   -1  mistakes=3  caption="touch an unrelated object"',
            "6.5-7.5   -1  mistakes=3",
        )
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp), body)
            report = build_audit_report(events, source_dir=source)
        self.assertEqual(report["checks"]["mistake_integrity"], "fail")
        self.assertTrue(any("labels/caption mismatch" in error for error in report["errors"]))

    def test_caption_without_mistake_fails(self):
        body = BODY.replace("0.0-2.0   0", '0.0-2.0   0  caption="stray caption"')
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp), body)
            report = build_audit_report(events, source_dir=source)
        self.assertEqual(report["checks"]["mistake_integrity"], "fail")

    def test_multiple_mistake_labels_fail(self):
        body = BODY.replace("mistakes=3", "mistakes=3,1")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp), body)
            report = build_audit_report(events, source_dir=source)
        self.assertEqual(report["checks"]["mistake_integrity"], "fail")
        self.assertTrue(any("more than one" in error for error in report["errors"]))

    def test_overlapping_segments_fail_audit_and_validation(self):
        body = BODY.replace("2.5-4.5   1", "1.5-4.5   1")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp), body)
            report = build_audit_report(events, source_dir=source)
            self.assertEqual(report["checks"]["temporal_integrity"], "fail")
            self.assertTrue(any("overlapping" in error for error in report["errors"]))
            record_report = validate_records(events, [], [], [])
            self.assertTrue(
                any("overlapping" in error for error in record_report["errors"])
            )
            with self.assertRaisesRegex(ValueError, "converter audit failed"):
                convert_dataset("egooops", source, "dev", Path(tmp) / "out")

    def test_media_duration_whitelist(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = make_source(root)
            videos = source / "videos" / "ion"
            videos.mkdir(parents=True)
            (videos / "V001.MP4").write_bytes(b"")
            events = list(get_adapter("egooops").iter_events(source, "dev"))
            # Max annotated end is 10.0; a 9.0 s medium is an unlisted overrun.
            report = build_audit_report(
                events, source_dir=source, media_prober=lambda path: 9.0
            )
            self.assertEqual(report["checks"]["media_duration"]["status"], "fail")
            self.assertTrue(
                any("unexpected annotation overrun" in error for error in report["errors"])
            )
            # A known-exception video with the documented overrun passes.
            known_body = BODY.replace("8.0-10.0   2", "8.0-262.934   2")
            known = make_source(
                root / "known", body=known_body, video_id="S1720002"
            )
            known_videos = known / "videos" / "ion"
            known_videos.mkdir(parents=True)
            (known_videos / "S1720002.MP4").write_bytes(b"")
            known_events = list(get_adapter("egooops").iter_events(known, "dev"))
            report = build_audit_report(
                known_events, source_dir=known, media_prober=lambda path: 262.029
            )
            self.assertEqual(report["checks"]["media_duration"]["status"], "pass")
            self.assertEqual(
                report["checks"]["media_duration"]["measured"]["S1720002"]["overrun"],
                0.905,
            )
            self.assertEqual(report["errors"], [])

    def test_media_duration_not_checked_without_ffprobe_or_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
            report = build_audit_report(events, source_dir=None)
            self.assertEqual(report["checks"]["media_duration"]["status"], "not_checked")
            with patch(
                "egoproof.adapters.egooops.audit.shutil.which", return_value=None
            ):
                report = build_audit_report(events, source_dir=source)
            self.assertEqual(
                report["checks"]["media_duration"],
                {"status": "not_checked", "reason": "ffprobe not available"},
            )


class DurationValueTemplateTest(unittest.TestCase):
    OPTIONS = [
        "under 5 seconds",
        "5 to under 10 seconds",
        "10 to under 20 seconds",
        "20 to under 40 seconds",
        "40 to under 80 seconds",
        "80 seconds or more",
        "cannot determine",
    ]
    BINS = OPTIONS[:6]

    def _duration_seeds(self, source: Path, *, seed: int = 7):
        adapter = get_adapter("egooops")
        events = tuple(adapter.iter_events(source, "dev"))
        dependencies = tuple(adapter.dependency_templates())
        context = TemplateContext(
            dataset="egooops",
            video_id="V001",
            events=events,
            capabilities=adapter.capabilities(),
            dependency_index={item.template_id: item for item in dependencies},
            prompt_context=adapter.prompt_context(source, "dev"),
            rng=random.Random(seed),
            media_duration_sec=max(event.end_sec for event in events) + 10.0,
        )
        template = next(
            item for item in adapter.question_templates()
            if item.template_id == "egooops_e_duration_value_v1"
        )
        return list(template.generate(context))

    def test_half_open_boundaries_skip_unaligned_and_choose_adjacent_false_bin(self):
        durations = [
            4.999, 5.0, 9.999, 10.0, 19.999,
            20.0, 39.999, 40.0, 79.999, 80.0,
        ]
        lines = [f"0.000-{duration:.3f}   0" for duration in durations]
        lines.append("0.000-1.000   -1")
        body = "\n".join(lines) + "\n"

        with tempfile.TemporaryDirectory() as tmp:
            source = make_source(Path(tmp), body)
            seeds = self._duration_seeds(source)
            repeated = self._duration_seeds(source)

        expected_gold = [
            self.OPTIONS[0], self.OPTIONS[1],
            self.OPTIONS[1], self.OPTIONS[2],
            self.OPTIONS[2], self.OPTIONS[3],
            self.OPTIONS[3], self.OPTIONS[4],
            self.OPTIONS[4], self.OPTIONS[5],
        ]
        self.assertEqual([item.gold_answer for item in seeds], expected_gold)
        self.assertEqual(
            [(item.gold_answer, item.false_answer) for item in seeds],
            [(item.gold_answer, item.false_answer) for item in repeated],
        )
        self.assertEqual(len(seeds), len(durations))
        for item in seeds:
            self.assertEqual(list(item.options), self.OPTIONS)
            gold_index = self.OPTIONS.index(item.gold_answer)
            false_index = self.OPTIONS.index(item.false_answer)
            self.assertEqual(abs(gold_index - false_index), 1)

    @unittest.skipUnless(EGOOOPS_METADATA.is_file(), "EgoOops annotations are not in datasets/egooops")
    def test_reference_distribution_remains_populated_and_bounded(self):
        source = Path(__file__).resolve().parents[1] / "datasets" / "egooops"
        seeds = self._duration_seeds(source)
        histogram = Counter(item.gold_answer for item in seeds)

        self.assertEqual(len(seeds), 503)
        self.assertEqual(
            [histogram[option] for option in self.BINS],
            [41, 77, 130, 116, 85, 54],
        )
        self.assertTrue(all(histogram[option] > 0 for option in self.BINS))
        self.assertEqual(histogram["cannot determine"], 0)
        self.assertLessEqual(max(histogram.values()) / len(seeds), 0.30)


class DurationCompareTemplateTest(unittest.TestCase):
    def _compare_seeds(
        self,
        source: Path,
        *,
        seed: int = 7,
        media_duration: float | None = None,
    ):
        adapter = get_adapter("egooops")
        events = tuple(adapter.iter_events(source, "dev"))
        dependencies = tuple(adapter.dependency_templates())
        context = TemplateContext(
            dataset="egooops",
            video_id="V001",
            events=events,
            capabilities=adapter.capabilities(),
            dependency_index={item.template_id: item for item in dependencies},
            prompt_context=adapter.prompt_context(source, "dev"),
            rng=random.Random(seed),
            media_duration_sec=media_duration,
        )
        template = next(
            item for item in adapter.question_templates()
            if item.template_id == "egooops_e_duration_compare_v1"
        )
        return list(template.generate(context)), context.omissions

    def test_hybrid_tie_threshold_boundaries(self):
        self.assertEqual(duration_comparison_relation(10.0, 9.0), DURATION_SAME)
        self.assertEqual(
            duration_comparison_relation(10.001, 9.0),
            DURATION_LONGER,
        )
        self.assertEqual(duration_comparison_relation(100.0, 90.0), DURATION_SAME)
        self.assertEqual(
            duration_comparison_relation(100.0, 89.999),
            DURATION_LONGER,
        )
        self.assertEqual(
            duration_comparison_relation(89.999, 100.0),
            DURATION_SHORTER,
        )
        self.assertEqual(
            duration_comparison_relation(10.0000000004, 9.0),
            DURATION_SAME,
        )

    def test_unique_labels_pair_once_with_seeded_orientation_and_two_clips(self):
        body = "\n".join([
            "0.0-2.0   0",
            "3.0-8.0   1",
            "9.0-11.0   1",
            "12.0-32.0   2",
        ]) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            source = make_source(Path(tmp), body)
            seeds, omissions = self._compare_seeds(
                source,
                seed=11,
                media_duration=40.0,
            )
            repeated, _ = self._compare_seeds(
                source,
                seed=11,
                media_duration=40.0,
            )
        self.assertEqual(len(seeds), 1)
        self.assertEqual(omissions, [])
        self.assertEqual(seeds, repeated)
        seed = seeds[0]
        self.assertEqual(len(seed.event_ids), 2)
        self.assertEqual(set(seed.reference_clip_spans), set(seed.event_ids))
        self.assertNotIn("segment-0001", " ".join(seed.event_ids))
        self.assertNotIn("segment-0002", " ".join(seed.event_ids))
        self.assertEqual(seed.false_answer, DURATION_SAME)
        self.assertIn("about the same amount of time", seed.false_claim)
        self.assertIn(seed.gold_answer, {DURATION_LONGER, DURATION_SHORTER})

    def test_same_gold_uses_seeded_longer_or_shorter_false_relation(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = make_source(
                Path(tmp),
                "0.0-10.0   0\n12.0-21.5   1\n",
            )
            seeds, _ = self._compare_seeds(
                source,
                seed=3,
                media_duration=25.0,
            )
        self.assertEqual(len(seeds), 1)
        self.assertEqual(seeds[0].gold_answer, DURATION_SAME)
        self.assertIn(seeds[0].false_answer, {DURATION_LONGER, DURATION_SHORTER})
        self.assertNotEqual(seeds[0].gold_answer, seeds[0].false_answer)
        self.assertNotIn("about the same", seeds[0].false_claim)

    @unittest.skipUnless(EGOOOPS_METADATA.is_file(), "EgoOops annotations are not in datasets/egooops")
    def test_reference_distribution_is_populated_and_orientation_is_balanced(self):
        source = Path(__file__).resolve().parents[1] / "datasets" / "egooops"
        adapter = get_adapter("egooops")
        events = list(adapter.iter_events(source, "all"))
        dependencies = {
            item.template_id: item for item in adapter.dependency_templates()
        }
        template = next(
            item for item in adapter.question_templates()
            if item.template_id == "egooops_e_duration_compare_v1"
        )
        duration_value_template = next(
            item for item in adapter.question_templates()
            if item.template_id == "egooops_e_duration_value_v1"
        )
        by_video: dict[str, list[EventRecord]] = {}
        for event in events:
            by_video.setdefault(event.video_id, []).append(event)
        rng = random.Random(7)
        seeds = []
        for video_id in sorted(by_video):
            video_events = tuple(sorted(
                by_video[video_id],
                key=lambda item: (
                    item.start_sec, item.end_sec, item.event_id,
                ),
            ))
            context = TemplateContext(
                dataset="egooops",
                video_id=video_id,
                events=video_events,
                capabilities=adapter.capabilities(),
                dependency_index=dependencies,
                prompt_context=adapter.prompt_context(source, "all"),
                rng=rng,
                media_duration_sec=max(item.end_sec for item in video_events) + 10.0,
            )
            # Match production template order: duration-value consumes the
            # shared RNG before duration-compare chooses pair orientations.
            list(duration_value_template.generate(context))
            seeds.extend(template.generate(context))
        histogram = Counter(item.gold_answer for item in seeds)
        self.assertEqual(len(seeds), 1368)
        self.assertEqual(
            histogram,
            Counter({
                DURATION_LONGER: 625,
                DURATION_SHORTER: 605,
                DURATION_SAME: 138,
            }),
        )
        self.assertLessEqual(
            abs(histogram[DURATION_LONGER] - histogram[DURATION_SHORTER])
            / (histogram[DURATION_LONGER] + histogram[DURATION_SHORTER]),
            0.05,
        )


class ClipPolicyTest(unittest.TestCase):
    def test_duration_padding_floor_ratio_ceil_and_media_edges(self):
        body = "\n".join([
            "0.0-1.0   0",
            "10.0-15.0   0",
            "30.0-45.0   0",
            "60.0-110.0   0",
            "130.0-230.0   0",
            "250.0-251.0   0",
        ]) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            events, _ = iter_fixture_events(Path(tmp), body)
        media_duration = 270.0

        self.assertEqual(
            build_duration_clip_span(events[0], events, media_duration),
            [0.0, 2.5],
        )
        self.assertEqual(
            build_duration_clip_span(events[1], events, media_duration),
            [8.5, 16.5],
        )
        self.assertEqual(
            build_duration_clip_span(events[2], events, media_duration),
            [28.5, 46.5],
        )
        self.assertEqual(
            build_duration_clip_span(events[3], events, media_duration),
            [55.0, 115.0],
        )
        self.assertEqual(
            build_duration_clip_span(events[4], events, media_duration),
            [120.0, 240.0],
        )
        self.assertEqual(
            build_duration_clip_span(events[5], events, media_duration),
            [248.5, 270.0],
        )
        self.assertEqual(
            build_duration_clip_span(events[2], [events[2]], media_duration),
            [0.0, media_duration],
        )

    def test_candidate_questions_have_question_level_clip_spans(self):
        adapter = get_adapter("egooops")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
            prompt_context = adapter.prompt_context(source, "dev")
        omissions: list[dict] = []
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            list(adapter.dependency_templates()),
            tuple(
                template for template in adapter.question_templates()
                if template.definition.status == "active"
            ),
            media_durations={"V001": 12.0},
            prompt_context=prompt_context,
            omissions=omissions,
        )
        self.assertTrue(questions)
        self.assertEqual(
            len({question.question_id for question in questions}),
            len(questions),
        )
        for question in questions:
            if question.template_id == "egooops_e_temporal_localization_v1":
                span = question.reference_clip_spans[question.event_ids[0]]
                self.assertAlmostEqual(
                    span[1] - span[0], LOCALIZATION_WINDOW_SEC, places=6
                )
            elif question.template_id in {
                "egooops_e_window_order_v1",
                "egooops_c1_window_order_consistency_v1",
            }:
                # One contiguous span covering the window, repeated per event.
                window_events = [
                    next(item for item in events if item.event_id == event_id)
                    for event_id in question.event_ids
                ]
                expected = [
                    min(event.start_sec for event in window_events),
                    max(event.end_sec for event in window_events),
                ]
                for event_id in question.event_ids:
                    self.assertEqual(
                        question.reference_clip_spans[event_id], expected
                    )
            else:
                for event_id in question.event_ids:
                    event = next(item for item in events if item.event_id == event_id)
                    self.assertEqual(
                        question.reference_clip_spans[event_id],
                        event.evidence["event_span"],
                    )
        self.assertEqual(
            {item["reason"] for item in omissions},
            # Every fixture segment is shorter than the localization frame
            # floor, so placement never gets as far as the 12 s source.
            {"action_below_frame_floor", "balance_downsampled_correct"},
        )

    def test_provenance_link_parent_never_materializes_item_links(self):
        """The duration pair is the manifest's only provenance link.

        Both duration templates are blocked, so the generation paths that honour
        template status never emit them. Generating with the full template set
        keeps the provenance-link path covered: the parent's binned value is
        neither necessary nor sufficient for the comparison, so the edge never
        materializes item links.
        """
        adapter = get_adapter("egooops")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
            prompt_context = adapter.prompt_context(source, "dev")
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            list(adapter.dependency_templates()),
            adapter.question_templates(),
            media_durations={"V001": 12.0},
            prompt_context=prompt_context,
        )
        comparison = next(
            item for item in questions
            if item.template_id == "egooops_e_duration_compare_v1"
        )
        self.assertEqual(len(comparison.event_ids), 2)
        self.assertEqual(len(comparison.reference_clip_spans), 2)
        self.assertEqual(comparison.upstream_question_ids, [])
        for question in questions:
            if question.template_id == "egooops_e_duration_value_v1":
                self.assertEqual(question.upstream_question_ids, [])
                self.assertEqual(question.downstream_question_ids, [])

    def test_missing_media_skips_duration_and_records_omissions(self):
        adapter = get_adapter("egooops")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
            prompt_context = adapter.prompt_context(source, "dev")
        omissions: list[dict] = []
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            adapter.dependency_templates(),
            adapter.question_templates(),
            prompt_context=prompt_context,
            omissions=omissions,
        )
        self.assertFalse(any(
            item.template_id == "egooops_e_duration_value_v1"
            for item in questions
        ))
        self.assertEqual(
            sum(
                item["reason"] == "missing_media_duration"
                and item["template_id"].startswith("egooops_e_duration_")
                for item in omissions
            ),
            5,
        )

    def test_known_media_overrun_omits_every_question_for_event(self):
        adapter = get_adapter("egooops")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp), "0.0-5.0   0\n")
            prompt_context = adapter.prompt_context(source, "dev")
        omissions: list[dict] = []
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            adapter.dependency_templates(),
            adapter.question_templates(),
            media_durations={"V001": 1.5},
            prompt_context=prompt_context,
            omissions=omissions,
        )
        self.assertEqual(questions, [])
        self.assertTrue(omissions)
        self.assertEqual(
            {item["reason"] for item in omissions},
            {"annotation_exceeds_media_duration"},
        )

    def test_question_clip_schema_and_policy_validation(self):
        adapter = get_adapter("egooops")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp))
            prompt_context = adapter.prompt_context(source, "dev")
        dependencies = list(adapter.dependency_templates())
        template_objects = list(adapter.question_templates())
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            dependencies,
            template_objects,
            media_durations={"V001": 12.0},
            prompt_context=prompt_context,
        )
        exact = next(
            item for item in questions
            if item.template_id == "egooops_e_step_existence_v1"
        )

        for spans in (
            {},
            {**exact.reference_clip_spans, "extra": [0.0, 1.0]},
            {exact.event_ids[0]: [float("nan"), 1.0]},
            {exact.event_ids[0]: [1.0, 1.0]},
        ):
            invalid = copy.deepcopy(exact)
            invalid.reference_clip_spans = spans
            with self.subTest(spans=spans):
                with self.assertRaises(ValidationError):
                    invalid.validate()

        padded_non_duration = copy.deepcopy(exact)
        event = next(item for item in events if item.event_id == exact.event_ids[0])
        padded_non_duration.reference_clip_spans[event.event_id] = [
            event.start_sec,
            event.end_sec + 0.5,
        ]
        report = validate_records(
            events,
            [padded_non_duration],
            dependencies,
            [item.definition for item in template_objects],
            media_durations={"V001": 12.0},
        )
        self.assertTrue(any(
            "non-duration clip must equal event span" in error
            for error in report["errors"]
        ))

        duration = copy.deepcopy(next(
            item for item in questions
            if item.template_id == "egooops_e_duration_value_v1"
        ))
        duration.reference_clip_spans[duration.event_ids[0]][1] -= 0.1
        report = validate_records(
            events,
            [duration],
            dependencies,
            [item.definition for item in template_objects],
            media_durations={"V001": 12.0},
        )
        self.assertTrue(any(
            "duration clip policy mismatch" in error
            for error in report["errors"]
        ))


class ExecutionMistakeC3TemplateTest(unittest.TestCase):
    """Contract C3 defined-step fulfilment/taxonomy probes (label audit §7.9)."""

    BODY = "\n".join([
        '0.0-2.0    0  mistakes=0  caption="wrong object"',
        '2.5-4.5    0',
        '5.0-6.0    0',
        '6.5-8.5    1  mistakes=4  caption="wrong way"',
        '9.0-11.0   2  mistakes=3  caption="accident defined"',
        '11.5-13.5  2',
        '14.0-16.0  2  mistakes=5  caption="other defined"',
        '16.5-18.5  -1  mistakes=3  caption="accident undefined"',
    ]) + "\n"

    def _generate(self, source, events, prompt_context):
        adapter = get_adapter("egooops")
        omissions: list[dict] = []
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            adapter.dependency_templates(),
            adapter.question_templates(),
            media_durations={"V001": 20.0},
            prompt_context=prompt_context,
            omissions=omissions,
        )
        return questions, omissions

    def test_negative_pairing_downsampling_and_taxonomy_scope(self):
        adapter = get_adapter("egooops")
        with tempfile.TemporaryDirectory() as tmp:
            events, source = iter_fixture_events(Path(tmp), self.BODY)
            prompt_context = adapter.prompt_context(source, "dev")
        questions, omissions = self._generate(source, events, prompt_context)

        fulfilment = [
            item for item in questions
            if item.template_id == "egooops_c3_execution_fulfilment_v1"
        ]
        taxonomy = [
            item for item in questions
            if item.template_id == "egooops_c3_fulfilment_taxonomy_v1"
        ]
        fulfilment_omissions = [
            item for item in omissions
            if item["template_id"] == "egooops_c3_execution_fulfilment_v1"
        ]
        taxonomy_omissions = [
            item for item in omissions
            if item["template_id"] == "egooops_c3_fulfilment_taxonomy_v1"
        ]

        # Object (idx0) and Accident-defined (idx2) each find a same-instruction
        # correct negative; Way (idx1) has no correct idx1 occurrence at all.
        self.assertEqual(len(fulfilment), 4)
        self.assertEqual(
            Counter(item.gold_answer for item in fulfilment),
            Counter({
                "does not fulfil the standard procedure": 2,
                "fulfils the standard procedure": 2,
            }),
        )
        self.assertEqual(
            Counter(item["reason"] for item in fulfilment_omissions),
            Counter({
                "no_same_instruction_negative": 1,
                "not_selected_negative": 1,
            }),
        )

        # Taxonomy is scoped to exactly the mistakes that materialized a
        # fulfilment question (Object, Accident-defined) — Way is excluded
        # here too even though it independently satisfies C3 eligibility.
        self.assertEqual(len(taxonomy), 2)
        self.assertEqual(
            {item.gold_answer for item in taxonomy},
            {"working with wrong objects", "unintended actions"},
        )
        self.assertEqual(
            Counter(item["reason"] for item in taxonomy_omissions),
            Counter({"no_matching_fulfilment_question": 1}),
        )

        # Others(defined) and Accident(undefined) never enter either template.
        c3_event_ids = {
            event_id
            for item in fulfilment + taxonomy
            for event_id in item.event_ids
        }
        others_event = next(
            event for event in events
            if event.mistake["label_names"] == ["others"]
        )
        undefined_accident_event = next(
            event for event in events
            if event.instruction["membership"] == "unscheduled"
        )
        self.assertNotIn(others_event.event_id, c3_event_ids)
        self.assertNotIn(undefined_accident_event.event_id, c3_event_ids)

    @unittest.skipUnless(EGOOOPS_METADATA.is_file(), "EgoOops annotations are not in datasets/egooops")
    def test_reference_distribution_matches_object_way_accident_defined_counts(self):
        adapter = get_adapter("egooops")
        source = Path(__file__).resolve().parents[1] / "datasets" / "egooops"
        events = list(adapter.iter_events(source, "all"))
        media_durations = {
            video_id: max(
                event.end_sec for event in events if event.video_id == video_id
            ) + 100.0
            for video_id in {event.video_id for event in events}
        }
        prompt_context = adapter.prompt_context(source, "all")
        questions = generate_candidates(
            events,
            adapter.capabilities(),
            adapter.dependency_templates(),
            adapter.question_templates(),
            media_durations=media_durations,
            prompt_context=prompt_context,
        )
        fulfilment = [
            item for item in questions
            if item.template_id == "egooops_c3_execution_fulfilment_v1"
        ]
        taxonomy = [
            item for item in questions
            if item.template_id == "egooops_c3_fulfilment_taxonomy_v1"
        ]

        self.assertEqual(len(fulfilment), 100)
        self.assertEqual(
            Counter(item.gold_answer for item in fulfilment),
            Counter({
                "fulfils the standard procedure": 50,
                "does not fulfil the standard procedure": 50,
            }),
        )
        self.assertEqual(len(taxonomy), 50)
        self.assertEqual(
            Counter(item.gold_answer for item in taxonomy),
            Counter({
                "working in the wrong way or moving": 21,
                "working with wrong objects": 20,
                "unintended actions": 9,
            }),
        )
        self.assertEqual(
            {item.event_ids[0] for item in taxonomy},
            {
                item.event_ids[0] for item in fulfilment
                if item.gold_answer == "does not fulfil the standard procedure"
            },
        )


class TemplateActivationTest(unittest.TestCase):
    def test_default_build_skips_blocked_duration_templates_entirely(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = make_source(root)
            out = root / "out"
            report = build_dataset("egooops", source, "dev", out)
            self.assertTrue(report["schema_valid"])
            candidates = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            manifest = read_json(out / "dataset_manifest.json")
            omissions = read_jsonl(out / "generation_omissions.jsonl")
            templates = read_json(out / "question_templates.json")
        used_templates = {item.template_id for item in candidates}
        self.assertNotIn("egooops_e_duration_compare_v1", used_templates)
        self.assertNotIn("egooops_e_duration_value_v1", used_templates)
        self.assertEqual(
            {
                item["template_id"] for item in templates
                if item.get("status") == "blocked"
            },
            {"egooops_e_duration_value_v1", "egooops_e_duration_compare_v1"},
        )
        # A blocked template never runs, so it records no omissions either --
        # unlike an active template that generation filters event by event.
        self.assertFalse(any(
            item["template_id"].startswith("egooops_e_duration_")
            for item in omissions
        ))
        self.assertEqual(manifest["counts"]["question_templates"], 12)
        self.assertEqual(manifest["counts"]["question_templates_blocked"], 2)
        self.assertEqual(
            manifest["counts"]["generation_omissions"],
            len(omissions),
        )
        self.assertIn("generation_omissions", manifest["outputs"])
        self.assertIs(manifest["generation_parameters"]["include_blocked"], False)

    def test_include_blocked_runs_duration_templates_and_records_omissions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = make_source(root)
            out = root / "out"
            report = build_dataset("egooops", source, "dev", out, include_blocked=True)
            self.assertTrue(report["schema_valid"])
            candidates = read_jsonl(
                out / "candidate_questions.jsonl", QuestionRecord
            )
            manifest = read_json(out / "dataset_manifest.json")
            omissions = read_jsonl(out / "generation_omissions.jsonl")
            used_templates = {item.template_id for item in candidates}
            # The fixture carries no media durations, so the templates now run
            # but every candidate is dropped for want of a clip span.
            self.assertNotIn("egooops_e_duration_compare_v1", used_templates)
            self.assertNotIn("egooops_e_duration_value_v1", used_templates)
            for template_id in (
                "egooops_e_duration_value_v1", "egooops_e_duration_compare_v1",
            ):
                self.assertTrue(any(
                    item["template_id"] == template_id
                    and item["reason"] == "missing_media_duration"
                    for item in omissions
                ), template_id)
            self.assertIs(manifest["generation_parameters"]["include_blocked"], True)

    def test_generate_cli_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = make_source(root)
            out = root / "out"
            convert_dataset("egooops", source, "dev", out)
            questions = generate_from_events(
                out / "events.jsonl",
                out / "candidate_questions.jsonl",
                include_blocked=True,
            )
            used_templates = {item.template_id for item in questions}
            self.assertNotIn("egooops_e_duration_compare_v1", used_templates)


class ManifestAndSchemaTest(unittest.TestCase):
    def test_manifest_versioning_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = make_source(root)
            out = root / "out"
            build_dataset(
                "egooops", source, "dev", out,
                download_date="2026-07-01", media_checksums="stat",
            )
            manifest = read_json(out / "dataset_manifest.json")
        versioning = manifest["versioning"]
        self.assertEqual(
            set(versioning),
            {
                "annotation_repo_commit", "converter_commit", "dataset_download_date",
                "shared_schema_version", "audit_signoff", "media_checksum_policy",
                "media_checksums",
            },
        )
        # The fixture annotation directory is not a git checkout.
        self.assertIsNone(versioning["annotation_repo_commit"])
        self.assertEqual(versioning["dataset_download_date"], "2026-07-01")
        self.assertEqual(versioning["shared_schema_version"], "5.0")
        self.assertEqual(manifest["benchmark_version"], BENCHMARK_VERSION)
        self.assertEqual(manifest["schema_version"], "5.0")
        self.assertEqual(versioning["audit_signoff"], {"date": None, "reviewer": None})
        self.assertEqual(versioning["media_checksum_policy"], "stat")

    def test_provenance_classes_are_valid(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, _ = iter_fixture_events(Path(tmp))
        for event in events:
            self.assertTrue(event.provenance)
            self.assertTrue(set(event.provenance.values()) <= PROVENANCE_CLASSES)
            self.assertNotIn("source", event.provenance.values())
            self.assertNotIn("evidence.clip_span", event.provenance)
            self.assertNotIn("instruction.action_object_pairs", event.provenance)
            self.assertNotIn("clip_span", event.evidence)
            self.assertNotIn("provenance", event.evidence)

    def test_schema_4_1_records_are_rejected_on_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, _ = iter_fixture_events(Path(tmp))
        old_record = events[0].to_dict()
        old_record["schema_version"] = "4.1"
        with self.assertRaisesRegex(ValidationError, "schema_version"):
            EventRecord.from_dict(old_record)

    def test_instruction_block_consistency_enforced(self):
        event = EventRecord(
            dataset_id="egooops", task_id="ion", video_id="V001",
            source_segment_index=0, event_id="egooops:ion:V001:segment-0000",
            event={"start_sec": 0.0, "end_sec": 1.0, "duration_sec": 1.0},
            evidence={
                "event_span": [0.0, 1.0],
                "event_fully_observed": None, "sampled_timestamps": None,
            },
            source_annotation_ids=["meta/metadata.json::V001::segments[0]"],
            instruction={
                "index": -1, "text": None,
                "membership": "aligned",
            },
        )
        with self.assertRaisesRegex(ValidationError, "aligned instruction"):
            event.validate()


class AuditSection6ShapeTest(unittest.TestCase):
    """Emitted evidence records must match label audit section 6/6.1."""

    SECTION6_TOP_LEVEL_KEYS = {
        "schema_version", "dataset_id", "task_id", "video_id",
        "source_segment_index", "event_id", "event", "instruction",
        "mistake", "evidence", "source_annotation_ids", "provenance",
    }

    def test_record_shape_matches_section_6(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, _ = iter_fixture_events(Path(tmp))
        for event in events:
            record = event.to_dict()
            self.assertEqual(set(record), self.SECTION6_TOP_LEVEL_KEYS)
            self.assertEqual(record["dataset_id"], "egooops")
            self.assertEqual(
                record["event_id"],
                f"egooops:{record['task_id']}:{record['video_id']}"
                f":segment-{record['source_segment_index']:04d}",
            )
            self.assertEqual(
                set(record["event"]), {"start_sec", "end_sec", "duration_sec"}
            )
            self.assertEqual(
                record["event"]["duration_sec"],
                record["event"]["end_sec"] - record["event"]["start_sec"],
            )
            self.assertEqual(
                set(record["instruction"]), {"index", "text", "membership"}
            )
            self.assertEqual(set(record["mistake"]), {
                "is_mistake", "is_correct", "label_indices", "label_names",
                "description",
            })
            self.assertEqual(set(record["evidence"]), {
                "event_span", "event_fully_observed",
                "sampled_timestamps",
            })
            self.assertEqual(
                record["evidence"]["event_span"],
                [record["event"]["start_sec"], record["event"]["end_sec"]],
            )
            self.assertNotIn("clip_span", record["evidence"])
            self.assertEqual(
                record["source_annotation_ids"],
                [
                    f"meta/metadata.json::{record['video_id']}"
                    f"::segments[{record['source_segment_index']}]"
                ],
            )

    def test_mistake_block_follows_section_7_1(self):
        with tempfile.TemporaryDirectory() as tmp:
            events, _ = iter_fixture_events(Path(tmp))
        mistakes = [event for event in events if event.mistake["is_mistake"]]
        correct = [event for event in events if event.mistake["is_correct"]]
        self.assertEqual(len(mistakes), 1)
        self.assertEqual(len(correct), 4)
        mistake = mistakes[0].mistake
        # Ordered per-index lookup against mistake_classes.json.
        self.assertEqual(mistake["label_indices"], [3])
        self.assertEqual(mistake["label_names"], ["unintended actions"])
        self.assertEqual(mistake["description"], "touch an unrelated object")
        for event in correct:
            self.assertEqual(event.mistake["label_indices"], [])
            self.assertEqual(event.mistake["label_names"], [])
            self.assertIsNone(event.mistake["description"])

    def test_invalid_mistake_index_rejected(self):
        body = BODY.replace("mistakes=3", "mistakes=9")
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValidationError, "mistake-class index"):
                iter_fixture_events(Path(tmp), body)


if __name__ == "__main__":
    unittest.main()

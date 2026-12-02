import json
import tempfile
import unittest
from pathlib import Path

from egoproof.adapters.egooops.microqr import MICROQR_SCAN_POLICY_VERSION
from egoproof.adapters.egooops.prompt_context import (
    MICROQR_LEGEND_POLICY_VERSION,
    MISTAKE_CLASSES,
    assemble_prompt_context,
    build_authoritative_spec,
    build_prompt_context,
)
from egoproof.models import EventRecord, ValidationError


INSTRUCTIONS = ["Connect switch S1 to the battery box."]


def event(
    event_id: str,
    *,
    video_id: str = "V001",
    start: float = 10.0,
    end: float = 12.5,
) -> EventRecord:
    return EventRecord(
        dataset_id="egooops",
        task_id="electronics",
        video_id=video_id,
        source_segment_index=0,
        event_id=event_id,
        event={"start_sec": start, "end_sec": end, "duration_sec": end - start},
        evidence={
            "event_span": [start, end],
            "event_fully_observed": None,
            "sampled_timestamps": None,
        },
        source_annotation_ids=["meta/metadata.json::fixture"],
        instruction={"index": 0, "text": INSTRUCTIONS[0], "membership": "aligned"},
        mistake={
            "is_mistake": False,
            "is_correct": True,
            "label_indices": [],
            "label_names": [],
            "description": None,
        },
    )


def microqr_context(*, available_video: str = "V001") -> dict:
    return assemble_prompt_context(
        {"electronics": INSTRUCTIONS},
        MISTAKE_CLASSES,
        microqr={
            "available_videos": [available_video],
            "fps": 2.0,
            "inventory": {
                "electronics": {"1": "battery box", "2": "switch S1"},
            },
            "policy_version": MICROQR_LEGEND_POLICY_VERSION,
            "scan_policy_version": MICROQR_SCAN_POLICY_VERSION,
            "sightings": {
                available_video: [
                    {
                        "grid": "r1c1",
                        "hit_count": 5,
                        "marker": "1",
                        "t_end": 12.0,
                        "t_start": 10.0,
                    },
                    {
                        "grid": "r2c2",
                        "hit_count": 1,
                        "marker": "2",
                        "t_end": 12.5,
                        "t_start": 12.5,
                    },
                ],
            },
            "video_tasks": {available_video: "electronics"},
        },
    )


def source_tree(root: Path, *, write_jsonl: bool = True, object_name: str = "battery box") -> Path:
    source = root / "dataset"
    meta = source / "EgoOops-annotations" / "meta"
    inventory = meta / "microqr"
    sightings = source / "derived" / "microqr_sightings"
    inventory.mkdir(parents=True)
    sightings.mkdir(parents=True)
    (meta / "metadata.json").write_text(json.dumps({
        "videos": [{
            "task_id": "electronics",
            "video_id": "V001",
            "segments": [{
                "startTime": 10.0,
                "endTime": 12.5,
                "instruction": 0,
                "labels": [],
                "caption": "",
            }],
        }],
        "instructions": {"electronics": INSTRUCTIONS},
    }), encoding="utf-8")
    (meta / "mistake_classes.json").write_text(
        json.dumps(MISTAKE_CLASSES), encoding="utf-8"
    )
    (inventory / "electronics.json").write_text(
        json.dumps({"1": "battery box"}), encoding="utf-8"
    )
    (sightings / "report.json").write_text(json.dumps({
        "fps": 2.0,
        "policy_version": MICROQR_SCAN_POLICY_VERSION,
        "results": [{
            "status": "completed",
            "task_id": "electronics",
            "video_id": "V001",
        }],
    }), encoding="utf-8")
    if write_jsonl:
        (sightings / "V001.jsonl").write_text(json.dumps({
            "decode_modes": ["native", "up2"],
            "decoder_version": "3.1.1",
            "grid": "r1c1",
            "hit_count": 3,
            "marker": "1",
            "object_name": object_name,
            "policy_version": MICROQR_SCAN_POLICY_VERSION,
            "t_end": 11.0,
            "t_start": 10.0,
            "task_id": "electronics",
            "video_id": "V001",
        }) + "\n", encoding="utf-8")
    return source


class MicroQRMatchingTest(unittest.TestCase):
    def test_half_open_matching_relative_times_and_three_anchor_cap(self):
        item = event("event-1", start=10.2, end=12.5)
        spec = build_authoritative_spec(
            "step_existence",
            "electronics",
            [item],
            microqr_context(),
            {item.event_id: [10.2, 12.5]},
        )
        text = spec["text"]
        self.assertIn("battery box (marker 1): 4 decoded frames", text)
        self.assertIn(
            "anchors 0.3s upper-left (r1c1), 0.8s upper-left (r1c1), "
            "1.8s upper-left (r1c1)",
            text,
        )
        self.assertNotIn("switch S1 (marker 2):", text)
        diagnostics = spec["microqr_diagnostics"]
        self.assertEqual(diagnostics["matched_hit_count"], 4)
        self.assertEqual(diagnostics["rendered_anchor_count"], 3)
        self.assertEqual(diagnostics["legend_marker_count"], 1)

    def test_start_is_included_and_end_is_excluded(self):
        item = event("event-1")
        spec = build_authoritative_spec(
            "step_existence",
            "electronics",
            [item],
            microqr_context(),
            {item.event_id: [10.0, 12.5]},
        )
        self.assertIn("battery box (marker 1): 5 decoded frames", spec["text"])
        self.assertNotIn("switch S1 (marker 2):", spec["text"])

    def test_duplicate_spans_are_one_segment_but_overlaps_stay_independent(self):
        first = event("event-1")
        second = event("event-2")
        context = microqr_context()
        duplicate = build_authoritative_spec(
            "duration_compare",
            "electronics",
            [first, second],
            context,
            {first.event_id: [10.0, 12.5], second.event_id: [10.0, 12.5]},
        )
        self.assertEqual(len(duplicate["microqr_diagnostics"]["segments"]), 1)
        self.assertNotIn("Segment 2:", duplicate["text"])

        overlapping = build_authoritative_spec(
            "duration_compare",
            "electronics",
            [first, second],
            context,
            {first.event_id: [10.0, 11.5], second.event_id: [11.0, 12.5]},
        )
        self.assertEqual(len(overlapping["microqr_diagnostics"]["segments"]), 2)
        self.assertIn("Segment 2:", overlapping["text"])
        self.assertEqual(
            overlapping["microqr_diagnostics"]["matched_hit_count"], 6
        )

    def test_available_video_without_span_hits_is_explicit(self):
        item = event("event-1", start=20.0, end=21.0)
        spec = build_authoritative_spec(
            "step_existence",
            "electronics",
            [item],
            microqr_context(),
            {item.event_id: [20.0, 21.0]},
        )
        self.assertIn("Segment 1: no marker decoded.", spec["text"])
        self.assertEqual(spec["microqr_diagnostics"]["legend_marker_count"], 0)

    def test_unavailable_video_omits_the_entire_legend(self):
        item = event("event-1", video_id="V002")
        spec = build_authoritative_spec(
            "step_existence",
            "electronics",
            [item],
            microqr_context(),
            {item.event_id: [10.0, 12.5]},
        )
        self.assertNotIn("Object markers", spec["text"])
        self.assertNotIn("microqr_diagnostics", spec)

    def test_absent_sightings_directory_preserves_legacy_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = source_tree(Path(temporary))
            sightings = source / "derived" / "microqr_sightings"
            for path in sightings.iterdir():
                path.unlink()
            sightings.rmdir()
            context = build_prompt_context(source)
        self.assertNotIn("microqr", context)

    def test_completed_scan_requires_jsonl_and_matching_object_name(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = source_tree(Path(temporary), write_jsonl=False)
            with self.assertRaisesRegex(ValidationError, "has no JSONL"):
                build_prompt_context(source)
        with tempfile.TemporaryDirectory() as temporary:
            source = source_tree(Path(temporary), object_name="wrong name")
            with self.assertRaisesRegex(ValidationError, "object name mismatch"):
                build_prompt_context(source)

    def test_loader_normalizes_complete_scan(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = source_tree(Path(temporary))
            context = build_prompt_context(source)
        microqr = context["microqr"]
        self.assertEqual(microqr["available_videos"], ["V001"])
        self.assertEqual(microqr["sightings"]["V001"], [{
            "grid": "r1c1",
            "hit_count": 3,
            "marker": "1",
            "t_end": 11.0,
            "t_start": 10.0,
        }])


if __name__ == "__main__":
    unittest.main()

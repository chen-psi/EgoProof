import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from egoproof.adapters.egooops.microqr import (
    Detection,
    Observation,
    ScanJob,
    build_jobs,
    consolidate_detections,
    discover_videos,
    grid_for_bbox,
    load_inventory,
    merge_tracks,
    normalize_bbox,
    render_sightings_text,
    run_microqr_scan,
    scan_video,
)
from egoproof.cli import build_parser


class EgoOopsMicroQRTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.source = self.root / "egooops"
        self.videos = self.source / "videos"
        self.inventory_dir = (
            self.source / "EgoOops-annotations" / "meta" / "microqr"
        )
        self.inventory_dir.mkdir(parents=True)
        (self.inventory_dir / "electronics.json").write_text(
            json.dumps({"1": "battery box", "2": "switch S1", "3": "switch S2"}),
            encoding="utf-8",
        )
        (self.inventory_dir / "ion.json").write_text(
            json.dumps({"1": "copper", "8": "microplate"}),
            encoding="utf-8",
        )
        for task_id, video_ids in {
            "electronics": ["S1790001", "S1790002"],
            "ion": ["S1720001"],
        }.items():
            task_dir = self.videos / task_id
            task_dir.mkdir(parents=True)
            for video_id in video_ids:
                (task_dir / f"{video_id}.MP4").write_bytes(b"video")

    def tearDown(self):
        self.temporary.cleanup()

    def test_discovers_and_filters_nested_source_videos(self):
        self.assertEqual(
            [(task, path.stem) for task, path in discover_videos(self.source)],
            [
                ("electronics", "S1790001"),
                ("electronics", "S1790002"),
                ("ion", "S1720001"),
            ],
        )
        self.assertEqual(
            [path.stem for _, path in discover_videos(self.source, task="ion")],
            ["S1720001"],
        )
        self.assertEqual(
            [path.stem for _, path in discover_videos(
                self.source, video_id="S1790002"
            )],
            ["S1790002"],
        )

    def test_load_inventory_normalizes_order_and_rejects_bad_entries(self):
        inventory = load_inventory(self.inventory_dir / "electronics.json")
        self.assertEqual(
            list(inventory.items()),
            [("1", "battery box"), ("2", "switch S1"), ("3", "switch S2")],
        )
        invalid = self.inventory_dir / "invalid.json"
        invalid.write_text(json.dumps({"x": "object"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "invalid MicroQR marker"):
            load_inventory(invalid)

    def test_build_jobs_uses_canonical_derived_paths(self):
        output = self.source / "derived" / "microqr_sightings"
        jobs = build_jobs(
            self.source, output, task="electronics", video_id="S1790001"
        )
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].jsonl_path, output / "S1790001.jsonl")
        self.assertEqual(jobs[0].text_path, output / "S1790001.txt")
        self.assertEqual(
            jobs[0].inventory_path, self.inventory_dir / "electronics.json"
        )

    def test_normalizes_upscaled_bbox_and_quantizes_grid(self):
        bbox = normalize_bbox(
            [(20, 40), (60, 40), (60, 80), (20, 80)], scale=2
        )
        self.assertEqual(bbox, (10.0, 20.0, 30.0, 40.0))
        self.assertEqual(
            grid_for_bbox(bbox, width=90, height=90),
            "r2c1",
        )
        self.assertEqual(
            grid_for_bbox((80, 80, 100, 100), width=90, height=90),
            "r3c3",
        )

    def test_whitelists_deduplicates_and_confirms_reliable_markers(self):
        inventory = {"1": "battery box", "2": "switch S1", "3": "switch S2"}

        def detection(frame, marker, mode, grid="r1c1"):
            return Detection(
                frame_index=frame,
                t_sec=frame / 2,
                marker=marker,
                bbox=(0, 0, 10, 10),
                grid=grid,
                mode=mode,
            )

        confirmed, weak, invalid = consolidate_detections([
            detection(0, "1", "native"),
            detection(1, "1", "up2"),
            detection(3, "2", "native"),
            detection(3, "2", "up2"),
            detection(4, "3", "native"),
            detection(5, "999", "up2"),
        ], inventory)

        self.assertEqual(
            [(item.frame_index, item.marker, item.modes) for item in confirmed],
            [
                (0, "1", ("native",)),
                (1, "1", ("up2",)),
                (3, "2", ("native", "up2")),
            ],
        )
        self.assertEqual([(item.frame_index, item.marker) for item in weak], [(4, "3")])
        self.assertEqual([item.marker for item in invalid], ["999"])

    def test_merges_only_adjacent_observations_in_the_same_grid(self):
        inventory = {"1": "battery box"}

        def observation(frame, t_sec, grid):
            return Observation(
                frame_index=frame,
                t_sec=t_sec,
                marker="1",
                bbox=(0, 0, 10, 10),
                grid=grid,
                modes=("up2",),
            )

        tracks = merge_tracks([
            observation(0, 0.0, "r1c1"),
            observation(1, 0.5, "r1c1"),
            observation(4, 2.0, "r1c1"),
            observation(5, 2.5, "r2c1"),
        ], inventory, decoder_version="3.1.1")

        self.assertEqual(len(tracks), 3)
        self.assertEqual(
            (tracks[0]["t_start"], tracks[0]["t_end"], tracks[0]["hit_count"]),
            (0.0, 0.5, 2),
        )
        self.assertEqual(tracks[1]["grid"], "r1c1")
        self.assertEqual(tracks[2]["grid"], "r2c1")

    def test_text_contains_inventory_tracks_and_honesty_controls(self):
        text = render_sightings_text(
            task_id="electronics",
            video_id="S1790001",
            inventory={"1": "battery box", "2": "switch S1"},
            tracks=[{
                "grid": "r1c1",
                "hit_count": 3,
                "marker": "2",
                "object_name": "switch S1",
                "t_end": 2.0,
                "t_start": 1.0,
            }],
        )
        self.assertIn("1 = battery box; 2 = switch S1", text)
        self.assertIn("switch S1 (marker 2): 1.0-2.0s, upper-left (r1c1)", text)
        self.assertIn("absence does not prove the object is absent", text)
        self.assertIn("No marker is associated with the hand", text)

    def test_legacy_pair_without_manifest_is_not_treated_as_complete(self):
        output = self.root / "output"
        output.mkdir()
        job = build_jobs(self.source, output, video_id="S1790001")[0]
        job.jsonl_path.write_text("{}\n")
        job.text_path.write_text("existing\n")
        with mock.patch("egoproof.adapters.egooops.microqr.subprocess.check_output",
                        return_value="ffmpeg test\n"), mock.patch.dict(
                            "sys.modules", {"cv2": None}):
            with self.assertRaises(ImportError):
                scan_video(job)

    def test_decoder_restores_four_corners_from_double_scale(self):
        import sys
        from types import SimpleNamespace
        from egoproof.adapters.egooops.microqr import _decode_frame
        points = [SimpleNamespace(x=x, y=y) for x, y in [(20, 40), (60, 40), (60, 80), (20, 80)]]
        barcode = SimpleNamespace(text="1", position=SimpleNamespace(
            top_left=points[0], top_right=points[1], bottom_right=points[2], bottom_left=points[3]))
        decoder = SimpleNamespace(read_barcodes=lambda *a, **k: [barcode],
                                  BarcodeFormat=SimpleNamespace(MicroQRCode=1))
        with mock.patch.dict(sys.modules, {"zxingcpp": decoder}):
            hit = _decode_frame(None, frame_index=2, t_sec=1., width=90, height=90,
                                mode="up2", scale=2)[0]
        self.assertEqual(hit.corners, ((10., 20.), (30., 20.), (30., 40.), (10., 40.)))
        self.assertEqual(hit.bbox, (10., 20., 30., 40.))

    def test_resume_requires_matching_input_and_output_hashes(self):
        from egoproof.benchmark.common import sha256_file
        from egoproof.adapters.egooops.microqr import MICROQR_SCAN_POLICY_VERSION, MICROQR_SCHEMA_VERSION
        output = self.root / "resume"
        output.mkdir()
        job = build_jobs(self.source, output, video_id="S1790001")[0]
        job.jsonl_path.write_text("")
        job.text_path.write_text("no confirmed hits")
        manifest = {"status": "completed", "signature": {
            "schema_version": MICROQR_SCHEMA_VERSION, "policy_version": MICROQR_SCAN_POLICY_VERSION,
            "source_sha256": sha256_file(job.video_path), "inventory_sha256": sha256_file(job.inventory_path),
            "fps": 2., "merge_gap_sec": .5, "decoder_version": "test", "ffmpeg_version": "ffmpeg test"},
            "jsonl_sha256": sha256_file(job.jsonl_path), "text_sha256": sha256_file(job.text_path),
            "result": {"status": "completed", "video_id": job.video_id}}
        job.jsonl_path.with_suffix(".manifest.json").write_text(json.dumps(manifest))
        with mock.patch("egoproof.adapters.egooops.microqr.subprocess.check_output", return_value="ffmpeg test\n"), mock.patch(
                "egoproof.adapters.egooops.microqr._decoder_version", return_value="test"), mock.patch.dict("sys.modules", {"cv2": None}):
            self.assertEqual(scan_video(job)["status"], "skipped")
            job.jsonl_path.write_text("corrupt")
            with self.assertRaises(ImportError):
                scan_video(job)

    def test_geometry_is_preserved_after_consolidation_and_merge(self):
        corners = ((10., 20.), (30., 20.), (30., 40.), (10., 40.))
        confirmed, _, _ = consolidate_detections([
            Detection(0, 0., "1", (10, 20, 30, 40), "r1c1", mode, corners)
            for mode in ("native", "up2")
        ], {"1": "copper"})
        track = merge_tracks(confirmed, {"1": "copper"})[0]
        self.assertEqual(track["schema_version"], "egooops_microqr_sightings_v2")
        self.assertEqual(track["observations"][0]["corners"], [list(p) for p in corners])
        self.assertEqual(track["observations"][0]["frame_index"], 0)

    def test_run_isolates_video_failures_and_writes_report(self):
        output = self.root / "scan-output"

        def fake_scan(job, **kwargs):
            if job.video_id == "S1790002":
                raise RuntimeError("decoder failed")
            return {
                "status": "completed",
                "task_id": job.task_id,
                "video_id": job.video_id,
                "video_path": str(job.video_path),
            }

        with mock.patch(
            "egoproof.adapters.egooops.microqr.scan_video",
            side_effect=fake_scan,
        ):
            report = run_microqr_scan(
                self.source,
                out_dir=output,
                task="electronics",
                workers=2,
            )

        self.assertEqual(report["completed"], 1)
        self.assertEqual(report["failed"], 1)
        self.assertTrue((output / "report.json").is_file())
        saved = json.loads((output / "report.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["failed"], 1)
        self.assertIn("decoder failed", saved["results"][1]["error"])

    def test_dry_run_and_cli_expose_the_planned_interface(self):
        report = run_microqr_scan(
            self.source,
            task="ion",
            video_id="S1720001",
            dry_run=True,
        )
        self.assertTrue(report["dry_run"])
        self.assertEqual(report["jobs"][0]["video_id"], "S1720001")

        args = build_parser().parse_args([
            "scan-microqr",
            "--source", str(self.source),
            "--task", "ion",
            "--video-id", "S1720001",
            "--fps", "2",
            "--workers", "4",
            "--ffmpeg", "/tools/ffmpeg",
            "--dry-run",
        ])
        self.assertEqual(args.command, "scan-microqr")
        self.assertEqual(args.workers, 4)
        self.assertTrue(args.dry_run)


if __name__ == "__main__":
    unittest.main()

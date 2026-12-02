import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from egoproof.adapters.egooops.microqr_overlay import (
    DEFAULT_FONT, filter_files, layout_badges, load_observations,
    probe_video, render_video, run_microqr_overlay,
)
from egoproof.adapters.egooops.microqr import Observation, merge_tracks
from egoproof.benchmark.common import sha256_file
from egoproof.cli import build_parser

FFMPEG = os.environ.get("FFMPEG_BIN", shutil.which("ffmpeg") or "")
FFPROBE = os.environ.get("FFPROBE_BIN", shutil.which("ffprobe") or "")
FONT = os.environ.get("MICROQR_FONT", DEFAULT_FONT)
needs_pillow = unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is not installed")


class OverlayTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def hit(self, marker="1", t=0., bbox=(80, 80, 100, 100), grid="r1c1"):
        return {"marker": marker, "t_sec": t, "bbox": bbox, "grid": grid}

    @needs_pillow
    def test_layout_capacity_bounds_order_and_end_clipping(self):
        hits = [self.hit(str(i)) for i in (4, 3, 2, 1)]
        badges, omitted, size = layout_badges(hits, width=1280, height=720,
                                              duration=.2, font_path=Path(FONT))
        self.assertEqual([b["marker"] for b in badges], ["1", "2", "3"])
        self.assertEqual([o["marker"] for o in omitted], ["4"])
        self.assertEqual(size, 36)
        for badge in badges:
            x, y, w, h = badge["box"]
            self.assertGreaterEqual(x, 0)
            self.assertGreaterEqual(y, 0)
            self.assertLessEqual(x + w, 1280)
            self.assertLessEqual(y + h, 720)
            self.assertEqual(badge["end"], .2)
        ys = [b["y"] for b in badges]
        self.assertEqual(len(set(ys)), 3)

    @needs_pillow
    def test_gap_and_grid_movement_do_not_interpolate(self):
        badges, _, _ = layout_badges([
            self.hit(t=0.), self.hit(t=1.5, bbox=(1100, 600, 1140, 640), grid="r3c3")
        ], width=1280, height=720, duration=3, font_path=Path(FONT))
        self.assertEqual([(b["start"], b["end"]) for b in badges], [(0., .5), (1.5, 2.)])
        self.assertNotEqual(badges[0]["slot"], badges[1]["slot"])

    def test_read_geometry_and_reject_legacy_or_incomplete(self):
        path = self.root / "scan.jsonl"
        obs = Observation(0, 0., "1", (0, 0, 10, 10), "r1c1", ("native", "up2"),
                          ((0, 0), (10, 0), (10, 10), (0, 10)))
        tracks = merge_tracks([obs], {"1": "copper"})
        path.write_text(json.dumps(tracks[0]) + "\n")
        self.assertEqual(len(load_observations(path, fps=2, width=1280, height=720)), 1)
        tracks[0]["hit_count"] = 2
        path.write_text(json.dumps(tracks[0]))
        with self.assertRaisesRegex(ValueError, "hit_count"):
            load_observations(path, fps=2, width=1280, height=720)
        path.write_text('{}')
        with self.assertRaisesRegex(ValueError, "v2 sightings"):
            load_observations(path, fps=2, width=1280, height=720)

    def test_cli_and_dry_run_do_not_write(self):
        source = self.root / "source"
        (source / "videos/ion").mkdir(parents=True)
        (source / "videos/ion/V001.MP4").write_bytes(b'video')
        args = build_parser().parse_args(['render-microqr-overlay', '--source', str(source), '--dry-run'])
        self.assertTrue(args.dry_run)
        report = run_microqr_overlay(source, dry_run=True)
        self.assertEqual(report["videos"], 1)
        self.assertFalse((source / 'videos_qr_badge').exists())

    def test_disjoint_batches_and_failed_video_retry_report(self):
        source = self.root / "source"
        task = source / "videos/ion"
        task.mkdir(parents=True)
        for video_id in ("V001", "V002", "V003"):
            (task / f"{video_id}.MP4").write_bytes(b"video")
        report_path = self.root / "batch-report.json"
        def render(path, *args, **kwargs):
            if path.stem == "V003":
                raise ValueError("invalid scan geometry")
            return {"task_id": "ion", "video_id": path.stem, "status": "completed"}
        with mock.patch("egoproof.adapters.egooops.microqr_overlay.render_video", side_effect=render):
            report = run_microqr_overlay(source, workers=2, exclude_video_ids=("V001",),
                                          report_path=report_path)
        self.assertEqual(report["videos"], 2)
        self.assertEqual(report["completed"], 1)
        self.assertEqual(report["failed"], 1)
        self.assertEqual(report["retry"], ["V003"])
        self.assertEqual(report["pending"], [])
        self.assertEqual(json.loads(report_path.read_text())["retry"], ["V003"])
        self.assertFalse((source / "videos_qr_badge/report.json").exists())

    @unittest.skipUnless(FFMPEG and FFPROBE and Path(FONT).is_file(),
                         "set FFMPEG_BIN, FFPROBE_BIN and MICROQR_FONT for integration tests")
    def test_real_ffmpeg_half_open_windows_and_position_updates(self):
        import numpy as np
        badges = [dict(slot=0, start=.5, end=1., x=20, y=20, marker='4'),
                  dict(slot=0, start=1., end=1.5, x=200, y=20, marker='12')]
        filters, commands = filter_files(badges, 24)
        (self.root / 'filter.txt').write_text(filters)
        (self.root / 'commands.txt').write_text(commands)
        shutil.copyfile(FONT, self.root / 'font.ttf')
        raw = subprocess.check_output([
            FFMPEG, '-v', 'error', '-f', 'lavfi', '-i', 'color=black:s=320x180:r=10:d=2',
            '-filter_script:v', 'filter.txt', '-pix_fmt', 'rgb24', '-f', 'rawvideo', 'pipe:1'], cwd=self.root)
        frames = np.frombuffer(raw, np.uint8).reshape(-1, 180, 320, 3)
        self.assertEqual([i for i, frame in enumerate(frames) if frame.max()], list(range(5, 15)))
        self.assertGreater(frames[5, :, :150].max(), 0)
        self.assertEqual(frames[10, :, :150].max(), 0)
        self.assertGreater(frames[10, :, 150:].max(), 0)

    @unittest.skipUnless(FFMPEG and FFPROBE and Path(FONT).is_file(),
                         "set FFMPEG_BIN, FFPROBE_BIN and MICROQR_FONT for integration tests")
    def test_render_manifest_resume_and_tamper_detection(self):
        source, scan, output = [self.root / n for n in ('source.mp4', 'scan.jsonl', 'output.mp4')]
        subprocess.run([FFMPEG, '-v', 'error', '-f', 'lavfi', '-i',
                        'color=black:s=320x180:r=10:d=2', '-c:v', 'libx264', str(source)], check=True)
        scan.write_text('')
        scan.with_suffix('.manifest.json').write_text(json.dumps({
            'status': 'completed', 'signature': {'source_sha256': sha256_file(source), 'fps': 2},
            'jsonl_sha256': sha256_file(scan), 'result': {'width': 320, 'height': 180}}))
        kwargs = dict(task_id='ion', ffmpeg_bin=FFMPEG, ffprobe_bin=FFPROBE, font_path=Path(FONT))
        result = render_video(source, scan, output, **kwargs)
        self.assertEqual(result['status'], 'completed')
        self.assertEqual(result['output_metadata']['frame_count'], 20)
        self.assertEqual(render_video(source, scan, output, **kwargs)['status'], 'skipped')
        output.write_bytes(b'partial video')
        self.assertEqual(render_video(source, scan, output, **kwargs)['status'], 'completed')
        scan.write_text('{}')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            render_video(source, scan, output, **kwargs)


if __name__ == '__main__':
    unittest.main()

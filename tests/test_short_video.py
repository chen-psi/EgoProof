import base64
import json
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from egoproof.benchmark.short_video import (POLICY, MediaInputError, binary,
    decoded_frame_count, single_frame_url, evidence_status)
from egoproof.benchmark.runner import _media_sampling_audit
from tests.test_egoproof_local_qwen import _interface, _FakeCompletions


class ShortVideoTest(unittest.TestCase):
    def audit(self, root, count):
        (root / 'sidecar.json').write_text(json.dumps({
            'output_fps': 2, 'output_frame_count': count, 'output_duration_sec': .5,
        }))
        return _media_sampling_audit(root, {'sidecar_path': 'sidecar.json'}, sampling_fps=2, max_frames=768)

    def test_single_frame_payload_and_original_timestamps(self):
        if not shutil.which(binary('ffmpeg')):
            self.skipTest('ffmpeg required')
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'one.mp4'
            subprocess.run([binary('ffmpeg'), '-v', 'error', '-f', 'lavfi', '-i',
                'color=red:size=32x32:rate=2', '-frames:v', '1', '-c:v', 'libx264',
                '-threads', '1', str(video)], check=True)
            original = video.read_bytes()
            self.assertEqual(decoded_frame_count(video), 1)
            payload = single_frame_url(video).split(',', 1)[1].split(',')
            self.assertEqual(payload[0], payload[1])
            self.assertTrue(base64.b64decode(payload[0]).startswith(b'\x89PNG'))
            audit = self.audit(root, 1)
            self.assertEqual(audit['sampled_timestamps_sec'], [0., 0.])
            self.assertEqual(audit['short_video']['policy_version'], POLICY)
            client = _FakeCompletions()
            _interface(client).query('system', 'question', video_paths=[str(video)], media_sampling=audit)
            metadata = client.calls[0]['extra_body']['media_io_kwargs']['video']
            self.assertEqual(metadata['frames_indices'], [0, 0])
            self.assertEqual(metadata['duration'], .5)
            self.assertEqual(video.read_bytes(), original)

    def test_zero_frames_never_call_provider(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'empty.mp4'
            video.touch()
            client = _FakeCompletions()
            with patch('egoproof.benchmark.local_qwen.decoded_frame_count', return_value=0):
                with self.assertRaises(MediaInputError):
                    _interface(client).query('s', 'q', video_paths=[str(video)], media_sampling=self.audit(root, 0))
            self.assertEqual(client.calls, [])

    def test_multiframe_transport_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            video = root / 'normal.mp4'
            video.touch()
            client = _FakeCompletions()
            with patch('egoproof.benchmark.local_qwen.decoded_frame_count', return_value=10):
                _interface(client).query('s', 'q', video_paths=[str(video)], media_sampling=self.audit(root, 10))
            content = client.calls[0]['messages'][1]['content']
            self.assertEqual(content[1]['video_url']['url'], video.as_uri())

    def test_evidence_is_not_automatically_passed(self):
        self.assertEqual(evidence_status('egooops_e_observed_order_v1', 'option'), 'insufficient_temporal_evidence')
        self.assertEqual(evidence_status('egooops_e_step_existence_v1', 'option'), 'pending_single_frame_review')


if __name__ == '__main__':
    unittest.main()

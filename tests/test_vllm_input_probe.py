import asyncio
from contextlib import redirect_stderr
import dataclasses
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from egoproof.benchmark import vllm_probe as probe


class Frames:
    def __init__(self, count):
        self.shape = (count, 1080, 1920, 3)
        self.picked = None

    def __getitem__(self, pick):
        out = Frames(len(pick))
        out.picked = list(pick)
        return out


class Tensor:
    def __init__(self, shape, values=None):
        self.shape = shape
        self.values = values

    def tolist(self):
        return self.values


def processed(frames=None, grid=None):
    """A fake vLLM processor output holding one video item."""
    item = ({"video_grid_thw": SimpleNamespace(data=Tensor((3,), grid))} if grid
            else {"pixel_values_videos": SimpleNamespace(data=Tensor((frames, 70, 6912)))})
    return {"mm_kwargs": {"video": [item]}, "prompt_token_ids": []}


class VideoInputProbeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {
            "BENCHMARK_VIDEO_PROBE_DIR": self.tmp.name,
            "BENCHMARK_VIDEO_PROBE_MODEL": "test-model",
            "BENCHMARK_VIDEO_PROBE_MAX_FRAMES": "32",
        })
        env.start()
        self.addCleanup(env.stop)

    def connector(self, count=32, wrapped=False, fail=False):
        result = (Frames(count), {"frames_indices": list(range(count)), "fps": 30.0,
                                  "video_backend": "opencv", "do_sample_frames": False})
        output = SimpleNamespace(media=result) if wrapped else result

        class Connector:
            media_io_kwargs = {"video": {"num_frames": 32, "max_frames": 32}}

            def fetch_video(self, url, **kwargs):
                if fail:
                    raise RuntimeError("decoder failed")
                return output

            async def fetch_video_async(self, url, **kwargs):
                if fail:
                    raise RuntimeError("decoder failed")
                return output

        probe._patch(SimpleNamespace(MediaConnector=Connector))
        return Connector(), output

    def processor(self, output, temporal_patch=2):
        info = SimpleNamespace(get_hf_config=lambda: SimpleNamespace(
            vision_config=SimpleNamespace(temporal_patch_size=temporal_patch)))

        class Processor:
            def __init__(self):
                self.info = info

            def apply(self, inputs, timing_ctx):
                return output

            def get_dummy_mm_inputs(self, mm_counts):
                return self.apply(None, None)

        probe._patch_processor(SimpleNamespace(BaseMultiModalProcessor=Processor))
        return Processor()

    def records(self):
        return [json.loads(line) for path in Path(self.tmp.name).glob("*.jsonl")
                for line in path.read_text().splitlines()]

    def test_sync_023_tuple_preserved_and_no_resolution_limit(self):
        connector, output = self.connector()
        self.assertIs(connector.fetch_video("file:///tmp/a.mp4"), output)
        row = self.records()[-1]
        self.assertEqual(row["shape"], [32, 1080, 1920, 3])
        self.assertEqual((row["layout"], row["height"], row["width"]), ("NHWC", 1080, 1920))
        self.assertEqual(row["frame_indices"], list(range(32)))
        self.assertEqual(row["effective_media_io_kwargs"], {"num_frames": 32, "max_frames": 32})
        # Loader evidence alone is not a pass: the processed input is required.
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])
        self.processor(processed(frames=32)).apply(None, None)
        self.assertTrue(probe.summarize(self.tmp.name)["passed"])

    def test_async_031_wrapper_preserved_short_input_not_padded(self):
        connector, output = self.connector(count=3, wrapped=True)
        actual = asyncio.run(connector.fetch_video_async("file:///tmp/a.mp4", video_processor="Qwen3VLVideoProcessor"))
        self.assertIs(actual, output)
        row = self.records()[-1]
        self.assertEqual(row["frame_count"], 3)
        self.assertEqual(row["processor"], "Qwen3VLVideoProcessor")

    def test_excessive_frames_are_logged_and_warned_without_blocking(self):
        connector, output = self.connector(count=33)
        warnings = StringIO()
        with redirect_stderr(warnings):
            self.assertIs(connector.fetch_video("file:///tmp/a.mp4"), output)
        self.assertIn("frame_count=33", warnings.getvalue())
        self.assertFalse(self.records()[-1]["passed"])
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])

    def test_merged_request_override_is_visible_and_warned(self):
        connector, output = self.connector(count=64)
        connector.media_io_kwargs = {"video": {"num_frames": 64, "max_frames": 64}}
        with redirect_stderr(StringIO()):
            self.assertIs(asyncio.run(connector.fetch_video_async("file:///tmp/a.mp4")), output)
        self.assertEqual(self.records()[-1]["effective_media_io_kwargs"]["num_frames"], 64)
        self.assertFalse(self.records()[-1]["passed"])

    def test_decode_error_is_not_a_pass(self):
        connector, _ = self.connector(fail=True)
        with self.assertRaises(RuntimeError):
            connector.fetch_video("file:///tmp/a.mp4")
        self.assertEqual(self.records()[-1]["event"], "decode_error")
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])

    def test_empty_or_installed_only_is_not_a_pass(self):
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])
        self.connector()
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])

    def test_missing_model_and_malformed_log_are_not_passes(self):
        connector, _ = self.connector()
        connector.fetch_video("file:///tmp/a.mp4")
        self.processor(processed(frames=32)).apply(None, None)
        self.assertFalse(probe.summarize(self.tmp.name, ["other-model"])["passed"])
        with next(Path(self.tmp.name).glob("*.jsonl")).open("a") as out:
            out.write('{"partial":')
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])

    def test_urls_do_not_leak_base64_credentials_or_tokens(self):
        connector, _ = self.connector()
        connector.fetch_video("data:video/mp4;base64,PRIVATE_BYTES")
        connector.fetch_video("https://user:password@example.com/clip?token=SECRET")
        data = "\n".join(p.read_text() for p in Path(self.tmp.name).glob("*.jsonl"))
        for value in ("PRIVATE_BYTES", "password", "SECRET"):
            self.assertNotIn(value, data)

    def test_short_clip_is_padded_to_exactly_the_target(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_PAD_FRAMES": "32"}):
            connector, _ = self.connector(count=29, wrapped=True)
            frames, metadata = connector.fetch_video("file:///tmp/a.mp4").media
        self.assertEqual(frames.shape[0], 32)
        self.assertEqual((frames.picked[0], frames.picked[-1]), (0, 28))
        self.assertEqual(sorted(set(frames.picked)), list(range(29)))
        self.assertEqual(metadata["frames_indices"], frames.picked)
        self.assertFalse(metadata["do_sample_frames"])
        row = self.records()[-1]
        self.assertEqual((row["frame_count"], row["padded_from"], row["passed"]), (32, 29, True))

    def test_with_padding_fewer_than_target_after_loader_is_warned(self):
        # Record undersampling after processing while allowing the model request.
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_PAD_FRAMES": "32"}):
            connector, _ = self.connector(count=32)
            self.assertEqual(connector.fetch_video("file:///tmp/a.mp4")[0].shape[0], 32)
            output = processed(grid=[7, 16, 28])
            with redirect_stderr(StringIO()) as warnings:
                self.assertIs(self.processor(output).apply(None, None), output)
        self.assertIn("frame_count=14", warnings.getvalue())
        self.assertEqual(self.records()[-1]["frame_count"], 14)
        self.assertFalse(self.records()[-1]["passed"])

    def test_processed_frames_use_temporal_groups_or_frame_tensors(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_PAD_FRAMES": "32"}):
            self.processor(processed(grid=[16, 16, 28])).apply(None, None)
            self.processor(processed(frames=32)).apply(None, None)
        rows = [r for r in self.records() if r["event"] == "processed_video"]
        self.assertEqual([(r["frame_count"], r["frame_source"]) for r in rows],
                         [(32, "video_grid_thw"), (32, "pixel_values_videos")])

    def test_cached_video_placeholder_does_not_fail_processing(self):
        connector, _ = self.connector()
        connector.fetch_video("file:///tmp/a.mp4")
        self.processor(processed(frames=32)).apply(None, None)
        self.processor({"mm_kwargs": {"video": [None]}}).apply(None, None)
        summary = probe.summarize(self.tmp.name)
        self.assertTrue(summary["passed"])
        self.assertEqual(summary["models"]["test-model"]["cached_videos"], 1)

    def test_unexpected_probe_item_warns_without_blocking_model(self):
        output = {"mm_kwargs": {"video": [object()]}}
        with redirect_stderr(StringIO()) as warnings:
            self.assertIs(self.processor(output).apply(None, None), output)
        self.assertIn("could not inspect processed input", warnings.getvalue())
        self.assertEqual(self.records()[-1]["event"], "probe_error")

    def test_startup_profiling_inputs_are_not_checked(self):
        processor = self.processor(processed(frames=768))
        processor.get_dummy_mm_inputs({"video": 1})
        self.assertFalse([r for r in self.records() if r["event"] == "processed_video"])
        with redirect_stderr(StringIO()):
            processor.apply(None, None)
        self.assertFalse(self.records()[-1]["passed"])

    def internvl(self, metadata, count=3):
        """Fake vLLM InternVL processor modules, patched like the server."""
        class Details:
            @staticmethod
            def select_text(full, token):
                return full

        class HfProcessor:
            start_image_token, end_image_token = "<img>", "</img>"
            ctx_video_token, image_seq_length = "<V>", 1

            def get_video_repl(self, num_patches):
                return "".join(f"Frame{i + 1}: <img><V></img>" for i in range(num_patches))

        @dataclasses.dataclass
        class Replacement:
            replacement: object

        class Processor:
            def _get_prompt_repl_video(self, mm_items, hf_processor, out_mm_data):
                return Replacement(lambda i: hf_processor.get_video_repl(out_mm_data["video_num_patches"][i]))

        hf = SimpleNamespace(InternVLProcessor=HfProcessor, PromptUpdateDetails=Details)
        probe._patch_internvl_processor(hf)
        probe._patch_internvl(SimpleNamespace(InternVLMultiModalProcessor=Processor))
        items = {"video": SimpleNamespace(metadata=[metadata])}
        update = Processor()._get_prompt_repl_video(items, HfProcessor(), {"video_num_patches": [count]})
        return update.replacement(0)

    def test_internvl_frame_labels_carry_loader_times(self):
        metadata = {"frames_indices": [0, 0, 45], "fps": 30.0}
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_FRAME_TIMES": "1"}):
            text = self.internvl(metadata)
        self.assertEqual(text, "Frame1 (0.00 s): <img><V></img>Frame2 (0.00 s): <img><V></img>"
                               "Frame3 (1.50 s): <img><V></img>")
        row = self.records()[-1]
        self.assertEqual((row["event"], row["frame_times"], row["passed"]),
                         ("frame_labels", [0.0, 0.0, 1.5], True))
        self.assertEqual(probe.summarize(self.tmp.name)["models"]["test-model"]["labelled_videos"], 1)

    def test_internvl_labels_off_or_profiling_keep_original(self):
        metadata = {"frames_indices": [0, 1, 2], "fps": 30.0}
        self.assertEqual(self.internvl(metadata), "Frame1: <img><V></img>Frame2: <img><V></img>"
                                                  "Frame3: <img><V></img>")
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_FRAME_TIMES": "1"}):
            token = probe._PROFILING.set(True)
            try:
                self.assertTrue(self.internvl(None).startswith("Frame1: "))
            finally:
                probe._PROFILING.reset(token)
        self.assertFalse(self.records())

    def test_internvl_without_frame_times_warns_and_uses_original_labels(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_FRAME_TIMES": "1"}):
            with redirect_stderr(StringIO()) as warnings:
                result = self.internvl({"frames_indices": [0, 1, 2]})
        self.assertIn("cannot label", warnings.getvalue())
        self.assertEqual(result, "Frame1: <img><V></img>Frame2: <img><V></img>"
                                 "Frame3: <img><V></img>")
        self.assertFalse(self.records()[-1]["passed"])
        self.assertFalse(probe.summarize(self.tmp.name)["passed"])

    def test_processor_cache_reparse_keeps_missed_video_metadata(self):
        first, second = {"frames_indices": [0], "fps": 30.0}, {"frames_indices": [5], "fps": 30.0}

        class Items(list):
            def __init__(self, data, metadata):
                super().__init__(data)
                self.metadata = metadata

        class Processor:
            def apply(self, *args):
                return {}

            def _get_cache_missing_items(self, cache, mm_data_items, mm_hashes):
                # vLLM re-parses bare frames: metadata comes back as [None].
                return {"video": [True, False]}, {"video": Items(["frames"], [None])}

        probe._patch_processor(SimpleNamespace(BaseMultiModalProcessor=Processor))
        items = {"video": Items(["frames", "frames"], [first, second])}
        _, missing = Processor()._get_cache_missing_items(None, items, None)
        self.assertEqual(missing["video"].metadata, [second])

    def test_parser_keeps_loader_metadata_for_every_video(self):
        class Items(list):
            metadata = []

        class Parser:
            def _get_video_with_metadata(self, video):
                return video

            def _parse_video_data(self, data):
                return Items(self._get_video_with_metadata(v)[0] for v in data)  # 0.23 drops it

        probe._patch_parse(SimpleNamespace(MultiModalDataParser=Parser, VideoProcessorItems=Items))
        items = Parser()._parse_video_data([("a", {"fps": 30.0}), ("b", None)])
        self.assertEqual(items.metadata, [{"fps": 30.0}, None])

    def test_subclass_of_patched_class_is_still_patched(self):
        class Base:
            def apply(self, inputs, timing_ctx):
                return {}

        probe._patch_processor(SimpleNamespace(BaseMultiModalProcessor=Base))

        class Child(Base):
            def _get_prompt_repl_video(self, *args):
                return None

        probe._patch_internvl(SimpleNamespace(InternVLMultiModalProcessor=Child))
        self.assertIn("_benchmark_video_probe", vars(Child))

    def video_module(self):
        calls = []

        class TorchFrames:  # torchcodec hands back a torch.Tensor
            def numpy(self):
                return "numpy-frames"

        def decode_video(backend, loader_cls, data, target, sampling_kwargs, backend_kwargs,
                         *, frame_recovery):
            calls.append((backend, backend_kwargs, frame_recovery))
            frames = TorchFrames() if backend == "torchcodec" else f"{backend}-frames"
            return frames, "source", [0], [0]

        module = SimpleNamespace(
            decode_video=decode_video,
            resolve_video_backend_kwargs=lambda backend, kwargs: ({}, {"seek_mode": "exact"}))
        return module, calls

    def torchcodec(self):
        decoders = SimpleNamespace(VideoDecoder=object)
        return patch.dict(sys.modules, {"torchcodec": SimpleNamespace(decoders=decoders),
                                        "torchcodec.decoders": decoders})

    def test_torchcodec_codec_replaces_opencv_except_frame_recovery(self):
        module, calls = self.video_module()
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_CODEC": "torchcodec"}), self.torchcodec():
            probe._patch_video_codec(module)
            probe._patch_video_codec(module)
        args = (None, b"video", None, {})
        # torchcodec frames come back as numpy, like OpenCV's.
        self.assertEqual(module.decode_video("opencv", *args, {}, frame_recovery=False),
                         ("numpy-frames", "source", [0], [0]))
        self.assertEqual(module.decode_video("opencv", *args, {}, frame_recovery=True)[0],
                         "opencv-frames")
        self.assertEqual(module.decode_video("pynvvideocodec", *args, {"hw": 1},
                                             frame_recovery=False)[0], "pynvvideocodec-frames")
        self.assertEqual(calls, [("torchcodec", {"seek_mode": "exact"}, False),
                                 ("opencv", {}, True), ("pynvvideocodec", {"hw": 1}, False)])

    def test_default_codec_leaves_decoder_untouched(self):
        module, _ = self.video_module()
        original = module.decode_video
        probe._patch_video_codec(module)
        self.assertIs(module.decode_video, original)
        probe._write_installed()
        self.assertEqual(self.records()[0]["video_codec"], "opencv")

    def test_torchcodec_codec_fails_closed_without_decoder_or_library(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_CODEC": "torchcodec"}):
            with self.torchcodec(), self.assertRaises(ImportError):
                probe._patch_video_codec(SimpleNamespace())  # vLLM 0.23
            module, _ = self.video_module()
            with patch.dict(sys.modules, {"torchcodec": None}), self.assertRaises(ImportError):
                probe._patch_video_codec(module)

    def test_launcher_installs_hook_in_fresh_python_process(self):
        root = Path(self.tmp.name)
        packages = ("vllm", "vllm/entrypoints", "vllm/entrypoints/cli",
                    "vllm/multimodal", "vllm/multimodal/media", "vllm/multimodal/processing")
        for name in packages:
            package = root / name
            package.mkdir(parents=True, exist_ok=True)
            (package / "__init__.py").touch()
        (root / "vllm/multimodal/media/connector.py").write_text('''
class Frames:
    shape = (4, 64, 96, 3)
class MediaConnector:
    media_io_kwargs = {"video": {"num_frames": 32, "max_frames": 32}}
    def fetch_video(self, url, **kwargs):
        return Frames(), {"frames_indices": [0, 1, 2, 3]}
    async def fetch_video_async(self, url, **kwargs):
        return Frames(), {"frames_indices": [0, 1, 2, 3]}
''')
        (root / "vllm/multimodal/processing/processor.py").write_text('''
from types import SimpleNamespace
class Tensor:
    shape = (4, 70, 6912)
class BaseMultiModalProcessor:
    info = SimpleNamespace(get_hf_config=lambda: SimpleNamespace())
    def apply(self, inputs, timing_ctx):
        return {"mm_kwargs": {"video": [{"pixel_values_videos": Tensor()}]}}
''')
        (root / "vllm/entrypoints/cli/main.py").write_text('''
import asyncio
from vllm.multimodal.media.connector import MediaConnector
from vllm.multimodal.processing.processor import BaseMultiModalProcessor
asyncio.run(MediaConnector().fetch_video_async("file:///tmp/video.mp4"))
BaseMultiModalProcessor().apply(None, None)
''')
        repo = Path(__file__).resolve().parents[1]
        logs = root / "launched"
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(repo))))
        result = subprocess.run([
            sys.executable, "-m", "egoproof.benchmark.vllm_probe", "serve",
            "--log-dir", str(logs), "--model-label", "child-model", "--",
            "serve", "fake-model",
        ], cwd=repo, env=env, text=True, capture_output=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary = probe.summarize(logs, ["child-model"])
        self.assertTrue(summary["passed"], summary)
        self.assertEqual(summary["models"]["child-model"]["max_frames"], 4)
        self.assertEqual(summary["models"]["child-model"]["processed_max_frames"], 4)


@dataclasses.dataclass
class Wrapped:
    media: tuple
    original_bytes: bytes = b""


class DecodeCacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        env = patch.dict(os.environ, {
            "BENCHMARK_VIDEO_PROBE_DIR": self.tmp.name,
            "BENCHMARK_VIDEO_PROBE_MODEL": "test-model",
            "BENCHMARK_VIDEO_PROBE_MAX_FRAMES": "32",
            "BENCHMARK_VIDEO_DECODE_CACHE_GIB": "1",
        })
        env.start()
        self.addCleanup(env.stop)
        self.video = Path(self.tmp.name) / "a.mp4"
        self.video.write_bytes(b"video")
        self.url = f"file://{self.video}"

    def connector(self, count=4, decode_bytes=0, side_effect=None, gate=None):
        """A patched connector counting decodes; ``gate`` holds async decodes until set."""
        calls = []

        def decode(url):
            calls.append(url)
            if side_effect:
                effect = side_effect.pop(0) if side_effect else None
                if effect:
                    raise effect
            frames = np.full((count, 2, 2, 3), len(calls), dtype=np.uint8)
            metadata = {"frames_indices": list(range(count)), "fps": 30.0, "total_num_frames": count}
            return Wrapped((frames, metadata), b"x" * decode_bytes)

        class Connector:
            media_io_kwargs = {"video": {"num_frames": 32}}
            allowed_local_media_path = "/"

            def fetch_video(self, url, **kwargs):
                return decode(url)

            async def fetch_video_async(self, url, **kwargs):
                if gate is not None:
                    await gate.wait()
                else:
                    await asyncio.sleep(0)
                return decode(url)

        probe._patch(SimpleNamespace(MediaConnector=Connector))
        return Connector(), calls

    def records(self, event="video_input"):
        rows = [json.loads(line) for path in Path(self.tmp.name).glob("*.jsonl")
                for line in path.read_text().splitlines()]
        return [row for row in rows if row["event"] == event]

    def test_disabled_by_default_returns_the_loader_object(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_DECODE_CACHE_GIB": "0"}):
            connector, calls = self.connector()
        first, second = connector.fetch_video(self.url), connector.fetch_video(self.url)
        self.assertEqual(len(calls), 2)
        self.assertIsNot(first.media[0], second.media[0])
        self.assertNotIn("decode_cache", self.records()[-1])

    def test_repeat_decodes_once_and_is_still_recorded(self):
        connector, calls = self.connector()
        first = connector.fetch_video(self.url)
        second = connector.fetch_video(self.url)
        self.assertEqual(len(calls), 1)
        self.assertIs(first.media[0], second.media[0])
        self.assertEqual([r["decode_cache"] for r in self.records()], ["miss", "hit"])
        self.assertEqual(self.records()[1]["frame_indices"], [0, 1, 2, 3])
        counts = probe.summarize(self.tmp.name)["models"]["test-model"]
        self.assertEqual((counts["decode_cache_hits"], counts["decode_cache_misses"]), (1, 1))

    def test_original_bytes_and_wrapper_type_survive_a_hit(self):
        connector, _ = self.connector(decode_bytes=7)
        connector.fetch_video(self.url)
        hit = connector.fetch_video(self.url)
        self.assertIsInstance(hit, Wrapped)
        self.assertEqual(hit.original_bytes, b"x" * 7)

    def test_cached_frames_are_read_only_and_metadata_is_private(self):
        connector, _ = self.connector()
        first = connector.fetch_video(self.url)
        with self.assertRaises(ValueError):
            first.media[0][0, 0, 0, 0] = 9
        first.media[1]["frames_indices"].append(99)
        self.assertEqual(connector.fetch_video(self.url).media[1]["frames_indices"], [0, 1, 2, 3])

    def test_changed_parameters_or_file_do_not_hit(self):
        connector, calls = self.connector()
        connector.fetch_video(self.url)
        connector.fetch_video(self.url, video_processor="other")
        self.assertEqual(len(calls), 2)
        connector.media_io_kwargs = {"video": {"num_frames": 8}}
        connector.fetch_video(self.url)
        self.assertEqual(len(calls), 3)
        stat = self.video.stat()
        os.utime(self.video, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000))
        connector.fetch_video(self.url)
        self.assertEqual(len(calls), 4)

    def test_remote_and_missing_files_are_not_cached(self):
        connector, calls = self.connector()
        for url in ("https://example.com/a.mp4", f"file://{self.tmp.name}/missing.mp4"):
            connector.fetch_video(url)
            connector.fetch_video(url)
        self.assertEqual(len(calls), 4)

    def test_failed_decode_is_not_cached(self):
        connector, calls = self.connector(side_effect=[RuntimeError("decoder failed")])
        with self.assertRaises(RuntimeError):
            connector.fetch_video(self.url)
        self.assertEqual(self.records("decode_error")[-1]["error_type"], "RuntimeError")
        connector.fetch_video(self.url)
        self.assertEqual(len(calls), 2)

    def test_lru_evicts_oldest_and_skips_oversized_items(self):
        size = 4 * 2 * 2 * 3
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_DECODE_CACHE_GIB": str(2.5 * size / 2**30)}):
            connector, calls = self.connector()
        urls = []
        for name in "bcd":
            path = Path(self.tmp.name) / f"{name}.mp4"
            path.write_bytes(b"v")
            urls.append(f"file://{path}")
        connector.fetch_video(urls[0])
        connector.fetch_video(urls[1])
        connector.fetch_video(urls[0])  # now most recent
        connector.fetch_video(urls[2])  # evicts urls[1]
        self.assertEqual(len(calls), 3)
        connector.fetch_video(urls[0])
        self.assertEqual(len(calls), 3)
        connector.fetch_video(urls[1])
        self.assertEqual(len(calls), 4)
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_DECODE_CACHE_GIB": str(size / 2 / 2**30)}):
            small, small_calls = self.connector()
        small.fetch_video(self.url)
        small.fetch_video(self.url)
        self.assertEqual(len(small_calls), 2)

    def test_short_clip_is_padded_on_hits_without_changing_the_cache(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_PAD_FRAMES": "8"}):
            connector, calls = self.connector(count=4)
            first = connector.fetch_video(self.url)
            second = connector.fetch_video(self.url)
        self.assertEqual(len(calls), 1)
        self.assertEqual(first.media[0].shape[0], 8)
        self.assertEqual(second.media[0].shape[0], 8)
        self.assertEqual([r["padded_from"] for r in self.records()], [4, 4])

    def test_frame_hash_matches_on_miss_and_hit(self):
        with patch.dict(os.environ, {"BENCHMARK_VIDEO_FRAME_HASH": "1"}):
            connector, _ = self.connector()
            connector.fetch_video(self.url)
            connector.fetch_video(self.url)
        hashes = [r["frames_sha256"] for r in self.records()]
        self.assertEqual(len(hashes), 2)
        self.assertEqual(hashes[0], hashes[1])

    def test_concurrent_requests_share_one_decode(self):
        async def run():
            gate = asyncio.Event()
            connector, calls = self.connector(gate=gate)
            tasks = [asyncio.create_task(connector.fetch_video_async(self.url)) for _ in range(8)]
            await asyncio.sleep(0.01)
            gate.set()
            results = await asyncio.gather(*tasks)
            return calls, results

        calls, results = asyncio.run(run())
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 8)
        self.assertEqual(sorted(r["decode_cache"] for r in self.records()), ["hit"] * 7 + ["miss"])

    def test_waiters_receive_a_decode_error_and_it_is_not_cached(self):
        async def run():
            gate = asyncio.Event()
            connector, calls = self.connector(side_effect=[RuntimeError("decoder failed")], gate=gate)
            tasks = [asyncio.create_task(connector.fetch_video_async(self.url)) for _ in range(3)]
            await asyncio.sleep(0.01)
            gate.set()
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            await connector.fetch_video_async(self.url)
            return calls, outcomes

        calls, outcomes = asyncio.run(run())
        self.assertTrue(all(isinstance(o, RuntimeError) for o in outcomes))
        self.assertEqual(len(self.records("decode_error")), 3)
        self.assertEqual(len(calls), 2)

    def test_cancelled_owner_hands_the_decode_to_a_waiter(self):
        async def run():
            gate = asyncio.Event()
            connector, calls = self.connector(gate=gate)
            owner = asyncio.create_task(connector.fetch_video_async(self.url))
            await asyncio.sleep(0)
            waiter = asyncio.create_task(connector.fetch_video_async(self.url))
            await asyncio.sleep(0.01)
            owner.cancel()
            await asyncio.sleep(0.01)
            gate.set()
            result = await asyncio.wait_for(waiter, 5)
            return owner, calls, result

        owner, calls, result = asyncio.run(run())
        self.assertTrue(owner.cancelled())
        self.assertEqual(len(calls), 1)
        self.assertEqual(result.media[0].shape[0], 4)
        self.assertEqual(self.records("decode_error"), [])

    def test_cancelled_waiter_does_not_affect_the_others(self):
        async def run():
            gate = asyncio.Event()
            connector, calls = self.connector(gate=gate)
            tasks = [asyncio.create_task(connector.fetch_video_async(self.url)) for _ in range(3)]
            await asyncio.sleep(0.01)
            tasks[1].cancel()
            await asyncio.sleep(0.01)
            gate.set()
            outcomes = await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)
            return calls, outcomes

        calls, outcomes = asyncio.run(run())
        self.assertEqual(len(calls), 1)
        self.assertIsInstance(outcomes[1], asyncio.CancelledError)
        self.assertEqual(outcomes[0].media[0].shape[0], 4)
        self.assertEqual(outcomes[2].media[0].shape[0], 4)

    def test_installed_event_records_the_cache_limit(self):
        self.connector()
        self.assertEqual(self.records("probe_installed")[-1]["decode_cache_gib"], 1.0)


if __name__ == "__main__":
    unittest.main()

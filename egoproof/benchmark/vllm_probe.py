"""Observe vLLM video inputs at the loader and after the model processor.

No vLLM/torch imports at startup. The import hook works in API subprocesses
as well as the launcher, and supports vLLM 0.23 tuples / 0.31 MediaWithBytes.

With ``--pad-to N`` a loader output with fewer than N frames (a clip with
fewer native frames than the budget) is padded to N by repeating
neighbouring frames, marked as already sampled so no processor resamples it,
and both checks then require exactly N frames.

With ``--label-frame-times`` InternVL's "FrameK:" video labels (the only
roster family without timestamps) become "FrameK (T s):", T taken from the
loader's frame indices and source fps of the frames the model receives.

With ``--video-codec torchcodec`` (vLLM 0.31) every OpenCV decode goes through
torchcodec instead: OpenCV's in-memory stream reader segfaults the server on
videos over 2 GiB, while torchcodec decodes the same indices to identical
pixels. Frame recovery is OpenCV-only and keeps OpenCV.

With ``BENCHMARK_VIDEO_DECODE_CACHE_GIB`` set above 0, decoded local videos are
kept in a byte-limited LRU, so repeated requests for one video reuse the first
decode. ``BENCHMARK_VIDEO_FRAME_HASH=1`` adds ``frames_sha256`` to every
``video_input`` record to verify that the frames do not change.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures
import contextvars
import copy
import dataclasses
import datetime as dt
import fcntl
import functools
import hashlib
import importlib.abc
import importlib.machinery
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import threading
import uuid
from urllib.parse import urlsplit, urlunsplit
from urllib.request import url2pathname

TARGET = "vllm.multimodal.media.connector"
PROCESSOR_TARGET = "vllm.multimodal.processing.processor"
REGISTRY_TARGET = "vllm.multimodal.registry"
PARSE_TARGET = "vllm.multimodal.parse"
INTERNVL_TARGET = "vllm.model_executor.models.internvl"
INTERNVL_PROCESSOR_TARGET = "vllm.transformers_utils.processors.internvl"
VIDEO_TARGET = "vllm.multimodal.video"
GLM_TARGET = "vllm.model_executor.models.glm4_1v"
VIDEO_CODECS = ("opencv", "torchcodec")
# Startup memory profiling processes synthetic videos of other lengths.
_PROFILING = contextvars.ContextVar("benchmark_video_probe_profiling", default=False)
_METADATA_SINK = contextvars.ContextVar("benchmark_video_probe_metadata", default=None)
_FRAME_TIMES = contextvars.ContextVar("benchmark_video_probe_frame_times", default=None)
SCHEMA = "vllm_video_input_probe_v1"


class InputRejected(ValueError):
    """Frame-time metadata cannot support the probe's optional labels."""


def _warn(message):
    print(f"WARNING: vLLM video input probe: {message}", file=sys.stderr, flush=True)


def _json_value(value):
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if hasattr(value, "tolist"):
        return _json_value(value.tolist())
    raise TypeError(f"Unsupported probe metadata type: {type(value).__name__}")


def _write(event):
    try:
        root = Path(os.environ["BENCHMARK_VIDEO_PROBE_DIR"])
        record = {
            "schema": SCHEMA,
            "time_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "pid": os.getpid(),
            "model": os.environ["BENCHMARK_VIDEO_PROBE_MODEL"],
            **event,
        }
        # Separate files per process; flock also serializes threads in that process.
        # No image pixels, prompts, API keys, or base64 media are written.
        with (root / f"video-input-{os.getpid()}.jsonl").open("a", encoding="utf-8") as out:
            fcntl.flock(out, fcntl.LOCK_EX)
            out.write(json.dumps(_json_value(record), ensure_ascii=False) + "\n")
            out.flush()
            fcntl.flock(out, fcntl.LOCK_UN)
    except Exception as exc:
        _warn(f"could not write audit record ({type(exc).__name__}: {exc})")


def _source(url):
    digest = hashlib.sha256(url.encode()).hexdigest()
    if url.startswith("data:"):
        display = url.split(",", 1)[0]
    else:
        parts = urlsplit(url)
        # Strip remote credentials and query strings, preserving local paths.
        display = urlunsplit((parts.scheme, parts.hostname or "", parts.path, "", ""))
    return {"source": display, "source_url_sha256": digest}


def _context(connector, url, kwargs):
    return {
        "event_id": uuid.uuid4().hex,
        **_source(url),
        "processor": kwargs.get("video_processor"),
        # Already merged by vLLM: server defaults + accepted request overrides.
        "effective_media_io_kwargs": dict(connector.media_io_kwargs.get("video", {})),
    }


def _pad_target():
    value = os.environ.get("BENCHMARK_VIDEO_PAD_FRAMES")
    return int(value) if value else None


def _pad(result, target):
    """Repeat neighbouring frames up to ``target``; returns (result, padded_from)."""
    frames, metadata = result.media if hasattr(result, "media") else result
    count = int(frames.shape[0]) if len(frames.shape) else 0
    if not target or count == 0 or count >= target:
        return result, None
    # Evenly spread repeats over the clip, first and last frame kept.
    pick = [round(k * (count - 1) / (target - 1)) for k in range(target)]
    indices = metadata.get("frames_indices")
    if indices is None:
        indices = list(range(count))
    padded = (frames[pick], {**metadata, "frames_indices": [int(indices[i]) for i in pick],
                             # The loader already chose every frame: no resampling.
                             "do_sample_frames": False})
    return _with_media(result, padded), count


def _with_media(result, media):
    if not hasattr(result, "media"):
        return media
    # vLLM 0.31 MediaWithBytes; never mutate the loader's (cached) object.
    if dataclasses.is_dataclass(result):
        return dataclasses.replace(result, media=media)
    wrapper = copy.copy(result)
    wrapper.media = media
    return wrapper


class _OwnerAbandoned(Exception):
    """The request decoding a video was cancelled; a waiter takes over the decode."""


class _DecodeCache:
    """Byte-limited LRU of decoded videos; concurrent misses share a single decode."""

    def __init__(self, limit_bytes):
        self.limit_bytes = limit_bytes
        self.used_bytes = 0
        self.items = collections.OrderedDict()
        self.pending = {}
        self.lock = threading.Lock()

    def claim(self, key):
        """Return (future, owner); only the owner decodes and resolves the future."""
        with self.lock:
            if key in self.items:
                self.items.move_to_end(key)
                future = concurrent.futures.Future()
                future.set_result(self.items[key][0])
                return future, False
            if key in self.pending:
                return self.pending[key], False
            future = self.pending[key] = concurrent.futures.Future()
            return future, True

    def store(self, key, future, result):
        size = _freeze(result)
        with self.lock:
            del self.pending[key]
            if size is not None and size <= self.limit_bytes:
                self.items[key] = (result, size)
                self.used_bytes += size
                while self.used_bytes > self.limit_bytes:
                    _, (_, evicted) = self.items.popitem(last=False)
                    self.used_bytes -= evicted
        future.set_result(result)

    def fail(self, key, future, exc):
        with self.lock:
            del self.pending[key]
        future.set_exception(exc)


def _freeze(result):
    """Make cached frames read-only and return the bytes they hold; None if not cacheable."""
    frames, _ = result.media if hasattr(result, "media") else result
    if not hasattr(frames, "setflags"):
        return None
    # original_bytes must stay: vLLM's MM hash reads it when it is smaller than the frames.
    frames.setflags(write=False)
    return int(frames.nbytes) + len(getattr(result, "original_bytes", b""))


def _share(result):
    """A new wrapper and metadata per request; only the read-only frames are shared."""
    frames, metadata = result.media if hasattr(result, "media") else result
    return _with_media(result, (frames, copy.deepcopy(metadata)))


def _decode_cache_gib():
    return float(os.environ.get("BENCHMARK_VIDEO_DECODE_CACHE_GIB") or 0)


def _decode_cache():
    gib = _decode_cache_gib()
    return _DecodeCache(int(gib * 2**30)) if gib > 0 else None


def _cache_key(connector, url, kwargs):
    """Identify one decode of a local file; None sends the request down the uncached path."""
    if not url.startswith("file://"):
        return None
    parts = urlsplit(url)
    try:
        stat = os.stat(url2pathname(parts.netloc + parts.path))
    except OSError:
        return None  # vLLM reports the missing file.
    # A hit skips vLLM's path check, so the allowed root is part of the identity.
    return (url, stat.st_size, stat.st_mtime_ns, str(getattr(connector, "allowed_local_media_path", None)),
            json.dumps(connector.media_io_kwargs, sort_keys=True, default=str),
            json.dumps(kwargs, sort_keys=True, default=str))


def _frame_check(count, limit, target):
    if target:
        return [] if count == target else [f"frame_count={count} != required {target}"]
    return [] if 0 < count <= limit else [f"frame_count={count} outside [1, {limit}]"]


def _record_output(result, context, padded_from=None):
    frames, metadata = result.media if hasattr(result, "media") else result
    shape = [int(d) for d in frames.shape]
    count = shape[0] if shape else 0
    # Decoders may return numpy or torch in either order; channels-last as in vLLM.
    layout = "NHWC" if len(shape) == 4 and shape[-1] in (1, 3, 4) else "NCHW"
    height = width = None
    if len(shape) == 4:
        height, width = (shape[2], shape[3]) if layout == "NCHW" else (shape[1], shape[2])
    indices = _json_value(metadata.get("frames_indices"))
    limit = int(os.environ["BENCHMARK_VIDEO_PROBE_MAX_FRAMES"])
    violations = _frame_check(count, limit, _pad_target())
    if len(shape) != 4:
        violations.append(f"unexpected video shape: {shape}")
    if indices is not None and len(indices) != count:
        violations.append("frame index count differs from decoded frame count")
    digest = {}
    if os.environ.get("BENCHMARK_VIDEO_FRAME_HASH") == "1":
        pixels = frames.cpu().numpy() if hasattr(frames, "cpu") else frames
        digest = {"frames_sha256": hashlib.sha256(pixels.tobytes()).hexdigest()}
    _write({
        **context, **digest, "event": "video_input", "boundary": "before_model_processor",
        "frame_count": count, "frame_limit": limit, "padded_from": padded_from,
        "shape": shape, "layout": layout, "height": height, "width": width,
        "frame_indices": indices,
        "metadata": {k: metadata.get(k) for k in (
            "fps", "duration", "total_num_frames", "video_backend", "do_sample_frames")},
        "passed": not violations, "violations": violations,
    })
    if violations:
        _warn("decoded input: " + "; ".join(violations))
    return result


def _observe(result, context):
    observed = result
    try:
        observed, padded_from = _pad(result, _pad_target())
        return _record_output(observed, context, padded_from)
    except Exception as exc:
        _write({**context, "event": "probe_error", "error_type": type(exc).__name__})
        _warn(f"could not inspect decoded input ({type(exc).__name__}: {exc})")
        return observed


def _patch(module):
    cls = module.MediaConnector
    if "_benchmark_video_probe" in vars(cls):
        return
    original = cls.fetch_video
    original_async = cls.fetch_video_async
    cache = _decode_cache()

    def decode_failed(key, future, exc, context):
        # A cancelled owner decoded nothing wrong: its waiters retry instead of failing.
        cache.fail(key, future, exc if isinstance(exc, Exception) else _OwnerAbandoned())
        if isinstance(exc, Exception):
            _write({**context, "event": "decode_error", "error_type": type(exc).__name__})

    def waiter_failed(exc, context):
        _write({**context, "event": "decode_error", "error_type": type(exc).__name__})

    def served(result, context, owner):
        return _observe(_share(result), {**context, "decode_cache": "miss" if owner else "hit"})

    @functools.wraps(original)
    def fetch(self, video_url, **kwargs):
        context = _context(self, video_url, kwargs)
        key = _cache_key(self, video_url, kwargs) if cache else None
        if key is None:
            try:
                result = original(self, video_url, **kwargs)
            except Exception as exc:
                _write({**context, "event": "decode_error", "error_type": type(exc).__name__})
                raise
            return _observe(result, context)
        while True:
            future, owner = cache.claim(key)
            if owner:
                try:
                    cache.store(key, future, original(self, video_url, **kwargs))
                except BaseException as exc:
                    decode_failed(key, future, exc, context)
                    raise
            try:
                return served(future.result(), context, owner)
            except _OwnerAbandoned:
                continue
            except Exception as exc:
                if not owner:
                    waiter_failed(exc, context)
                raise

    @functools.wraps(original_async)
    async def fetch_async(self, video_url, **kwargs):
        context = _context(self, video_url, kwargs)
        key = _cache_key(self, video_url, kwargs) if cache else None
        if key is None:
            try:
                result = await original_async(self, video_url, **kwargs)
            except Exception as exc:
                _write({**context, "event": "decode_error", "error_type": type(exc).__name__})
                raise
            return _observe(result, context)
        while True:
            future, owner = cache.claim(key)
            if owner:
                try:
                    cache.store(key, future, await original_async(self, video_url, **kwargs))
                except BaseException as exc:
                    decode_failed(key, future, exc, context)
                    raise
            try:
                # shield: one cancelled waiter must not cancel the future the others share.
                result = future.result() if future.done() else await asyncio.shield(asyncio.wrap_future(future))
            except _OwnerAbandoned:
                continue
            except Exception as exc:
                if not owner:
                    waiter_failed(exc, context)
                raise
            return served(result, context, owner)

    cls.fetch_video = fetch
    cls.fetch_video_async = fetch_async
    cls._benchmark_video_probe = True
    _write_installed()


def _processed_frames(item, temporal_patch):
    """Frames the model receives for one processed video item."""
    fields = {key: getattr(value, "data", value) for key, value in item.items()}
    grid = fields.get("video_grid_thw")
    if grid is not None:
        # Qwen-VL/GLM: temporal groups of ``temporal_patch`` frames.
        return int(grid.tolist()[0]) * temporal_patch, "video_grid_thw"
    for key in ("pixel_values_videos", "pixel_values_flat_video"):
        if fields.get(key) is not None and len(fields[key].shape) >= 3:
            return int(fields[key].shape[0]), key
    return None, None


def _patch_processor(module):
    cls = module.BaseMultiModalProcessor
    if "_benchmark_video_probe" in vars(cls):
        return
    original = cls.apply

    @functools.wraps(original)
    def apply(self, *args, **kwargs):
        output = original(self, *args, **kwargs)
        if _PROFILING.get():
            return output
        try:
            videos = output["mm_kwargs"]["video"] or []
        except (KeyError, TypeError):
            return output
        if not videos:
            return output
        try:
            vision = getattr(self.info.get_hf_config(), "vision_config", None)
            temporal_patch = int(getattr(vision, "temporal_patch_size", 1) or 1)
            limit = int(os.environ["BENCHMARK_VIDEO_PROBE_MAX_FRAMES"])
        except Exception as exc:
            _write({"event": "probe_error", "error_type": type(exc).__name__})
            _warn(f"could not inspect processed input ({type(exc).__name__}: {exc})")
            return output
        for item in videos:
            context = {"event_id": uuid.uuid4().hex, "processor": type(self).__name__}
            if item is None:
                # vLLM uses None for a processed item already held in its MM cache.
                _write({**context, "event": "processed_video_cache_hit"})
                continue
            try:
                count, source = _processed_frames(item, temporal_patch)
            except Exception as exc:
                _write({**context, "event": "probe_error", "error_type": type(exc).__name__})
                _warn(f"could not inspect processed input ({type(exc).__name__}: {exc})")
                continue
            violations = (["frame count not identifiable after the processor"] if count is None
                          else _frame_check(count, limit, _pad_target()))
            _write({**context, "event": "processed_video", "boundary": "after_model_processor",
                    "frame_count": count, "frame_source": source,
                    "temporal_patch_size": temporal_patch, "frame_limit": limit,
                    "passed": not violations, "violations": violations})
            if violations:
                _warn("processed input: " + "; ".join(violations))
                if os.environ.get('BENCHMARK_VIDEO_STRICT_FRAMES') == '1':
                    raise InputRejected('Processed video must preserve the requested frame count: ' + '; '.join(violations))
        return output

    cls.apply = apply
    if hasattr(cls, "_get_cache_missing_items"):
        cls._get_cache_missing_items = _keep_missing_metadata(cls._get_cache_missing_items)
    if hasattr(cls, "get_dummy_mm_inputs"):  # vLLM 0.31 profiling entry
        cls.get_dummy_mm_inputs = _profiling(cls.get_dummy_mm_inputs)
    cls._benchmark_video_probe = True


def _keep_missing_metadata(method):
    """Carry video metadata into the processor-cache re-parse of missed items.

    The re-parse sees bare frames for models that do not request metadata
    (InternVL), so the frame-time labels would never get times.
    """
    @functools.wraps(method)
    def wrapped(self, cache, mm_data_items, mm_hashes):
        mm_is_cached, missing = method(self, cache, mm_data_items, mm_hashes)
        videos, missed = mm_data_items.get("video"), missing.get("video")
        metadata = getattr(videos, "metadata", None)
        if (isinstance(metadata, list) and missed is not None
                and not any(getattr(missed, "metadata", None) or ())):
            idxs = [i for i, hit in enumerate(mm_is_cached.get("video", ())) if not hit]
            if len(idxs) == len(missed):
                missed.metadata = [metadata[i] for i in idxs]
        return mm_is_cached, missing
    return wrapped


def _profiling(method):
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        token = _PROFILING.set(True)
        try:
            return method(*args, **kwargs)
        finally:
            _PROFILING.reset(token)
    return wrapped


def _patch_registry(module):
    cls = module.MultiModalRegistry
    if "_benchmark_video_probe" in vars(cls) or not hasattr(cls, "get_dummy_mm_inputs"):
        return
    cls.get_dummy_mm_inputs = _profiling(cls.get_dummy_mm_inputs)  # vLLM 0.23
    cls._benchmark_video_probe = True


def _label_frame_times():
    return os.environ.get("BENCHMARK_VIDEO_FRAME_TIMES") == "1"


def _collect_metadata(method):
    """Record each top-level video's loader metadata while a sink is open."""
    @functools.wraps(method)
    def wrapped(self, video):
        sink = _METADATA_SINK.get()
        if sink is None:
            return method(self, video)
        token = _METADATA_SINK.set(None)  # 0.31 recurses into MediaWithBytes
        try:
            result = method(self, video)
        finally:
            _METADATA_SINK.reset(token)
        sink.append(result[1])
        return result
    return wrapped


def _patch_parse(module):
    cls = module.MultiModalDataParser
    if "_benchmark_video_probe" in vars(cls):
        return
    original = cls._parse_video_data

    @functools.wraps(original)
    def parse_video(self, data):
        sink = []
        token = _METADATA_SINK.set(sink)
        try:
            items = original(self, data)
        finally:
            _METADATA_SINK.reset(token)
        # vLLM 0.23 drops metadata unless the model requires it (0.31 keeps it).
        if (isinstance(items, module.VideoProcessorItems) and not items.metadata
                and len(sink) == len(items)):
            items.metadata = sink
        return items

    cls._get_video_with_metadata = _collect_metadata(cls._get_video_with_metadata)
    cls._parse_video_data = parse_video
    cls._benchmark_video_probe = True


def _frame_times(metadata, count):
    indices = (metadata or {}).get("frames_indices")
    fps = (metadata or {}).get("fps")
    if indices is None or not fps or len(indices) != count:
        raise InputRejected(f"cannot label {count} frames with times: "
                            f"frames_indices={indices is not None}, fps={fps}")
    try:
        return [int(i) / float(fps) for i in indices]
    except (TypeError, ValueError, ZeroDivisionError) as exc:
        raise InputRejected(f"cannot label {count} frames with times: invalid metadata") from exc


def _patch_internvl(module):
    cls = module.InternVLMultiModalProcessor
    if "_benchmark_video_probe" in vars(cls):
        return
    original = cls._get_prompt_repl_video

    @functools.wraps(original)
    def prompt_repl_video(self, mm_items, hf_processor, out_mm_data):
        update = original(self, mm_items, hf_processor, out_mm_data)
        if not _label_frame_times() or _PROFILING.get():
            return update
        replacement = update.replacement
        videos = mm_items.get("video")
        counts = out_mm_data.get("video_num_patches")
        if counts is None:
            return update

        def labelled(item_idx):
            context = {"event_id": uuid.uuid4().hex, "processor": type(self).__name__}
            count = None
            try:
                count = int(counts[item_idx])
                metadata = videos.metadata[item_idx] if videos is not None and videos.metadata else None
                times = _frame_times(metadata, count)
            except (InputRejected, IndexError, TypeError, ValueError) as exc:
                _write({**context, "event": "frame_labels", "frame_count": count,
                        "frame_times": None, "passed": False, "violations": [str(exc)]})
                _warn(str(exc) + "; using the model's original frame labels")
                return replacement(item_idx)
            token = _FRAME_TIMES.set(times)
            label_error = None
            try:
                try:
                    rendered = replacement(item_idx)
                except InputRejected as exc:
                    label_error = exc
            finally:
                _FRAME_TIMES.reset(token)
            if label_error is not None:
                _write({**context, "event": "frame_labels", "frame_count": count,
                        "frame_times": None, "passed": False, "violations": [str(label_error)]})
                _warn(str(label_error) + "; using the model's original frame labels")
                return replacement(item_idx)
            _write({**context, "event": "frame_labels", "frame_count": count,
                    "frame_times": [round(t, 2) for t in times], "passed": True, "violations": []})
            return rendered

        return dataclasses.replace(update, replacement=labelled)

    cls._get_prompt_repl_video = prompt_repl_video
    cls._benchmark_video_probe = True


def _patch_internvl_processor(module):
    cls = module.InternVLProcessor
    if "_benchmark_video_probe" in vars(cls):
        return
    original = cls.get_video_repl

    @functools.wraps(original)
    def get_video_repl(self, num_patches):
        times = _FRAME_TIMES.get()
        if times is None:
            return original(self, num_patches)
        if len(times) != num_patches:
            raise InputRejected(f"{len(times)} frame times for {num_patches} frames")
        frame = self.start_image_token + self.ctx_video_token * self.image_seq_length + self.end_image_token
        # Same layout as vLLM's "Frame{i + 1}: " labels, plus the frame's time.
        full = "".join(f"Frame{i + 1} ({t:.2f} s): {frame}" for i, t in enumerate(times))
        if hasattr(module, "cached_encode"):  # vLLM 0.31 returns token ids
            ids = module.cached_encode(self.tokenizer, full, add_special_tokens=False)
            return module.PromptUpdateDetails.select_token_id(ids, self.ctx_video_token_id)
        return module.PromptUpdateDetails.select_text(full, self.ctx_video_token)

    cls.get_video_repl = get_video_repl
    cls._benchmark_video_probe = True


def _video_codec():
    return os.environ.get("BENCHMARK_VIDEO_CODEC") or "opencv"


def _patch_video_codec(module):
    if _video_codec() == "opencv" or "_benchmark_video_codec" in vars(module):
        return
    original = getattr(module, "decode_video", None)
    if original is None:
        raise ImportError(f"--video-codec {_video_codec()} needs vLLM 0.31 decode_video")
    # Fail at server startup (e.g. FFmpeg libraries not loaded), not per request.
    from torchcodec.decoders import VideoDecoder  # noqa: F401
    _, codec_kwargs = module.resolve_video_backend_kwargs("torchcodec", {})

    @functools.wraps(original)
    def decode_video(backend, loader_cls, data, target, sampling_kwargs, backend_kwargs,
                     *, frame_recovery):
        # Molmo2 hard-codes "opencv", so the media-io "backend" kwarg cannot do this.
        if backend == "opencv" and not frame_recovery:
            frames, *rest = original("torchcodec", loader_cls, data, target, sampling_kwargs,
                                     codec_kwargs, frame_recovery=False)
            # Keep OpenCV's numpy NHWC contract: torchcodec returns a torch.Tensor, which
            # the InternVL/Nemotron (Image.fromarray) and Gemma4 (PIL .size) paths reject.
            return (frames.numpy() if hasattr(frames, "numpy") else frames, *rest)
        return original(backend, loader_cls, data, target, sampling_kwargs, backend_kwargs,
                        frame_recovery=frame_recovery)

    module.decode_video = decode_video
    module._benchmark_video_codec = True


def _patch_glm_padded_timestamps(module):
    """Keep all 32 pre-sampled frames in GLM-5 Next's timestamp placeholders.

    The model features already contain the padded frames. The inherited GLM
    timestamp helpers incorrectly deduplicate their original source indices.
    This opt-in correction keeps 16 labels for those 16 temporal feature groups.
    """
    if os.environ.get('BENCHMARK_GLM_PRESERVE_PADDED_FRAMES') != '1':
        return
    cls = module.Glm4vProcessingInfo
    if getattr(cls, '_benchmark_glm_padded_timestamps', False):
        return
    def wrap(original):
        @functools.wraps(original)
        def timestamps(self, metadata, total_frames):
            indices = metadata.get('frames_indices')
            if (type(self).__name__ == 'Glm5NextProcessingInfo'
                    and metadata.get('do_sample_frames') is False
                    and indices is not None and len(indices) == 32
                    and len(set(indices)) < 32):
                if total_frames != 32:
                    raise InputRejected('GLM padded timestamp correction requires 32 model-input frames')
                fps = float(metadata['fps'])
                if fps <= 0:
                    raise InputRejected('GLM video fps must be positive')
                times = [int(int(i) / fps) for i in indices[::2]]
                _write({'event': 'frame_labels', 'frame_count': 32, 'temporal_groups': 16,
                        'frame_times': times, 'processor': type(self).__name__,
                        'passed': True, 'violations': [], 'preserved_padded_frames': True})
                return times
            return original(self, metadata, total_frames)
        return timestamps
    for name in ('_get_video_second_idx_glm4v', '_get_video_second_idx_glm46v', '_get_video_second_idx_glmga'):
        if hasattr(cls, name):
            setattr(cls, name, wrap(getattr(cls, name)))
    cls._benchmark_glm_padded_timestamps = True


def _write_installed():
    try:
        version = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    _write({"event": "probe_installed", "vllm_version": version, "video_codec": _video_codec(),
            "decode_cache_gib": _decode_cache_gib()})


PATCHES = {TARGET: _patch, PROCESSOR_TARGET: _patch_processor,
           REGISTRY_TARGET: _patch_registry, PARSE_TARGET: _patch_parse,
           INTERNVL_TARGET: _patch_internvl,
           INTERNVL_PROCESSOR_TARGET: _patch_internvl_processor,
           VIDEO_TARGET: _patch_video_codec, GLM_TARGET: _patch_glm_padded_timestamps}


class _Loader(importlib.abc.Loader):
    def __init__(self, original, patch):
        self.original = original
        self.patch = patch

    def create_module(self, spec):
        return self.original.create_module(spec)

    def exec_module(self, module):
        self.original.exec_module(module)
        self.patch(module)


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in PATCHES:
            return None
        spec = importlib.machinery.PathFinder.find_spec(fullname, path, target)
        if spec is None or spec.loader is None:
            raise ImportError(f"Probe cannot instrument {fullname}")
        spec.loader = _Loader(spec.loader, PATCHES[fullname])
        return spec


def install():
    for name, patch in PATCHES.items():
        if name in sys.modules:
            patch(sys.modules[name])
    if not any(isinstance(f, _Finder) for f in sys.meta_path):
        sys.meta_path.insert(0, _Finder())


def summarize(root, expected_models=()):
    models = {}
    malformed = []
    for path in sorted(Path(root).glob("video-input-*.jsonl")):
        for number, line in enumerate(path.read_text().splitlines(), 1):
            try:
                row = json.loads(line)
                if row.get("schema") != SCHEMA:
                    raise ValueError("unknown schema")
                model = row["model"]
                state = models.setdefault(model, {
                    "installed": False, "video_codec": None, "video_inputs": 0, "decode_errors": 0,
                    "violations": 0, "probe_errors": 0, "min_frames": None, "max_frames": None,
                    "padded_inputs": 0, "processed_videos": 0,
                    "cached_videos": 0,
                    "processed_min_frames": None, "processed_max_frames": None,
                    "labelled_videos": 0,
                    "decode_cache_hits": 0, "decode_cache_misses": 0,
                })
                if row["event"] == "probe_installed":
                    state["installed"] = True
                    state["video_codec"] = row.get("video_codec", "opencv")
                elif row["event"] == "decode_error":
                    state["decode_errors"] += 1
                elif row["event"] == "probe_error":
                    state["probe_errors"] += 1
                elif row["event"] == "video_input":
                    count = row["frame_count"]
                    state["video_inputs"] += 1
                    state["violations"] += int(not row["passed"])
                    state["min_frames"] = count if state["min_frames"] is None else min(state["min_frames"], count)
                    state["max_frames"] = count if state["max_frames"] is None else max(state["max_frames"], count)
                    state["padded_inputs"] += int(row.get("padded_from") is not None)
                    state["decode_cache_hits"] += int(row.get("decode_cache") == "hit")
                    state["decode_cache_misses"] += int(row.get("decode_cache") == "miss")
                elif row["event"] == "processed_video":
                    count = row["frame_count"]
                    state["processed_videos"] += 1
                    state["violations"] += int(not row["passed"])
                    if count is not None:
                        low, high = state["processed_min_frames"], state["processed_max_frames"]
                        state["processed_min_frames"] = count if low is None else min(low, count)
                        state["processed_max_frames"] = count if high is None else max(high, count)
                elif row["event"] == "processed_video_cache_hit":
                    state["cached_videos"] += 1
                elif row["event"] == "frame_labels":
                    state["labelled_videos"] += 1
                    state["violations"] += int(not row["passed"])
                else:
                    raise ValueError("unknown event")
            except (ValueError, KeyError, TypeError) as exc:
                malformed.append(f"{path.name}:{number}: {exc}")
    missing = sorted(set(expected_models) - set(models))
    # A model whose processor bypassed the post-processor hook cannot pass.
    passed = bool(models) and not malformed and not missing and all(
        s["installed"] and s["video_inputs"] > 0 and s["processed_videos"] > 0
        and s["violations"] == 0
        and s["decode_errors"] == 0 and s["probe_errors"] == 0
        for s in models.values()
    )
    return {"passed": passed, "models": models, "missing_models": missing, "malformed_records": malformed}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    serve = commands.add_parser("serve", help="Launch vLLM with an inherited input probe")
    serve.add_argument("--log-dir", required=True)
    serve.add_argument("--model-label", required=True)
    serve.add_argument("--max-frames", type=int, default=32)
    serve.add_argument("--pad-to", type=int,
                       help="Pad loader outputs shorter than this by repeating frames; "
                            "both checks then require exactly this many frames")
    serve.add_argument("--label-frame-times", action="store_true",
                       help="Add each frame's time to InternVL's FrameK video labels")
    serve.add_argument("--video-codec", choices=VIDEO_CODECS, default="opencv",
                       help="Decode OpenCV-backed videos with this codec (torchcodec: "
                            "needed for videos over 2 GiB; requires vLLM 0.31 and FFmpeg libraries)")
    serve.add_argument("vllm_args", nargs=argparse.REMAINDER)
    summary = commands.add_parser("summary")
    summary.add_argument("log_dir")
    summary.add_argument("--expect-model", action="append", default=[])
    args = parser.parse_args(argv)
    if args.command == "summary":
        result = summarize(args.log_dir, args.expect_model)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0 if result["passed"] else 1
    if args.max_frames < 1:
        parser.error("--max-frames must be positive")
    if args.pad_to is not None and not 0 < args.pad_to <= args.max_frames:
        parser.error("--pad-to must be positive and not exceed --max-frames")
    vllm_args = args.vllm_args
    if vllm_args[:1] == ["--"]:
        vllm_args = vllm_args[1:]
    if vllm_args[:1] != ["serve"]:
        parser.error("pass vLLM arguments after '-- serve MODEL ...'")
    root = Path(args.log_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.glob("video-input-*.jsonl")):
        parser.error("use a fresh probe directory for each server launch")
    bootstrap = Path(__file__).resolve().parent / "probe_bootstrap"
    repo = Path(__file__).resolve().parents[2]
    os.environ.update({
        "BENCHMARK_VIDEO_PROBE_DIR": str(root),
        "BENCHMARK_VIDEO_PROBE_MODEL": args.model_label,
        "BENCHMARK_VIDEO_PROBE_MAX_FRAMES": str(args.max_frames),
        "BENCHMARK_VIDEO_PAD_FRAMES": str(args.pad_to or ""),
        "BENCHMARK_VIDEO_FRAME_TIMES": "1" if args.label_frame_times else "",
        "BENCHMARK_VIDEO_CODEC": args.video_codec,
        "PYTHONPATH": os.pathsep.join(filter(None, (str(bootstrap), str(repo), os.environ.get("PYTHONPATH")))),
    })
    # exec preserves PID/signal handling in the existing Slurm cleanup trap.
    os.execv(sys.executable, [sys.executable, "-m", "vllm.entrypoints.cli.main", *vllm_args])


if __name__ == "__main__":
    raise SystemExit(main())

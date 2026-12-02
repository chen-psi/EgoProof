"""Resumable local-model inference for the Questions release bank.

The release's question tool loads, validates and renders the questions (the
package's own Evaluation_Tool, or ``egoproof.release_tool`` for a package of
data files only), so question identity and wording match the GPT/Gemini runs exactly. Only the
answer line of multiple-choice prompts is replaced with a JSON instruction,
which keeps answers compatible with the ``option_prefix_v1`` probability
protocol. Gold is never read here; scoring is a separate stage.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from egoproof.io import atomic_write_json, atomic_write_jsonl, read_json

from . import self_consistency, strategies, verdict, zero_shot_cot
from .common import canonical_hash, sha256_file
from .model_state import model_locked, write_model_state
from .probabilities import (
    FIELDS as PROBABILITY_FIELDS,
    NOTE as PROBABILITY_NOTE,
    PROTOCOL as PROBABILITY_PROTOCOL,
    answer_prefix,
    probability_metrics,
)
from .short_video import MediaInputError


RUN_SCHEMA = "process_hall.questions_release.run.v1"
PROMPT_ADAPTATION = "json_option_label_v1"
RELEASE_ANSWER_LINE = "Answer (one option label only):"
CONDITIONS = ("clean", "neutral", "helpful", "misleading")
# Paper diagnostics are optional and default off (whitepaper section 13);
# cross_view is archived and rejected by the current release planner.
DEFAULT_EXPERIMENTS: tuple[str, ...] = ()
# Registered only with provider-native generation settings (gpt/gemini);
# there is no equivalent for a local model, so it is reported, never run.
UNSUPPORTED_EXPERIMENTS = {
    "reasoning_budget": "registry defines provider-native reasoning settings only; "
                        "no registered setting for local models",
}
MAX_RESPONSE_TOKENS = 64
# Native thinking (e.g. Qwen3-VL-*-Thinking): one budget covers reasoning and
# answer, and the JSON constraint applies only after the reasoning ends.
REASONING_MODE = "native_think"
# How the Qwen3 thinking chat template re-renders a saved reasoning turn; the
# generation prompt already ends with THINK_OPEN.
THINK_OPEN, THINK_CLOSE = "<think>\n", "\n</think>\n\n"
NONE = strategies.NONE
# Registered strategies that build a trace before the final answer (see strategies.py).
GRAPH_STRATEGIES = strategies.built_names()
# Built before the final answer like a graph; kept apart because it is a baseline.
TRACE_STRATEGIES = {*GRAPH_STRATEGIES, verdict.NAME, *self_consistency.NAMES, zero_shot_cot.NAME}
# Answer-label alternatives kept from the constrained generation itself.
GENERATION_TOP_LOGPROBS = 20
# Not a sampling rate: high enough that loaders computing duration*fps reach the frame cap
# (cluster/config/models.sh BENCHMARK_MODEL_VIDEO_SAMPLING_FPS). A request's media_io_kwargs
# replace the server's, so without it short clips decode a few frames padded to the cap.
DEFAULT_VIDEO_FPS = 30.0
DEFAULT_VIDEO_MAX_FRAMES = 32
DATA_FILES = (
    "Questions/paired_conditions/qa.jsonl",
    "Questions/paired_conditions/media.jsonl",
    "Questions/paired_conditions/experiments.jsonl",
)
# Present only in a package that carries its own tool.
TOOL_FILES = (
    "Evaluation_Tool/core.py",
    "Evaluation_Tool/temporal_answers.py",
)
RELEASE_FILES = DATA_FILES + TOOL_FILES
EXPORT_COLUMNS = (
    "question_id", "variant_id", "experiment", "condition", "dataset", "layer",
    "family", "model_requested", "query_en", "options_json", "normalized_status",
    "prediction", "prediction_label", "raw_output", "termination_status",
    "exact_format", "latency_sec", "input_sha256", "error",
)


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _own_tool(package: str | Path) -> Path | None:
    tool = Path(package) / "Evaluation_Tool"
    return tool if (tool / "core.py").is_file() else None


def release_tools(package: str | Path) -> tuple[Any, Any]:
    """The question tool's core and temporal_answers modules.

    A package that carries an Evaluation_Tool directory is read with its own copy,
    imported by file path; any other package with ``egoproof.release_tool``.
    """
    tool = _own_tool(package)
    if tool is None:
        from ..release_tool import core, temporal_answers
        return core, temporal_answers
    return (
        _load_module("questions_release_core", tool / "core.py"),
        _load_module("questions_release_temporal", tool / "temporal_answers.py"),
    )


@contextmanager
def release_tool_imports(package: str | Path):
    """Resolve the lazy imports of a package's own Evaluation_Tool, which are by bare name."""
    tool = _own_tool(package)
    if tool is None:
        yield
        return
    path = str(tool.resolve())
    sys.path.insert(0, path)
    try:
        yield
    finally:
        sys.path.remove(path)


def release_file_hashes(package: str | Path) -> dict[str, str]:
    """Hashes that bind a run to its package: the data files, and its own tool if it has one."""
    names = DATA_FILES + (TOOL_FILES if _own_tool(package) else ())
    return {name: sha256_file(Path(package) / name) for name in names}


def check_release_files(recorded: dict[str, str], package: str | Path) -> None:
    """Raise unless ``package`` holds the files a run recorded when it was planned.

    The tool's files are compared only when both the run and the package have them:
    a run does not depend on where the tool was loaded from.
    """
    for name, value in release_file_hashes(package).items():
        if name in TOOL_FILES and name not in recorded:
            continue
        if recorded.get(name) != value:
            raise ValueError(f"{name} differs from the release this run was planned on")


def prompt_question_id(question_id: str, variant_id: str) -> str:
    """Opaque per-input ID; the release forbids source IDs in prompts."""
    value = hashlib.sha256(f"{question_id}\0{variant_id}".encode("utf-8"))
    return "q-" + value.hexdigest()[:12]


def option_labels(question: dict[str, Any]) -> dict[str, str]:
    return {chr(65 + index): option["id"] for index, option in enumerate(question["options"])}


def adapt_prompt(release_prompt: str, question: dict[str, Any], pid: str) -> str:
    if question["answer_type"] != "multiple_choice":
        # Interval prompts already ask for release-format JSON only.
        return release_prompt
    head, sep, tail = release_prompt.rpartition("\n\n")
    if not sep or tail != RELEASE_ANSWER_LINE:
        raise ValueError(f"unexpected release answer line: {question['question_id']}")
    return (
        f'{head}\n\nAnswer with JSON only: '
        f'{{"question_id":"{pid}","option_id":"<one option label>"}}'
    )


def response_schema(question: dict[str, Any], pid: str) -> dict[str, Any]:
    if question["answer_type"] == "multiple_choice":
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["question_id", "option_id"],
            "properties": {
                "question_id": {"type": "string", "const": pid},
                "option_id": {"type": "string", "enum": list(option_labels(question))},
            },
        }
    return {
        "anyOf": [
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status", "start_sec", "end_sec"],
                "properties": {
                    "status": {"type": "string", "const": "localized"},
                    "start_sec": {"type": "number"},
                    "end_sec": {"type": "number"},
                },
            },
            {
                "type": "object",
                "additionalProperties": False,
                "required": ["status"],
                "properties": {"status": {"type": "string", "const": "cannot_determine"}},
            },
        ]
    }


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def parse_option_answer(raw: str, request: dict[str, Any]) -> dict[str, Any]:
    invalid = {"normalized_status": "invalid", "prediction": None,
               "prediction_label": None, "exact_format": False}
    try:
        value = json.loads(raw, object_pairs_hook=_unique_object)
    except (TypeError, ValueError):
        return {**invalid, "parse_status": "invalid_json"}
    if not isinstance(value, dict) or set(value) != {"question_id", "option_id"}:
        return {**invalid, "parse_status": "invalid_fields"}
    if value["question_id"] != request["prompt_question_id"]:
        return {**invalid, "parse_status": "question_id_mismatch"}
    label = value["option_id"]
    if not isinstance(label, str) or label not in request["option_labels"]:
        return {**invalid, "parse_status": "invalid_option"}
    return {"normalized_status": "valid", "prediction": request["option_labels"][label],
            "prediction_label": label, "exact_format": True, "parse_status": "valid"}


def parse_answer(raw: str, request: dict[str, Any], temporal: Any) -> dict[str, Any]:
    if request["answer_type"] == "multiple_choice":
        return parse_option_answer(raw, request)
    parsed = temporal.parse_temporal_output(raw, max_sec=request["max_time_sec"])
    return {
        "normalized_status": parsed["normalized_status"],
        "prediction": parsed["prediction"],
        "prediction_label": None,
        "exact_format": parsed["normalized_status"] == "valid",
        "parse_status": parsed["normalized_status"],
    }


def _media_duration(recipe: dict[str, Any]) -> float:
    # The clip's local clock starts at its first native frame.
    return float(recipe["end_sec"]) - float(recipe["clock_origin_source_sec"])


def mitigation_identity(mitigation: str) -> dict[str, Any] | None:
    if mitigation == verdict.NAME:
        return verdict.identity()
    if self_consistency.k_of(mitigation):
        return self_consistency.identity(self_consistency.k_of(mitigation))
    if mitigation == zero_shot_cot.NAME:
        return zero_shot_cot.identity()
    return strategies.identity(mitigation)


def build_requests(
    jobs: list[dict[str, Any]],
    media: dict[str, dict[str, Any]],
    *,
    model: str,
    media_root: Path,
    media_variant: str,
    video_fps: float | None,
    video_max_frames: int,
    mitigation: str = NONE,
    reasoning_max_tokens: int = 0,
) -> list[dict[str, Any]]:
    method_identity = mitigation_identity(mitigation)
    requests = []
    for job in jobs:
        question = job["qa"]
        pid = prompt_question_id(job["question_id"], job["variant_id"])
        prompt = adapt_prompt(job["prompt"], question, pid)
        schema = response_schema(question, pid)
        segments = [
            {
                "media_id": media_id,
                "segment_id": media[media_id]["segment_id"],
                "path": str(media_root / media[media_id]["canonical_path"]),
            }
            for media_id in question["media_ids"]
        ]
        decoding = {"max_tokens": MAX_RESPONSE_TOKENS, "temperature": 0.0}
        top = GENERATION_TOP_LOGPROBS if question["answer_type"] == "multiple_choice" else None
        if reasoning_max_tokens:
            # Label alternatives are not located in a reasoning stream; the
            # option_prefix_v1 probabilities remain the reported measure.
            decoding = {"max_tokens": reasoning_max_tokens, "reasoning": REASONING_MODE,
                        "temperature": 0.0}
            top = None
        sampling = {"fps": video_fps, "max_frames": video_max_frames}
        identity = {
            "decoding": decoding,
            "generation_top_logprobs": top,
            "media_ids": question["media_ids"],
            "media_variant": media_variant,
            "model": model,
            "prompt_adaptation": PROMPT_ADAPTATION,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
            "release_request_id": job["request_id"],
            "response_schema": schema,
            "video_sampling": sampling,
        }
        if method_identity is not None:
            # Absent for the baseline, so its request hashes are unchanged.
            identity["mitigation"] = method_identity
        extra = {}
        if self_consistency.k_of(mitigation) or mitigation == zero_shot_cot.NAME:
            # Samples answer the release's own prompt; prompt_sha256 above still keys it.
            extra["release_prompt"] = job["prompt"]
        requests.append({
            **extra,
            "answer_type": question["answer_type"],
            "cluster_id": question["cluster_id"],
            "condition": job["condition"],
            "dataset": question["dataset"],
            "decoding": decoding,
            "details": job["details"],
            "experiment": job["experiment"],
            "family": question["family"],
            "generation_top_logprobs": top,
            "input_sha256": job["input_sha256"],
            "layer": question["layer"],
            "max_time_sec": _media_duration(media[question["media_ids"][0]])
            if len(question["media_ids"]) == 1 else None,
            "media": segments,
            "media_variant": media_variant,
            "mitigation": mitigation,
            "model": model,
            "option_labels": option_labels(question),
            "options_json": json.dumps(question["options"], ensure_ascii=False,
                                       sort_keys=True, separators=(",", ":")),
            "prompt": prompt,
            "prompt_question_id": pid,
            "prompt_sha256": identity["prompt_sha256"],
            "query_en": question["query"],
            "release_prompt_sha256": job["prompt_sha256"],
            "request_hash": canonical_hash(identity),
            "request_id": job["request_id"],
            "response_schema": schema,
            "system_prompt": strategies.system_prompt(mitigation),
            "question_id": job["question_id"],
            "variant_id": job["variant_id"],
            "video_sampling": sampling,
        })
    return requests


def plan(
    package: str | Path,
    *,
    model: str,
    media_root: str | Path,
    media_variant: str,
    conditions: tuple[str, ...] = CONDITIONS,
    experiments: tuple[str, ...] = DEFAULT_EXPERIMENTS,
    include_main: bool = True,
    datasets: tuple[str, ...] = (),
    question_ids: tuple[str, ...] = (),
    video_fps: float | None = DEFAULT_VIDEO_FPS,
    video_max_frames: int = DEFAULT_VIDEO_MAX_FRAMES,
    technical_smoke: bool = False,
    mitigation: str = NONE,
    reasoning_max_tokens: int = 0,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if reasoning_max_tokens < 0:
        raise ValueError("reasoning_max_tokens must be non-negative")
    if reasoning_max_tokens and mitigation in TRACE_STRATEGIES:
        raise ValueError(f"{mitigation} is not defined for native thinking")
    package = Path(package)
    presentation_file = package / "presentation_identity.json"
    presentation = None
    if presentation_file.exists():
        presentation = read_json(presentation_file)
        if presentation.get("review_status") != "reviewed":
            if not technical_smoke:
                raise ValueError("presentation bank is awaiting changed-input review")
            if conditions != ("clean",) or experiments or not question_ids or not include_main:
                raise ValueError("technical smoke requires selected main questions, Clean only, no experiments")
            allowed = {json.loads(line)["question_id"] for line in
                       (package / "concat_manifest.jsonl").read_text().splitlines() if line.strip()}
            if not set(question_ids) <= allowed:
                raise ValueError("technical smoke may select only changed joined questions")
        if media_variant != presentation.get("presentation_protocol"):
            raise ValueError("media_variant must match the presentation bank protocol")
    unsupported = sorted(set(experiments) & set(UNSUPPORTED_EXPERIMENTS))
    if unsupported:
        raise ValueError(f"not supported for local models: {', '.join(unsupported)}")
    if (video_fps is not None and video_fps <= 0) or video_max_frames <= 0:
        raise ValueError("video sampling must be positive")
    core, _ = release_tools(package)
    with release_tool_imports(package):
        qa, media, registry = core.load_bank(package / "Questions/paired_conditions")
        jobs = core.plan_requests(qa, media, registry, list(conditions), list(experiments),
                                  main_bank=include_main)
    if datasets:
        unknown = set(datasets) - {q["dataset"] for q in qa.values()}
        if unknown:
            raise ValueError(f"unknown datasets: {sorted(unknown)}")
        jobs = [job for job in jobs if job["qa"]["dataset"] in datasets]
    if question_ids:
        unknown = set(question_ids) - qa.keys()
        if unknown:
            raise ValueError(f"unknown question IDs: {sorted(unknown)}")
        jobs = [job for job in jobs if job["question_id"] in question_ids]
    if not jobs:
        raise ValueError("no requests selected")
    requests = build_requests(
        jobs, media, model=model, media_root=Path(media_root).resolve(),
        media_variant=media_variant, video_fps=(float(video_fps) if video_fps is not None else None),
        video_max_frames=video_max_frames, mitigation=mitigation,
        reasoning_max_tokens=reasoning_max_tokens,
    )
    registered = {row["experiment"] for row in registry}
    release_files = release_file_hashes(package)
    if presentation is not None:
        release_files["presentation_identity.json"] = sha256_file(presentation_file)
        release_files["concat_manifest.jsonl"] = sha256_file(package / "concat_manifest.jsonl")
    identity = {
        "schema": RUN_SCHEMA,
        "release_files": release_files,
        "prompt_adaptation": PROMPT_ADAPTATION,
        "model": model,
        "media_root": str(Path(media_root).resolve()),
        "media_variant": media_variant,
        "conditions": list(conditions),
        "experiments": sorted(experiments),
        "include_main": include_main,
        "datasets": sorted(datasets),
        "question_ids": sorted(question_ids),
        "subset": bool(datasets or question_ids),
        "technical_smoke": technical_smoke,
        "presentation_review_status": presentation and presentation.get("review_status"),
        "video_sampling": {"fps": (float(video_fps) if video_fps is not None else None), "max_frames": video_max_frames},
        "not_applicable_experiments": {
            name: reason for name, reason in UNSUPPORTED_EXPERIMENTS.items() if name in registered
        },
        "planned_requests_sha256": canonical_hash(
            [request["request_hash"] for request in requests]),
        "expected_requests": len(requests),
        "probability_protocol": PROBABILITY_PROTOCOL,
        "gold_read": False,
    }
    if mitigation != NONE:
        identity["mitigation"] = mitigation_identity(mitigation)
    if reasoning_max_tokens:
        identity["reasoning"] = {"mode": REASONING_MODE, "max_tokens": reasoning_max_tokens}
    return identity, requests


def _bind_identity(root: Path, model: str, identity: dict[str, Any]) -> None:
    path = root / "identities" / f"{model}.json"
    if path.exists() and read_json(path) != identity:
        raise ValueError(
            f"{root} already holds a different run for {model}; use a new run directory")
    atomic_write_json(path, identity)


def _media_kwargs(request: dict[str, Any]) -> dict[str, Any]:
    return {
        "video_paths": [segment["path"] for segment in request["media"]],
        "video_labels": [segment["segment_id"] for segment in request["media"]],
        "media_io_kwargs": {"video": {
            **({"fps": request["video_sampling"]["fps"]}
               if request["video_sampling"].get("fps") is not None else {}),
            "num_frames": request["video_sampling"]["max_frames"],
            "max_frames": request["video_sampling"]["max_frames"],
        }},
    }


def reasoning_prefix(reasoning: str) -> str:
    return THINK_OPEN + reasoning.strip("\n") + THINK_CLOSE


def _option_prefix(result: dict[str, Any], request: dict[str, Any]) -> str:
    prefix = answer_prefix(result["raw_output"], request["option_labels"],
                           result["prediction_label"], request["prompt_question_id"])
    if result.get("reasoning_output") is not None:
        # Scored in the context the answer was produced in: after its reasoning.
        prefix = reasoning_prefix(result["reasoning_output"]) + prefix
    return prefix


def generation_label_logprobs(
    answer: dict[str, Any], prefix: str, labels: list[str], selected: str,
) -> dict[str, Any]:
    """Locate the generated answer-label token and keep its reported top
    alternatives. These come from the constrained generation, so they are a
    consistency check for ``option_prefix_v1``, never a substitute for it."""
    tokens = answer["tokens"]
    if not tokens:
        return {"generation_label_status": "not_returned"}
    text = "".join(token["token"] for token in tokens)
    if text.strip() != answer["text"]:
        return {"generation_label_status": "token_text_mismatch"}
    offset = answer["leading_whitespace"] + len(prefix)
    position = 0
    for index, token in enumerate(tokens):
        start, position = position, position + len(token["token"])
        if start <= offset < position:
            exact = start == offset and token["token"] == selected
            found = {alt["token"]: alt["logprob"] for alt in token["top_logprobs"]
                     if alt["token"] in labels}
            return {
                "generation_label_status": "label_token" if exact else "merged_token",
                "generation_label_index": index,
                "generation_label_token": token["token"],
                "generation_top_logprobs": token["top_logprobs"],
                "generation_option_logprobs": found if exact else None,
            }
    return {"generation_label_status": "label_not_found"}


def execute_request(
    request: dict[str, Any], llm_interface: Any, temporal: Any, *, retries: int,
    trace_dir: Path | None = None,
) -> dict[str, Any]:
    started = time.monotonic()
    reasoning = request["decoding"].get("reasoning") == REASONING_MODE
    max_tokens = request["decoding"]["max_tokens"]
    truncation_limit = max(max_tokens, int(os.environ.get(
        "PROCESS_HALL_TRUNCATION_MAX_TOKENS", str(MAX_RESPONSE_TOKENS))))
    attempt_max_tokens = []
    base = {key: request[key] for key in (
        "request_hash", "request_id", "question_id", "variant_id", "experiment",
        "condition", "input_sha256", "dataset", "layer", "family", "cluster_id",
        "answer_type", "prompt_question_id", "query_en", "options_json",
    )}
    base["model_requested"] = request["model"]
    top = request["generation_top_logprobs"]
    if self_consistency.k_of(request.get("mitigation")):
        return _execute_self_consistency(request, llm_interface, base, retries, started,
                                         trace_dir)
    if request.get("mitigation") == zero_shot_cot.NAME:
        return _execute_self_consistency(request, llm_interface, base, retries, started,
                                         trace_dir, executor=zero_shot_cot.execute)
    error = ""
    truncated_output = ""
    truncated_reasoning = None
    graph = None
    for attempt in range(1, retries + 2):
        attempt_max_tokens.append(max_tokens)
        try:
            if graph is None and request.get("mitigation") in GRAPH_STRATEGIES:
                # Built once; a failed final answer retries without rebuilding it.
                graph = strategies.build(request, llm_interface, _media_kwargs(request))
            if graph is None and request.get("mitigation") == verdict.NAME:
                # Checkpointed per step: a retry resumes the trace, it never rebuilds it.
                graph = verdict.build_trace(
                    request, llm_interface, _media_kwargs(request),
                    trace_dir and trace_dir / f"{request['request_hash']}.json")
            kwargs = dict(
                system_prompt=request["system_prompt"],
                user_prompt=graph["final_prompt"] if graph else request["prompt"],
                temperature=0.0,
                max_tokens=max_tokens, structured_answers=True,
                response_schema=request["response_schema"],
                response_schema_name="questions_release_answer", **_media_kwargs(request),
            )
            if reasoning:
                answer = llm_interface.query_with_reasoning(**kwargs)
            elif top:
                answer = llm_interface.query_with_logprobs(top_logprobs=top, **kwargs)
            else:
                answer = {"text": llm_interface.query(**kwargs), "tokens": [],
                          "leading_whitespace": 0}
            raw = answer["text"]
            result = {
                **base, **parse_answer(raw, request, temporal),
                "raw_output": raw, "termination_status": "complete", "status": "complete",
                "attempts": attempt, "attempt_max_tokens": attempt_max_tokens,
                "latency_sec": time.monotonic() - started, "error": "",
            }
            if reasoning:
                result.update(reasoning_output=answer["reasoning"],
                              completion_token_ids=answer["token_ids"])
            if graph:
                result.update(mitigation=request["mitigation"], **graph)
                if "trace_calls" in graph:
                    result.update(total_calls=graph["trace_calls"] + 1,
                                  answer_retries=attempt - 1)
            if top and result["normalized_status"] == "valid":
                result.update(generation_label_logprobs(
                    answer, _option_prefix(result, request),
                    list(request["option_labels"]), result["prediction_label"]))
            return result
        except Exception as exc:  # persisted so the request can be retried on resume
            error = f"{type(exc).__name__}: {exc}"
            truncated = (isinstance(exc, RuntimeError)
                         and "output-token limit was reached" in str(exc))
            if truncated:
                max_tokens = min(max_tokens * 4, truncation_limit)
                truncated_output = getattr(exc, "partial_text", truncated_output)
                truncated_reasoning = getattr(exc, "partial_reasoning", None)
            # Greedy thinking that exhausts its budget would repeat itself.
            if isinstance(exc, MediaInputError) or (truncated and reasoning):
                break
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    # raw_output stays empty (it keys probability identity); the last truncated
    # generation is kept separately for diagnosis.
    return {
        **base, **({"mitigation": request["mitigation"], **graph} if graph else {}),
        "normalized_status": "run_error", "prediction": None,
        "prediction_label": None, "exact_format": False,
        "parse_status": "media_error" if error.startswith("MediaInputError:") else "provider_error",
        "raw_output": "", "truncated_output": truncated_output,
        **({"truncated_reasoning": truncated_reasoning} if reasoning else {}),
        "termination_status": "run_error", "status": "failed",
        "attempts": attempt, "attempt_max_tokens": attempt_max_tokens,
        "latency_sec": time.monotonic() - started, "error": error,
    }


def _execute_self_consistency(request, llm_interface, base, retries, started, trace_dir,
                              executor=self_consistency.execute):
    """Votes over checkpointed samples (or another multi-call baseline's ``executor``);
    a failed call leaves the request for resume."""
    error = ""
    for attempt in range(1, retries + 2):
        try:
            result = executor(request, llm_interface, _media_kwargs(request), base)
            return {**result, "attempts": attempt}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, MediaInputError):
                break
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    return {
        **base, "mitigation": request["mitigation"], "normalized_status": "run_error",
        "prediction": None, "prediction_label": None, "exact_format": False,
        "parse_status": "media_error" if error.startswith("MediaInputError:") else "provider_error",
        "raw_output": "", "termination_status": "run_error", "status": "failed",
        "attempts": attempt, "latency_sec": time.monotonic() - started, "error": error,
    }


# no_answer_truncated: native thinking hit its budget, so there is no answer prefix to score.
FINAL_PROBABILITY_STATUSES = {"complete", "not_applicable", "invalid_response", "no_answer_truncated"}
TRUNCATED_PROBABILITY = {"probability_status": "no_answer_truncated",
                         "probability_error": "reasoning reached its token budget; no answer to score"}


def answer_final(result: dict[str, Any]) -> bool:
    """A saved answer that is never regenerated: complete, or native thinking that hit its
    budget (greedy decoding would repeat it; scored incorrect)."""
    return result.get("status") == "complete" or "truncated_reasoning" in result


def _answer_context(request: dict[str, Any], result: dict[str, Any]) -> tuple[Any, str]:
    """System and user prompt of the call that produced the saved answer."""
    return request["system_prompt"], result.get("final_prompt") or request["prompt"]


def probability_identity(
    request: dict[str, Any], result: dict[str, Any], scoring_model: dict[str, Any],
) -> dict[str, Any]:
    identity = {
        "request_hash": request["request_hash"],
        "raw_output_hash": canonical_hash(result.get("raw_output", "")),
        "result_status": result.get("status"),
        "probability_protocol": PROBABILITY_PROTOCOL,
        "scoring_model": {k: v for k, v in scoring_model.items() if k != "base_url"},
    }
    if request.get("mitigation", NONE) != NONE:
        identity["answer_context_hash"] = canonical_hash(_answer_context(request, result))
    if result.get("reasoning_output") is not None:
        identity["reasoning_output_hash"] = canonical_hash(result["reasoning_output"])
    return identity


def score_probability(
    request: dict[str, Any], result: dict[str, Any], llm_interface: Any,
    scoring_model: dict[str, Any], *, retries: int,
) -> dict[str, Any]:
    """``option_prefix_v1`` at the saved answer's label prefix. The saved
    answer is only read; a scoring failure never alters it."""
    record = {**probability_identity(request, result, scoring_model),
              **dict.fromkeys(PROBABILITY_FIELDS), "option_logprobs": None,
              "option_id_logprobs": None, "option_token_ids": None, "prefix_hash": None,
              "probability_status": "failed", "probability_error": "", "attempts": 0}
    if request["answer_type"] != "multiple_choice":
        return {**record, "probability_status": "not_applicable"}
    if "truncated_reasoning" in result:
        return {**record, **TRUNCATED_PROBABILITY}
    if result.get("status") != "complete":
        return {**record, "probability_error": "answer missing; rerun inference first"}
    if result.get("normalized_status") != "valid":
        return {**record, "probability_status": "invalid_response",
                "probability_error": "saved answer is not a valid option"}
    if request.get("mitigation") == zero_shot_cot.NAME:
        return zero_shot_cot.score(request, result, llm_interface, _media_kwargs(request),
                                   record, retries)
    if self_consistency.k_of(request.get("mitigation")):
        return self_consistency.score(request, result, llm_interface, _media_kwargs(request),
                                      scoring_model, record, retries)
    prefix = _option_prefix(result, request)
    record["prefix_hash"] = canonical_hash(prefix)
    labels = list(request["option_labels"])
    for attempt in range(1, retries + 2):
        record["attempts"] = attempt
        try:
            scores = llm_interface.score_option_prefix(
                *_answer_context(request, result), prefix, labels, **_media_kwargs(request))
            if set(scores["option_logprobs"]) != set(labels):
                raise ValueError("Provider returned incomplete answer labels")
            metrics = probability_metrics(scores["option_logprobs"], result["prediction_label"])
            return {
                **record, **scores, **metrics,
                "option_id_logprobs": {request["option_labels"][label]: value
                                       for label, value in scores["option_logprobs"].items()},
                "probability_status": "complete", "probability_error": "",
            }
        except Exception as exc:
            record["probability_error"] = f"{type(exc).__name__}: {exc}"
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    return record


def probability_cached(
    existing: dict[str, Any], request: dict[str, Any], result: dict[str, Any],
    scoring_model: dict[str, Any],
) -> bool:
    identity = probability_identity(request, result, scoring_model)
    if any(existing.get(key) != value for key, value in identity.items()):
        return False
    if existing.get("probability_status") not in FINAL_PROBABILITY_STATUSES:
        return False
    if existing["probability_status"] != "complete":
        return True
    try:
        expected = (self_consistency.prefix_hash(result)
                    if self_consistency.k_of(request.get("mitigation"))
                    else zero_shot_cot.prefix_hash(request, result)
                    if request.get("mitigation") == zero_shot_cot.NAME
                    else canonical_hash(_option_prefix(result, request)))
        if existing.get("prefix_hash") != expected:
            return False
        metrics = probability_metrics(existing["option_logprobs"], result["prediction_label"])
        return all(existing.get(key) == value for key, value in metrics.items())
    except (KeyError, TypeError, ValueError):
        return False


def process_request(
    request: dict[str, Any], result: dict[str, Any] | None, llm_interface: Any,
    temporal: Any, scoring_model: dict[str, Any] | None, *, results_dir: Path,
    probabilities_dir: Path, retries: int,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Answer (unless already saved), then score immediately so the server's
    prefix cache still holds this request's video and prompt."""
    if result is None:
        result = execute_request(request, llm_interface, temporal, retries=retries,
                                 trace_dir=results_dir.parent / "verdict_traces")
        atomic_write_json(results_dir / f"{request['request_hash']}.json", result)
    record = None
    if scoring_model is not None:
        record = score_probability(request, result, llm_interface, scoring_model,
                                   retries=retries)
        atomic_write_json(probabilities_dir / f"{request['request_hash']}.json", record)
    return result, record


def export_answers(root: Path, model: str, requests: list[dict[str, Any]]) -> dict[str, int]:
    """Write release-shaped answers.jsonl/csv for every saved result."""
    rows = []
    for request in requests:
        path = root / "results" / model / "raw" / f"{request['request_hash']}.json"
        if path.exists():
            rows.append(read_json(path))
    rows.sort(key=lambda row: row["request_id"])
    out = root / "answers" / model
    atomic_write_jsonl(out / "answers.jsonl", rows)
    tmp = out / "answers.csv.tmp"
    with tmp.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXPORT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "prediction": json.dumps(row.get("prediction"),
                                                             ensure_ascii=False)})
    tmp.replace(out / "answers.csv")
    return dict(Counter(row["normalized_status"] for row in rows))


def export_probabilities(
    root: Path, model: str, requests: list[dict[str, Any]], scoring_model: dict[str, Any],
) -> dict[str, Any]:
    """Item JSONL, option CSV and summary under report_with_probabilities/<model>/."""
    rows, counts = [], Counter()
    for request in requests:
        result_path = root / "results" / model / "raw" / f"{request['request_hash']}.json"
        record_path = root / "results" / model / "probabilities" / f"{request['request_hash']}.json"
        result = read_json(result_path) if result_path.exists() else {}
        record = read_json(record_path) if record_path.exists() else {
            "probability_status": "not_started"}
        counts[record["probability_status"]] += 1
        rows.append({
            **{key: request[key] for key in (
                "request_hash", "request_id", "question_id", "variant_id", "experiment",
                "condition", "dataset", "layer", "family", "cluster_id", "answer_type",
                "input_sha256", "option_labels", "prompt")},
            **{key: result.get(key) for key in (
                "normalized_status", "prediction", "prediction_label", "raw_output",
                "generation_label_status", "generation_option_logprobs")},
            # Only thinking runs carry it; baseline item files keep their shape.
            **({"reasoning_output": result["reasoning_output"]}
               if result.get("reasoning_output") is not None else {}),
            **{key: value for key, value in record.items() if key != "request_hash"},
        })
    destination = root / "report_with_probabilities" / model
    atomic_write_jsonl(destination / "item_results.jsonl", rows)
    fields = ["question_id", "variant_id", "experiment", "condition", "dataset", "layer",
              "family", "prompt", "option_labels", "prediction_label", "prediction",
              "raw_output", *PROBABILITY_FIELDS, "option_id_logprobs",
              "generation_label_status", "generation_option_logprobs",
              "probability_status", "probability_error", "probability_protocol",
              "request_hash"]
    tmp = destination / "option_results.csv.tmp"
    with tmp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            if row["answer_type"] == "multiple_choice":
                writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                                 if isinstance(v, (dict, list)) else v for k, v in row.items()})
    tmp.replace(destination / "option_results.csv")
    summary = {
        "model": model, "probability_protocol": PROBABILITY_PROTOCOL,
        "note": PROBABILITY_NOTE, "scoring_model": scoring_model,
        "counts": dict(counts), "total": len(rows),
        "complete": set(counts) <= FINAL_PROBABILITY_STATUSES,
    }
    atomic_write_json(destination / "probability_summary.json", summary)
    return summary


@model_locked
def run_release(
    run_dir: str | Path,
    *,
    package: str | Path,
    model: str,
    media_root: str | Path,
    media_variant: str,
    base_url: str = "http://localhost:8001/v1",
    api_key: str = "not-needed",
    conditions: tuple[str, ...] = CONDITIONS,
    experiments: tuple[str, ...] = DEFAULT_EXPERIMENTS,
    include_main: bool = True,
    datasets: tuple[str, ...] = (),
    question_ids: tuple[str, ...] = (),
    video_fps: float | None = DEFAULT_VIDEO_FPS,
    video_max_frames: int = DEFAULT_VIDEO_MAX_FRAMES,
    workers: int = 4,
    retries: int = 2,
    option_probabilities: bool = True,
    technical_smoke: bool = False,
    mitigation: str = NONE,
    reasoning_max_tokens: int = 0,
    llm_interface: Any | None = None,
) -> dict[str, Any]:
    if workers <= 0 or retries < 0:
        raise ValueError("workers must be positive and retries non-negative")
    root = Path(run_dir)
    identity, requests = plan(
        package, model=model, media_root=media_root, media_variant=media_variant,
        conditions=conditions, experiments=experiments, include_main=include_main,
        datasets=datasets, question_ids=question_ids, video_fps=video_fps,
        video_max_frames=video_max_frames, technical_smoke=technical_smoke,
        mitigation=mitigation, reasoning_max_tokens=reasoning_max_tokens,
    )
    _, temporal = release_tools(package)
    _bind_identity(root, model, identity)
    atomic_write_jsonl(root / "requests" / f"{model}.jsonl", requests)
    if llm_interface is None:
        from .local_qwen import LocalQwenInterface
        llm_interface = LocalQwenInterface(api_key=api_key, model=model, base_url=base_url)

    scoring_model = None
    if option_probabilities:
        if any(r["answer_type"] == "multiple_choice" for r in requests):
            # Fail before any inference if the server cannot score probabilities.
            scoring_model = llm_interface.probability_preflight()
            if scoring_model.get("model") != model:
                raise ValueError("Probability provider model does not match requested model")
        else:
            scoring_model = {"model": model, "probability_status": "not_applicable"}

    results_dir = root / "results" / model / "raw"
    probabilities_dir = root / "results" / model / "probabilities"
    results_dir.mkdir(parents=True, exist_ok=True)
    probabilities_dir.mkdir(parents=True, exist_ok=True)
    tasks, skipped = [], 0
    for request in requests:
        path = results_dir / f"{request['request_hash']}.json"
        result = read_json(path) if path.exists() else None
        # Answers that parsed as invalid are kept, never regenerated.
        if not (result and result.get("request_hash") == request["request_hash"]
                and answer_final(result)):
            result = None
        if result is not None:
            record_path = probabilities_dir / f"{request['request_hash']}.json"
            if scoring_model is None or (record_path.exists() and probability_cached(
                    read_json(record_path), request, result, scoring_model)):
                skipped += 1
                continue
        tasks.append((request, result))

    state = {
        "identity": f"identities/{model}.json",
        "model": model,
        "outputs": {"requests": f"requests/{model}.jsonl",
                    "results_dir": f"results/{model}/raw",
                    "probabilities_dir": f"results/{model}/probabilities",
                    "answers": f"answers/{model}/answers.jsonl",
                    "probability_report": f"report_with_probabilities/{model}"},
        "status": {"model_run_complete": False, "scored": False,
                   "option_probabilities": "skipped_by_request"
                   if scoring_model is None else "incomplete"},
    }
    write_model_state(root, model, state)
    answered = failed = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(process_request, request, result, llm_interface, temporal,
                                scoring_model, results_dir=results_dir,
                                probabilities_dir=probabilities_dir, retries=retries)
                for request, result in tasks
            ]
            for future in as_completed(futures):
                result, _ = future.result()
                if answer_final(result):
                    answered += 1
                else:
                    failed += 1
    finally:
        counts = export_answers(root, model, requests)
        complete_answers = sum(
            answer_final(read_json(path))
            for path in (results_dir / f"{r['request_hash']}.json" for r in requests)
            if path.exists())
        state["status"]["model_run_complete"] = complete_answers == len(requests)
        state["normalized_status_counts"] = counts
        probability_summary = None
        if scoring_model is not None:
            probability_summary = export_probabilities(root, model, requests, scoring_model)
            state["status"]["option_probabilities"] = (
                "complete" if probability_summary["complete"] else "incomplete")
            state["probability_counts"] = probability_summary["counts"]
        write_model_state(root, model, state)
    return {"requests": len(requests), "processed": len(tasks), "answer_failures": failed,
            "skipped": skipped, "normalized_status_counts": counts,
            "option_probabilities": state["status"]["option_probabilities"],
            "probability_counts": probability_summary and probability_summary["counts"],
            "not_applicable_experiments": identity["not_applicable_experiments"]}

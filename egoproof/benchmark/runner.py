"""Per-question, resumable EgoProof model execution."""

from __future__ import annotations

import math
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from egoproof.io import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl
from egoproof.models import QuestionRecord

from .common import canonical_hash, load_run, question_hash
from .short_video import POLICY, MediaInputError
from .model_state import model_locked, write_model_state
from .prompts import (
    option_map,
    parse_interval_response,
    parse_response,
    system_prompt_for,
)


MAX_RESPONSE_TOKENS = 64
DEFAULT_VIDEO_MAX_FRAMES = 32


def _gold_option(question: QuestionRecord) -> str:
    return next(key for key, value in option_map(question).items() if value == question.gold_answer)


def _false_answer_option(question: QuestionRecord) -> str:
    return next(key for key, value in option_map(question).items() if value == question.false_answer)


def _hedge_option(question: QuestionRecord) -> str | None:
    if question.hedge_option is None:
        return None
    return next(key for key, value in option_map(question).items() if value == question.hedge_option)


def _option_answer(
    raw: str, question: QuestionRecord, request: dict[str, Any]
) -> dict[str, Any]:
    predicted, parse_status = parse_response(raw, question)
    return {
        "is_correct": (
            predicted == request["gold_option"] if parse_status == "valid" else False
        ),
        "parse_status": parse_status,
        "predicted_interval": None,
        "predicted_option": predicted,
    }


def _interval_answer(
    raw: str, question: QuestionRecord, request: dict[str, Any]
) -> dict[str, Any]:
    predicted, parse_status = parse_interval_response(raw, question)
    return {
        # An interval answer has no gold option to match, so "picked the gold
        # option" is undefined for it. None keeps it out of every option metric;
        # False would silently count it as a miss in the accuracy denominator.
        "is_correct": None,
        "parse_status": parse_status,
        "predicted_interval": predicted,
        "predicted_option": "",
    }


# Adding an answer format means adding an entry here. An unknown format raises
# rather than falling back to the option path, which would score it wrongly.
_ANSWER_PARSERS = {
    "option": _option_answer,
    "interval": _interval_answer,
}


def _select_questions(
    questions: list[QuestionRecord], per_template: int | None
) -> list[QuestionRecord]:
    if per_template is None:
        return questions
    if per_template <= 0:
        raise ValueError("per_template must be positive")
    counts: Counter[str] = Counter()
    selected = []
    for question in questions:
        if counts[question.template_id] < per_template:
            selected.append(question)
            counts[question.template_id] += 1
    return selected


def _build_requests(
    root: Path,
    questions: list[QuestionRecord],
    prompts_by_question: dict[str, list[dict[str, Any]]],
    media_index: dict[str, dict[str, Any]],
    conditions: list[str],
    model: str,
    video_sampling_fps: float | None,
    video_max_frames: int,
) -> list[dict[str, Any]]:
    requests = []
    for question in questions:
        prompt_rows = prompts_by_question.get(question.question_id)
        if not prompt_rows:
            raise ValueError(f"missing rendered prompt for question: {question.question_id}")
        # option_map is empty without options, so the three option lookups
        # below raise StopIteration on any non-option answer format.
        is_option = question.answer_format == "option"
        false_answer_option = _false_answer_option(question) if is_option else None
        hedge_option = _hedge_option(question) if is_option else None
        gold_option = _gold_option(question) if is_option else None
        for prompt_row in prompt_rows:
            for condition in conditions:
                media = media_index.get(question.question_id) if condition == "video" else None
                if condition == "video" and media is None:
                    raise ValueError(f"missing media for video condition: {question.question_id}")
                media_sampling = (
                    _media_sampling_audit(
                        root, media,
                        sampling_fps=video_sampling_fps,
                        max_frames=video_max_frames,
                    )
                    if media else None
                )
                request_identity = {
                    "condition": condition,
                    "decoding": {
                        "max_tokens": MAX_RESPONSE_TOKENS,
                        "temperature": 0.0,
                    },
                    "media_hash": media["media_hash"] if media else None,
                    "model": model,
                    "prompt_hash": prompt_row["prompt_hash"],
                    "prompt_mode": prompt_row["prompt_mode"],
                    "question_content_hash": question_hash(question),
                }
                if media_sampling is not None:
                    request_identity["media_sampling"] = media_sampling
                # The answer format picks the system prompt, the response
                # schema and the parser, so it belongs in the identity. Written
                # only when it is not the default, the way media_sampling is,
                # which leaves existing option request hashes untouched. Keep
                # this condition identical to benchmark.selection._request_identity.
                if question.answer_format != "option":
                    request_identity["answer_format"] = question.answer_format
                requests.append({
                    **request_identity,
                    "answer_format": question.answer_format,
                    "false_answer_option": false_answer_option,
                    "gold_interval": question.gold_interval,
                    "gold_option": gold_option,
                    "hedge_option": hedge_option,
                    "media_path": media["media_path"] if media else None,
                    "media_sampling": media_sampling,
                    "options": prompt_row["options"],
                    "prompt": prompt_row["prompt"],
                    "question_id": question.question_id,
                    "request_hash": canonical_hash(request_identity),
                    "response_schema": prompt_row["response_schema"],
                    "system_prompt": system_prompt_for(question),
                    "template_id": question.template_id,
                    "video_id": question.video_id,
                })
    return sorted(
        requests, key=lambda row: (row["question_id"], row["prompt_mode"], row["condition"])
    )


def _uniform_frame_indices(total_frames: int, sampled_frames: int) -> list[int]:
    if total_frames <= 0 or sampled_frames <= 0 or sampled_frames > total_frames:
        raise ValueError("invalid frame sampling dimensions")
    if sampled_frames == total_frames:
        return list(range(total_frames))
    if sampled_frames == 1:
        return [0]
    return [
        index * (total_frames - 1) // (sampled_frames - 1)
        for index in range(sampled_frames)
    ]


def _media_sampling_audit(
    root: Path,
    media: dict[str, Any],
    *,
    sampling_fps: float | None,
    max_frames: int,
) -> dict[str, Any]:
    sidecar_path = root / media["sidecar_path"]
    sidecar = read_json(sidecar_path)
    input_fps = sidecar.get("output_fps")
    input_frame_count = sidecar.get("output_frame_count")
    duration = sidecar.get("output_duration_sec")
    if not isinstance(input_fps, (int, float)) or input_fps <= 0:
        raise ValueError(
            f"media sidecar lacks output_fps; rerun materialize: {sidecar_path}"
        )
    if not isinstance(input_frame_count, int) or input_frame_count < 0:
        raise ValueError(
            f"media sidecar lacks output_frame_count; rerun materialize: {sidecar_path}"
        )
    if not isinstance(duration, (int, float)) or duration <= 0:
        raise ValueError(f"media sidecar has invalid output duration: {sidecar_path}")
    adaptation = {
        "policy_version": POLICY,
        "original_frame_count": input_frame_count,
        "model_input_frame_count": 2 if input_frame_count == 1 else input_frame_count,
        "action": "duplicate" if input_frame_count == 1 else "reject" if input_frame_count == 0 else "unchanged",
        "output_duration_sec": float(duration),
    }
    if input_frame_count < 2:
        return {
            "input_fps": float(input_fps), "input_frame_count": input_frame_count,
            "max_frames": max_frames, "requested_fps": sampling_fps,
            "sampled_frame_count": 2 if input_frame_count else 0,
            "sampled_frame_indices": [0, 0] if input_frame_count else [],
            "sampled_timestamps_sec": [0.0, 0.0] if input_frame_count else [],
            "short_video": adaptation,
        }
    if sampling_fps is None:
        # The server/model chooses frames; do not invent an audit of its indices.
        return {
            "short_video": {**adaptation, "model_input_frame_count": None},
            "input_fps": float(input_fps), "input_frame_count": input_frame_count,
            "max_frames": max_frames, "requested_fps": None,
            "sampling_policy": "model_default",
            "sampled_frame_count": None, "sampled_frame_indices": None,
            "sampled_timestamps_sec": None,
        }
    sampled_frame_count = min(
        input_frame_count,
        max_frames,
        max(1, math.floor(float(duration) * sampling_fps)),
    )
    sampled_frame_indices = _uniform_frame_indices(
        input_frame_count, sampled_frame_count
    )
    return {
        "short_video": {**adaptation, "model_input_frame_count": sampled_frame_count},
        "input_fps": float(input_fps),
        "input_frame_count": input_frame_count,
        "max_frames": max_frames,
        "requested_fps": sampling_fps,
        "sampled_frame_count": sampled_frame_count,
        "sampled_frame_indices": sampled_frame_indices,
        "sampled_timestamps_sec": [
            round(index / float(input_fps), 6)
            for index in sampled_frame_indices
        ],
    }


def _execute_request(
    root: Path,
    request: dict[str, Any],
    question: QuestionRecord,
    llm_interface: Any,
    *,
    retries: int,
) -> dict[str, Any]:
    start_time = time.monotonic()
    error = ""
    truncated_output = ""
    answer_format = request["answer_format"]
    # Opt-in recovery preserves the original request identity and records each
    # actual budget separately, so resumed results remain auditable.
    truncation_limit = max(MAX_RESPONSE_TOKENS, int(os.environ.get(
        "PROCESS_HALL_TRUNCATION_MAX_TOKENS", str(MAX_RESPONSE_TOKENS)
    )))
    max_tokens = MAX_RESPONSE_TOKENS
    attempt_max_tokens = []
    # Checked outside the retry loop: an unsupported format is a coding error,
    # not a provider failure, and must not be retried into a "failed" result.
    if answer_format not in _ANSWER_PARSERS:
        raise ValueError(f"unsupported answer_format: {answer_format}")
    for attempt in range(1, retries + 2):
        attempt_max_tokens.append(max_tokens)
        try:
            media_path = request["media_path"]
            if media_path and request["media_sampling"]["input_frame_count"] == 0:
                raise MediaInputError("Video has no decodable frames")
            raw = llm_interface.query(
                system_prompt=request["system_prompt"],
                user_prompt=request["prompt"],
                temperature=0.0,
                max_tokens=max_tokens,
                video_paths=[str(root / media_path)] if media_path else [],
                media_sampling=request["media_sampling"],
                media_io_kwargs=(
                    {
                        "video": {
                            **({"fps": request["media_sampling"]["requested_fps"]}
                               if request["media_sampling"].get("requested_fps") is not None else {}),
                            "num_frames": request["media_sampling"]["max_frames"],
                            "max_frames": request["media_sampling"]["max_frames"],
                        }
                    }
                    if media_path else None
                ),
                structured_answers=True,
                response_schema=request["response_schema"],
                response_schema_name="process_hall_answer",
            )
            answer = _ANSWER_PARSERS[answer_format](raw, question, request)
            return {
                "answer_format": answer_format,
                "attempts": attempt,
                "attempt_max_tokens": attempt_max_tokens,
                "condition": request["condition"],
                "error": "",
                "false_answer_option": request["false_answer_option"],
                "gold_interval": request["gold_interval"],
                "gold_option": request["gold_option"],
                "hedge_option": request["hedge_option"],
                "is_correct": answer["is_correct"],
                "latency_ms": round((time.monotonic() - start_time) * 1000),
                "media_hash": request["media_hash"],
                "media_sampling": request["media_sampling"],
                "model": request["model"],
                "parse_status": answer["parse_status"],
                "predicted_interval": answer["predicted_interval"],
                "predicted_option": answer["predicted_option"],
                "prompt_hash": request["prompt_hash"],
                "prompt_mode": request["prompt_mode"],
                "qualification_status": "candidate_qualification",
                "question_id": request["question_id"],
                "raw_response": raw,
                "request_hash": request["request_hash"],
                "status": "complete",
                "template_id": request["template_id"],
                "video_id": request["video_id"],
            }
        except Exception as exc:  # provider errors are persisted for resumption
            error = f"{type(exc).__name__}: {exc}"
            if isinstance(exc, RuntimeError) and "output-token limit was reached" in str(exc):
                max_tokens = min(max_tokens * 4, truncation_limit)
                truncated_output = getattr(exc, "partial_text", truncated_output)
            if isinstance(exc, MediaInputError):
                break
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    return {
        "answer_format": answer_format,
        "attempts": attempt,
        "attempt_max_tokens": attempt_max_tokens,
        "condition": request["condition"],
        "error": error,
        "false_answer_option": request["false_answer_option"],
        "hedge_option": request["hedge_option"],
        "latency_ms": round((time.monotonic() - start_time) * 1000),
        "media_hash": request["media_hash"],
        "media_sampling": request["media_sampling"],
        "model": request["model"],
        "parse_status": "media_error" if error.startswith("MediaInputError:") else "provider_error",
        "predicted_option": "",
        "prompt_hash": request["prompt_hash"],
        "prompt_mode": request["prompt_mode"],
        "qualification_status": "candidate_qualification",
        "question_id": request["question_id"],
        "raw_response": "",
        "request_hash": request["request_hash"],
        "status": "failed",
        "truncated_output": truncated_output,
        "template_id": request["template_id"],
        "video_id": request["video_id"],
    }


@model_locked
def run_benchmark(
    run_dir: str | Path,
    *,
    provider: str = "local-qwen",
    model: str = "qwen2.5-vl-7b",
    base_url: str = "http://localhost:8001/v1",
    api_key: str = "not-needed",
    conditions: tuple[str, ...] = ("video", "text"),
    workers: int = 4,
    retries: int = 2,
    resume: bool = False,
    per_template: int | None = None,
    video_sampling_fps: float | None = None,
    video_max_frames: int = DEFAULT_VIDEO_MAX_FRAMES,
    llm_interface: Any | None = None,
    collect_option_probabilities: bool = False,
    probability_output_dir: str | Path | None = None,
) -> dict[str, Any]:
    if provider != "local-qwen" and llm_interface is None:
        raise ValueError("only the local-qwen provider is supported")
    normalized_conditions = list(dict.fromkeys(value.strip() for value in conditions))
    if not normalized_conditions or set(normalized_conditions) - {"video", "text"}:
        raise ValueError("conditions must contain video and/or text")
    if workers <= 0 or retries < 0:
        raise ValueError("workers must be positive and retries non-negative")
    root = Path(run_dir)
    manifest, all_questions, _ = load_run(root)
    if video_sampling_fps is not None:
        if (
            not isinstance(video_sampling_fps, (int, float))
            or isinstance(video_sampling_fps, bool)
            or not math.isfinite(video_sampling_fps)
            or video_sampling_fps <= 0
        ):
            raise ValueError("video_sampling_fps must be positive when specified")
        video_sampling_fps = float(video_sampling_fps)
    if (
        not isinstance(video_max_frames, int)
        or isinstance(video_max_frames, bool)
        or video_max_frames <= 0
    ):
        raise ValueError("video_max_frames must be a positive integer")
    questions = _select_questions(all_questions, per_template)
    question_index = {question.question_id: question for question in questions}
    prompts_path = root / "prompts.jsonl"
    if not prompts_path.exists():
        raise ValueError(
            "no rendered prompts found; run `benchmark render-prompts` before `benchmark run`"
        )
    prompts_by_question: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in read_jsonl(prompts_path):
        prompts_by_question[row["question_id"]].append(row)
    media_path = root / "media_manifest.jsonl"
    media_index = {
        row["question_id"]: row for row in read_jsonl(media_path)
    } if media_path.exists() else {}
    requests = _build_requests(
        root, questions, prompts_by_question, media_index, normalized_conditions, model,
        video_sampling_fps, video_max_frames,
    )
    if llm_interface is None:
        from egoproof.benchmark.local_qwen import LocalQwenInterface
        llm_interface = LocalQwenInterface(
            api_key=api_key, model=model, base_url=base_url
        )

    probability_identity = None
    if collect_option_probabilities:
        from .probabilities import _validate_destination
        _validate_destination(root, probability_output_dir)
    if collect_option_probabilities and any(
        request["answer_format"] == "option" for request in requests
    ):
        probability_identity = llm_interface.probability_preflight()
        if probability_identity.get("model") != model:
            raise ValueError("Probability provider model does not match requested model")

    requests_path = root / "requests" / f"{model}.jsonl"
    atomic_write_jsonl(requests_path, requests)
    model_state = {
        "base_url": base_url,
        "conditions": normalized_conditions,
        "decoding": {
            "max_tokens": MAX_RESPONSE_TOKENS,
            "temperature": 0.0,
        },
        "model": model,
        "outputs": {
            "requests": f"requests/{model}.jsonl",
            "results_dir": f"results/{model}/raw",
        },
        "prompt_modes": (manifest.get("prompt_generation") or {}).get("prompt_modes", []),
        "provider": provider,
        "request_manifest_hash": canonical_hash(requests),
        "status": {"model_run_complete": False, "scored": False},
        "video_sampling": {
            "fps": video_sampling_fps,
            "max_frames": video_max_frames,
        },
    }
    write_model_state(root, model, model_state)
    results_dir = root / "results" / model / "raw"
    results_dir.mkdir(parents=True, exist_ok=True)
    pending = []
    skipped = 0
    for request in requests:
        result_path = results_dir / f"{request['request_hash']}.json"
        if resume and result_path.exists():
            existing = read_json(result_path)
            if (
                existing.get("request_hash") == request["request_hash"]
                and existing.get("status") == "complete"
            ):
                skipped += 1
                continue
        pending.append(request)

    completed = failed = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                _execute_request, root, request,
                question_index[request["question_id"]], llm_interface,
                retries=retries,
            ): request
            for request in pending
        }
        for future in as_completed(futures):
            request = futures[future]
            result = future.result()
            atomic_write_json(
                results_dir / f"{request['request_hash']}.json", result
            )
            if result["status"] == "complete":
                completed += 1
            else:
                failed += 1

    model_state["status"]["model_run_complete"] = (
        failed == 0 and completed + skipped == len(requests)
    )
    write_model_state(root, model, model_state)
    summary = {
        "completed": completed,
        "failed": failed,
        "requests": len(requests),
        "skipped": skipped,
    }

    if collect_option_probabilities:
        from .probabilities import _collect
        summary["probabilities"] = _collect(
            root, model=model, base_url=base_url, api_key=api_key,
            workers=workers, retries=retries, resume=resume,
            output_dir=probability_output_dir, llm_interface=llm_interface,
            provider_identity=probability_identity,
        )
    return summary

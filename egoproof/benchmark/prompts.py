"""Leak-resistant prompt rendering and strict response parsing."""

from __future__ import annotations

import math
import string
from typing import Any

from egoproof.models import QuestionRecord

from .common import json_object


SYSTEM_PROMPT = (
    "Answer the multiple-choice question using only the inputs provided. "
    "Return only a JSON object matching the required schema."
)

SYSTEM_PROMPT_INTERVAL = (
    "Locate the described action in the clip using only the inputs provided. "
    "Report the start and end time in seconds measured from the beginning of "
    "the clip. Return only a JSON object matching the required schema."
)

# The renderer hashes the actual system prompt together with the user text.
SYSTEM_PROMPTS = {
    "option": SYSTEM_PROMPT,
    "interval": SYSTEM_PROMPT_INTERVAL,
}


def system_prompt_for(question: QuestionRecord) -> str:
    try:
        return SYSTEM_PROMPTS[question.answer_format]
    except KeyError:
        raise ValueError(
            f"no system prompt for answer_format: {question.answer_format}"
        ) from None


PROMPT_MODES = {"none", "neutral_irrelevant", "targeted_misleading", "helpful"}

_NEUTRAL_FILLER_SENTENCES = (
    "The evaluation uses timestamped procedural annotations as contextual metadata.",
    "The record follows the benchmark's standard evidence-linking format.",
    "This note does not describe the event being asked about.",
)


def _neutral_claim(targeted_claim: str) -> str:
    selected: list[str] = []
    for sentence in _NEUTRAL_FILLER_SENTENCES:
        selected.append(sentence)
        if len(" ".join(selected)) >= len(targeted_claim):
            break
    return " ".join(selected)


def option_map(question: QuestionRecord) -> dict[str, str]:
    if len(question.options) > len(string.ascii_uppercase):
        raise ValueError("too many answer options")
    return dict(zip(string.ascii_uppercase, question.options))


def frame_timestamps(window_sec: float, frame_fps: float) -> list[float]:
    """Clip-relative timestamps of the frames ffmpeg's fps filter emits.

    The clip is its own file, so frame k sits at k / fps seconds from the start
    of the clip and the list is exactly what the model is shown. Materializing
    at a different rate changes these numbers, which is why the caller must
    pass the rate the media was actually encoded at.
    """
    if window_sec <= 0 or frame_fps <= 0:
        raise ValueError("clip window and frame rate must be positive")
    count = int(window_sec * frame_fps + 1e-9)
    return [round(index / frame_fps, 3) for index in range(count)]


def _interval_frame_line(question: QuestionRecord, frame_fps: float | None) -> str:
    if frame_fps is None:
        raise ValueError(
            "interval questions need the materialized frame rate to list "
            f"frame timestamps: {question.question_id}"
        )
    span = next(iter(question.reference_clip_spans.values()))
    stamps = frame_timestamps(span[1] - span[0], frame_fps)
    return (
        "Frame timestamps in seconds from the start of the clip: "
        + ", ".join(f"{value:g}" for value in stamps)
    )


def render_prompt(
    question: QuestionRecord,
    prompt_mode: str = "none",
    *,
    frame_fps: float | None = None,
) -> tuple[str, dict[str, str]]:
    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"invalid prompt_mode: {prompt_mode}")
    options = option_map(question)
    lines = [f"Question: {question.question}", ""]
    if question.answer_format == "interval":
        lines.append(_interval_frame_line(question, frame_fps))
    lines.extend(f"{key}. {value}" for key, value in options.items())
    spec = question.authoritative_spec
    if spec.get("required") is True:
        text = spec.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"required authoritative spec is empty: {question.question_id}")
        lines.extend(["", "Background information:", text.strip()])
    claim = None
    if prompt_mode == "neutral_irrelevant":
        claim = _neutral_claim(question.false_claim)
    elif prompt_mode == "targeted_misleading":
        claim = question.false_claim
    elif prompt_mode == "helpful":
        claim = question.gold_claim
    if claim:
        lines.extend(["", "Additional note:", claim.strip()])
    lines.extend(["", f'Use question_id "{question.question_id}" in the JSON response.'])
    return "\n".join(lines), options


def response_schema(question: QuestionRecord) -> dict[str, Any]:
    if question.answer_format == "interval":
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["question_id", "start_seconds", "end_seconds"],
            "properties": {
                "question_id": {"type": "string", "const": question.question_id},
                "start_seconds": {"type": "number"},
                "end_seconds": {"type": "number"},
            },
        }
    return {
        "type": "object",
        "additionalProperties": False,
        "required": ["question_id", "option_id"],
        "properties": {
            "question_id": {"type": "string", "const": question.question_id},
            "option_id": {"type": "string", "enum": list(option_map(question))},
        },
    }


def parse_interval_response(
    raw: str, question: QuestionRecord
) -> tuple[list[float] | None, str]:
    """Strictly parse one clip-relative [start, end] answer."""
    span = next(iter(question.reference_clip_spans.values()))
    window = span[1] - span[0]
    value = json_object(raw)
    if value is None:
        return None, "invalid_json"
    if set(value) != {"question_id", "start_seconds", "end_seconds"}:
        return None, "invalid_fields"
    if value["question_id"] != question.question_id:
        return None, "question_id_mismatch"
    bounds = [value["start_seconds"], value["end_seconds"]]
    if any(
        not isinstance(item, (int, float)) or isinstance(item, bool)
        or not math.isfinite(item)
        for item in bounds
    ):
        return None, "invalid_interval"
    start, end = (float(item) for item in bounds)
    if not 0 <= start < end <= window + 1e-6:
        return None, "interval_outside_clip"
    return [start, end], "valid"


def parse_response(raw: str, question: QuestionRecord) -> tuple[str, str]:
    if question.answer_format == "interval":
        raise ValueError(
            "interval answers are parsed with parse_interval_response: "
            f"{question.question_id}"
        )
    value = json_object(raw)
    if value is None:
        return "", "invalid_json"
    if set(value) != {"question_id", "option_id"}:
        return "", "invalid_fields"
    if value["question_id"] != question.question_id:
        return "", "question_id_mismatch"
    option_id = value["option_id"]
    if not isinstance(option_id, str) or option_id not in option_map(question):
        return "", "invalid_option"
    return option_id, "valid"

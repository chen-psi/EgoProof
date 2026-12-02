"""Render prompt text for each configured prompt condition into a run artifact."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from egoproof.io import atomic_write_json, atomic_write_jsonl

from .common import canonical_hash, load_run
from .prompts import PROMPT_MODES, system_prompt_for, render_prompt, response_schema


def render_prompts(
    run_dir: str | Path, *, prompt_modes: tuple[str, ...] = ("none",)
) -> dict[str, Any]:
    root = Path(run_dir)
    manifest, questions, _ = load_run(root)
    normalized = list(dict.fromkeys(value.strip() for value in prompt_modes))
    if not normalized or set(normalized) - PROMPT_MODES:
        raise ValueError("prompt_modes must be a non-empty subset of PROMPT_MODES")
    frame_fps = manifest.get("media", {}).get("fps")
    if any(question.answer_format == "interval" for question in questions) and not (
        isinstance(frame_fps, (int, float)) and not isinstance(frame_fps, bool)
        and frame_fps > 0
    ):
        raise ValueError(
            "interval questions list the frame timestamps the model is shown, "
            "so the run must be materialized before prompts are rendered"
        )
    records: list[dict[str, Any]] = []
    for question in questions:
        for prompt_mode in normalized:
            prompt, options = render_prompt(
                question, prompt_mode, frame_fps=frame_fps
            )
            records.append({
                "options": options,
                "prompt": prompt,
                "prompt_hash": canonical_hash({"system": system_prompt_for(question), "user": prompt}),
                "prompt_mode": prompt_mode,
                "question_id": question.question_id,
                "response_schema": response_schema(question),
            })
    records.sort(key=lambda row: (row["question_id"], row["prompt_mode"]))
    atomic_write_jsonl(root / "prompts.jsonl", records)
    manifest["prompt_generation"] = {"prompt_modes": normalized}
    manifest["outputs"]["prompts"] = "prompts.jsonl"
    manifest["status"]["prompts_rendered"] = True
    atomic_write_json(root / "run_manifest.json", manifest)
    return {
        "prompt_modes": normalized,
        "prompts": len(records),
        "questions": len(questions),
    }

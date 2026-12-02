"""Zero-shot CoT with the SC-5 output budget, on the Questions release bank.

The algorithm is a port of the frozen baseline implementation named in ``SOURCE``:
Kojima et al. Section 3.1 two-stage zero-shot CoT: a reasoning request is followed by a
separate answer-extraction request; both see the whole video and the original task.
Greedy decoding throughout.

Two changes from the registered run, which truncated 881 of 968 interval requests in
the reasoning stage:
- the per-request output budget matches SC-5 (five samples of 768 tokens, 3,840 in
  all): reasoning may use 3,740 tokens, extraction keeps its registered 100;
- the reasoning stage is free text, as in Kojima et al. The registered JSON envelope
  ``{"reasoning"}`` is dropped: with it, greedy decoding kept writing inside the string
  after reaching an answer (v1 smoke: 19 of 20 interval requests hit 3,740 tokens).
  Extraction keeps its JSON answer schema.
A reasoning stage that stops on length still aborts without extraction (invalid answer).

Only the runtime is local, as for Self-Consistency (self_consistency.py): the release's
own prompt and video layout, the probed vLLM server, xgrammar JSON without free
whitespace.

Option probabilities (``option_prefix_v1``): the answer label is re-scored without
constraint at the extraction call's own answer prefix (up to the quote that opens
``option_id``), in the context of that call (the original task, the saved reasoning and
the cue). The saved answer is only read. Interval requests are ``not_applicable``.
"""

from __future__ import annotations

import copy
import json
import math
import time
from typing import Any

from .common import canonical_hash
from .probabilities import probability_metrics
from .self_consistency import (
    SERVER_STRUCTURED_OUTPUTS, _obj, interval_schema, options_of, output, release_answer,
)
from .short_video import MediaInputError


NAME = "zero_shot_cot_sc5budget"
VERSION = "v2_free_text_reasoning"
REGISTERED_CAPS = {"zero_shot_cot_reasoning": 768, "zero_shot_cot_answer_extraction": 100}
TOTAL_BUDGET = 5 * 768  # SC-5: five samples of 768 tokens
CAPS = {"zero_shot_cot_reasoning": TOTAL_BUDGET - 100, "zero_shot_cot_answer_extraction": 100}
GREEDY = {"temperature": 0.0, "top_p": 1.0, "top_k": -1, "min_p": 0.0, "seed": 0,
          "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
CALL_ATTEMPTS = 2  # one exact retry after a transport failure
# Frozen text (paper_cot_v2.cot).
ANSWER_OVERRIDE = ("\nFor this request override only the response format: return the "
                   "answer as the specified JSON object.")
CUE_OPTIONS = "Therefore, among the displayed options, the answer is"
CUE_INTERVAL = "Therefore, the requested temporal interval is"
SOURCE = ("methods/cot_self_refine/workspace/artifacts/Evidence_Gated_Development/"
          "paper_cot_v2.py")
PROBABILITY_CONTEXT = "answer_extraction_call_own_prefix"


def identity() -> dict[str, Any]:
    return {
        "strategy": NAME, "version": VERSION, "caps": CAPS, "registered_caps": REGISTERED_CAPS,
        "total_output_budget": TOTAL_BUDGET, "sampling": GREEDY,
        "templates_sha256": canonical_hash({
            "reasoning": "free_text", "answer": ANSWER_OVERRIDE,
            "cues": [CUE_OPTIONS, CUE_INTERVAL]}),
        "server_structured_outputs": SERVER_STRUCTURED_OUTPUTS, "source": SOURCE,
    }


def answer_schema(options: list[str] | None) -> dict[str, Any]:
    return _obj({"option_id": {"type": "string", "enum": list(options)}}) if options \
        else interval_schema()


def base_prompt(request: dict[str, Any]) -> str:
    return "Q: " + request["release_prompt"] + "\nA: Let's think step by step."


def extraction_prompt(request: dict[str, Any], reasoning: str) -> str:
    cue = CUE_OPTIONS if options_of(request) else CUE_INTERVAL
    return base_prompt(request) + "\n" + reasoning + "\n" + cue + ANSWER_OVERRIDE


def _call(request, provider, media_kwargs, stage, prompt, schema) -> dict[str, Any]:
    messages, kwargs = provider._build_messages(request["system_prompt"], prompt,
                                                dict(media_kwargs))
    body = {k: GREEDY[k] for k in ("top_k", "min_p", "repetition_penalty")}
    if schema is not None:
        body["structured_outputs"] = {"json": schema}
    if kwargs.get("media_io_kwargs"):
        body["media_io_kwargs"] = kwargs["media_io_kwargs"]
    started = time.monotonic()
    error = None
    for attempt in range(1, CALL_ATTEMPTS + 1):
        try:
            response = provider.client.chat.completions.create(
                model=provider.model, messages=messages, max_tokens=CAPS[stage],
                seed=GREEDY["seed"], temperature=GREEDY["temperature"], top_p=GREEDY["top_p"],
                presence_penalty=GREEDY["presence_penalty"],
                frequency_penalty=GREEDY["frequency_penalty"], extra_body=body)
            break
        except MediaInputError:
            raise
        except Exception as exc:
            error = exc
            if attempt < CALL_ATTEMPTS:
                time.sleep(2.0)
    else:
        raise error
    choice = response.choices[0]
    usage = getattr(response, "usage", None)
    row = {"stage": stage, "raw": choice.message.content or "",
           "finish_reason": choice.finish_reason, "max_tokens": CAPS[stage], "attempts": attempt,
           "prompt_tokens": getattr(usage, "prompt_tokens", None),
           "completion_tokens": getattr(usage, "completion_tokens", None),
           "wall_sec": time.monotonic() - started, "parsed": None}
    try:
        if choice.finish_reason != "stop":
            raise ValueError("Native generation truncated; no silent acceptance")
        if schema is None:
            row.update(status="complete", parsed=row["raw"])
        else:
            value = json.loads(row["raw"])
            if not isinstance(value, dict):
                raise ValueError("Incomplete structured result")
            row.update(status="complete", parsed=value)
    except (ValueError, TypeError) as exc:
        row.update(status="error", error=type(exc).__name__, message=str(exc))
    return row


def execute(request: dict[str, Any], provider: Any, media_kwargs: dict[str, Any],
            base: dict[str, Any]) -> dict[str, Any]:
    options = options_of(request)
    started = time.monotonic()
    prompt = base_prompt(request)
    calls = [_call(request, provider, media_kwargs, "zero_shot_cot_reasoning", prompt, None)]
    reasoning = calls[0]["parsed"]
    if calls[0]["status"] != "complete" or not reasoning.strip():
        value = {"prediction": None, "output_error": "Initial reasoning did not complete"}
    else:
        calls.append(_call(request, provider, media_kwargs, "zero_shot_cot_answer_extraction",
                           extraction_prompt(request, reasoning), answer_schema(options)))
        value = output(copy.deepcopy(calls[1]["parsed"]), options, request["max_time_sec"])
    return {
        **base, **release_answer(value["prediction"], request),
        "answer_source": NAME, "mitigation": request["mitigation"],
        "termination_status": "complete", "status": "complete", "attempts": 1,
        "latency_sec": time.monotonic() - started, "error": "",
        "cot_output_error": value["output_error"], "cot_calls": calls,
        "cot_usage": {"prompt_tokens": sum(c.get("prompt_tokens") or 0 for c in calls),
                      "completion_tokens": sum(c.get("completion_tokens") or 0 for c in calls)},
        "total_calls": len(calls),
    }


# --- option_prefix_v1 at the extraction call's own answer prefix ---

def answer_prefix(raw: str, label: str) -> str:
    """Extraction output up to and including the quote that opens option_id's value."""
    if json.loads(raw) != {"option_id": label}:
        raise ValueError("Extraction output does not hold the stored answer label")
    key = raw.index('"option_id"') + len('"option_id"')
    pos = key
    while raw[pos].isspace():
        pos += 1
    if raw[pos] != ":":
        raise ValueError("Missing JSON colon")
    pos += 1
    while raw[pos].isspace():
        pos += 1
    if raw[pos:pos + len(label) + 2] != f'"{label}"':
        raise ValueError("Escaped answer labels are unsupported")
    return raw[:pos + 1]


def scoring_context(request: dict[str, Any], result: dict[str, Any]) -> tuple[str, str]:
    calls = result["cot_calls"]
    if len(calls) != 2 or calls[1]["stage"] != "zero_shot_cot_answer_extraction":
        raise ValueError("No answer-extraction call to score")
    return extraction_prompt(request, calls[0]["parsed"]), \
        answer_prefix(calls[1]["raw"], result["prediction_label"])


def prefix_hash(request: dict[str, Any], result: dict[str, Any]) -> str:
    return canonical_hash(scoring_context(request, result))


def score(request: dict[str, Any], result: dict[str, Any], provider: Any,
          media_kwargs: dict[str, Any], record: dict[str, Any], retries: int) -> dict[str, Any]:
    prompt, prefix = scoring_context(request, result)
    record = {**record, "probability_context": PROBABILITY_CONTEXT,
              "prefix_hash": canonical_hash((prompt, prefix)),
              "scoring_prompt_hash": canonical_hash(prompt)}
    labels = list(request["option_labels"])
    for attempt in range(1, retries + 2):
        record["attempts"] = attempt
        try:
            scores = provider.score_option_prefix(request["system_prompt"], prompt, prefix,
                                                  labels, **media_kwargs)
            if set(scores["option_logprobs"]) != set(labels):
                raise ValueError("Provider returned incomplete answer labels")
            if not all(math.isfinite(v) or v == -math.inf
                       for v in scores["option_logprobs"].values()):
                raise ValueError("Non-numeric label log-probability")
            metrics = probability_metrics(scores["option_logprobs"], result["prediction_label"])
            return {**record, **scores, **metrics,
                    "option_id_logprobs": {request["option_labels"][k]: v
                                           for k, v in scores["option_logprobs"].items()},
                    "probability_status": "complete", "probability_error": ""}
        except Exception as exc:
            record["probability_error"] = f"{type(exc).__name__}: {exc}"
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    return record


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    from collections import Counter
    stages: dict[str, Counter] = {}
    for result in results:
        for call in result.get("cot_calls", []):
            stages.setdefault(call["stage"], Counter())[
                f"{call['status']}:{call['finish_reason']}"] += 1
    tokens = [c.get("completion_tokens") or 0 for r in results for c in r.get("cot_calls", [])]
    return {
        "requests": len(results),
        "normalized_status": dict(Counter(r["normalized_status"] for r in results)),
        "output_errors": dict(Counter(str(r.get("cot_output_error")) for r in results)),
        "calls_by_stage_status_finish": {k: dict(v) for k, v in stages.items()},
        "calls": len(tokens), "completion_tokens": sum(tokens),
        "max_completion_tokens_per_request": max(
            (sum(c.get("completion_tokens") or 0 for c in r.get("cot_calls", [])) for r in results),
            default=0),
    }

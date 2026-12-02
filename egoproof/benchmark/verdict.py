"""VERDICT step-wise verification as a baseline (docs/baselines/verdict.md).

Sinha et al., arXiv 2608.10665, Algorithm 1: the base model writes its reasoning one
newline-delimited step at a time; each step after the first has three sampled
candidates, each scored by a Visual, a Logical and a Contextual judge (the same model).
Eq. (3)-(4) turn the three scores into consensus scores; a candidate is accepted when
their dispersion is below EPS and their mean above TAU, otherwise the candidate with the
best mean minus dispersion is taken. The finished trace is read out by the same model in
the release's own JSON answer format, so parsing and option_prefix_v1 match the direct
baseline.

Accepted steps continue the same assistant turn. Qwen3.6's chat template trims message
content, which would drop the newline that ends every accepted step, so base calls send
the server's template with that one trim removed (``base_template``); the server needs
--trust-request-chat-template. ``preflight`` checks that both templates render the same
first-step prompt and that a continuation keeps its newlines.

Each step is checkpointed, so a stopped job resumes at the last finished step; step
seeds depend only on the release request id and the step index, never on the method.
"""

from __future__ import annotations

import hashlib
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from egoproof.io import atomic_write_json, read_json

from .common import canonical_hash
from .strategies import split_answer_line
from .short_video import MediaInputError


NAME = "verdict"
VERSION = "v0.4"
N_CANDIDATES = 3
# Explicit: the server would otherwise apply Qwen3.6's generation_config (top_k=20, top_p=0.95).
NEUTRAL = {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0}
CANDIDATE = {"n": N_CANDIDATES, "temperature": 0.8, "top_p": 0.6, "max_tokens": 1000, "stop": ["\n"]}
FIRST = {**CANDIDATE, "n": 1}
JUDGE = {"n": 1, "temperature": 0.0, "max_tokens": 16}
LAM = (1.5, 1.0, 0.8)  # Visual, Logical, Contextual
TAU, EPS = 0.6, 0.1
PARSE_FAIL_SCORE = 0.5
SAFETY_MAX_STEPS = 128
CALL_ATTEMPTS = 4
RUN_SEED = 20261105
ROLES = ("V", "L", "C")
NUM = re.compile(r"[-+]?\d*\.?\d+")
CONTEXT_ERRORS = ("maximum context length", "longer than the maximum model length",
                  "max_model_len")

BASE_SUFFIX = " Reason step by step."
READOUT = "Reasoning:\n{trace}\n\nGive the final answer that this reasoning arrives at."

VISUAL_SYSTEM = """You are a Visual Verification Specialist. Your task is to verify if a reasoning step accurately describes the video frames provided.

Guidelines for Scoring:
1) 1.0 (Confirmed): The object and its spatial relation are clearly visible.
2) 0.8 (Highly Likely): The description uses relative terms (e.g., "closer to the center," "on the left") that match a human observer's perspective.
3) 0.5 (Ambiguous): The object exists, but the spatial description is vague or debatable.
4) 0.0 (False): The object is missing, or the description directly contradicts the visual evidence.

Maintain a balance between strictness and common-sense spatial reasoning. Output ONLY a number between 0.0 and 1.0."""
VISUAL_USER = """TASK:
Audit the "Current Reasoning Step" for visual accuracy based ONLY on the provided video frames.

VERIFICATION LOGIC
A step should receive a HIGH score (0.7-1.0) if:
1. The objects mentioned (e.g., "front wheel") are present.
2. The spatial descriptors (e.g., "left side," "closest to") are accurate from a standard viewer's perspective.
3. The step helps progress toward answering the main question.

A step should receive a LOW score (0.0-0.3) if:
1. It identifies the wrong object.
2. It makes a definitive claim about something obscured or cropped out.
3. It describes a spatial relationship that is clearly inverted (e.g., saying something is on the "right" when it is on the "left").
QUESTION:
{question}

PREVIOUS REASONING STEPS (ASSUMED CORRECT):
{previous_steps}

CURRENT REASONING STEP TO VERIFY:
{current_step}

OUTPUT
Based on the video frames, provide the support score as a single number between 0.0 and 1.0."""
LOGICAL_SYSTEM = """You are a Formal Logic Auditor. Your sole task is to determine the logical validity of a specific "Current Step" based strictly on provided premises.

Follow these strict rules:
1. INTERNAL CONSISTENCY: Evaluate the step ONLY based on the provided Question and Previous Steps.
2. NO EXTERNAL KNOWLEDGE: If the reasoning requires an outside fact not mentioned in the text, it is a logical leap; score it lower.
3. FORMAL VALIDITY: Check for logical fallacies (e.g., affirming the consequent, non-sequiturs).
4. OUTPUT RESTRICTION: You are a machine-readable scoring engine. Your output MUST be a single float between 0.0 and 1.0. Do not provide text, labels, or explanations."""
LOGICAL_USER = """SCORING RUBRIC

Evaluate the candidate step and assign a score from 0.0 to 1.0 based on the following:
1) 1.0 (Strict Entailment): The step follows necessarily from the premises. If the previous steps are true, this step MUST be true.
2) 0.7 - 0.9 (Strong Inference): The step is highly probable or the most likely logical next step, though it involves a small, reasonable inductive leap.
3) 0.4 - 0.6 (Weak Inference): The step is possible but requires significant assumptions or is only one of many equally likely outcomes.
4) 0.1 - 0.3 (Logical Leap/Hallucination): The step introduces information that has no basis in the previous steps or the question.
5) 0.0 (Contradiction/Fallacy): The step directly contradicts the previous steps or violates a fundamental rule of logic.

CONSTRAINT:
Output ONLY the numerical score. Do not include any words or formatting other than the number itself.

QUESTION:
{question}

PREVIOUS REASONING STEPS (ASSUMED CORRECT):
{previous_steps}

CURRENT REASONING STEP TO VERIFY:
{current_step}"""
CONTEXTUAL_SYSTEM = """You are a Contextual Auditor. Your task is to evaluate whether a reasoning step is a valid link in a given context.
A "valid link" is defined as:
1. PERCEPTUAL GROUNDING: If the step identifies an object or state, is it a necessary precondition for future actions?
2. LOGICAL NECESSITY: Does this step provide the "Why" or "What" required for the next "How"?
3. TEMPORAL CONSISTENCY: Does the step respect the flow of time (Observation -> Planning -> Action)?
4. MECHANISM: If an action is described, is the physical or logical mechanism plausible?
SCORING PHILOSOPHY:
- A foundational observation (e.g., "Identify X") that is necessary for the goal should be scored HIGH (0.9-1.0).
- Only score LOW if the step is a non-sequitur, physically impossible, or breaks the temporal chain.
OUTPUT RULE: Output EXACTLY one real number between 0.0 and 1.0. No text. No formatting."""
CONTEXTUAL_USER = """CONTEXTUAL SCORING RUBRIC:
1) 1.0 (Essential Link): The step is a correct observation or a logically necessary action. It perfectly sets the stage for or executes a causal change.
2) 0.7 - 0.9 (Plausible Step): The step is a logical progression, even if it is a simple identification of a relevant object.
3) 0.5 (Neutral/Informational): The step provides context that is neither helpful nor harmful to the causal chain.
4) 0.2 - 0.4 (Weak/Irrelevant): The step identifies something unrelated to the goal or assumes a result without a cause.
5) 0.0 (Causal Break): The step violates physics, reverses time, or is a total logical failure.
STRUCTURES:
- Do not penalize "Observation" steps. Identifying the "actors" in a scene is the first step of a causal chain.
- If the step is identifying an object mentioned in the Question, it is a 1.0.
Output only the numerical score.

QUESTION:
{question}

PREVIOUS REASONING STEPS (ASSUMED CORRECT):
{previous_steps}

CURRENT REASONING STEP TO VERIFY:
{current_step}"""
PROMPTS = {"V": (VISUAL_SYSTEM, VISUAL_USER), "L": (LOGICAL_SYSTEM, LOGICAL_USER),
           "C": (CONTEXTUAL_SYSTEM, CONTEXTUAL_USER)}

TEMPLATE_PATH = Path(os.environ.get(
    "VERDICT_CHAT_TEMPLATE",
    Path(__file__).resolve().parents[2] / "artifacts/models/Qwen3.6-27B/chat_template.jinja"))
TRIMMED = "{%- set content = render_content(message.content, true)|trim %}"
UNTRIMMED_ASSISTANT = ("{%- if message.role == \"assistant\" %}"
                       "{%- set content = render_content(message.content, true) %}"
                       "{%- else %}" + TRIMMED + "{%- endif %}")
_template: str | None = None


def base_template() -> str:
    """The served Qwen3.6 template with assistant content left untrimmed."""
    global _template
    if _template is None:
        source = TEMPLATE_PATH.read_text()
        if source.count(TRIMMED) != 1:
            raise ValueError(f"unexpected chat template: {TEMPLATE_PATH}")
        _template = source.replace(TRIMMED, UNTRIMMED_ASSISTANT)
    return _template


def identity() -> dict[str, Any]:
    templates = {"base_suffix": BASE_SUFFIX, "readout": READOUT, "prompts": PROMPTS,
                 "template_patch": [TRIMMED, UNTRIMMED_ASSISTANT]}
    return {
        "strategy": NAME, "version": VERSION, "templates_sha256": canonical_hash(templates),
        "base_template_sha256": hashlib.sha256(base_template().encode()).hexdigest(),
        "sampling": {"candidate": CANDIDATE, "first": FIRST, "judge": JUDGE, "neutral": NEUTRAL},
        "consensus": {"lambda": list(LAM), "tau": TAU, "eps": EPS},
        "limits": {"parse_fail_score": PARSE_FAIL_SCORE, "safety_max_steps": SAFETY_MAX_STEPS},
        "run_seed": RUN_SEED,
    }


def seed_of(request_id: str, step: int) -> int:
    digest = hashlib.sha256(f"{RUN_SEED}\0{request_id}\0{step}".encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def parse_score(text: str | None) -> float | None:
    match = NUM.search(text or "")
    return None if match is None else min(max(float(match.group()), 0.0), 1.0)


def consensus(raw: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Eq. (3): (1 + lam_i) s_i - mean_{j != i} s_j = lam_i * raw_i, then clip (S2)."""
    lam = np.array(LAM)
    m = len(raw)
    a = -np.ones((m, m)) / (m - 1)
    np.fill_diagonal(a, 1 + lam)
    try:
        s = np.linalg.solve(a, lam * raw)
    except np.linalg.LinAlgError:  # S2: fall back to the raw scores
        s = np.array(raw, dtype=float)
    s = np.clip(s, 0.0, 1.0)
    mean = float(s.mean())
    return s, mean, float(np.abs(s - mean).mean())


def select(raw_scores: np.ndarray) -> tuple[int, list[tuple[np.ndarray, float, float]], bool]:
    """Eq. (4); ties go to the lowest index (argmax). True when nothing was accepted."""
    stats = [consensus(row) for row in raw_scores]
    accepted = [i for i, (_, mean, disp) in enumerate(stats) if disp < EPS and mean > TAU]
    if accepted:
        return max(accepted, key=lambda i: stats[i][1]), stats, False
    return max(range(len(stats)), key=lambda i: stats[i][1] - stats[i][2]), stats, True


def is_eos(choice: Any) -> bool:
    # vLLM: stop_reason is "\n" for the stop string, None for the main EOS and the token
    # id for generation_config's second EOS; "length" is a truncated step, not an end.
    return choice.finish_reason == "stop" and getattr(choice, "stop_reason", None) != "\n"


class ContextLimit(RuntimeError):
    """The trace no longer fits the model context."""


def _create(provider: Any, messages: list[dict[str, Any]], media: dict[str, Any] | None,
            params: dict[str, Any], extra: dict[str, Any], seed: int | None = None) -> Any:
    body = {**NEUTRAL, **extra}
    if media:
        body["media_io_kwargs"] = media
    kwargs = dict(model=provider.model, messages=messages, extra_body=body, **params)
    if seed is not None:
        kwargs["seed"] = seed
    error = None
    for attempt in range(1, CALL_ATTEMPTS + 1):
        try:
            return provider.client.chat.completions.create(**kwargs)
        except MediaInputError:
            raise
        except Exception as exc:  # retried here so a failure never rebuilds the trace
            if any(marker in str(exc) for marker in CONTEXT_ERRORS):
                raise ContextLimit(str(exc)[:500]) from exc
            error = exc
            time.sleep(min(2.0 * attempt, 10.0))
    raise error


def base_messages(provider: Any, media_kwargs: dict[str, Any], head: str,
                  steps: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any] | None, dict[str, Any]]:
    messages, kwargs = provider._build_messages(None, head + BASE_SUFFIX, dict(media_kwargs))
    extra: dict[str, Any] = {"chat_template": base_template()}
    if steps:
        # Each accepted step ended at the newline it was stopped on.
        messages.append({"role": "assistant", "content": "".join(s + "\n" for s in steps)})
        extra.update(continue_final_message=True, add_generation_prompt=False)
    return messages, kwargs.get("media_io_kwargs"), extra


def judge_messages(provider: Any, media_kwargs: dict[str, Any], role: str, head: str,
                   steps: list[str], candidate: str) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    system, user = PROMPTS[role]
    text = user.format(question=head, previous_steps="\n".join(steps), current_step=candidate)
    messages, kwargs = provider._build_messages(system, text, dict(media_kwargs))
    return messages, kwargs.get("media_io_kwargs")


def _usage(response: Any) -> dict[str, int]:
    usage = getattr(response, "usage", None)
    return {"prompt_tokens": getattr(usage, "prompt_tokens", 0) or 0,
            "completion_tokens": getattr(usage, "completion_tokens", 0) or 0}


def _choice_log(choice: Any) -> dict[str, Any]:
    return {"text": choice.message.content or "", "finish_reason": choice.finish_reason,
            "stop_reason": getattr(choice, "stop_reason", None)}


def _load(path: Path | None, request: dict[str, Any], key: str) -> dict[str, Any]:
    if path is not None and path.exists():
        state = read_json(path)
        if state.get("request_hash") == request["request_hash"] and state.get("identity") == key:
            return state
    return {"request_hash": request["request_hash"], "identity": key, "steps": [], "log": [],
            "done": False, "stop": None}


def _save(path: Path | None, state: dict[str, Any]) -> None:
    if path is not None:
        atomic_write_json(path, state)


def build_trace(request: dict[str, Any], provider: Any, media_kwargs: dict[str, Any],
                checkpoint: Path | None = None) -> dict[str, Any]:
    head, answer_line = split_answer_line(request["prompt"])
    state = _load(checkpoint, request, canonical_hash(identity()))
    steps, log = state["steps"], state["log"]
    if not steps and not state["stop"]:
        started = time.monotonic()
        seed = seed_of(request["request_id"], 0)
        messages, media, extra = base_messages(provider, media_kwargs, head, steps)
        response = _create(provider, messages, media, FIRST, extra, seed)
        choice = response.choices[0]
        steps.append(choice.message.content or "")
        state["done"] = is_eos(choice)
        log.append({"t": 0, "seed": seed, "cands": [_choice_log(choice)], "chosen": 0,
                    "base_usage": _usage(response), "wall_sec": time.monotonic() - started})
        _save(checkpoint, state)
    with ThreadPoolExecutor(max_workers=N_CANDIDATES * len(ROLES)) as pool:
        while not state["done"] and not state["stop"] and len(steps) < SAFETY_MAX_STEPS:
            started = time.monotonic()
            t = len(steps)
            seed = seed_of(request["request_id"], t)
            try:
                messages, media, extra = base_messages(provider, media_kwargs, head, steps)
                response = _create(provider, messages, media, CANDIDATE, extra, seed)
                outs = sorted(response.choices, key=lambda c: c.index)
                cands = [c.message.content or "" for c in outs]
                jobs = [judge_messages(provider, media_kwargs, role, head, steps, cand)
                        for cand in cands for role in ROLES]
                judged = list(pool.map(lambda job: _create(provider, job[0], job[1], JUDGE, {}), jobs))
            except ContextLimit as exc:
                state["stop"] = "context_limit"
                log.append({"t": t, "seed": seed, "context_limit": str(exc)})
                _save(checkpoint, state)
                break
            texts = [r.choices[0].message.content or "" for r in judged]
            parsed = [parse_score(x) for x in texts]
            raw = np.array([PARSE_FAIL_SCORE if p is None else p for p in parsed]).reshape(
                len(cands), len(ROLES))
            chosen, stats, fallback = select(raw)
            steps.append(cands[chosen])
            state["done"] = is_eos(outs[chosen])
            judge_usage = [_usage(r) for r in judged]
            log.append({
                "t": t, "seed": seed, "cands": [_choice_log(c) for c in outs],
                "judge_raw_text": texts, "parse_fail": [p is None for p in parsed],
                "raw": raw.tolist(), "consensus": [s.tolist() for s, _, _ in stats],
                "mean": [m for _, m, _ in stats], "disp": [d for _, _, d in stats],
                "chosen": chosen, "fallback": fallback, "base_usage": _usage(response),
                "judge_usage": {k: sum(u[k] for u in judge_usage) for k in judge_usage[0]},
                "wall_sec": time.monotonic() - started,
            })
            _save(checkpoint, state)
    if not state["done"] and not state["stop"]:
        state["stop"] = "safety_max_steps"
        _save(checkpoint, state)
    trace = "\n".join(steps)
    verified = [entry for entry in log if "fallback" in entry]
    usage = {k: sum(e["base_usage"][k] + e.get("judge_usage", {}).get(k, 0)
                    for e in log if "base_usage" in e)
             for k in ("prompt_tokens", "completion_tokens")}
    return {
        "final_prompt": f"{head}\n\n{READOUT.format(trace=trace)}\n\n{answer_line}",
        "verdict_steps": steps, "verdict_log": log,
        "hit_cap": state["stop"] == "safety_max_steps", "verdict_stop": state["stop"] or "eos",
        "trace_calls": 1 + 10 * len(verified),
        "truncated_steps": sum(e["cands"][e["chosen"]]["finish_reason"] == "length"
                               for e in log if "cands" in e),
        "fallback_steps": sum(e["fallback"] for e in verified),
        "verified_steps": len(verified), "trace_usage": usage,
    }


def _tokenize(provider: Any, payload: dict[str, Any]) -> list[int]:
    from .probability_provider import _http
    tokens = _http(provider, "/tokenize", {"model": provider.model, **payload}).get("tokens")
    if not tokens:
        raise ValueError("Serving tokenizer did not return token IDs")
    return tokens


def preflight(provider: Any, request: dict[str, Any], media_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Check template equivalence, continuation newlines and seeded repeatability."""
    from .probability_provider import _http
    head, _ = split_answer_line(request["prompt"])
    user = [{"role": "user", "content": head + BASE_SUFFIX}]
    served = _tokenize(provider, {"messages": user, "add_generation_prompt": True})
    patched = _tokenize(provider, {"messages": user, "add_generation_prompt": True,
                                   "chat_template": base_template()})
    if served != patched:
        raise ValueError("Patched template renders the first step differently")
    steps = ["Step one.", ""]
    continued = _tokenize(provider, {
        "messages": [*user, {"role": "assistant", "content": "".join(s + "\n" for s in steps)}],
        "add_generation_prompt": False, "continue_final_message": True,
        "chat_template": base_template()})
    if continued[:len(served)] != served:
        raise ValueError("Continuation does not extend the first-step prompt")
    tail = _http(provider, "/detokenize", {"model": provider.model,
                                           "tokens": continued[len(served):]})["prompt"]
    if tail != "Step one.\n\n":
        raise ValueError(f"Continuation lost its newlines: {tail!r}")
    messages, media, extra = base_messages(provider, media_kwargs, head, [])
    seed = seed_of(request["request_id"], 0)
    repeats = [[c.message.content for c in sorted(
        _create(provider, messages, media, CANDIDATE, extra, seed).choices, key=lambda c: c.index)]
        for _ in range(2)]
    return {"first_step_tokens": len(served), "continuation_tail": tail,
            "template_equivalent": True, "seeded_candidates": repeats,
            "seeded_repeat_identical": repeats[0] == repeats[1],
            "seeded_candidates_distinct": len(set(repeats[0])) > 1,
            "request_id": request["request_id"], "seed": seed}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Trace statistics reported beside accuracy (doc section 4.10)."""
    rows = [r for r in results if "verdict_log" in r]
    verified = [e for r in rows for e in r["verdict_log"] if "fallback" in e]
    chosen = [e["cands"][e["chosen"]] for r in rows for e in r["verdict_log"] if "cands" in e]
    judges = [p for e in verified for p in e["parse_fail"]]

    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    return {
        "requests": len(rows),
        "mean_steps": mean(len(r["verdict_steps"]) for r in rows),
        "mean_trace_calls": mean(r["trace_calls"] for r in rows),
        "mean_total_calls": mean(r.get("total_calls", r["trace_calls"] + 1) for r in rows),
        "mean_prompt_tokens": mean(r["trace_usage"]["prompt_tokens"] for r in rows),
        "mean_completion_tokens": mean(r["trace_usage"]["completion_tokens"] for r in rows),
        "mean_latency_sec": mean(r.get("latency_sec", 0) for r in rows),
        "fallback_rate": mean(e["fallback"] for e in verified),
        "judge_parse_fail_rate": mean(judges),
        "empty_step_rate": mean(c["text"] == "" for c in chosen),
        "truncated_step_rate": mean(c["finish_reason"] == "length" for c in chosen),
        "hit_cap_rate": mean(r["hit_cap"] for r in rows),
        "stop_counts": {k: sum(r["verdict_stop"] == k for r in rows)
                        for k in sorted({r["verdict_stop"] for r in rows})},
        "answer_retries": sum(r.get("answer_retries", 0) for r in rows),
    }

"""Self-Consistency (SC-3 / SC-5) as a baseline on the Questions release bank.

The algorithm is a port of the frozen baseline implementation named in ``SOURCE``
(its ``cot`` and ``vote``, and the ``render`` of its batch caller):
five independent chain-of-thought samples with seeds 0..4 at temperature 0.7, each a
JSON object ``{"reasoning", "answer"}`` limited to 768 tokens, then a plurality vote.
SC-3 votes over the first three of the same five samples, so it never generates.
Invalid or truncated samples stay in the pool as invalid votes; ties go to the earliest
sample; a localized interval vote returns the generated interval with the largest
summed IoU to the others (earliest on ties).

Only the runtime is local: the release's own prompt and video layout, the vLLM server
of the other Qwen3.6 runs, and one request per sample. The server must run with
``--structured-outputs-config '{"backend":"xgrammar","disable_any_whitespace":true}'``
as the frozen engine did. The five samples are stored only inside each SC-5 result
(one file per request); the SC-3 arm reads them from there (``PROCESS_HALL_SC_POOL``),
verified by a sample key that excludes K, and reuses SC-5's per-sample scores.

Option probabilities (``option_prefix_v1``): each valid sample is re-scored without
constraint at its own answer-label prefix, in the context that produced it. The arm's
label probabilities are the mean over its first K valid samples, renormalised over the
labels; the selected answer is the vote. Votes and samples are only read.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from egoproof.io import read_json

from .common import canonical_hash
from .probabilities import probability_metrics
from .short_video import MediaInputError


NAME = "self_consistency"
VERSION = "v1"
K_VALUES = (3, 5)
NAMES = {f"{NAME}_{k}": k for k in K_VALUES}
POOL = 5
SEEDS = tuple(range(POOL))
TEMPERATURE = 0.7
MAX_TOKENS = 768
# Explicit, so the server's generation_config (top_k=20, top_p=0.95) never applies;
# the frozen offline engine passed these through SamplingParams.
SAMPLING = {"temperature": TEMPERATURE, "top_p": 1.0, "top_k": -1, "min_p": 0.0,
            "repetition_penalty": 1.0, "presence_penalty": 0.0, "frequency_penalty": 0.0}
# Frozen text (published_video_baselines_v1.cot, sc_batch_calls_v1.render).
OVERRIDE = ("\nFor this run override only the output format: reason step by step, then give "
            "the final answer in the answer field. Return reasoning and answer as JSON.")
FIELD_ORDER = "\nReturn JSON fields in this order: reasoning, answer"
SERVER_STRUCTURED_OUTPUTS = {"backend": "xgrammar", "disable_any_whitespace": True}
TIE_RULE = "Earliest sample among maximal vote counts; earliest interval medoid on ties"
INTERVAL_AGGREGATION = ("Status vote followed by generated-interval IoU medoid; "
                        "video adaptation")
PROBABILITY_AGGREGATION = "mean_of_valid_sample_label_probabilities_at_own_prefix"
CALL_ATTEMPTS = 2  # one exact same-seed retry after a transport failure
SOURCE = ("methods/tcd_self_consistency/workspace/artifacts/Evidence_Gated_Development/"
          "published_video_baselines_v1.py")


def k_of(mitigation: str | None) -> int | None:
    return NAMES.get(mitigation or "")


def identity(k: int) -> dict[str, Any]:
    return {
        "strategy": f"{NAME}_{k}", "version": VERSION, "k": k, "pool": POOL,
        "seeds": list(SEEDS[:k]), "sampling": SAMPLING, "max_tokens": MAX_TOKENS,
        "templates_sha256": canonical_hash({"override": OVERRIDE, "field_order": FIELD_ORDER}),
        "server_structured_outputs": SERVER_STRUCTURED_OUTPUTS, "tie_rule": TIE_RULE,
        "interval_aggregation": INTERVAL_AGGREGATION,
        "probability_aggregation": PROBABILITY_AGGREGATION, "source": SOURCE,
    }


# --- frozen schema and validation (contrastive_evidence.obj, temporal_evidence_v2) ---

def _obj(fields: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": list(fields),
            "additionalProperties": False}


def interval_schema() -> dict[str, Any]:
    return {"anyOf": [
        _obj({"status": {"type": "string", "const": "localized"},
              "start_sec": {"type": "number"}, "end_sec": {"type": "number"}}),
        _obj({"status": {"type": "string", "const": "cannot_determine"}})]}


def sample_schema(options: list[str] | None) -> dict[str, Any]:
    answer = _obj({"option_id": {"type": "string", "enum": list(options)}}) if options \
        else interval_schema()
    return _obj({"reasoning": {"type": "string"}, "answer": answer})


def validate_interval(value: Any, maximum: float | None) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("No complete structured temporal output")
    if value == {"status": "cannot_determine"}:
        return copy.deepcopy(value)
    if set(value) != {"status", "start_sec", "end_sec"} or value["status"] != "localized":
        raise ValueError("Unexpected interval output keys/status")
    a, b = value["start_sec"], value["end_sec"]
    if any(isinstance(x, bool) or not isinstance(x, (float, int)) or not math.isfinite(x)
           for x in (a, b)):
        raise ValueError("Endpoints must be finite numbers")
    if maximum is None:
        raise ValueError("Interval answer without a single-clip scope")
    if not 0 <= a < b <= maximum:
        raise ValueError("Invalid or out-of-clip interval; never silently clamp")
    return copy.deepcopy(value)


def checked(value: Any, options: list[str] | None, maximum: float | None) -> dict[str, Any]:
    if options:
        if not isinstance(value, dict) or set(value) != {"option_id"} \
                or value["option_id"] not in options:
            raise ValueError("Invalid displayed option")
        return copy.deepcopy(value)
    return validate_interval(value, maximum)


def output(value: Any, options: list[str] | None, maximum: float | None) -> dict[str, Any]:
    try:
        return {"prediction": checked(value, options, maximum), "output_error": None}
    except (KeyError, TypeError, ValueError) as error:
        return {"prediction": None, "output_error": str(error)}


def interval_overlap(a: dict[str, Any], b: dict[str, Any]) -> float:
    overlap = max(0., min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"]))
    return overlap / ((a["end_sec"] - a["start_sec"]) + (b["end_sec"] - b["start_sec"]) - overlap)


def vote(samples: list[dict[str, Any]], options: list[str] | None) -> dict[str, Any]:
    """Frozen vote: no dropping invalid votes; temporal medoid is an adaptation."""
    if not samples:
        raise ValueError("Empty sample pool")

    def key(s):
        p = s["prediction"]
        return "__invalid__" if p is None else p["option_id"] if options else p["status"]
    counts = Counter(key(s) for s in samples)
    maximum = max(counts.values())
    winner = next(key(s) for s in samples if counts[key(s)] == maximum)
    if winner == "__invalid__":
        return {"prediction": None, "vote_counts": dict(counts), "invalid_votes": counts[winner]}
    pool = [s["prediction"] for s in samples if key(s) == winner]
    if not options and winner == "localized":
        prediction = max(enumerate(pool), key=lambda pair: (
            sum(interval_overlap(pair[1], p) for p in pool), -pair[0]))[1]
    else:
        prediction = pool[0]
    return {"prediction": copy.deepcopy(prediction), "vote_counts": dict(counts),
            "invalid_votes": counts.get("__invalid__", 0), "tie_rule": TIE_RULE,
            "interval_aggregation": INTERVAL_AGGREGATION if not options else None}


# --- local runtime ---

def options_of(request: dict[str, Any]) -> list[str] | None:
    return list(request["option_labels"]) if request["answer_type"] == "multiple_choice" else None


def sample_prompt(request: dict[str, Any]) -> str:
    """The release's own prompt (its answer line included), then the frozen override."""
    return request["release_prompt"] + OVERRIDE + FIELD_ORDER


def sample_key(request: dict[str, Any], seed: int) -> str:
    return canonical_hash({
        "version": VERSION, "release_request_id": request["request_id"],
        "model": request["model"], "system_prompt": request["system_prompt"],
        "prompt": sample_prompt(request), "schema": sample_schema(options_of(request)),
        "sampling": SAMPLING, "seed": seed, "max_tokens": MAX_TOKENS,
        "media": [(m["media_id"], m["path"]) for m in request["media"]],
        "media_variant": request["media_variant"], "video_sampling": request["video_sampling"],
        "server_structured_outputs": SERVER_STRUCTURED_OUTPUTS,
    })


POOL_ENV = "PROCESS_HALL_SC_POOL"
_pool_index: dict[str, dict[str, str]] = {}


def pool_root() -> Path:
    """The SC-5 arm whose saved results hold the shared sample pool."""
    value = os.environ.get(POOL_ENV)
    if not value:
        raise RuntimeError(f"set {POOL_ENV} to the self_consistency_5 arm directory")
    return Path(value)


def _pool_paths(request: dict[str, Any]) -> tuple[Path, Path]:
    root = pool_root()
    index = _pool_index.get(str(root))
    if index is None:
        index = {}
        for line in (root / "requests" / f"{request['model']}.jsonl").read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                index[row["request_id"]] = row["request_hash"]
        _pool_index[str(root)] = index
    name = f"{index[request['request_id']]}.json"
    base = root / "results" / request["model"]
    return base / "raw" / name, base / "probabilities" / name


def pool_samples(request: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """SC-5's samples for this request, verified by key, and its probability record."""
    raw_path, probability_path = _pool_paths(request)
    if not raw_path.exists():
        raise RuntimeError(f"SC-5 result missing for {request['request_id']}; run SC-5 first")
    pool = read_json(raw_path)
    keys = [sample_key(request, seed) for seed in SEEDS]
    if pool.get("status") != "complete" or pool.get("sc_sample_keys") != keys:
        raise RuntimeError(f"SC-5 samples do not match this request: {raw_path}")
    rows = [{"seed": seed, "key": key, "raw": raw, "status": status, "finish_reason": finish,
             "parsed": None, **usage}
            for seed, key, raw, status, finish, usage in zip(
                SEEDS, keys, pool["sc_sample_raw"], pool["sc_sample_status"],
                pool["sc_finish_reasons"], pool["sc_sample_usage"])]
    for row in rows:
        if row["status"] == "complete":
            row["parsed"] = json.loads(row["raw"])
    record = read_json(probability_path) if probability_path.exists() else None
    return rows, record


def generate_sample(request: dict[str, Any], provider: Any, media_kwargs: dict[str, Any],
                    seed: int) -> dict[str, Any]:
    schema = sample_schema(options_of(request))
    messages, kwargs = provider._build_messages(request["system_prompt"], sample_prompt(request),
                                                dict(media_kwargs))
    body = {k: SAMPLING[k] for k in ("top_k", "min_p", "repetition_penalty")}
    body["structured_outputs"] = {"json": schema}
    if kwargs.get("media_io_kwargs"):
        body["media_io_kwargs"] = kwargs["media_io_kwargs"]
    started = time.monotonic()
    error = None
    for attempt in range(1, CALL_ATTEMPTS + 1):
        try:
            response = provider.client.chat.completions.create(
                model=provider.model, messages=messages, max_tokens=MAX_TOKENS, seed=seed,
                temperature=SAMPLING["temperature"], top_p=SAMPLING["top_p"],
                presence_penalty=SAMPLING["presence_penalty"],
                frequency_penalty=SAMPLING["frequency_penalty"], extra_body=body)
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
    row = {"seed": seed, "raw": choice.message.content or "",
           "finish_reason": choice.finish_reason, "attempts": attempt,
           "prompt_tokens": getattr(usage, "prompt_tokens", None),
           "completion_tokens": getattr(usage, "completion_tokens", None),
           "wall_sec": time.monotonic() - started}
    try:
        if choice.finish_reason != "stop":
            raise ValueError("Native generation truncated; no silent acceptance")
        value = json.loads(row["raw"])
        if not isinstance(value, dict):
            raise ValueError("Incomplete structured result")
        row.update(status="complete", parsed=value)
    except (ValueError, TypeError) as exc:
        row.update(status="error", error=type(exc).__name__, message=str(exc))
    return row


def generate_pool(request: dict[str, Any], provider: Any,
                  media_kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    """All five samples, concurrently; they are saved inside the SC-5 result."""
    with ThreadPoolExecutor(max_workers=POOL) as pool:
        rows = list(pool.map(lambda seed: generate_sample(request, provider, media_kwargs, seed),
                             SEEDS))
    for row in rows:
        row["key"] = sample_key(request, row["seed"])
    return rows


def sample_values(rows: list[dict[str, Any]], request: dict[str, Any]) -> list[dict[str, Any]]:
    options = options_of(request)
    values = []
    for row in rows:
        raw = copy.deepcopy(row.get("parsed"))
        values.append({**output(raw.get("answer") if isinstance(raw, dict) else None,
                                options, request["max_time_sec"]), "seed": row["seed"]})
    return values


def release_answer(prediction: dict[str, Any] | None, request: dict[str, Any]) -> dict[str, Any]:
    """The vote in the release's normalized answer shape."""
    if prediction is None:
        return {"normalized_status": "invalid", "prediction": None, "prediction_label": None,
                "exact_format": False, "parse_status": "invalid_vote", "raw_output": ""}
    if request["answer_type"] == "multiple_choice":
        label = prediction["option_id"]
        raw = json.dumps({"question_id": request["prompt_question_id"], "option_id": label},
                         separators=(",", ":"))
        return {"normalized_status": "valid", "prediction": request["option_labels"][label],
                "prediction_label": label, "exact_format": True, "parse_status": "valid",
                "raw_output": raw}
    return {"normalized_status": "valid", "prediction": copy.deepcopy(prediction),
            "prediction_label": None, "exact_format": True, "parse_status": "valid",
            "raw_output": json.dumps(prediction, separators=(",", ":"))}


def execute(request: dict[str, Any], provider: Any, media_kwargs: dict[str, Any],
            base: dict[str, Any]) -> dict[str, Any]:
    """SC-5 generates the pool; smaller K reads it from the SC-5 arm."""
    k = k_of(request["mitigation"])
    started = time.monotonic()
    rows = generate_pool(request, provider, media_kwargs) if k == POOL else pool_samples(request)[0]
    rows = rows[:k]
    values = sample_values(rows, request)
    voted = vote(values, options_of(request))
    usage_keys = ("prompt_tokens", "completion_tokens", "wall_sec", "attempts")
    return {
        **base, **release_answer(voted["prediction"], request),
        "answer_source": f"{NAME}_{k}_vote", "mitigation": request["mitigation"],
        "termination_status": "complete", "status": "complete", "attempts": 1,
        "latency_sec": time.monotonic() - started, "error": "",
        "sc_k": k, "sc_vote": voted, "sc_samples": values,
        "sc_sample_keys": [r["key"] for r in rows],
        "sc_sample_status": [r["status"] for r in rows],
        "sc_finish_reasons": [r["finish_reason"] for r in rows],
        "sc_sample_raw": [r["raw"] for r in rows],
        "sc_sample_usage": [{key: r.get(key) for key in usage_keys} for r in rows],
        "sc_usage": {"prompt_tokens": sum(r.get("prompt_tokens") or 0 for r in rows),
                     "completion_tokens": sum(r.get("completion_tokens") or 0 for r in rows)},
        "samples_generated": k == POOL,
        "total_calls": k,
    }


# --- option_prefix_v1 at each sample's own answer prefix ---

def sample_answer_prefix(raw: str, label: str) -> str:
    """Prefix of a sample up to and including the quote that opens answer.option_id."""
    decoder = json.JSONDecoder()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("answer", {}).get("option_id") != label:
        raise ValueError("Sample does not hold the stored answer label")

    def skip(pos):
        while raw[pos].isspace():
            pos += 1
        return pos

    def walk(pos, path):
        pos = skip(pos)
        if raw[pos] != "{":
            raise ValueError("Expected a JSON object")
        pos += 1
        while True:
            pos = skip(pos)
            key, pos = decoder.raw_decode(raw, pos)
            pos = skip(pos)
            if raw[pos] != ":":
                raise ValueError("Missing JSON colon")
            pos = skip(pos + 1)
            if path and key == path[0]:
                if len(path) == 1:
                    if raw[pos:pos + len(label) + 2] != f'"{label}"':
                        raise ValueError("Escaped answer labels are unsupported")
                    return raw[:pos + 1]
                return walk(pos, path[1:])
            _, pos = decoder.raw_decode(raw, pos)
            pos = skip(pos)
            if raw[pos] != ",":
                raise ValueError("answer.option_id not found")
            pos += 1

    return walk(0, ["answer", "option_id"])


def prefix_hash(result: dict[str, Any]) -> str:
    prefixes = []
    for value, raw in zip(result["sc_samples"], result["sc_sample_raw"]):
        prefixes.append(None if value["prediction"] is None
                        else sample_answer_prefix(raw, value["prediction"]["option_id"]))
    return canonical_hash(prefixes)


SAMPLE_PROBABILITY_KEYS = ("seed", "status", "sample_label", "prefix_hash", "option_logprobs",
                            "option_token_ids", "scoring_prompt_hash", "used_full_vocabulary",
                            "error")


def _score_sample(request, value, raw, provider, media_kwargs, known, retries):
    if value["prediction"] is None:
        return {"seed": value["seed"], "status": "invalid_sample"}
    label = value["prediction"]["option_id"]
    prefix = sample_answer_prefix(raw, label)
    digest = canonical_hash(prefix)
    cached = known.get(value["seed"])
    if cached and cached.get("status") == "complete" and cached.get("prefix_hash") == digest \
            and cached.get("sample_label") == label:
        return {**cached, "reused_from_pool": True}
    labels = list(request["option_labels"])
    error = ""
    for attempt in range(1, retries + 2):
        try:
            scores = provider.score_option_prefix(request["system_prompt"], sample_prompt(request),
                                                  prefix, labels, **media_kwargs)
            if set(scores["option_logprobs"]) != set(labels):
                raise ValueError("Provider returned incomplete answer labels")
            return {"seed": value["seed"], "status": "complete", "sample_label": label,
                    "prefix_hash": digest, **scores}
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    return {"seed": value["seed"], "status": "failed", "error": error}


def score(request: dict[str, Any], result: dict[str, Any], provider: Any,
          media_kwargs: dict[str, Any], scoring_model: dict[str, Any], record: dict[str, Any],
          retries: int) -> dict[str, Any]:
    """Per-sample scores; SC-3 reuses SC-5's when scoring model and prefix agree."""
    record = {**record, "probability_aggregation": PROBABILITY_AGGREGATION,
              "prefix_hash": prefix_hash(result)}
    known = {}
    if result["sc_k"] < POOL:
        pool = pool_samples(request)[1]
        if pool and pool.get("scoring_model") == record["scoring_model"]:
            known = {s["seed"]: s for s in pool.get("sample_probabilities") or []}
    samples = [_score_sample(request, value, raw, provider, media_kwargs, known, retries)
               for value, raw in zip(result["sc_samples"], result["sc_sample_raw"])]
    record["sample_probabilities"] = [{k: s.get(k) for k in SAMPLE_PROBABILITY_KEYS}
                                      for s in samples]
    record["sample_scores_reused"] = sum(bool(s.get("reused_from_pool")) for s in samples)
    record["attempts"] = 1
    failed = [s for s in samples if s["status"] == "failed"]
    if failed:
        return {**record, "probability_status": "failed",
                "probability_error": f"{len(failed)} sample(s) failed: {failed[0]['error']}"}
    scored = [s for s in samples if s["status"] == "complete"]
    labels = list(request["option_labels"])
    mean = {label: math.fsum(math.exp(s["option_logprobs"][label]) for s in scored) / len(scored)
            for label in labels}
    logprobs = {label: (math.log(v) if v > 0 else -math.inf) for label, v in mean.items()}
    metrics = probability_metrics(logprobs, result["prediction_label"])
    return {**record, **metrics, "option_logprobs": logprobs,
            "option_token_ids": scored[0]["option_token_ids"],
            "option_id_logprobs": {request["option_labels"][k]: v for k, v in logprobs.items()},
            "samples_scored": len(scored), "probability_status": "complete",
            "probability_error": ""}


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [r for r in results if "sc_vote" in r]

    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None
    statuses = Counter(s for r in rows for s in r["sc_sample_status"])
    finish = Counter(f for r in rows for f in r["sc_finish_reasons"])
    return {
        "requests": len(rows),
        "sample_status": dict(statuses), "finish_reasons": dict(finish),
        "invalid_vote_rate": mean(r["normalized_status"] != "valid" for r in rows),
        "unanimous_rate": mean(max(r["sc_vote"]["vote_counts"].values()) == r["sc_k"]
                               for r in rows),
        "mean_invalid_votes": mean(r["sc_vote"]["invalid_votes"] for r in rows),
        "mean_prompt_tokens": mean(r["sc_usage"]["prompt_tokens"] for r in rows),
        "mean_completion_tokens": mean(r["sc_usage"]["completion_tokens"] for r in rows),
        "mean_latency_sec": mean(r.get("latency_sec", 0) for r in rows),
    }


def preflight(provider: Any, request: dict[str, Any], media_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Seeded repeatability and compact JSON, on one request, outside the checkpoints."""
    from .probability_provider import _server_info
    config = (_server_info(provider).get("vllm_config") or {}).get("structured_outputs_config", {})
    if config.get("disable_any_whitespace") is not True or config.get("backend") != "xgrammar":
        raise ValueError("Start vLLM with --structured-outputs-config "
                         "'{\"backend\":\"xgrammar\",\"disable_any_whitespace\":true}'")
    first = [generate_sample(request, provider, media_kwargs, s) for s in (0, 1)]
    again = generate_sample(request, provider, media_kwargs, 0)
    return {"request_id": request["request_id"], "server_structured_outputs": config,
            "seed0_repeat_identical": first[0]["raw"] == again["raw"],
            "seeds_distinct": first[0]["raw"] != first[1]["raw"],
            # xgrammar without free whitespace emits json.dumps' default separators
            # (", ", ": ") when no separators are given, as the frozen engine did.
            "fixed_json_layout": all(
                r["raw"] in {json.dumps(json.loads(r["raw"]), ensure_ascii=a) for a in (False, True)}
                for r in first if r["status"] == "complete"),
            "samples": [{k: r.get(k) for k in ("seed", "status", "finish_reason", "raw",
                                               "completion_tokens")} for r in [*first, again]],
            "prompt_sha256": hashlib.sha256(sample_prompt(request).encode()).hexdigest()}

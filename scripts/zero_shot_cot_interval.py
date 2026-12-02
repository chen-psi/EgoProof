"""Zero-shot CoT with the SC-5 output budget on the main bank (interval questions, or all).

  preflight  server structured-output mode and one greedy call pair, repeated identically
  shard      shard <i>/<n> of the interval questions (resumable)
  merge      the shards' results into arms/zero_shot_cot_sc5budget
  report     standard reports (2000 bootstrap draws), call statistics, Full_Deliverables.json

--scope interval (default) or full selects the population; --question-ids or --smoke N
restricts every action to a subset, which never reports completion. Option probabilities
are option_prefix_v1 at the extraction call's own prefix (egoproof/benchmark/
zero_shot_cot.py); interval probabilities are not_applicable.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(os.environ.get("BENCHMARK_REPOSITORY_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from egoproof.io import atomic_write_json as put, atomic_write_jsonl, read_json as read, read_jsonl
from egoproof.benchmark import questions_release as release, zero_shot_cot as cot
from scripts.self_consistency_full import MEDIA_ROOT, MEDIA_VARIANT, MODEL, PACKAGE, VIDEO_FPS, \
    _finish_arm, interface, link

ARM = cot.NAME


def plan(ids: tuple[str, ...]):
    return release.plan(PACKAGE, model=MODEL, media_root=MEDIA_ROOT, media_variant=MEDIA_VARIANT,
                        question_ids=ids, mitigation=ARM, video_fps=VIDEO_FPS)


def interval_ids(scope: str = "interval") -> tuple[str, ...]:
    _, requests = release.plan(PACKAGE, model=MODEL, media_root=MEDIA_ROOT,
                               media_variant=MEDIA_VARIANT, video_fps=VIDEO_FPS)
    return tuple(sorted({r["question_id"] for r in requests
                         if scope == "full" or r["answer_type"] == "temporal_interval"}))


def selected(ids: tuple[str, ...], scope: str) -> tuple[str, ...]:
    every = interval_ids(scope)
    if set(ids) - set(every):
        raise SystemExit(f"not in scope {scope}: {sorted(set(ids) - set(every))[:5]}")
    return ids or every


def preflight(out: Path, base_url: str, ids: tuple[str, ...]) -> None:
    from egoproof.benchmark.probability_provider import _server_info
    provider = interface(base_url)
    config = (_server_info(provider).get("vllm_config") or {}).get("structured_outputs_config", {})
    _, requests = plan(ids[:1])
    request = next(r for r in requests if r["condition"] == "clean")
    base = {"request_id": request["request_id"]}
    first, again = (cot.execute(request, provider, release._media_kwargs(request), base)
                    for _ in range(2))
    keys = ("raw", "finish_reason", "completion_tokens", "status")
    result = {"request_id": request["request_id"], "server_structured_outputs": config,
              "xgrammar_compact": config.get("backend") == "xgrammar"
              and config.get("disable_any_whitespace") is True,
              "greedy_repeat_identical": [c["raw"] for c in first["cot_calls"]]
              == [c["raw"] for c in again["cot_calls"]],
              "calls": [{k: c.get(k) for k in ("stage", *keys)} for c in first["cot_calls"]],
              "prediction": first["prediction"]}
    put(out / "Preflight.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "calls"}), flush=True)
    if not result["xgrammar_compact"]:
        raise SystemExit("preflight failed: start vLLM with xgrammar, disable_any_whitespace")


def run(root: Path, base_url: str, workers: int, ids: tuple[str, ...], label: str) -> None:
    summary = release.run_release(
        root / "arms" / ARM, package=PACKAGE, model=MODEL, media_root=MEDIA_ROOT,
        media_variant=MEDIA_VARIANT, base_url=base_url, question_ids=ids, workers=workers,
        mitigation=ARM, video_fps=VIDEO_FPS)
    print(json.dumps({"scope": label, "arm": ARM, **summary}), flush=True)


def merge(out: Path, count: int, ids: tuple[str, ...]) -> None:
    identity, requests = plan(ids)
    root = out / "arms" / ARM
    release._bind_identity(root, MODEL, identity)
    atomic_write_jsonl(root / "requests" / f"{MODEL}.jsonl", requests)
    located, scoring_model = 0, {"model": MODEL}
    for r in requests:
        name = f"{r['request_hash']}.json"
        for k in range(count):
            source = out / "shards" / str(k) / "arms" / ARM / "results" / MODEL
            if (source / "raw" / name).exists():
                break
        else:
            continue
        located += 1
        for kind in ("raw", "probabilities"):
            if (source / kind / name).exists():
                link(source / kind / name, root / "results" / MODEL / kind / name)
                if kind == "probabilities":
                    scoring_model = read(source / kind / name).get("scoring_model") or scoring_model
    print(json.dumps({"located": located, **_finish_arm(root, identity, requests, scoring_model)},
                     indent=2), flush=True)


def report(out: Path, subset: bool, scope: str) -> None:
    from egoproof.benchmark.release_scoring import score_release
    root = out / "arms" / ARM
    requests = read_jsonl(root / f"requests/{MODEL}.jsonl")
    results = [read(p) for p in (root / f"results/{MODEL}/raw/{r['request_hash']}.json"
                                 for r in requests) if p.exists()]
    counts = read(root / f"report_with_probabilities/{MODEL}/probability_summary.json")["counts"]
    mc = sum(r["answer_type"] == "multiple_choice" for r in requests)
    stage = {
        "expected": len(requests), "answers": len(results),
        # An invalid answer (reasoning truncated, extraction invalid) is the method's answer.
        "answer_validation_complete": len(results) == len(requests)
        and all(release.answer_final(r) for r in results),
        "probabilities": counts,
        # A valid answer is scored; an invalid one has no label to score.
        "probabilities_complete": counts.get("complete", 0) + counts.get("invalid_response", 0) == mc
        and counts.get("not_applicable", 0) == len(requests) - mc,
        "calls": cot.summarize(results),
    }
    score_release(root, model=MODEL, package=PACKAGE, bootstrap_iterations=2000)
    missing = [name for name, ok in (("answers", stage["answer_validation_complete"]),
                                     ("probability records", stage["probabilities_complete"]))
               if not ok]
    population = ("all questions (5,252 x 4 conditions)" if scope == "full"
                  else "interval questions (242 x 4 conditions)")
    put(out / "Full_Deliverables.json", {
        "scope": ("SMOKE subset of " if subset else "") + f"EgoProof main bank {population}, 1 run",
        "population": scope,
        "probability_note": "option_prefix_v1 at the answer-extraction call's own prefix, in that "
                            "call's context; interval requests not_applicable",
        "subset": subset, "arm": ARM, "identity": cot.identity(), "stage": stage,
        "standard_report": str(root / "report" / MODEL),
        "probability_report": str(root / "report_with_probabilities" / MODEL),
        f"{scope}_evaluation_complete": not missing and not subset,
        **({"full_evaluation_complete": not missing and not subset} if scope == "full" else {}),
        "missing_stage": missing or None})
    print(json.dumps(stage, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("preflight", "shard", "merge", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", default="0/1", help="<index>/<count>")
    parser.add_argument("--shards", type=int, default=1, help="merge: number of shards")
    parser.add_argument("--question-ids", default="")
    parser.add_argument("--smoke", type=int, default=0, help="first N questions in scope")
    parser.add_argument("--scope", choices=("interval", "full"), default="interval")
    parser.add_argument("--base-url", default=os.environ.get("EGO_SERVER_URL", "http://127.0.0.1:8001/v1"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "Subset.json").exists() and not args.question_ids and not args.smoke:
        given = tuple(read(out / "Subset.json")["question_ids"])
    else:
        given = tuple(x for x in args.question_ids.split(",") if x) or \
            interval_ids(args.scope)[:args.smoke]
        if given:
            put(out / "Subset.json", {"question_ids": list(given)})
    ids = selected(given, args.scope)
    # The whole bank is planned without a question filter, so the run is not a subset.
    planned = () if args.scope == "full" and not given else ids
    if args.action == "preflight":
        preflight(out, args.base_url, ids)
    elif args.action == "shard":
        index, count = map(int, args.shard.split("/"))
        run(out / "shards" / str(index), args.base_url, args.workers,
            planned if count == 1 else ids[index::count],
            f"shard {index}/{count}")
    elif args.action == "merge":
        merge(out, args.shards, planned)
    else:
        report(out, subset=bool(given), scope=args.scope)

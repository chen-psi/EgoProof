"""VERDICT baseline on the dev-sub panel (docs/baselines/verdict.md).

  preflight  template, continuation and seed checks against the running server
  run        VERDICT through questions_release (resumable), arms/verdict
  direct-run the direct baseline through the same code and server, arms/direct_release
  direct-ref the existing direct answers for the same requests, arms/direct
  report     standard reports for every arm, VERDICT minus each direct arm, agreement of
             the two direct arms, trace statistics

Requests, answers and option_prefix_v1 probabilities use the main benchmark's release
pipeline, so the arms pair by release request id.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(os.environ.get("BENCHMARK_REPOSITORY_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))
from egoproof.io import atomic_write_json as put, read_json as read, read_jsonl
from egoproof.benchmark import questions_release as release, verdict

MODEL = "qwen3.6-27b"
PACKAGE = Path(os.environ.get("EGO_RELEASE_PACKAGE", ROOT / "artifacts/egoproof/Questions"))
MEDIA_ROOT = Path(os.environ.get("EGO_MEDIA_ROOT", ROOT / "artifacts/egoproof"))
MEDIA_VARIANT = "egoproof-hf-main-5b6067dbf76d-v1"
VIDEO_FPS = release.DEFAULT_VIDEO_FPS
PANEL = ROOT / "docs/egoproof_dev_sub_ids.txt"
# Completed direct run on the same panel; its saved answers are copied, not regenerated.
DIRECT_SOURCE = Path(os.environ["VERDICT_DEVSUB_DIRECT_SOURCE"]) if os.environ.get("VERDICT_DEVSUB_DIRECT_SOURCE") else None


def ids(limit: int | None = None) -> tuple[str, ...]:
    panel = PANEL.read_text().split()
    return tuple(panel[:limit] if limit else panel)


def plan(mitigation: str, limit: int | None = None, video_fps: float | None = VIDEO_FPS):
    return release.plan(PACKAGE, model=MODEL, media_root=MEDIA_ROOT, media_variant=MEDIA_VARIANT,
                        question_ids=ids(limit), mitigation=mitigation, video_fps=video_fps)


def interface(base_url: str):
    from egoproof.benchmark.local_qwen import LocalQwenInterface
    return LocalQwenInterface(model=MODEL, base_url=base_url)


def preflight(out: Path, base_url: str) -> None:
    _, requests = plan(verdict.NAME)
    request = next(r for r in requests if r["condition"] == "clean")
    result = verdict.preflight(interface(base_url), request, release._media_kwargs(request))
    put(out / "Preflight.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "seeded_candidates"}), flush=True)


def run(out: Path, base_url: str, workers: int, limit: int | None,
        mitigation: str = verdict.NAME) -> None:
    arm = "verdict" if mitigation == verdict.NAME else "direct_release"
    summary = release.run_release(
        out / "arms" / arm, package=PACKAGE, model=MODEL, media_root=MEDIA_ROOT,
        media_variant=MEDIA_VARIANT, base_url=base_url, question_ids=ids(limit),
        workers=workers, mitigation=mitigation, video_fps=VIDEO_FPS)
    print(json.dumps(summary), flush=True)


def direct_ref(out: Path, source: Path, limit: int | None) -> None:
    """Copy the saved direct answers and probabilities; nothing is regenerated."""
    # The source run recorded fps None in its requests, although its own provider sent
    # fps 30 to the server (its Plan.json media_io_kwargs and video probe logs).
    identity, requests = plan(release.NONE, limit, video_fps=None)
    root = out / "arms/direct"
    source_requests = {r["request_hash"] for r in read_jsonl(source / f"requests/{MODEL}.jsonl")}
    missing = [r["request_id"] for r in requests if r["request_hash"] not in source_requests]
    if missing:
        raise ValueError(f"{len(missing)} dev-sub requests are not in {source}")
    release._bind_identity(root, MODEL, {**identity, "source_run": str(source)})
    put(root / "Source.json", {"source": str(source), "copied": len(requests)})
    from egoproof.io import atomic_write_jsonl
    atomic_write_jsonl(root / "requests" / f"{MODEL}.jsonl", requests)
    for kind in ("raw", "probabilities"):
        (root / "results" / MODEL / kind).mkdir(parents=True, exist_ok=True)
        for r in requests:
            name = f"{r['request_hash']}.json"
            shutil.copy2(source / "results" / MODEL / kind / name, root / "results" / MODEL / kind / name)
    counts = release.export_answers(root, MODEL, requests)
    probabilities = release.export_probabilities(root, MODEL, requests, {"model": MODEL})
    from egoproof.benchmark.model_state import write_model_state
    write_model_state(root, MODEL, {
        "model": MODEL, "identity": f"identities/{MODEL}.json",
        "status": {"model_run_complete": True, "scored": False,
                   "option_probabilities": "complete" if probabilities["complete"] else "incomplete"},
        "outputs": {"requests": f"requests/{MODEL}.jsonl", "answers": f"answers/{MODEL}/answers.jsonl"},
        "normalized_status_counts": counts, "probability_counts": probabilities["counts"]})
    print(json.dumps({"direct": counts, "probabilities": probabilities["counts"]}), flush=True)


def direct_agreement(arms: Path) -> dict:
    """The rerun direct arm against the copied one, request by request."""
    def load(arm):
        root = arms / arm
        rows = {}
        for r in read_jsonl(root / f"requests/{MODEL}.jsonl"):
            result = read(root / f"results/{MODEL}/raw/{r['request_hash']}.json")
            prob = read(root / f"results/{MODEL}/probabilities/{r['request_hash']}.json")
            rows[r["request_id"]] = (result.get("prediction_label"), prob.get("option_logprobs") or {})
        return rows
    new, old = load("direct_release"), load("direct")
    if new.keys() != old.keys():
        raise ValueError("direct arms cover different requests")
    differ = sorted(k for k in new if new[k][0] != old[k][0])
    deltas = [abs(new[k][1][label] - old[k][1][label]) for k in new for label in new[k][1]
              if label in old[k][1]]
    return {"requests": len(new), "same_answer": len(new) - len(differ),
            "different_answer_request_ids": differ,
            "max_abs_option_logprob_diff": max(deltas) if deltas else None,
            "mean_abs_option_logprob_diff": sum(deltas) / len(deltas) if deltas else None}


def report(out: Path) -> None:
    from egoproof.benchmark.release_scoring import compare_release, score_release
    arms = out / "arms"
    stages = {}
    for arm in ("verdict", "direct_release", "direct"):
        root = arms / arm
        requests = read_jsonl(root / f"requests/{MODEL}.jsonl")
        results = [read(p) for p in (root / f"results/{MODEL}/raw/{r['request_hash']}.json"
                                     for r in requests) if p.exists()]
        mc = sum(r["answer_type"] == "multiple_choice" for r in requests)
        probabilities = read(root / f"report_with_probabilities/{MODEL}/probability_summary.json")
        stages[arm] = {
            "expected": len(requests), "answers": len(results),
            "answer_validation_complete": len(results) == len(requests) and all(
                r["normalized_status"] == "valid" for r in results),
            "probabilities": probabilities["counts"],
            "probabilities_complete": probabilities["counts"].get("complete", 0) == mc
            and probabilities["counts"].get("not_applicable", 0) == len(requests) - mc,
        }
        score_release(root, model=MODEL, package=PACKAGE, bootstrap_iterations=2000)
        if arm == "verdict":
            stages[arm]["trace"] = verdict.summarize(results)
    # Primary: the direct baseline rerun with the same code and server; the copied arm is a check.
    for right in ("direct_release", "direct"):
        compare_release(arms / "verdict", MODEL, arms / right, MODEL, package=PACKAGE,
                        output_dir=arms / f"paired_comparison/verdict_minus_{right}", iterations=2000)
    agreement = direct_agreement(arms)
    complete = all(s["answer_validation_complete"] and s["probabilities_complete"]
                   for s in stages.values())
    put(out / "Smoke_Deliverables.json", {
        "scope": "dev-sub smoke (40 questions x 4 conditions), 1 run", "arms": stages,
        "standard_reports": {arm: str(arms / arm / "report" / MODEL) for arm in stages},
        "paired_comparison": str(arms / "paired_comparison/verdict_minus_direct_release"),
        "reference_comparison": str(arms / "paired_comparison/verdict_minus_direct"),
        "direct_agreement": agreement,
        "preflight": read(out / "Preflight.json") if (out / "Preflight.json").exists() else None,
        "panel_complete": complete, "missing_stage": None if complete else "see arms"})
    print(json.dumps({**stages, "direct_agreement": agreement}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("preflight", "run", "direct-run", "direct-ref", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--base-url", default=os.environ.get("EGO_SERVER_URL", "http://127.0.0.1:8001/v1"))
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, help="first N panel questions only")
    parser.add_argument("--source", type=Path, default=DIRECT_SOURCE,
                        help="completed direct run for direct-ref; default $VERDICT_DEVSUB_DIRECT_SOURCE")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == "preflight":
        preflight(out, args.base_url)
    elif args.action == "run":
        run(out, args.base_url, args.workers, args.limit)
    elif args.action == "direct-run":
        run(out, args.base_url, args.workers, args.limit, release.NONE)
    elif args.action == "direct-ref":
        if args.source is None:
            parser.error("direct-ref needs --source or VERDICT_DEVSUB_DIRECT_SOURCE")
        direct_ref(out, args.source.resolve(), args.limit)
    else:
        report(out)

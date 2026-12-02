"""VERDICT baseline and its direct baseline on the full EgoProof main bank.

  shard  preflight, then VERDICT and direct for shard <i>/<n> of the main questions
         (resumable), under shards/<i>/arms/{verdict,direct_release}
  merge  the shards' saved results into arms/{verdict,direct_release} for the full plan
  report standard reports, VERDICT minus direct, trace statistics, Full_Deliverables.json

Same pipeline and server settings as scripts/verdict_devsub.py; nothing is regenerated
when merging or reporting.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verdict_devsub as devsub
from verdict_devsub import MODEL, PACKAGE, put, read, read_jsonl, release, verdict

ARMS = {"verdict": verdict.NAME, "direct_release": release.NONE}


def full_plan(mitigation: str, question_ids: tuple[str, ...] = ()):
    return release.plan(PACKAGE, model=MODEL, media_root=devsub.MEDIA_ROOT,
                        media_variant=devsub.MEDIA_VARIANT, question_ids=question_ids,
                        mitigation=mitigation, video_fps=devsub.VIDEO_FPS)


def shard_ids(index: int, count: int) -> tuple[str, ...]:
    _, requests = full_plan(release.NONE)
    return tuple(sorted({r["question_id"] for r in requests})[index::count])


def shard(out: Path, index: int, count: int, base_url: str, workers: int) -> None:
    root = out / "shards" / str(index)
    ids = shard_ids(index, count)
    _, requests = full_plan(verdict.NAME, ids)
    request = next(r for r in requests if r["condition"] == "clean")
    put(root / "Preflight.json", verdict.preflight(
        devsub.interface(base_url), request, release._media_kwargs(request)))
    for arm, mitigation in ARMS.items():
        summary = release.run_release(
            root / "arms" / arm, package=PACKAGE, model=MODEL, media_root=devsub.MEDIA_ROOT,
            media_variant=devsub.MEDIA_VARIANT, base_url=base_url, question_ids=ids,
            workers=workers, mitigation=mitigation, video_fps=devsub.VIDEO_FPS)
        print(json.dumps({"shard": index, "arm": arm, **summary}), flush=True)


def merge(out: Path, count: int) -> None:
    from egoproof.benchmark.model_state import write_model_state
    from egoproof.io import atomic_write_jsonl
    summary = {}
    for arm, mitigation in ARMS.items():
        identity, requests = full_plan(mitigation)
        root = out / "arms" / arm
        release._bind_identity(root, MODEL, identity)
        atomic_write_jsonl(root / "requests" / f"{MODEL}.jsonl", requests)
        located, scoring_model = 0, {"model": MODEL}
        for r in requests:
            name = f"{r['request_hash']}.json"
            for k in range(count):
                source = out / "shards" / str(k) / "arms" / arm / "results" / MODEL
                if (source / "raw" / name).exists():
                    break
            else:
                continue
            located += 1
            for kind in ("raw", "probabilities", "verdict_traces"):
                if (source / kind / name).exists():
                    (root / "results" / MODEL / kind).mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source / kind / name, root / "results" / MODEL / kind / name)
                    if kind == "probabilities":
                        scoring_model = read(source / kind / name).get("scoring_model") or scoring_model
        counts = release.export_answers(root, MODEL, requests)
        probabilities = release.export_probabilities(root, MODEL, requests, scoring_model)
        complete = sum(release.answer_final(read(root / f"results/{MODEL}/raw/{r['request_hash']}.json"))
                       for r in requests if (root / f"results/{MODEL}/raw/{r['request_hash']}.json").exists())
        write_model_state(root, MODEL, {
            "model": MODEL, "identity": f"identities/{MODEL}.json",
            "status": {"model_run_complete": complete == len(requests), "scored": False,
                       "option_probabilities": "complete" if probabilities["complete"] else "incomplete"},
            "outputs": {"requests": f"requests/{MODEL}.jsonl", "answers": f"answers/{MODEL}/answers.jsonl",
                        "probability_report": f"report_with_probabilities/{MODEL}"},
            "normalized_status_counts": counts, "probability_counts": probabilities["counts"]})
        summary[arm] = {"expected": len(requests), "located": located, "answers": counts,
                        "probabilities": probabilities["counts"]}
    print(json.dumps(summary, indent=2), flush=True)


def report(out: Path) -> None:
    from egoproof.benchmark.release_scoring import compare_release, score_release
    arms = out / "arms"
    stages = {}
    for arm in ARMS:
        root = arms / arm
        requests = read_jsonl(root / f"requests/{MODEL}.jsonl")
        results = [read(p) for p in (root / f"results/{MODEL}/raw/{r['request_hash']}.json"
                                     for r in requests) if p.exists()]
        mc = sum(r["answer_type"] == "multiple_choice" for r in requests)
        counts = read(root / f"report_with_probabilities/{MODEL}/probability_summary.json")["counts"]
        stages[arm] = {
            "expected": len(requests), "answers": len(results),
            # Main-benchmark rule: every request has a
            # final answer and MC answers, being structured, are valid. A final interval answer
            # outside the clip is the model's answer and is scored incorrect.
            "answer_validation_complete": len(results) == len(requests) and all(
                release.answer_final(r) and (r["answer_type"] != "multiple_choice"
                                             or r["normalized_status"] == "valid") for r in results),
            "normalized_status": dict(Counter(r["normalized_status"] for r in results)),
            "probabilities": counts,
            "probabilities_complete": counts.get("complete", 0) + counts.get("invalid_response", 0) == mc
            and counts.get("not_applicable", 0) == len(requests) - mc,
        }
        score_release(root, model=MODEL, package=PACKAGE, bootstrap_iterations=2000)
        if arm == "verdict":
            stages[arm]["trace"] = verdict.summarize(results)
    compare_release(arms / "verdict", MODEL, arms / "direct_release", MODEL, package=PACKAGE,
                    output_dir=arms / "paired_comparison/verdict_minus_direct_release", iterations=2000)
    missing = [f"{arm}: {stage}" for arm, s in stages.items()
               for stage, ok in (("answers", s["answer_validation_complete"]),
                                 ("option probabilities", s["probabilities_complete"])) if not ok]
    put(out / "Full_Deliverables.json", {
        "scope": "full EgoProof main bank, 4 conditions, 1 run", "arms": stages,
        "standard_reports": {arm: str(arms / arm / "report" / MODEL) for arm in stages},
        "probability_reports": {arm: str(arms / arm / "report_with_probabilities" / MODEL) for arm in stages},
        "paired_comparison": str(arms / "paired_comparison/verdict_minus_direct_release"),
        "full_evaluation_complete": not missing, "missing_stage": missing or None})
    print(json.dumps(stages, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("shard", "merge", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", help="<index>/<count>")
    parser.add_argument("--shards", type=int, help="merge: number of shards")
    parser.add_argument("--base-url", default=devsub.os.environ.get("EGO_SERVER_URL", "http://127.0.0.1:8001/v1"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = args.out.resolve()
    if args.action == "shard":
        index, count = map(int, args.shard.split("/"))
        shard(out, index, count, args.base_url, args.workers)
    elif args.action == "merge":
        merge(out, args.shards)
    else:
        report(out)

"""Self-Consistency (SC-3, SC-5) on the EgoProof main bank with the local Qwen3.6 server.

  preflight  server structured-output mode, seeded repeatability, fixed JSON layout
  shard      SC-5 then SC-3 for shard <i>/<n> of the main questions (resumable); SC-3 reads
             SC-5's samples, so it only votes and scores
  merge      the shards' results into arms/self_consistency_{5,3} for the full plan
  direct     copy the direct baseline's saved answers and probabilities for the same
             requests from the VERDICT full run (nothing is regenerated)
  report     standard reports (2000 bootstrap draws), SC-5 / SC-3 minus direct, SC-5 minus
             SC-3, sample statistics, Full_Deliverables.json

--question-ids (comma separated) or --smoke N restricts every action to a subset; a subset
run is a smoke and never reports full completion. The five samples are stored only inside
the SC-5 results; merge and direct hard-link (no copies, no new inodes).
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
from egoproof.io import atomic_write_json as put, read_json as read, read_jsonl
from egoproof.benchmark import questions_release as release, self_consistency as sc

MODEL = "qwen3.6-27b"
PACKAGE = Path(os.environ.get("EGO_RELEASE_PACKAGE", ROOT / "artifacts/egoproof/Questions"))
MEDIA_ROOT = Path(os.environ.get("EGO_MEDIA_ROOT", ROOT / "artifacts/egoproof"))
MEDIA_VARIANT = "egoproof-hf-main-5b6067dbf76d-v1"
VIDEO_FPS = release.DEFAULT_VIDEO_FPS
# Completed direct_release run whose answers the SC arms are compared with.
DIRECT_SOURCE = Path(os.environ["SC_DIRECT_SOURCE"]) if os.environ.get("SC_DIRECT_SOURCE") else None
ARMS = {"self_consistency_5": "self_consistency_5", "self_consistency_3": "self_consistency_3"}
DIRECT = "direct_release"
COMPARISONS = (("self_consistency_5", DIRECT), ("self_consistency_3", DIRECT),
               ("self_consistency_5", "self_consistency_3"))


def plan(mitigation: str, ids: tuple[str, ...] = ()):
    return release.plan(PACKAGE, model=MODEL, media_root=MEDIA_ROOT, media_variant=MEDIA_VARIANT,
                        question_ids=ids, mitigation=mitigation, video_fps=VIDEO_FPS)


def smoke_ids(n: int) -> tuple[str, ...]:
    """Deterministic mix: interval questions are a third of the pick, the rest options."""
    _, requests = plan(release.NONE)
    kinds: dict[str, set[str]] = {}
    for r in requests:
        kinds.setdefault(r["answer_type"], set()).add(r["question_id"])
    intervals = max(1, n // 3)
    pick = sorted(kinds.get("temporal_interval", set()))[:intervals]
    pick += sorted(kinds["multiple_choice"])[:n - len(pick)]
    return tuple(sorted(pick))


def interface(base_url: str):
    from egoproof.benchmark.local_qwen import LocalQwenInterface
    return LocalQwenInterface(model=MODEL, base_url=base_url)


def link(source: Path, destination: Path) -> None:
    """Hard link (same file system: no new inode); a stale destination is replaced."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if os.path.samefile(source, destination):
            return
        destination.unlink()
    os.link(source, destination)


def preflight(out: Path, base_url: str, ids: tuple[str, ...]) -> None:
    _, requests = plan("self_consistency_5", ids)
    request = next(r for r in requests if r["condition"] == "clean"
                   and r["answer_type"] == "multiple_choice")
    result = sc.preflight(interface(base_url), request, release._media_kwargs(request))
    put(out / "Preflight.json", result)
    print(json.dumps({k: v for k, v in result.items() if k != "samples"}), flush=True)
    if not (result["seed0_repeat_identical"] and result["fixed_json_layout"]):
        raise SystemExit("preflight failed; see Preflight.json")


def run_arms(root: Path, base_url: str, workers: int, ids: tuple[str, ...], label: str) -> None:
    for arm, mitigation in ARMS.items():
        # SC-3 votes over SC-5's saved samples in the same root.
        os.environ[sc.POOL_ENV] = str(root / "arms" / "self_consistency_5")
        summary = release.run_release(
            root / "arms" / arm, package=PACKAGE, model=MODEL, media_root=MEDIA_ROOT,
            media_variant=MEDIA_VARIANT, base_url=base_url, question_ids=ids,
            workers=workers, mitigation=mitigation, video_fps=VIDEO_FPS)
        print(json.dumps({"scope": label, "arm": arm, **summary}), flush=True)


def shard_ids(index: int, count: int) -> tuple[str, ...]:
    _, requests = plan(release.NONE)
    return tuple(sorted({r["question_id"] for r in requests})[index::count])


def _finish_arm(root: Path, identity: dict, requests: list[dict], scoring_model: dict) -> dict:
    from egoproof.benchmark.model_state import write_model_state
    counts = release.export_answers(root, MODEL, requests)
    probabilities = release.export_probabilities(root, MODEL, requests, scoring_model)
    complete = sum(release.answer_final(read(p)) for p in (
        root / f"results/{MODEL}/raw/{r['request_hash']}.json" for r in requests) if p.exists())
    write_model_state(root, MODEL, {
        "model": MODEL, "identity": f"identities/{MODEL}.json",
        "status": {"model_run_complete": complete == len(requests), "scored": False,
                   "option_probabilities": "complete" if probabilities["complete"] else "incomplete"},
        "outputs": {"requests": f"requests/{MODEL}.jsonl", "answers": f"answers/{MODEL}/answers.jsonl",
                    "probability_report": f"report_with_probabilities/{MODEL}"},
        "normalized_status_counts": counts, "probability_counts": probabilities["counts"]})
    return {"expected": len(requests), "answers": counts, "probabilities": probabilities["counts"]}


def merge(out: Path, count: int) -> None:
    from egoproof.io import atomic_write_jsonl
    summary = {}
    for arm, mitigation in ARMS.items():
        identity, requests = plan(mitigation)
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
            for kind in ("raw", "probabilities"):
                if (source / kind / name).exists():
                    link(source / kind / name, root / "results" / MODEL / kind / name)
                    if kind == "probabilities":
                        scoring_model = read(source / kind / name).get("scoring_model") or scoring_model
        summary[arm] = {"located": located, **_finish_arm(root, identity, requests, scoring_model)}
    print(json.dumps(summary, indent=2), flush=True)


def direct(out: Path, ids: tuple[str, ...]) -> None:
    """The direct baseline's saved answers for the same requests; nothing is regenerated."""
    from egoproof.io import atomic_write_jsonl
    if DIRECT_SOURCE is None:
        raise SystemExit("Set SC_DIRECT_SOURCE to the completed direct_release run directory")
    identity, requests = plan(release.NONE, ids)
    source_requests = {r["request_hash"] for r in read_jsonl(DIRECT_SOURCE / f"requests/{MODEL}.jsonl")}
    missing = [r["request_id"] for r in requests if r["request_hash"] not in source_requests]
    if missing:
        raise SystemExit(f"{len(missing)} requests are not in {DIRECT_SOURCE}, e.g. {missing[:3]}")
    root = out / "arms" / DIRECT
    release._bind_identity(root, MODEL, {**identity, "source_run": str(DIRECT_SOURCE)})
    atomic_write_jsonl(root / "requests" / f"{MODEL}.jsonl", requests)
    scoring_model = {"model": MODEL}
    for r in requests:
        for kind in ("raw", "probabilities"):
            src = DIRECT_SOURCE / f"results/{MODEL}/{kind}/{r['request_hash']}.json"
            if src.exists():
                link(src, root / f"results/{MODEL}/{kind}/{r['request_hash']}.json")
                if kind == "probabilities":
                    scoring_model = read(src).get("scoring_model") or scoring_model
    print(json.dumps({DIRECT: _finish_arm(root, identity, requests, scoring_model)}), flush=True)


def report(out: Path, subset: bool) -> None:
    from egoproof.benchmark.release_scoring import compare_release, score_release
    arms = out / "arms"
    stages = {}
    for arm in (*ARMS, DIRECT):
        root = arms / arm
        requests = read_jsonl(root / f"requests/{MODEL}.jsonl")
        results = [read(p) for p in (root / f"results/{MODEL}/raw/{r['request_hash']}.json"
                                     for r in requests) if p.exists()]
        mc = sum(r["answer_type"] == "multiple_choice" for r in requests)
        counts = read(root / f"report_with_probabilities/{MODEL}/probability_summary.json")["counts"]
        stages[arm] = {
            "expected": len(requests), "answers": len(results),
            # Every request has a final answer. A vote that is invalid (most samples
            # truncated or out of clip) is the method's answer and is scored incorrect.
            "answer_validation_complete": len(results) == len(requests)
            and all(release.answer_final(r) for r in results),
            "normalized_status": dict(Counter(r["normalized_status"] for r in results)),
            "probabilities": counts,
            "probabilities_complete": counts.get("complete", 0) + counts.get("invalid_response", 0) == mc
            and counts.get("not_applicable", 0) == len(requests) - mc,
        }
        score_release(root, model=MODEL, package=PACKAGE, bootstrap_iterations=2000)
        if arm in ARMS:
            stages[arm]["samples"] = sc.summarize(results)
    comparisons = {}
    for left, right in COMPARISONS:
        name = f"{left}_minus_{right}"
        compare_release(arms / left, MODEL, arms / right, MODEL, package=PACKAGE,
                        output_dir=arms / "paired_comparison" / name, iterations=2000)
        comparisons[name] = str(arms / "paired_comparison" / name)
    missing = [f"{arm}: {stage}" for arm, s in stages.items()
               for stage, ok in (("answers", s["answer_validation_complete"]),
                                 ("option probabilities", s["probabilities_complete"])) if not ok]
    put(out / "Full_Deliverables.json", {
        "scope": ("SMOKE subset of " if subset else "") + "EgoProof main bank, 4 conditions, 1 run",
        "subset": subset, "arms": stages,
        "standard_reports": {arm: str(arms / arm / "report" / MODEL) for arm in stages},
        "probability_reports": {arm: str(arms / arm / "report_with_probabilities" / MODEL)
                                for arm in stages},
        "paired_comparisons": comparisons,
        "probability_note": ("SC arms: option_prefix_v1 at each valid sample's own answer prefix, "
                             "mean over the arm's first K samples; the selected answer is the vote"),
        "full_evaluation_complete": not missing and not subset,
        "missing_stage": missing or None})
    print(json.dumps(stages, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("preflight", "run", "shard", "merge", "direct", "report"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", help="<index>/<count>")
    parser.add_argument("--shards", type=int, help="merge: number of shards")
    parser.add_argument("--question-ids", default="")
    parser.add_argument("--smoke", type=int, default=0, help="subset of N questions")
    parser.add_argument("--base-url", default=os.environ.get("EGO_SERVER_URL", "http://127.0.0.1:8001/v1"))
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    ids = tuple(x for x in args.question_ids.split(",") if x) or (smoke_ids(args.smoke) if args.smoke else ())
    if ids:
        put(out / "Subset.json", {"question_ids": list(ids)})
    if args.action == "preflight":
        preflight(out, args.base_url, ids or smoke_ids(3))
    elif args.action == "run":
        if not ids:
            raise SystemExit("run is for subsets; use shard for the full bank")
        run_arms(out, args.base_url, args.workers, ids, "subset")
    elif args.action == "shard":
        index, count = map(int, args.shard.split("/"))
        run_arms(out / "shards" / str(index), args.base_url, args.workers,
                 shard_ids(index, count), f"shard {index}/{count}")
    elif args.action == "merge":
        merge(out, args.shards)
    elif args.action == "direct":
        direct(out, ids)
    else:
        report(out, subset=bool(ids) or (out / "Subset.json").exists())

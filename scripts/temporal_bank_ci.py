"""Bayesian bootstrap intervals for fixed-population temporal localization (mIoU).

Same resampling as scripts/current_bank_ci.py, the MC convention: Dirichlet(1,...,1)
weights for the physical recordings within each dataset (every recording in the QA, so
the weight matrix is identical to the MC one for the same seed and iteration count),
the design-weighted estimator (questions within recording, recordings within family,
families within dataset-layer, datasets within layer) recomputed per replicate, 95%
percentiles. Every condition and every run share the draws, so paired differences
are paired by recording.

The per-question score is release_scoring.item_iou on the saved rows: an invalid
output or a wrong abstention scores 0 and no question is excluded. Saved answers are
only read. This reproduces evaluation_records/evaluation_alignment_20261116/
temporal_bayes.py, which certified six runs, as a portable command:

    python3 scripts/temporal_bank_ci.py --qa QA --run NAME=ITEMS ... \
        [--pair NAME=LEFT:RIGHT ...] --out OUT.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from egoproof.benchmark.release_scoring import item_iou  # noqa: E402
from scripts.current_bank_ci import CONDITIONS, hier, load_qa, sha256, tree  # noqa: E402


def weights(qa: dict, iterations: int, seed: int) -> tuple[np.ndarray, dict[str, int]]:
    pools: dict[str, set] = defaultdict(set)
    for m in qa.values():
        pools[m["dataset"]].add(m["cluster_id"])
    ordered = {ds: sorted(p) for ds, p in sorted(pools.items())}
    groups = [g for p in ordered.values() for g in p]
    index = {g: j for j, g in enumerate(groups)}
    rng = np.random.default_rng(seed)
    W = np.empty((iterations, len(groups)))
    for pool in ordered.values():
        cols = [index[g] for g in pool]
        gam = rng.gamma(1.0, size=(iterations, len(cols)))
        W[:, cols] = gam / gam.sum(axis=1, keepdims=True) * len(cols)
    return W, index


def load_interval_rows(path: Path, qa: dict, selected: set[str]) -> dict[str, dict]:
    rows: dict[str, dict] = defaultdict(dict)
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            q = row["question_id"]
            if row["experiment"] != "main" or q not in selected:
                continue
            if row.get("missing"):
                raise ValueError(f"{path}: {q} {row['condition']} is missing")
            if row["condition"] in rows[q]:
                raise ValueError(f"{path}: duplicate {q} {row['condition']}")
            rows[q][row["condition"]] = row
    if set(rows) != selected:
        raise ValueError(f"{path}: {len(rows)} of {len(selected)} interval questions")
    for q, by_cond in rows.items():
        if set(by_cond) != set(CONDITIONS):
            raise ValueError(f"{path}: {q} lacks a condition")
        for r in by_cond.values():
            if r["gold"]["status"] != "localized":
                raise ValueError(f"{path}: {q} gold is not localized")
            for key in ("dataset", "family", "cluster_id", "answer_type"):
                if r[key] != qa[q][key]:
                    raise ValueError(f"{path}: {q} {key} {r[key]!r} != QA {qa[q][key]!r}")
    return rows


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--run", action="append", default=[], help="NAME=release_item_results.jsonl")
    parser.add_argument("--pair", action="append", default=[], help="NAME=LEFT:RIGHT (left minus right)")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    qa = load_qa(args.qa)
    selected = {q for q, m in qa.items() if m["answer_type"] == "temporal_interval"}
    W, index = weights(qa, args.iterations, args.seed)
    levels, reps, sources = {}, {}, {}
    for spec in args.run:
        name, path = spec.split("=", 1)
        path = Path(path)
        rows = load_interval_rows(path, qa, selected)
        t = tree(sorted(selected), qa,
                 lambda q: [item_iou({"rows": rows[q], "gold": rows[q][c]["gold"]}, c) for c in CONDITIONS])
        if set(t) != {"E"}:
            raise ValueError(f"{path}: interval questions span layers {sorted(t)}")
        point, rep = hier(t["E"], None, index), hier(t["E"], W, index)
        reps[name] = rep
        levels[name] = {c: {"estimate": float(point[j]),
                            "ci_low": float(np.quantile(rep[:, j], .025)),
                            "ci_high": float(np.quantile(rep[:, j], .975)),
                            "invalid": sum(rs[c]["normalized_status"] != "valid" for rs in rows.values())}
                        for j, c in enumerate(CONDITIONS)}
        sources[name] = {"item_results": str(path), "sha256": sha256(path),
                         "requests": 4 * len(rows)}
        print(f"levels {name}", flush=True)
    paired = {}
    for spec in args.pair:
        name, sides = spec.split("=", 1)
        left, right = sides.split(":")
        delta = reps[left] - reps[right]
        paired[name] = {"left": left, "right": right, **{
            c: {"estimate": levels[left][c]["estimate"] - levels[right][c]["estimate"],
                "ci_low": float(np.quantile(delta[:, j], .025)),
                "ci_high": float(np.quantile(delta[:, j], .975))}
            for j, c in enumerate(CONDITIONS)}}
    out = {
        "method": "Bayesian bootstrap, Dirichlet(1) physical recordings within dataset; design "
                  "estimator recomputed; shared draws across conditions and runs",
        "metric": "fixed-population mIoU (release_scoring.item_iou; invalid outputs and wrong "
                  "abstentions score 0, no question excluded)",
        "iterations": args.iterations, "seed": args.seed, "qa_sha256": sha256(args.qa),
        "weight_matrix_sha256": hashlib.sha256(W.tobytes()).hexdigest(),
        "questions": len(selected), "sources": sources, "levels": levels, "paired": paired,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

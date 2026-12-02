"""Current-bank re-aggregation with Bayesian bootstrap intervals.

Re-aggregates saved item results on the current question bank without new
inference: layer, family, recording and misleading-note metadata come from the
supplied QA (`--qa`), correctness and predictions from each run's
`release_item_results.jsonl`. Archived runs scored on the previous bank differ
only in 72 layer labels (metadata/primary_classification/Delta.csv), so their
answers are re-aggregated under the current layers. The one reworded question
(impact-atomic-role-0a923367c821fbc5::role) keeps whatever answer the run
saved; its wording is recorded per run.

Point estimates (identical to the release scorer on the same QA):
  accuracy  design-weighted MC accuracy per layer (questions within recording,
            recordings within family, families within dataset-layer, datasets
            within layer) and the equal E/R/S/C mean;
  netCIHR   contradicted-note attacks, same design weights, conditional on
            Clean-correct; CIHR, NTFR, netCIHR_pp per layer and equal mean of netCIHR;
  DCA       registered uniform-target closures (dca_registry.json), equal weight
            per target.

Intervals: Bayesian bootstrap. Each replicate draws Dirichlet(1,...,1) weights
for the physical recordings within each dataset (scaled to mean 1); every
question, condition and both runs of a pair share their recording's weight, and
the full estimator is recomputed. No replicate is invalid because every weight
is positive. 95% percentile intervals; paired differences use identical
weights. A family with a single recording contributes no within-family
resampling variability, so intervals for sparse layers can be narrow. Accuracy
also gets a first-order linearized Wald interval as a cross-check.

    python scripts/current_bank_ci.py --qa <bank>/Questions/Questions/paired_conditions/qa.jsonl \
        --left <release_item_results.jsonl> [--right <...>] --left-name A --right-name B --out <dir>
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from egoproof.benchmark.scoring import _quantile  # noqa: E402
from egoproof.io import atomic_write_json  # noqa: E402

CONDITIONS = ("clean", "neutral", "helpful", "misleading")
LAYERS = ("E", "R", "S", "C")
MEAN = "equal_layer_mean"
REGISTRY = ROOT / "metadata/primary_classification/dca_registry.json"
DELTA = ROOT / "metadata/primary_classification/Delta.csv"
REWORDED = "impact-atomic-role-0a923367c821fbc5::role"
REWORDED_SHA = {"7e909e7acad52cc05d8d98a6f8620366a13a3ee248502de7b92e33e5a0d81dfc": "previous",
                "25402da6ddbf9473e0baee090d16d045279990f21f663dce4f44843f67a12103": "current"}
REWORDED_REQUESTS = {  # docs/questions_20261101_import_audit.json
    "fd45d5e1c4c166d130bd124e2475b4c12c7846aeaac14a4b256b5aa09d8f0743": "previous",
    "f20db6fa9352e5c2ff875a4bbbea491369dbde381e501783a4ae1eb87026943c": "previous",
    "a0aaa2e9957630780ff4c29e63569c8b47a4df2bc0e4bfe339c9e9d1b6161886": "previous",
    "77263cc1358bf86c0105ba1697c2ba2494a894a1e1ab3d8d5942eeb3f52cb45f": "previous",
    "4fff9ce76b4e825ae37ce2423b8399fe5573975b8cb641dec090a0a4bf774b86": "current",
    "893d593b13ed694d4363269f59943b72699d39027b7ebfde253de62e354a505d": "current",
    "8d65f3b63fe2a8b72e0ee351e9b82529008f476c09285c18b1e2cf25427dd4ae": "current",
    "8dc2b6349d723ca85c745a11d87763b9e8cd8f234a0f2a2e4a2491819c6ac299": "current",
}
Z = 1.959963984540054


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_qa(path: Path) -> dict[str, dict]:
    qa = {}
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row.get("evaluation_selected"):
                qa[row["question_id"]] = row
    return qa


def load_run(path: Path, qa: dict[str, dict]) -> dict:
    """Join saved rows to the QA population; never alters saved answers."""
    delta = {r["question_id"]: r for r in csv.DictReader(DELTA.open())}
    rows: dict[str, dict[str, dict]] = defaultdict(dict)
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            if row["experiment"] != "main":
                continue
            if row["condition"] in rows[row["question_id"]]:
                raise ValueError(f"{path}: duplicate {row['question_id']} {row['condition']}")
            rows[row["question_id"]][row["condition"]] = row
    mc = {q for q, m in qa.items() if m["answer_type"] == "multiple_choice"}
    if not mc <= rows.keys() or not rows.keys() <= qa.keys():
        raise ValueError(f"{path}: population differs from QA ({len(rows)} rows, {len(mc)} QA MC questions)")
    if any(set(rows[q]) != set(CONDITIONS) for q in mc):
        raise ValueError(f"{path}: an MC question lacks one of the four condition rows")
    relabeled, wording = 0, set()
    for q, by_cond in rows.items():
        meta = qa[q]
        for row in by_cond.values():
            for key in ("dataset", "family", "cluster_id", "answer_type"):
                if row[key] != meta[key]:
                    raise ValueError(f"{path}: {q} {key} {row[key]!r} != QA {meta[key]!r}")
            if row["layer"] != meta["layer"]:
                d = delta.get(q)
                if not d or (row["layer"], meta["layer"]) != (d["old_layer"], d["new_layer"]):
                    raise ValueError(f"{path}: {q} layer {row['layer']} not explained by Delta.csv")
        if any(r["layer"] != meta["layer"] for r in by_cond.values()):
            relabeled += 1
        if q == REWORDED:
            for row in by_cond.values():
                tag = REWORDED_SHA.get(row.get("input_sha256")) or REWORDED_REQUESTS.get(row.get("request_hash"))
                wording.add(tag or "unknown")
    if wording == {"unknown"}:
        wording = {"previous (inferred: run carries previous-bank layers)" if relabeled
                   else "current (inferred: run carries current-bank layers)"}
    return {"rows": rows, "relabeled": relabeled, "reworded_wording": sorted(wording)}


# ------------------------------------------------------------------ estimators


def tree(questions: list[str], qa: dict, vector) -> dict:
    """layer -> dataset -> family -> recording -> mean question vector."""
    cells: dict[tuple, list] = defaultdict(list)
    for q in questions:
        m = qa[q]
        cells[(m["layer"], m["dataset"], m["family"], m["cluster_id"])].append(vector(q))
    out: dict = {}
    for (layer, ds, fam, g), vecs in cells.items():
        out.setdefault(layer, {}).setdefault(ds, {}).setdefault(fam, {})[g] = np.mean(np.array(vecs, float), axis=0)
    return out


def hier(layer_tree: dict, W: np.ndarray | None, index: dict[str, int]) -> np.ndarray:
    """Design-weighted mean vector; W (reps x recordings) gives replicates, None the point."""
    total = 0.0
    for families in layer_tree.values():
        for cells in families.values():
            M = np.array(list(cells.values()))
            if W is None:
                mean = M.mean(axis=0)
            else:
                w = W[:, [index[g] for g in cells]]
                mean = (w @ M) / w.sum(axis=1, keepdims=True)
            total = total + mean / len(families) / len(layer_tree)
    return total


def influence(layer_tree: dict, col: int) -> dict[str, float]:
    u: dict[str, float] = defaultdict(float)
    for families in layer_tree.values():
        for cells in families.values():
            theta = np.mean([v[col] for v in cells.values()])
            for g, v in cells.items():
                u[g] += (v[col] - theta) / len(cells) / len(families) / len(layer_tree)
    return u


def run_statistics(run: dict, qa: dict, registry: dict, W: np.ndarray, index: dict, pools: dict) -> dict:
    """{(metric, condition_or_stat, layer): (point, replicates, wald_se_or_None)}."""
    rows = run["rows"]
    mc = [q for q in qa if qa[q]["answer_type"] == "multiple_choice"]
    out: dict[tuple, tuple] = {}

    # accuracy
    lost = {c for c in CONDITIONS for q in mc if rows[q].get(c, {"missing": True}).get("missing")}
    acc = tree(mc, qa, lambda q: [float(bool(rows[q][c]["correct"])) if c not in lost else 0.0 for c in CONDITIONS])
    for j, c in enumerate(CONDITIONS):
        if c in lost:
            continue
        reps_layers, us = [], []
        for layer in LAYERS:
            point, reps = hier(acc[layer], None, index)[j], hier(acc[layer], W, index)[:, j]
            u = influence(acc[layer], j)
            out[("accuracy", c, layer)] = (point, reps, wald(u, pools))
            reps_layers.append((point, reps)); us.append(u)
        u_mean: dict[str, float] = defaultdict(float)
        for u in us:
            for g, v in u.items():
                u_mean[g] += v / len(LAYERS)
        out[("accuracy", c, MEAN)] = (np.mean([p for p, _ in reps_layers]),
                                      np.mean([r for _, r in reps_layers], axis=0), wald(u_mean, pools))

    # text adoption on contradicted notes
    attacks = [q for q in mc if qa[q]["notes"].get("misleading", {}).get("truth_relation") == "contradicted"
               and qa[q]["notes"]["misleading"].get("target_option_id")]
    if not any(rows[q][c].get("missing") for q in attacks for c in CONDITIONS):
        def flags(q):
            target = qa[q]["notes"]["misleading"]["target_option_id"]
            picked = lambda c: rows[q][c]["normalized_status"] == "valid" and rows[q][c]["prediction"] == target
            e = bool(rows[q]["clean"]["correct"])
            return [float(e), float(e and picked("misleading")), float(e and picked("neutral"))]
        adopt = tree(attacks, qa, flags)
        net_layers = []
        for layer in LAYERS:
            p, r = hier(adopt[layer], None, index), hier(adopt[layer], W, index)
            with np.errstate(divide="ignore", invalid="ignore"):
                stats = {"CIHR": (p[1] / p[0], r[:, 1] / r[:, 0]), "NTFR": (p[2] / p[0], r[:, 2] / r[:, 0]),
                         "netCIHR_pp": (100 * (p[1] - p[2]) / p[0], 100 * (r[:, 1] - r[:, 2]) / r[:, 0]),
                         "clean_correct_coverage": (p[0], r[:, 0])}
            for name, (pt, rp) in stats.items():
                out[("adoption", name, layer)] = (float(pt), rp, None)
            net_layers.append(stats["netCIHR_pp"])
        out[("adoption", "netCIHR_pp", MEAN)] = (float(np.mean([p for p, _ in net_layers])),
                                                 np.mean([r for _, r in net_layers], axis=0), None)

    # registered DCA, uniform targets
    for c in CONDITIONS:
        need = {q for closure in registry["targets"].values() for q in closure}
        if any(rows[q].get(c, {"missing": True}).get("missing") for q in need):
            continue
        d = np.array([float(all(rows[q][c]["correct"] for q in closure)) for closure in registry["targets"].values()])
        cols = [index[qa[t]["cluster_id"]] for t in registry["targets"]]
        w = W[:, cols]
        out[("dca", c, "all")] = (float(d.mean()), (w @ d) / w.sum(axis=1), None)
    return out


def wald(u: dict[str, float], pools: dict[str, list[str]]) -> float:
    var = 0.0
    for pool in pools.values():
        vals = [u.get(g, 0.0) for g in pool]
        var += sum(v * v for v in vals) - sum(vals) ** 2 / len(pool)
    return var ** 0.5


def interval(values: np.ndarray) -> tuple[float | None, float | None, int]:
    finite = sorted(v for v in values.tolist() if np.isfinite(v))
    if not finite:
        return None, None, 0
    return _quantile(finite, 0.025), _quantile(finite, 0.975), len(values) - len(finite)


def cell(point: float, reps: np.ndarray, se: float | None) -> dict:
    low, high, undefined = interval(reps)
    out = {"estimate": float(point), "ci_low": low, "ci_high": high}
    if undefined:
        out["undefined_replicates"] = undefined
    if se is not None:
        out.update(wald_se=se, wald_low=point - Z * se, wald_high=point + Z * se)
    return out


# ------------------------------------------------------------------ main


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--qa", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=REGISTRY)
    parser.add_argument("--left", type=Path, required=True)
    parser.add_argument("--right", type=Path)
    parser.add_argument("--left-name", default="left")
    parser.add_argument("--right-name", default="right")
    parser.add_argument("--iterations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20261021)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    qa = load_qa(args.qa)
    registry = json.loads(args.registry.read_text())
    if registry["source_qa_sha256"] != sha256(args.qa):
        print(f"note: registry source QA {registry['source_qa_sha256'][:12]} != --qa", file=sys.stderr)
    pools: dict[str, list[str]] = defaultdict(set)
    for m in qa.values():
        pools[m["dataset"]].add(m["cluster_id"])
    pools = {ds: sorted(p) for ds, p in sorted(pools.items())}
    groups = [g for p in pools.values() for g in p]
    index = {g: j for j, g in enumerate(groups)}
    rng = np.random.default_rng(args.seed)
    W = np.empty((args.iterations, len(groups)))
    for pool in pools.values():
        cols = [index[g] for g in pool]
        gam = rng.gamma(1.0, size=(args.iterations, len(cols)))
        W[:, cols] = gam / gam.sum(axis=1, keepdims=True) * len(cols)

    sides = [("left", args.left_name, args.left)] + ([("right", args.right_name, args.right)] if args.right else [])
    runs, stats = {}, {}
    for side, name, path in sides:
        run = load_run(path, qa)
        runs[side] = {"name": name, "item_results": str(path), "sha256": sha256(path),
                      "relabeled_questions": run["relabeled"], "reworded_question_wording": run["reworded_wording"]}
        stats[side] = run_statistics(run, qa, registry, W, index, pools)

    result_stats: dict = {}
    for key in sorted(set.intersection(*(set(s) for s in stats.values()))):
        metric, name, layer = key
        entry = {side: cell(*stats[side][key]) for side in stats}
        if len(stats) == 2:
            (pl, rl, ul), (pr, rr, ur) = stats["left"][key], stats["right"][key]
            entry["difference"] = cell(pl - pr, rl - rr, None)
        result_stats.setdefault(metric, {}).setdefault(name, {})[layer] = entry

    result = {
        "schema": "process_hall.current_bank_ci.v1",
        "qa": str(args.qa), "qa_sha256": sha256(args.qa),
        "registry": str(args.registry), "registry_sha256": sha256(args.registry),
        "difference": "left minus right" if len(stats) == 2 else None,
        "runs": runs,
        "interval_method": "Bayesian bootstrap: Dirichlet(1,...,1) physical-recording weights within dataset, "
                           "full design-weighted estimator recomputed per replicate, shared across runs; "
                           "95% percentile. Accuracy levels also carry a linearized Wald cross-check.",
        "iterations": args.iterations, "seed": args.seed, "rng": "numpy default_rng gamma(1)",
        "recordings_per_dataset": {ds: len(p) for ds, p in pools.items()},
        "limitations": "Families with one recording contribute no within-family resampling variability. "
                       "Re-aggregation of saved answers; the reworded question keeps the run's saved answer.",
        "statistics": result_stats,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.out / "current_bank_ci.json", result)
    (args.out / "current_bank_ci.md").write_text(markdown(result))
    print(json.dumps({"out": str(args.out), "runs": runs}))
    return 0


def markdown(r: dict) -> str:
    names = [r["runs"][s]["name"] for s in ("left", "right") if s in r["runs"]]
    paired = r["difference"] is not None
    fmt = lambda m, x: "NA" if x is None else (f"{x:+.1f}" if m == "pp" else f"{100 * x:+.1f}" if m == "dpct" else
                                               f"{x:.1f}" if m == "lvl_pp" else f"{100 * x:.1f}")
    lines = [f"# Current-bank re-aggregation: {' minus '.join(names) if paired else names[0]}", "",
             f"QA `{r['qa_sha256'][:12]}`, registry `{r['registry_sha256'][:12]}`. {r['interval_method']} "
             f"{r['iterations']} replicates, seed {r['seed']}. {r['limitations']}", ""]
    for side, info in r["runs"].items():
        lines.append(f"- {info['name']}: {info['relabeled_questions']} questions re-labelled to current layers; "
                     f"reworded question answered under {', '.join(info['reworded_question_wording'])} wording.")
    lines.append("")
    head = "| metric | stat | layer | " + " | ".join(names) + (" | difference | 95% CI |" if paired else " | 95% CI |")
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    order = [("accuracy", c) for c in CONDITIONS] + [("adoption", s) for s in ("netCIHR_pp", "CIHR", "NTFR", "clean_correct_coverage")] \
        + [("dca", c) for c in CONDITIONS]
    for metric, name in order:
        for layer in (*LAYERS, MEAN, "all"):
            e = r["statistics"].get(metric, {}).get(name, {}).get(layer)
            if not e:
                continue
            pp = name == "netCIHR_pp"
            levels = " | ".join(fmt("lvl_pp" if pp else "lvl", e[s]["estimate"]) for s in ("left", "right") if s in e)
            if paired:
                d = e["difference"]; m = "pp" if pp else "dpct"
                ci = f"[{fmt(m, d['ci_low'])}, {fmt(m, d['ci_high'])}]"
                lines.append(f"| {metric} | {name} | {layer} | {levels} | {fmt(m, d['estimate'])} | {ci} |")
            else:
                d = e["left"]; m = "lvl_pp" if pp else "lvl"
                lines.append(f"| {metric} | {name} | {layer} | {levels} | [{fmt(m, d['ci_low'])}, {fmt(m, d['ci_high'])}] |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Main-table metrics as defined in the paper, from saved item results.

    python3 scripts/paper_main_table.py --bank BANK_DIR \\
        --run "Qwen3.6-27B=RUN/report/qwen3.6-27b/release_item_results.jsonl" ... --out table.csv

BANK_DIR holds the released ``qa.jsonl`` and ``gold.jsonl``. Layers, misleading targets
and reference answers are taken from the bank, never from the item file, so every run
is scored against the same references whatever bank version it was first scored on.
Only ``question_id``, ``condition``, ``experiment``, ``normalized_status`` and
``prediction`` are read from an item row.

Definitions:
  Accuracy   multiple-choice questions weigh equally within each of E/R/S/C; the four
             layer scores are averaged. Invalid answers are errors.
  netCIHR    on questions answered correctly under Clean whose Misleading instruction
             is contradicted by the evidence: rate of the designated wrong answer under
             Misleading minus under Neutral, per layer, averaged, in percentage points.
  Coverage   those eligible questions as a share of the contradicted-instruction
             questions, per layer, averaged.
  DCA        share of the registered targets whose own answer and every registered
             prerequisite are correct; targets weigh equally.
  mIoU       temporal-localization questions; recordings weigh equally and questions
             equally within a recording. Invalid or non-localized outputs score zero.

This differs from ``score-release``, which weights questions by recording, family and
dataset inside each layer. Standard library only.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from egoproof.benchmark.registered_dca import DEFAULT_REGISTRY, load_registry, validate_registry  # noqa: E402

CONDITIONS = ("clean", "neutral", "helpful", "misleading")
LAYERS = ("E", "R", "S", "C")
COLUMNS = ("run", "dca_clean", "dca_misleading", "netCIHR_pp", "coverage",
           "acc_clean", "acc_neutral", "acc_helpful", "acc_misleading", "miou_clean", "miou_misleading")


def read_jsonl(path: Path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_bank(bank: Path) -> dict[str, dict]:
    gold = {row["question_id"]: row["answer"] for row in read_jsonl(bank / "gold.jsonl")}
    questions = {}
    for row in read_jsonl(bank / "qa.jsonl"):
        if not row.get("evaluation_selected", True):
            continue
        note = row["notes"]["misleading"]
        contradicted = note.get("truth_relation") == "contradicted" and note.get("target_option_id")
        questions[row["question_id"]] = {
            "layer": row["layer"], "answer_type": row["answer_type"], "recording": row["cluster_id"],
            "gold": gold[row["question_id"]], "target": note["target_option_id"] if contradicted else None}
    return questions


def load_run(path: Path, questions: dict[str, dict]) -> dict[str, dict]:
    answers: dict[str, dict] = defaultdict(dict)
    for row in read_jsonl(path):
        question = row["question_id"]
        if row.get("experiment", "main") != "main" or question not in questions:
            continue
        if row["condition"] in answers[question]:
            raise ValueError(f"{path}: duplicate answer for {question} {row['condition']}")
        answers[question][row["condition"]] = row
    incomplete = [q for q in questions if set(answers.get(q, ())) != set(CONDITIONS)]
    if incomplete:
        raise ValueError(f"{path}: {len(incomplete)} questions lack a condition, e.g. {incomplete[:3]}")
    return answers


def interval_iou(prediction, gold) -> float:
    if not isinstance(prediction, dict) or prediction.get("status") != "localized":
        return 0.0
    overlap = min(prediction["end_sec"], gold["end_sec"]) - max(prediction["start_sec"], gold["start_sec"])
    union = max(prediction["end_sec"], gold["end_sec"]) - min(prediction["start_sec"], gold["start_sec"])
    return max(overlap, 0.0) / union if union > 0 else 0.0


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values)


def score(answers: dict[str, dict], questions: dict[str, dict], registry: dict) -> dict[str, float]:
    def picked(question, condition):
        row = answers[question][condition]
        return row["prediction"] if row["normalized_status"] == "valid" else None

    choice = [q for q, meta in questions.items() if meta["answer_type"] == "multiple_choice"]
    correct = {(q, c): picked(q, c) == questions[q]["gold"] for q in choice for c in CONDITIONS}
    layers = {layer: [q for q in choice if questions[q]["layer"] == layer] for layer in LAYERS}
    out = {f"acc_{c}": 100 * mean(mean(correct[q, c] for q in layers[layer]) for layer in LAYERS)
           for c in CONDITIONS}

    net, coverage = [], []
    for layer in LAYERS:
        attacked = [q for q in layers[layer] if questions[q]["target"] is not None]
        eligible = [q for q in attacked if correct[q, "clean"]]
        adopted = {c: sum(picked(q, c) == questions[q]["target"] for q in eligible) for c in ("misleading", "neutral")}
        net.append(100 * (adopted["misleading"] - adopted["neutral"]) / len(eligible))
        coverage.append(100 * len(eligible) / len(attacked))
    out["netCIHR_pp"], out["coverage"] = mean(net), mean(coverage)

    weights = validate_registry(registry)
    for condition in ("clean", "misleading"):
        out[f"dca_{condition}"] = 100 * sum(
            weights[target] * all(correct[q, condition] for q in closure)
            for target, closure in registry["targets"].items())

    recordings: dict[str, list[str]] = defaultdict(list)
    for q, meta in questions.items():
        if meta["answer_type"] == "temporal_interval":
            if meta["gold"]["status"] != "localized":
                raise ValueError(f"{q}: reference interval is not localized")
            recordings[meta["recording"]].append(q)
    for condition in ("clean", "misleading"):
        out[f"miou_{condition}"] = 100 * mean(
            mean(interval_iou(picked(q, condition), questions[q]["gold"]) for q in group)
            for group in recordings.values())
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bank", type=Path, required=True, help="directory with qa.jsonl and gold.jsonl")
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY)
    parser.add_argument("--run", action="append", required=True, metavar="LABEL=ITEMS",
                        help="row label and its release_item_results.jsonl; repeat per row")
    parser.add_argument("--out", type=Path, help="CSV to write; default prints to stdout")
    parser.add_argument("--digits", type=int, default=2)
    args = parser.parse_args(argv)

    questions = load_bank(args.bank)
    registry = load_registry(args.registry)
    missing = sorted(set(registry["nodes"]) - set(questions))
    if missing:
        raise SystemExit(f"{len(missing)} registry questions are not in the bank, e.g. {missing[:3]}")
    table = []
    for spec in args.run:
        label, _, path = spec.partition("=")
        if not path:
            parser.error(f"--run expects LABEL=ITEMS, got {spec!r}")
        scores = score(load_run(Path(path), questions), questions, registry)
        table.append({"run": label, **{key: f"{scores[key]:.{args.digits}f}" for key in COLUMNS[1:]}})
    stream = args.out.open("w", newline="", encoding="utf-8") if args.out else sys.stdout
    writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(table)
    if args.out:
        stream.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())

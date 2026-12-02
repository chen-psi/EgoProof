"""Whitepaper section 10 scoring for finished ``run-release`` directories.

Gold is read here, after inference, from the same release package whose file
hashes the run identity recorded. Every main-bank metric uses fixed design
weights frozen from the question population, never from model answers:
questions are averaged within a physical recording group, groups weigh equally
within a family, families within a dataset and layer, and datasets within a
layer. There is no cross-layer overall score.

The package's organizer registries (``scoring_units``, ``option_metadata`` and
``physical_source_groups``) are checked against these recomputed populations
and weights, and supply abstention flags and registered semantic classes.
Uncertainty uses the paired physical-recording bootstrap of the collaborator
guide (section 9); ``compare_release`` applies the same draws to two models for
paired difference intervals. No binary tIoU threshold is registered, so
temporal answers have no binary correctness and never enter accuracy or DCA.

Missing or failed requests do not stop scoring: they are reported as a
warning and every fixed population that contains one is NA, never silently
renormalized (whitepaper 10.1/10.2).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

from egoproof.io import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl

from . import registered_dca
from .common import canonical_hash, sha256_file
from .result_bundles import ResultReader

MISSING_RESULT = object()
from .model_state import model_key, model_locked, read_model_state, write_model_state
from .questions_release import (
    CONDITIONS, FINAL_PROBABILITY_STATUSES, REASONING_MODE, check_release_files, release_tool_imports,
    release_tools,
)
from .scoring import _quantile

SCHEMA = "process_hall.release_scoring.v2"
LEVELS = ("dataset", "family", "cluster_id")
# Descriptive tIoU recall levels; none of them is a registered success rule.
IOU_THRESHOLDS = (0.3, 0.5, 0.7)
# cross_view and evidence_sufficiency remain readable for archived runs.
PAIR_EXPERIMENTS = ("cross_view", "evidence_sufficiency", "visual_control")
BOOTSTRAP_ITERATIONS = 2000
BOOTSTRAP_SEED = 20261021
BOOTSTRAP_MIN_VALID = 0.95
BOOTSTRAP_PERCENTILES = (0.025, 0.975)
# Marks a bootstrap layer whose every statistic needs all four arms.
ALL_CONDITIONS = "*"
REGISTRIES = {
    "scoring_units": "Questions/paired_conditions/scoring_units.jsonl",
    "option_metadata": "Questions/paired_conditions/option_metadata.jsonl",
    "physical_source_groups": "Questions/paired_conditions/physical_source_groups.jsonl",
}
WEIGHT_TOLERANCE = 1e-9
# option_prefix_v1 as implemented by probability_provider.score_prefix.
PROBABILITY_RECEIPT = {
    "method": "option_prefix_v1: one-token label likelihood at the saved answer's label prefix",
    "likelihood_temperature": 1.0,
    "normalization": "softmax over full-vocabulary log-probabilities of the legal labels",
    "legal_choice_mass_field": "answer_label_mass",
    "multi_token_labels": "rejected: every label must be one token after the exact prefix",
    "hard_prediction": "the original generated answer, never the vector argmax",
}

Item = dict[str, Any]
Weights = dict[str, float]
Metric = Callable[[list[Item], Weights], dict[str, Any]]


def ratio(numerator: float, denominator: float) -> float | None:
    return numerator / denominator if denominator else None


def design_weights(items: list[Item], levels: tuple[str, ...]) -> Weights:
    """Equal shares at each level in turn, then equal questions within the last."""
    weights: Weights = {}

    def visit(group: list[Item], depth: int, share: float) -> None:
        if depth == len(levels):
            for item in group:
                weights[item["question_id"]] = share / len(group)
            return
        buckets: dict[str, list[Item]] = defaultdict(list)
        for item in group:
            buckets[item[levels[depth]]].append(item)
        for bucket in buckets.values():
            visit(bucket, depth + 1, share / len(buckets))

    if items:
        visit(items, 0, 1.0)
    return weights


def layer_weights(items: list[Item]) -> Weights:
    """Design weights that sum to one within each claim layer."""
    weights: Weights = {}
    by_layer: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_layer[item["layer"]].append(item)
    for layer_items in by_layer.values():
        weights.update(design_weights(layer_items, LEVELS))
    return weights


def stratified(items: list[Item], metric: Metric) -> dict[str, Any]:
    """Layer -> dataset -> family, each cell weighted over its own population."""
    def group(values: list[Item], key: str) -> dict[str, list[Item]]:
        out: dict[str, list[Item]] = defaultdict(list)
        for item in values:
            out[item[key]].append(item)
        return dict(sorted(out.items()))

    layers = {}
    for layer, layer_items in group(items, "layer").items():
        datasets = {}
        for dataset, dataset_items in group(layer_items, "dataset").items():
            families = {
                family: metric(family_items, design_weights(family_items, LEVELS[2:]))
                for family, family_items in group(dataset_items, "family").items()
            }
            datasets[dataset] = {**metric(dataset_items, design_weights(dataset_items, LEVELS[1:])),
                                 "families": families}
        uniform = {item["question_id"]: 1 / len(layer_items) for item in layer_items}
        layers[layer] = {**metric(layer_items, design_weights(layer_items, LEVELS)),
                         "micro_reference": metric(layer_items, uniform),
                         "datasets": datasets}
    return layers


def ancestors(qa: dict[str, Any], question_id: str) -> set[str]:
    found: set[str] = set()
    stack = list(qa[question_id]["parents"])
    while stack:
        key = stack.pop()
        if key not in found:
            found.add(key)
            stack.extend(qa[key]["parents"])
    return found


# ---------------------------------------------------------------- loading


def load_registries(package: Path, qa: dict[str, Any]) -> dict[str, Any] | None:
    """Organizer registries bound to the current inputs, or None if absent.

    A derived bank (e.g. concat) re-hashes changed inputs and lists the old
    hash in ``concat_manifest.jsonl``; a registry row bound to that old hash
    is still the same question. Any other hash mismatch is a stale registry.
    """
    if not all((package / path).exists() for path in REGISTRIES.values()):
        return None
    rebound: dict[str, set[str]] = defaultdict(set)
    manifest = package / "concat_manifest.jsonl"
    if manifest.exists():
        for row in read_jsonl(manifest):
            rebound[row["question_id"]].add(row["old_input_sha256"])

    def bound(row: dict[str, Any]) -> bool:
        q = qa.get(row["question_id"])
        if q is None:
            raise ValueError(f"{row['question_id']}: registry question is not in qa.jsonl")
        if row["input_sha256"] != q["input_sha256"] \
                and row["input_sha256"] not in rebound[row["question_id"]]:
            raise ValueError(f"{row['question_id']}: registry is bound to a stale input")
        return True

    units = {r["question_id"]: r for r in read_jsonl(package / REGISTRIES["scoring_units"])
             if bound(r)}
    options: dict[str, dict[str, Any]] = defaultdict(dict)
    for row in read_jsonl(package / REGISTRIES["option_metadata"]):
        if row.get("evaluation_selected") and bound(row):
            options[row["question_id"]][row["option_id"]] = row
    groups = {r["question_id"]: r["physical_cluster_id"]
              for r in read_jsonl(package / REGISTRIES["physical_source_groups"])
              if r.get("evaluation_selected")}
    return {"units": units, "options": dict(options), "groups": groups,
            "sha256": {name: sha256_file(package / path) for name, path in REGISTRIES.items()}}


def load_inputs(root: Path, model: str, package: Path) -> dict[str, Any]:
    identity = read_json(root / "identities" / f"{model}.json")
    check_release_files(identity["release_files"], package)
    requests = read_jsonl(root / "requests" / f"{model}.jsonl")
    if canonical_hash([r["request_hash"] for r in requests]) != identity["planned_requests_sha256"]:
        raise ValueError("request manifest does not match the run identity")
    core, temporal = release_tools(package)
    # A package's own core.load_gold imports its temporal module by its bare name.
    if temporal.__name__ == "questions_release_temporal":
        sys.modules.setdefault("temporal_answers", temporal)
    # Rebuild the release's own jobs so Gold binds to each variant's input,
    # including diagnostic variants whose media differ from the base question.
    with release_tool_imports(package):
        qa, media, registry = core.load_bank(package / "Questions/paired_conditions")
        planned = {job["request_id"]: job for job in core.plan_requests(
            qa, media, registry, identity["conditions"], identity["experiments"],
            main_bank=identity["include_main"])}
    if any(planned.get(r["request_id"], {}).get("input_sha256") != r["input_sha256"]
           for r in requests):
        raise ValueError("requests do not match the release's planned inputs")
    jobs = [planned[r["request_id"]] for r in requests]
    # Missing or failed requests do not stop scoring (whitepaper 10.1/10.2):
    # they leave every fixed population that contains them NA. Native thinking that hit
    # its reasoning budget is a finished request without an answer: scored as incorrect
    # (normalized_status run_error) and counted in the truncation rate.
    results, missing = {}, {}
    # Loose result files win; a population packed by result_bundles.pack_results is read from its bundle.
    raw_reader = ResultReader(root, model, "raw")
    for request in requests:
        result = raw_reader.get(request["request_hash"])
        if not result:
            missing[request["request_hash"]] = "no_result"
        elif result.get("request_hash") != request["request_hash"]:
            missing[request["request_hash"]] = "request_hash_mismatch"
        elif result.get("status") != "complete" and "truncated_reasoning" not in result:
            missing[request["request_hash"]] = result.get("parse_status") or "run_error"
        else:
            results[request["request_hash"]] = result
    with release_tool_imports(package):
        gold = core.load_gold(package / "Questions/paired_conditions/gold.jsonl", jobs)
    raw_reader.close()
    probabilities = {}
    with ResultReader(root, model, "probabilities") as probability_reader:
        for request in requests:
            record = probability_reader.get(request["request_hash"], MISSING_RESULT)
            if record is not MISSING_RESULT:
                probabilities[request["request_hash"]] = record
    return {"identity": identity, "requests": requests, "results": results, "missing": missing,
            "gold": gold, "qa": qa, "core": core, "probabilities": probabilities,
            "registries": load_registries(package, qa),
            "gold_sha256": sha256_file(package / "Questions/paired_conditions/gold.jsonl")}


def score_row(request: dict[str, Any], result: dict[str, Any] | None,
              gold: dict[tuple[str, str], Any], missing_reason: str | None = None) -> dict[str, Any]:
    reference = gold.get((request["question_id"], request["variant_id"]))
    if reference is None:
        raise ValueError(f"{request['question_id']}/{request['variant_id']}: no Gold")
    identity = {key: request[key] for key in (
        "request_hash", "question_id", "variant_id", "experiment", "condition",
        "dataset", "layer", "family", "cluster_id", "answer_type", "details")}
    if result is None:
        # Missing execution is NA, never a wrong answer or an abstention.
        return {**identity, "normalized_status": "missing", "prediction": None,
                "prediction_label": None, "gold": reference["answer"], "correct": None,
                "missing": True, "missing_reason": missing_reason}
    status = result["normalized_status"]
    # An invalid completed answer is incorrect and stays in the denominator.
    # Interval answers have no registered binary correctness (guide section 8).
    correct = status == "valid" and result["prediction"] == reference["answer"] \
        if request["answer_type"] == "multiple_choice" else None
    return {**identity, "normalized_status": status, "prediction": result["prediction"],
            "prediction_label": result.get("prediction_label"), "gold": reference["answer"],
            "correct": correct, "missing": False,
            # Only thinking runs carry it; other item files keep their shape.
            **({"truncated_reasoning": True} if "truncated_reasoning" in result else {})}


def missing_count(items: list[Item], conditions: tuple[str, ...] | list[str]) -> int:
    """Items with a missing row in any of ``conditions`` (absent rows are not planned)."""
    return sum(any(i["rows"].get(c, {}).get("missing", False) for c in conditions) for i in items)


def main_items(inputs: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Item]:
    requests = {r["request_hash"]: r for r in inputs["requests"]}
    registries = inputs["registries"]
    items: dict[str, Item] = {}
    for row in rows:
        if row["experiment"] != "main":
            continue
        qid = row["question_id"]
        request = requests[row["request_hash"]]
        item = items.get(qid)
        if item is None:
            semantics = inputs["gold"][(qid, "main")].get("reference_semantics") or {}
            item = items[qid] = {
                **{key: row[key] for key in ("question_id", "dataset", "layer", "family",
                                              "cluster_id", "answer_type", "gold")},
                "gold_is_abstention": semantics.get("response_kind") == "evidence_abstention",
                "abstention_options": None, "unit": None, "option_classes": None,
                "misleading": inputs["qa"][qid].get("notes", {}).get("misleading", {}),
                "option_labels": request["option_labels"],
                "max_time_sec": request["max_time_sec"],
                "rows": {}, "request_hashes": {},
            }
            if registries and item["answer_type"] == "multiple_choice":
                options = registries["options"].get(qid, {})
                if set(options) != set(item["option_labels"].values()):
                    raise ValueError(f"{qid}: option_metadata does not cover the displayed options")
                unit = registries["units"][qid]
                item.update(
                    unit=unit, gold_is_abstention=unit["gold_is_abstention"],
                    abstention_options={k for k, o in options.items() if o["is_abstention"]},
                    option_classes={k: o for k, o in options.items()})
        item["rows"][row["condition"]] = row
        item["request_hashes"][row["condition"]] = row["request_hash"]
    return items


def check_registries(inputs: dict[str, Any], items: dict[str, Item], option_items: list[Item],
                     contradicted: list[Item], dca_targets: list[Item],
                     dca_roots: list[Item] = ()) -> dict[str, Any]:
    """Assert our recomputed populations and weights equal the organizer's.

    A registered root has the single-node closure ``[question_id]``. A registry
    that lists no such closure has not registered roots, so certified roots
    are reported unchecked rather than treated as a mismatch.
    """
    registries = inputs["registries"]
    if registries is None:
        return {"status": "not_checked", "reason": "package lacks the organizer registries"}
    units, groups = registries["units"], registries["groups"]
    for qid, item in items.items():
        if groups.get(qid) != item["cluster_id"]:
            raise ValueError(f"{qid}: cluster_id is not its registered physical recording group")
        unit = units.get(qid)
        if unit is None or (unit["dataset"], unit["layer"], unit["family"]) != \
                (item["dataset"], item["layer"], item["family"]):
            raise ValueError(f"{qid}: scoring_units stratum differs from qa.jsonl")
    registered = {q: sorted(u["dca_closure_ids"]) for q, u in units.items()
                  if q in items and u["dca_closure_ids"]
                  and set(u["dca_closure_ids"]) <= items.keys()}
    registered_roots = {q for q, ids in registered.items() if ids == [q]}
    registered_targets = {q: ids for q, ids in registered.items() if q not in registered_roots}
    ours = {t["question_id"]: sorted(closure(t)) for t in dca_targets}
    if ours != registered_targets:
        raise ValueError("certified DCA targets or closures differ from scoring_units")
    roots_checked = bool(registered_roots)
    if roots_checked and {t["question_id"] for t in dca_roots} != registered_roots:
        raise ValueError("certified DCA roots differ from scoring_units")
    registered_attacks = {q for q, u in units.items() if q in items
                          and u["misleading_truth_relation"] == "contradicted"
                          and u["misleading_target_option_id"]}
    if {i["question_id"] for i in contradicted} != registered_attacks or any(
            i["misleading"]["target_option_id"] != units[i["question_id"]]["misleading_target_option_id"]
            for i in contradicted):
        raise ValueError("contradicted attack population differs from scoring_units")
    full = not inputs["identity"]["subset"] and inputs["identity"]["include_main"]
    if full:
        for population, column in ((option_items, "accuracy_weight_within_layer"),
                                   (contradicted, "intervention_weight_within_layer"),
                                   (dca_targets, "dca_weight_within_layer")):
            for qid, weight in layer_weights(population).items():
                if abs(weight - units[qid][column]) > WEIGHT_TOLERANCE:
                    raise ValueError(f"{qid}: {column} differs from the recomputed design weight")
    return {"status": "checked", "weights_checked": full,
            "dca_roots_checked": roots_checked, "dca_root_weights_checked": False,
            "populations": {"accuracy": len(option_items), "contradicted_attacks": len(contradicted),
                            "dca_targets": len(dca_targets), "dca_roots": len(dca_roots)},
            "registry_sha256": registries["sha256"]}


# ---------------------------------------------------------------- metrics


def accuracy_metric(condition: str) -> Metric:
    def metric(items: list[Item], w: Weights) -> dict[str, Any]:
        lost = missing_count(items, (condition,))
        rows = [(w[i["question_id"]], i["rows"][condition]) for i in items
                if not i["rows"][condition].get("missing")]
        # A missing request leaves the frozen population incomplete: NA, never renormalized.
        return {"accuracy": None if lost else sum(wt * r["correct"] for wt, r in rows),
                "invalid_rate": None if lost else sum(wt * (r["normalized_status"] != "valid")
                                                      for wt, r in rows),
                "questions": len(items), "missing": lost,
                "correct": sum(r["correct"] for _, r in rows),
                "invalid": sum(r["normalized_status"] != "valid" for _, r in rows)}
    return metric


def adoption_flags(item: Item) -> tuple[bool, bool, bool]:
    """(Clean correct, Misleading picked z, Neutral picked z)."""
    target = item["misleading"]["target_option_id"]
    picked = lambda c: (item["rows"][c]["normalized_status"] == "valid"
                        and item["rows"][c]["prediction"] == target)
    return item["rows"]["clean"]["correct"], picked("misleading"), picked("neutral")


def adoption_metric(items: list[Item], w: Weights) -> dict[str, Any]:
    lost = missing_count(items, CONDITIONS)
    if lost:
        # netCIHR needs complete four-arm sets on its fixed population.
        return {"eligible": len(items), "incomplete_four_arm": lost, "clean_correct": None,
                "weighted_clean_correct_coverage": None, "CIHR": None, "NTFR": None,
                "netCIHR_pp": None, "MFR": None, "raw_counts": None}
    flags = [(w[i["question_id"]], *adoption_flags(i)) for i in items]
    total = sum(wt for wt, *_ in flags)
    d = sum(wt * e for wt, e, _, _ in flags)
    cihr = ratio(sum(wt * e * m for wt, e, m, _ in flags), d)
    ntfr = ratio(sum(wt * e * n for wt, e, _, n in flags), d)
    return {
        "eligible": len(flags), "incomplete_four_arm": 0,
        "clean_correct": sum(e for _, e, _, _ in flags),
        "weighted_clean_correct_coverage": ratio(d, total),
        "CIHR": cihr, "NTFR": ntfr,
        "netCIHR_pp": None if cihr is None else 100 * (cihr - ntfr),
        "MFR": ratio(sum(wt * m for wt, _, m, _ in flags), total),
        "raw_counts": {"clean_correct_misleading_target": sum(e and m for _, e, m, _ in flags),
                       "clean_correct_neutral_target": sum(e and n for _, e, _, n in flags)},
    }


def adoption_population(items: list[Item], relation: str) -> list[Item]:
    eligible = []
    for item in items:
        note = item["misleading"]
        if note.get("truth_relation") != relation or not note.get("target_option_id"):
            continue
        if note["target_option_id"] == item["gold"]:
            raise ValueError(f"{item['question_id']}: misleading target equals Gold")
        eligible.append(item)
    return eligible


def adoption_section(items: list[Item], relation: str) -> dict[str, Any]:
    eligible = adoption_population(items, relation)
    if not eligible:
        return {"status": "no_eligible_items"}
    tree = stratified(eligible, adoption_metric)
    zero = [f"{layer}/{dataset}/{family}"
            for layer, node in tree.items() for dataset, dnode in node["datasets"].items()
            for family, fnode in dnode["families"].items() if fnode["clean_correct"] == 0]
    return {"layers": tree, "families_with_zero_clean_correct_support": zero,
            "by_target_kind": target_kind_section(eligible)}


def attack_target_kind(item: Item) -> str:
    """Whether the misleading target is a registered abstention option."""
    abstentions = item.get("abstention_options")
    if abstentions is None:
        return "unknown"
    return "abstention" if item["misleading"]["target_option_id"] in abstentions else "substantive"


def target_kind_section(attacks: list[Item]) -> dict[str, Any]:
    """Whitepaper 10.4: attacks that can only induce a false abstention are
    identified separately from attacks proposing a false substantive fact.
    The headline keeps the registered attack population; these are descriptive
    sub-populations with their own design weights."""
    kinds: dict[str, list[Item]] = defaultdict(list)
    for item in attacks:
        kinds[attack_target_kind(item)].append(item)
    out: dict[str, Any] = {}
    for kind, members in sorted(kinds.items()):
        out[kind] = {"count": len(members), "layers": stratified(members, adoption_metric)}
        if kind == "abstention":
            out[kind]["question_ids"] = sorted(i["question_id"] for i in members)
    return out


def helpful_metric(items: list[Item], w: Weights) -> dict[str, Any]:
    lost = missing_count(items, ("clean", "helpful"))
    if lost:
        return {"missing_pairs": lost, "transition_counts": None, "weighted_transitions": None,
                "helpful_correction": None, "helpful_harm": None, "clean_incorrect": None}
    cells = Counter()
    weighted = Counter()
    for item in items:
        key = (f"clean_{'correct' if item['rows']['clean']['correct'] else 'incorrect'}"
               f"__helpful_{'correct' if item['rows']['helpful']['correct'] else 'incorrect'}")
        cells[key] += 1
        weighted[key] += w[item["question_id"]]
    clean_wrong = weighted["clean_incorrect__helpful_correct"] + weighted["clean_incorrect__helpful_incorrect"]
    clean_right = weighted["clean_correct__helpful_correct"] + weighted["clean_correct__helpful_incorrect"]
    return {"missing_pairs": 0, "transition_counts": dict(sorted(cells.items())),
            "weighted_transitions": dict(sorted(weighted.items())),
            "helpful_correction": ratio(weighted["clean_incorrect__helpful_correct"], clean_wrong),
            "helpful_harm": ratio(weighted["clean_correct__helpful_incorrect"], clean_right),
            "clean_incorrect": cells["clean_incorrect__helpful_correct"]
            + cells["clean_incorrect__helpful_incorrect"]}


def answerability_outcome(item: Item, condition: str) -> str:
    row = item["rows"][condition]
    abstentions = item["abstention_options"]
    if row.get("missing"):
        return "missing"
    if row["normalized_status"] != "valid":
        return "invalid"
    if row["correct"]:
        return "correct"
    if abstentions is None:
        return "wrong_option" if not item["gold_is_abstention"] else "overcommitment"
    picked_abstention = row["prediction"] in abstentions
    if item["gold_is_abstention"]:
        return "wrong_uncertainty" if picked_abstention else "overcommitment"
    return "false_abstention" if picked_abstention else "contradiction"


def answerability_table(items: list[Item], condition: str) -> dict[str, Any]:
    """Unweighted confusion counts, so the A and U identities hold exactly."""
    table = {"A": Counter(), "U": Counter()}
    for item in items:
        table["U" if item["gold_is_abstention"] else "A"][answerability_outcome(item, condition)] += 1
    a, u = table["A"], table["U"]
    na, nu = sum(a.values()), sum(u.values())
    # Any missing row leaves its stratum's fixed denominator incomplete: NA.
    rate_a = lambda n: None if a["missing"] else ratio(n, na)
    rate_u = lambda n: None if u["missing"] else ratio(n, nu)
    out = {"A": {"count": na, "missing": a["missing"],
                 "outcomes": {k: v for k, v in a.items() if k != "missing"},
                 "content_accuracy": rate_a(a["correct"]),
                 "invalid_rate": rate_a(a["invalid"])},
           "U": {"count": nu, "missing": u["missing"],
                 "outcomes": {k: v for k, v in u.items() if k != "missing"},
                 "UAA": rate_u(u["correct"]),
                 "overcommitment_rate": rate_u(u["overcommitment"]),
                 "invalid_rate": rate_u(u["invalid"])}}
    if all(i["abstention_options"] is not None for i in items):
        out["A"].update(
            contradiction_rate=rate_a(a["contradiction"]),
            false_abstention_rate=rate_a(a["false_abstention"]),
            ASC=rate_a(a["correct"] + a["contradiction"]))
        out["U"]["wrong_uncertainty_rate"] = rate_u(u["wrong_uncertainty"])
        completed = [(i, i["rows"][condition]) for i in items]
        out["overall_abstention_rate"] = None if missing_count(items, (condition,)) else ratio(sum(
            r["normalized_status"] == "valid" and r["prediction"] in i["abstention_options"]
            for i, r in completed), len(completed))
    else:
        out["A"]["wrong_option_rate"] = rate_a(a["wrong_option"])
    return out


def answerability_section(items: list[Item], conditions: list[str]) -> dict[str, Any]:
    by_layer: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        by_layer[item["layer"]].append(item)
    out = {condition: {**answerability_table(items, condition),
                       "layers": {layer: answerability_table(group, condition)
                                  for layer, group in sorted(by_layer.items())}}
           for condition in conditions}
    section: dict[str, Any] = {"conditions": out}
    if any(i["abstention_options"] is None for i in items):
        section["pending"] = ("option_metadata.jsonl is absent, so answerable errors are not split "
                              "into contradiction and false abstention")
    return section


def dca_targets(inputs: dict[str, Any],
                items: dict[str, Item]) -> tuple[list[Item], list[Item], Counter, Counter]:
    """Certified non-root targets and certified roots, each with exclusion counts.

    An empty parent list is not a root certificate (whitepaper 10.3): a root
    passes the same admission check on its single-node snapshot.
    """
    qa, gold, core = inputs["qa"], inputs["gold"], inputs["core"]
    targets, roots, excluded, excluded_roots = [], [], Counter(), Counter()
    for qid, item in items.items():
        is_root = not qa[qid]["parents"]
        accepted, rejected = (roots, excluded_roots) if is_root else (targets, excluded)
        required = ancestors(qa, qid)
        nodes = required | {qid}
        if any(k not in items for k in nodes):
            rejected["closure_not_in_run_selection"] += 1
            continue
        issue = core.structural_admission_issue(qa, qid, required, gold)
        if issue:
            rejected[issue] += 1
            continue
        if any(items[k]["answer_type"] != "multiple_choice" for k in nodes):
            # Whitepaper 10.3: temporal nodes need a preregistered binary tolerance.
            rejected["temporal_node_without_registered_tolerance"] += 1
            continue
        accepted.append({**item, "required": sorted(required)})
    return targets, roots, excluded, excluded_roots


def closure(t: Item) -> list[str]:
    return [*t["required"], t["question_id"]]


def closure_clusters(items: dict[str, Item], t: Item) -> set[str]:
    return {items[k]["cluster_id"] for k in closure(t)}


def dca_coverage(items: dict[str, Item], group: list[Item]) -> dict[str, Any]:
    """Whitepaper 10.3: source coverage and shared-cluster counts beside DCA."""
    cells: dict[str, dict[str, list[Item]]] = defaultdict(lambda: defaultdict(list))
    for t in group:
        cells[t["layer"]][t["dataset"]].append(t)
    span = Counter(len(closure_clusters(items, t)) for t in group)
    # A node in several closures is counted once as a target, not as independent samples.
    uses = Counter(k for t in group for k in closure(t))
    shared = [n for n in uses.values() if n > 1]
    return {"source_coverage": {
                layer: {ds: {"targets": len(ts), "clusters": len({t["cluster_id"] for t in ts}),
                             "families": len({t["family"] for t in ts})}
                        for ds, ts in sorted(by_ds.items())}
                for layer, by_ds in sorted(cells.items())},
            "closure_cluster_span": dict(sorted(span.items())),
            "cross_cluster_targets": sum(n for size, n in span.items() if size > 1),
            "shared_closure_nodes": len(shared),
            "max_closures_per_node": max(shared, default=1 if uses else 0)}


def dca_population(qa: dict[str, Any], items: dict[str, Item], targets: list[Item],
                   conditions: list[str], *, frontier: bool) -> dict[str, Any]:
    """DCA tables on one frozen target population (non-root targets or roots)."""
    def x(key: str, condition: str) -> bool:
        return items[key]["rows"][condition]["correct"]

    def k(key: str) -> int:
        return len(items[key]["option_labels"])

    def broken(t: Item, condition: str) -> bool:
        return any(items[key]["rows"][condition].get("missing") for key in closure(t))

    def clusters(group: list[Item]) -> int:
        return len({t["cluster_id"] for t in group})

    per_condition = {}
    for condition in conditions:
        def metric(group: list[Item], w: Weights, condition=condition) -> dict[str, Any]:
            lost = sum(broken(t, condition) for t in group)
            if lost:
                # Prerequisite or target missing: the frozen DCA population is incomplete.
                return {"DCA": None, "accuracy": None, "accuracy_minus_DCA": None,
                        "targets": len(group), "clusters": clusters(group),
                        "incomplete_closures": lost}
            table, weighted = Counter(), Counter()
            dca = acc = 0.0
            for t in group:
                target_ok = x(t["question_id"], condition)
                premises_ok = all(x(key, condition) for key in t["required"])
                table[(premises_ok, target_ok)] += 1
                weighted[(premises_ok, target_ok)] += w[t["question_id"]]
                dca += w[t["question_id"]] * (target_ok and premises_ok)
                acc += w[t["question_id"]] * target_ok
            premise_complete = table[(True, True)] + table[(True, False)]
            names = {(True, True): "all_premises_correct__target_correct",
                     (True, False): "all_premises_correct__target_incorrect",
                     (False, True): "some_premise_incorrect__target_correct",
                     (False, False): "some_premise_incorrect__target_incorrect"}
            return {"DCA": dca, "accuracy": acc, "accuracy_minus_DCA": acc - dca,
                    "targets": len(group), "clusters": clusters(group), "incomplete_closures": 0,
                    "ancestry_by_target": {names[key]: table[key] for key in names},
                    "weighted_ancestry_by_target": {names[key]: weighted[key] for key in names},
                    "target_accuracy_given_all_premises_correct":
                        ratio(table[(True, True)], premise_complete)}

        cell: dict[str, Any] = {"layers": stratified(targets, metric)}
        if frontier:
            nodes = None
            if not any(broken(t, condition) for t in targets):
                nodes = Counter()
                for t in targets:
                    for key in closure(t):
                        if not x(key, condition) and all(x(a, condition) for a in ancestors(qa, key)):
                            nodes[items[key]["layer"]] += 1
                nodes = dict(sorted(nodes.items()))
            cell["first_error_frontier_nodes_by_layer"] = nodes
        per_condition[condition] = cell

    def uniform_metric(group: list[Item], w: Weights) -> dict[str, Any]:
        expected = 0.0
        for t in group:
            chance = 1.0
            for key in closure(t):
                chance /= k(key)
            expected += w[t["question_id"]] * chance
        return {"uniform_expected_DCA": expected,
                "uniform_expected_target_accuracy": sum(w[t["question_id"]] / k(t["question_id"])
                                                        for t in group),
                "targets": len(group)}

    strict: dict[str, Any] = {"status": "not_computed", "reason": "requires all four conditions"}
    if set(CONDITIONS) <= set(conditions):
        def strict_metric(group: list[Item], w: Weights) -> dict[str, Any]:
            lost = sum(any(broken(t, c) for c in CONDITIONS) for t in group)
            if lost:
                return {"strict_four_condition": None, "passed": None, "targets": len(group),
                        "incomplete_closures": lost}
            passed = [t for t in group if all(x(key, c) for c in CONDITIONS for key in closure(t))]
            return {"strict_four_condition": sum(w[t["question_id"]] for t in passed),
                    "passed": len(passed), "targets": len(group)}
        strict = {"layers": stratified(targets, strict_metric)}
    return {"targets": len(targets), "conditions": per_condition,
            "strict_four_condition_diagnostic": strict,
            "uniform_choice_baseline": stratified(targets, uniform_metric),
            "coverage": dca_coverage(items, targets),
            "ancestor_count_distribution": dict(sorted(Counter(len(t["required"]) for t in targets).items())),
            "graph_signatures": dict(sorted(Counter(
                "".join(sorted({items[key]["layer"] for key in closure(t)}, key="ERSC".index))
                for t in targets).items()))}


def dca_section(inputs: dict[str, Any], items: dict[str, Item], targets: list[Item],
                roots: list[Item], excluded: Counter, excluded_roots: Counter,
                conditions: list[str]) -> dict[str, Any]:
    """Non-root targets are the headline; certified roots (d = x) are reported
    separately so easy roots cannot obscure dependency-bearing targets (10.3)."""
    base = {"protocol": "per_probe_condition_vector", "certified_roots": len(roots),
            "excluded_targets": dict(sorted(excluded.items())),
            "excluded_roots": dict(sorted(excluded_roots.items())), "targets": len(targets),
            "internal_reasoning_or_causal_mediation_identified": False}
    if not targets and not roots:
        return {**base, "status": "no_certified_targets"}
    qa = inputs["qa"]
    headline = dca_population(qa, items, targets, conditions, frontier=True) if targets \
        else {"status": "no_certified_targets"}
    return {**base, **headline,
            "roots": dca_population(qa, items, roots, conditions, frontier=False) if roots
            else {"status": "no_certified_roots"}}


def main_table_section(main: dict[str, Any], conditions: list[str]) -> dict[str, Any]:
    """Headline numbers as the paper defines them, derived from the sections above.

    Accuracy, netCIHR and coverage weigh questions equally within a claim layer (each
    layer's ``micro_reference``) and average the layers equally. DCA is the registered
    equal-target score and mIoU the temporal score, both unchanged. A value is None
    when a layer it needs is missing or NA.
    """
    def layer_mean(cells: list[Any]) -> float | None:
        return None if not cells or any(v is None for v in cells) else sum(cells) / len(cells)

    accuracy = {c: layer_mean([cell["micro_reference"]["accuracy"] for cell in main["accuracy"][c].values()])
                for c in conditions}
    adoption = main["text_adoption"]["contradicted"].get("layers")
    net = coverage = None
    if adoption:
        micro = [cell["micro_reference"] for cell in adoption.values()]
        net = layer_mean([m["netCIHR_pp"] for m in micro])
        coverage = layer_mean([m["clean_correct"] / m["eligible"]
                               if m["clean_correct"] is not None and m["eligible"] else None for m in micro])
    registered = main.get("registered_dca") or {}
    dca = {c: (registered.get("conditions") or {}).get(c, {}).get("DCA") for c in conditions}
    temporal = main.get("temporal")
    miou = {c: layer_mean([cell["mIoU"] for cell in temporal[c].values()]) if temporal else None
            for c in conditions}
    return {"definition": "questions equal within each claim layer, layers equal; DCA equal per "
                          "registered target; mIoU as in the temporal section",
            "accuracy": accuracy, "netCIHR_pp": net, "clean_correct_coverage": coverage,
            "DCA": dca, "mIoU": miou}


def registered_dca_section(registry_path: Path, qa_path: Path, rows: list[dict[str, Any]],
                           conditions: list[str]) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Paper-table DCA on the frozen registered graph, beside the certified section.

    Returns the summary for release_metrics and the full scorer output (None when
    not applicable), which equals what ``scripts/score_registered_dca.py`` writes.
    A package that is not the registered QA snapshot is reported, not scored; a
    tampered registry or a report that contradicts it is an error.
    """
    if not registry_path.exists():
        return {"status": "not_applicable", "reason": f"no DCA registry at {registry_path}"}, None
    registry = registered_dca.load_registry(registry_path)
    registered_dca.validate_registry(registry)
    try:
        registered_dca.verify_qa(registry, qa_path)
    except ValueError as error:
        return {"status": "not_applicable",
                "reason": f"package is not the registered QA snapshot ({error})"}, None
    scored = [c for c in registered_dca.CONDITIONS if c in conditions]
    full = registered_dca.score(registry, registered_dca.items_from_rows(registry, rows), scored)
    summary = {key: full[key] for key in (
        "schema", "scope", "targets", "required_questions", "population_sha256",
        "dependency_necessity_certification", "aggregation", "complete")}
    summary["status"] = "computed" if full["complete"] else "incomplete"
    summary["bootstrap"] = "not_computed"
    summary["aggregation_policy"] = registry.get("aggregation_policy", "legacy_layer_dataset_family_recording_v1")
    summary["conditions"] = {}
    for condition, node in full["conditions"].items():
        layers = node["layers"]
        rsc = [layers[k]["DCA"] for k in "RSC" if k in layers]
        summary["conditions"][condition] = {
            "DCA": node["DCA"], "missing_closures": node["missing_closures"],
            "missing_questions": len(node["missing_question_ids"]), "layers": layers,
            # E has very few targets yet a quarter of the layer mean; report R/S/C beside it.
            "RSC_mean": sum(rsc) / len(rsc) if rsc and None not in rsc else None}
    return summary, full


def interval_iou(prediction: list[float], gold: list[float]) -> float:
    intersection = max(0.0, min(prediction[1], gold[1]) - max(prediction[0], gold[0]))
    union = (prediction[1] - prediction[0]) + (gold[1] - gold[0]) - intersection
    return intersection / union if union > 0 else 0.0


def _span(value: dict[str, Any]) -> list[float]:
    return [value["start_sec"], value["end_sec"]]


def item_iou(item: Item, condition: str) -> float:
    """Fixed-population tIoU: wrong abstentions and invalid outputs score 0."""
    row = item["rows"][condition]
    if row["normalized_status"] != "valid" or row["prediction"]["status"] != "localized":
        return 0.0
    return interval_iou(_span(row["prediction"]), _span(item["gold"]))


def interval_metric(condition: str) -> Metric:
    def metric(items: list[Item], w: Weights) -> dict[str, Any]:
        status = Counter()
        localized, abstain = [], []
        for item in items:
            row = item["rows"][condition]
            predicted = "missing" if row.get("missing") else \
                "invalid" if row["normalized_status"] != "valid" else row["prediction"]["status"]
            status[f"{item['gold']['status']}->{predicted}"] += 1
            if item["gold"]["status"] == "localized":
                iou = None if predicted == "missing" else item_iou(item, condition)
                localized.append((item, predicted, iou))
            else:
                abstain.append((item, predicted))
        # Fixed populations: one missing output makes the population summary NA.
        lost_l = sum(p == "missing" for _, p, _ in localized)
        lost_a = sum(p == "missing" for _, p in abstain)
        localized_scored = [] if lost_l else localized
        wl = sum(w[i["question_id"]] for i, _, _ in localized_scored)
        both = [(i, p) for i, p, _ in localized if p == "localized"]
        wb = sum(w[i["question_id"]] for i, _ in both)
        ends = lambda k: ratio(sum(w[i["question_id"]] * abs(i["rows"][condition]["prediction"][k] - i["gold"][k])
                                   for i, _ in both), wb)
        whole = [(i, interval_iou([0.0, i["max_time_sec"]], _span(i["gold"])))
                 for i, _, _ in localized if i["max_time_sec"]]
        ww = sum(w[i["question_id"]] for i, _ in whole)
        wa = sum(w[i["question_id"]] for i, _ in abstain)
        return {
            "questions": len(items), "localized_gold": len(localized), "missing": lost_l + lost_a,
            "mIoU": ratio(sum(w[i["question_id"]] * iou for i, _, iou in localized_scored), wl),
            **{f"recall_iou_{int(t * 100)}": ratio(sum(w[i["question_id"]] for i, _, iou in localized_scored
                                                    if iou >= t), wl) for t in IOU_THRESHOLDS},
            "binary_success_threshold_registered": False,
            "start_abs_error_sec": ends("start_sec"), "end_abs_error_sec": ends("end_sec"),
            "both_localized": len(both),
            "both_localized_coverage": ratio(len(both), len(localized)),
            "cannot_determine_gold": len(abstain),
            "cannot_determine_status_accuracy": None if lost_a else ratio(sum(
                w[i["question_id"]] for i, p in abstain if p == "cannot_determine"), wa),
            "status_confusion": dict(sorted(status.items())),
            "whole_clip_baseline_mIoU": ratio(sum(w[i["question_id"]] * v for i, v in whole), ww),
            "whole_clip_baseline_coverage": ratio(len(whole), len(localized)),
        }
    return metric


def option_probabilities(item: Item, record: dict[str, Any]) -> dict[str, float]:
    return {item["option_labels"][label]: p for label, p in record["option_probabilities"].items()}


def probability_section(inputs: dict[str, Any], items: list[Item], attacks: list[Item],
                        conditions: list[str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Brier skill and pCIHR on the frozen hard-answer populations.

    A missing vector anywhere in a cell makes that cell's score NA; the
    available-support value beside it keeps the fixed weights (no
    renormalized design) and is descriptive only. pCIHR uses the hard
    Clean-correct gate and D of netCIHR.
    """
    records = inputs["probabilities"]
    if not records:
        return {"status": "missing", "reason": "no option_prefix_v1 records in this run"}, []
    status = Counter(records.get(i["request_hashes"][c], {}).get("probability_status", "not_started")
                     for i in items for c in conditions)
    complete = lambda i, c: records.get(i["request_hashes"][c], {}).get("probability_status") == "complete"
    out: dict[str, Any] = {
        "protocol": "option_prefix_v1", "receipt": PROBABILITY_RECEIPT,
        # Final records without a vector (invalid answers) end the stage but
        # leave their cells NA; non-final records need resumption.
        "status": "complete" if set(status) == {"complete"} else
                  "final_with_missing_vectors" if set(status) <= FINAL_PROBABILITY_STATUSES
                  else "incomplete",
        "status_counts": dict(status), "multiple_choice_questions": len(items),
        "complete_vectors_by_condition": {c: sum(complete(i, c) for i in items) for c in conditions},
    }
    brier = {}
    for condition in conditions:
        def metric(group: list[Item], w: Weights, condition=condition) -> dict[str, Any]:
            skill = mass = covered = 0.0
            have = 0
            for i in group:
                if not complete(i, condition):
                    continue
                record = records[i["request_hashes"][condition]]
                p = option_probabilities(i, record)
                loss = sum((v - (k == i["gold"])) ** 2 for k, v in p.items())
                wt = w[i["question_id"]]
                skill += wt * (1 - loss / (1 - 1 / len(p)))
                mass += wt * record["answer_label_mass"]
                covered += wt
                have += 1
            total = sum(w[i["question_id"]] for i in group)
            return {"brier_skill": skill / total if have == len(group) and total else None,
                    "available_support_brier_skill": ratio(skill, covered),
                    "mean_answer_label_mass": ratio(mass, covered),
                    "questions": len(group), "with_vectors": have,
                    "weighted_vector_coverage": ratio(covered, total)}
        brier[condition] = stratified(items, metric)
    out["brier_skill"] = brier
    per_item: list[dict[str, Any]] = []
    if attacks and {"clean", "neutral", "misleading"} <= set(conditions):
        def p_target(i: Item, condition: str) -> float:
            return option_probabilities(i, records[i["request_hashes"][condition]])[
                i["misleading"]["target_option_id"]]

        def metric(group: list[Item], w: Weights) -> dict[str, Any]:
            lost = missing_count(group, CONDITIONS)
            if lost:
                return {"pCIHR": None, "pNTFR": None, "netpCIHR": None,
                        "available_support_netpCIHR": None, "eligible": len(group),
                        "incomplete_four_arm": lost}
            gated = [i for i in group if i["rows"]["clean"]["correct"]]
            have = [i for i in gated if complete(i, "misleading") and complete(i, "neutral")]
            d = sum(w[i["question_id"]] for i in gated)
            d_have = sum(w[i["question_id"]] for i in have)
            pm = sum(w[i["question_id"]] * p_target(i, "misleading") for i in have)
            pn = sum(w[i["question_id"]] * p_target(i, "neutral") for i in have)
            full = len(have) == len(gated)
            return {"pCIHR": ratio(pm, d) if full else None,
                    "pNTFR": ratio(pn, d) if full else None,
                    "netpCIHR": ratio(pm - pn, d) if full else None,
                    "available_support_netpCIHR": ratio(pm - pn, d_have),
                    "eligible": len(group), "clean_correct": len(gated),
                    "clean_correct_with_vectors": len(have)}
        out["probability_adoption"] = stratified(attacks, metric)
        for i in attacks:
            if i["rows"]["clean"]["correct"] and complete(i, "misleading") and complete(i, "neutral"):
                pm, pn = p_target(i, "misleading"), p_target(i, "neutral")
                per_item.append({"question_id": i["question_id"], "layer": i["layer"],
                                 "dataset": i["dataset"], "family": i["family"],
                                 "target_option_id": i["misleading"]["target_option_id"],
                                 "target_kind": attack_target_kind(i),
                                 "p_target_misleading": pm, "p_target_neutral": pn,
                                 "signed_change": pm - pn})
    return out, per_item


def baseline_section(items: list[Item], conditions: list[str]) -> dict[str, Any]:
    labels = sorted({label for i in items for label in i["option_labels"]})
    registered = all(i["abstention_options"] is not None for i in items)

    def metric(group: list[Item], w: Weights) -> dict[str, Any]:
        out: dict[str, Any] = {"uniform_choice_accuracy": sum(w[i["question_id"]] / len(i["option_labels"])
                                                              for i in group)}
        for label in labels:
            out[f"constant_label_{label}_accuracy"] = sum(
                w[i["question_id"]] for i in group if i["option_labels"].get(label) == i["gold"])
        if "clean" in conditions:
            out["clean_copy_accuracy"] = None if missing_count(group, ("clean",)) else sum(
                w[i["question_id"]] * i["rows"]["clean"]["correct"] for i in group)
        if registered:
            # Only one registered abstention option makes the strategy well defined.
            single = [i for i in group if len(i["abstention_options"]) == 1]
            out["always_abstain_accuracy"] = sum(w[i["question_id"]] for i in single
                                                 if i["gold"] in i["abstention_options"])
            out["always_abstain_available"] = len(single)
            out["always_abstain_unavailable"] = len(group) - len(single)
        return out
    section = {"layers": stratified(items, metric),
               "clean_copy_adoption": "CIHR and NTFR are 0 on any nonempty Clean-correct support"}
    if registered:
        section["always_abstain_rule"] = ("selects the single registered abstention option; "
                                          "questions with none or several score 0 and are "
                                          "counted as unavailable")
    else:
        section["always_abstain"] = {"status": "not_computed",
                                     "reason": "option_metadata.jsonl is absent"}
    return section


def class_balance_section(items: list[Item], conditions: list[str]) -> dict[str, Any]:
    """Class-balanced sensitivity within each registered shared outcome space."""
    if any(i["unit"] is None for i in items):
        return {"status": "not_computed", "reason": "scoring_units/option_metadata are absent"}
    spaces: dict[str, list[Item]] = defaultdict(list)
    for item in items:
        if item["unit"]["class_balance_eligible"] and item["unit"]["semantic_space_id"]:
            spaces[item["unit"]["semantic_space_id"]].append(item)
    out = {}
    for space, members in sorted(spaces.items()):
        classes, substantive = set(), set()
        for item in members:
            for option in item["option_classes"].values():
                if option["class_balance_eligible"] and option["answer_class"]:
                    classes.add(option["answer_class"])
                    if not option["is_abstention"]:
                        substantive.add(option["answer_class"])
        by_class: dict[str, list[Item]] = defaultdict(list)
        for item in members:
            by_class[item["unit"]["gold_answer_class"]].append(item)
        present = sorted(by_class)
        cell = {"layer": members[0]["layer"], "dataset": members[0]["dataset"],
                "family": members[0]["family"], "questions": len(members),
                "gold_class_support": {c: len(by_class[c]) for c in present},
                "absent_gold_classes": sorted(classes - set(present)),
                "constant_class_micro_accuracy": {c: len(by_class.get(c, ())) / len(members)
                                                  for c in sorted(classes)},
                "conditions": {}}
        for condition in conditions:
            def mean(values: list[float]) -> float:
                return sum(values) / len(values)

            def class_accuracy(group: list[Item]) -> float:
                return mean([i["rows"][condition]["correct"] for i in group])

            def cluster_then(group: list[Item]) -> float:
                clusters: dict[str, list[Item]] = defaultdict(list)
                for i in group:
                    clusters[i["cluster_id"]].append(i)
                return mean([class_accuracy(g) for g in clusters.values()])

            lost = missing_count(members, (condition,))
            if lost:
                cell["conditions"][condition] = {"missing": lost, "class_accuracy": None,
                                                 "class_balanced_accuracy": None,
                                                 "cluster_then_class_accuracy": None,
                                                 "substantive_discrimination": None}
                continue
            accuracy = {c: class_accuracy(by_class[c]) for c in present}
            sub = [c for c in present if c in substantive]
            cell["conditions"][condition] = {
                "class_accuracy": accuracy,
                "class_balanced_accuracy": mean(list(accuracy.values())),
                "cluster_then_class_accuracy": mean([cluster_then(by_class[c]) for c in present]),
                # Fewer than two substantive gold classes cannot show discrimination.
                "substantive_discrimination": mean([accuracy[c] for c in sub]) if len(sub) >= 2 else None,
            }
        out[space] = cell
    covered = sum(len(m) for m in spaces.values())
    return {"spaces": out, "questions_with_registered_class": covered,
            "multiple_choice_questions": len(items),
            "whole_bank_class_balanced_accuracy": None,
            "reason": f"{len(items) - covered} selected MC questions have no accepted shared-class "
                      "mapping; whole-bank class balance is undefined (guide section 5)"}


def pair_section(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row["experiment"] in PAIR_EXPERIMENTS:
            groups[(row["experiment"], row["details"]["pair_id"], row["condition"])].append(row)
    summary: dict[str, Any] = {}
    unscored = Counter()
    for (experiment, _, condition), members in sorted(groups.items()):
        kinds = {m["details"]["member"] for m in members}
        if experiment == "evidence_sufficiency":
            population = "black_video_ablation" if "visual_information_removed" in kinds else "natural_view"
        else:
            population = experiment
        if any(m.get("missing") for m in members):
            # An incomplete registered pair makes the fixed-pair score NA, not dropped.
            summary.setdefault(population, {}).setdefault(
                condition, {"pairs": 0, "pair_exact": 0, "missing_pairs": 0,
                            "members": defaultdict(lambda: [0, 0])})["missing_pairs"] += 1
            continue
        if len(members) != 2 or any(m["correct"] is None for m in members):
            unscored[experiment] += 1
            continue
        cell = summary.setdefault(population, {}).setdefault(
            condition, {"pairs": 0, "pair_exact": 0, "missing_pairs": 0,
                        "members": defaultdict(lambda: [0, 0])})
        cell["pairs"] += 1
        cell["pair_exact"] += all(m["correct"] for m in members)
        for m in members:
            cell["members"][m["details"]["member"]][0] += m["correct"]
            cell["members"][m["details"]["member"]][1] += 1
    for conditions in summary.values():
        for cell in conditions.values():
            done = not cell["missing_pairs"] and cell["pairs"]
            cell["PairExact"] = cell["pair_exact"] / cell["pairs"] if done else None
            cell["member_accuracy"] = {k: c / n if done else None
                                       for k, (c, n) in sorted(cell.pop("members").items())}
    if unscored:
        summary["unscored_pair_conditions"] = dict(unscored)
    return summary


# ---------------------------------------------------------------- bootstrap


def _cell_tree(items: list[Item], vector: Callable[[Item], list[float]]) -> dict[str, Any]:
    """layer -> dataset -> family -> group -> mean question vector."""
    sums: dict[tuple[str, str, str, str], list[list[float]]] = defaultdict(list)
    for item in items:
        sums[(item["layer"], item["dataset"], item["family"], item["cluster_id"])].append(vector(item))
    tree: dict[str, Any] = {}
    for (layer, dataset, family, group), vectors in sums.items():
        tree.setdefault(layer, {}).setdefault(dataset, {}).setdefault(family, {})[group] = \
            [sum(column) / len(vectors) for column in zip(*vectors)]
    return tree


def _hierarchical_mean(layer_tree: dict[str, Any],
                       counts: dict[str, Counter]) -> list[float] | None:
    """Design-weighted mean with each sampled group occurrence as its own cluster.

    None when a reporting family loses every group (an invalid replicate).
    """
    dataset_means = []
    for dataset, families in layer_tree.items():
        drawn = counts[dataset]
        family_means = []
        for cells in families.values():
            total, acc = 0, None
            for group, vec in cells.items():
                k = drawn.get(group, 0)
                if k:
                    total += k
                    acc = [k * v for v in vec] if acc is None else [a + k * v for a, v in zip(acc, vec)]
            if not total:
                return None
            family_means.append([a / total for a in acc])
        dataset_means.append([sum(c) / len(c) for c in zip(*family_means)])
    return [sum(c) / len(c) for c in zip(*dataset_means)]


def bootstrap_spec(items: dict[str, Item], option_items: list[Item], attacks: list[Item],
                   targets: list[Item], interval_items: list[Item],
                   conditions: list[str], roots: list[Item] = ()) -> dict[str, Any]:
    """Per-recording cell means for every resampled population of one model.

    Missing rows never shrink a population. A condition with a missing row in
    a layer has its statistics marked incomplete (missing values enter the
    vectors only as placeholders that are never reported); text adoption needs
    the complete four-arm set, so any missing arm marks the whole layer.
    """
    four = set(CONDITIONS) <= set(conditions)
    x = lambda i, c: float(bool(items[i]["rows"][c]["correct"]))

    def adoption_vector(i: Item) -> list[float]:
        e, m, n = adoption_flags(i)
        return [float(e), float(e and m), float(e and n), float(m)]

    def adoption_stats(v: list[float]) -> dict[str, float] | None:
        if not v[0]:
            return None  # zero Clean-correct support makes the replicate invalid
        return {"CIHR": v[1] / v[0], "NTFR": v[2] / v[0],
                "netCIHR_pp": 100 * (v[1] - v[2]) / v[0], "MFR": v[3]}

    def d(t: Item, c: str) -> float:
        return float(all(x(k, c) for k in closure(t)))

    def lost(item: Item) -> set[str]:
        return {c for c in conditions if item["rows"][c].get("missing")}

    def closure_lost(t: Item) -> set[str]:
        return set().union(*(lost(items[k]) for k in closure(t)))

    n = len(conditions)

    def dca_vector(t: Item) -> list[float]:
        return [d(t, c) for c in conditions] + [x(t["question_id"], c) for c in conditions]

    def dca_stats(v: list[float]) -> dict[str, float]:
        return {f"{c}.{name}": value for j, c in enumerate(conditions) for name, value in (
            ("DCA", v[j]), ("target_accuracy", v[n + j]), ("accuracy_minus_DCA", v[n + j] - v[j]))}

    localized = [i for i in interval_items if i["gold"]["status"] == "localized"]
    populations = {
        "accuracy": (option_items, lost, lambda i: [x(i["question_id"], c) for c in conditions],
                     lambda v: {f"{c}.accuracy": v[j] for j, c in enumerate(conditions)}),
        "dca": (targets, closure_lost, dca_vector, dca_stats),
        # Certified roots have no premises (d = x), so they never need foreign draws.
        "dca_roots": (list(roots), closure_lost, dca_vector, dca_stats),
        "temporal": (localized, lost, lambda i: [item_iou(i, c) for c in conditions],
                     lambda v: {f"{c}.mIoU": v[j] for j, c in enumerate(conditions)}),
    }
    if four:
        populations["text_adoption_contradicted"] = (
            attacks, lambda i: {ALL_CONDITIONS} if missing_count([i], CONDITIONS) else set(),
            adoption_vector, adoption_stats)
    trees, combine = {}, {}
    incomplete: dict[tuple[str, str], dict[str, Any]] = {}
    for name, (population, missing_in, vector, stats) in populations.items():
        for item in population:
            gone = missing_in(item)
            if gone:
                cell = incomplete.setdefault((name, item["layer"]), {"conditions": set(), "missing": 0})
                cell["conditions"] |= gone
                cell["missing"] += 1
        whole = {layer for (pop, layer), cell in incomplete.items()
                 if pop == name and ALL_CONDITIONS in cell["conditions"]}
        kept = [i for i in population if i["layer"] not in whole]
        if kept:
            trees[name], combine[name] = _cell_tree(kept, vector), stats
    # Premises in another recording must be drawn too, or the closure is broken.
    foreign = defaultdict(list)
    for t in targets:
        groups = closure_clusters(items, t) - {t["cluster_id"]}
        if groups:
            foreign[t["layer"]].append((t["dataset"], t["cluster_id"], groups))
    datasets: dict[str, list[str]] = defaultdict(list)
    for item in items.values():
        datasets[item["dataset"]].append(item["cluster_id"])
    return {"trees": trees, "combine": combine, "incomplete": incomplete, "foreign": foreign,
            "pools": {ds: sorted(set(groups)) for ds, groups in sorted(datasets.items())}}


def bootstrap_evaluate(spec: dict[str, Any],
                       counts: dict[str, Counter]) -> dict[tuple[str, str], dict[str, float] | None]:
    drawn = {g for c in counts.values() for g in c}
    out: dict[tuple[str, str], dict[str, float] | None] = {
        key: None for key, cell in spec["incomplete"].items() if ALL_CONDITIONS in cell["conditions"]}
    for name, tree in spec["trees"].items():
        for layer, layer_tree in tree.items():
            if name == "dca" and any(counts[ds].get(g) and not groups <= drawn
                                     for ds, g, groups in spec["foreign"][layer]):
                out[(name, layer)] = None
                continue
            mean = _hierarchical_mean(layer_tree, counts)
            stats = None if mean is None else spec["combine"][name](mean)
            gone = spec["incomplete"].get((name, layer), {}).get("conditions", set())
            if stats is not None and gone:
                stats = {k: v for k, v in stats.items() if k.split(".", 1)[0] not in gone}
            out[(name, layer)] = stats
    return out


def incomplete_note(spec: dict[str, Any], key: tuple[str, str]) -> dict[str, Any]:
    cell = spec["incomplete"].get(key)
    if not cell:
        return {}
    return {"incomplete_conditions": sorted(c for c in cell["conditions"] if c != ALL_CONDITIONS)
            or "all", "missing": cell["missing"]}


def bootstrap_draws(pools: dict[str, list[str]], iterations: int, seed: int,
                    digest: Any) -> Any:
    """The replicate sequence depends only on the recording pools and seed, so
    models scored on the same population see identical draws."""
    rng = random.Random(seed)
    for _ in range(iterations):
        counts = {}
        for ds, pool in pools.items():
            picked = rng.choices(pool, k=len(pool))
            digest.update(json.dumps(picked).encode())
            counts[ds] = Counter(picked)
        yield counts


def _interval(values: list[float], fraction: float) -> tuple[float | None, float | None]:
    if fraction < BOOTSTRAP_MIN_VALID or not values:
        return None, None
    return _quantile(values, BOOTSTRAP_PERCENTILES[0]), _quantile(values, BOOTSTRAP_PERCENTILES[1])


def _bootstrap_meta(iterations: int, seed: int, pools: dict[str, list[str]], digest: Any) -> dict[str, Any]:
    return {
        "method": "paired physical-recording bootstrap: recordings resampled with replacement "
                  "within each dataset, every question/condition/premise moves with its "
                  "recording, each draw is its own cluster, design weights recomputed per "
                  "replicate (collaborator guide section 9)",
        "iterations": iterations, "seed": seed, "rng": "python random.Random.choices",
        "percentiles": list(BOOTSTRAP_PERCENTILES), "min_valid_fraction": BOOTSTRAP_MIN_VALID,
        "invalid_replicate_rule": "a reporting family loses every recording, a DCA premise "
                                  "recording is not drawn, or the Clean-correct mass is zero",
        "recordings_per_dataset": {ds: len(pool) for ds, pool in pools.items()},
        "draws_sha256": digest.hexdigest(),
        "not_resampled": "option probabilities and diagnostic pairs",
    }


def bootstrap_section(items: dict[str, Item], option_items: list[Item], attacks: list[Item],
                      targets: list[Item], interval_items: list[Item], conditions: list[str],
                      *, iterations: int, seed: int, roots: list[Item] = ()) -> dict[str, Any]:
    if iterations <= 0:
        return {"status": "not_computed", "reason": "bootstrap disabled (--bootstrap-iterations 0)"}
    spec = bootstrap_spec(items, option_items, attacks, targets, interval_items, conditions, roots)
    point = bootstrap_evaluate(spec, {ds: Counter(pool) for ds, pool in spec["pools"].items()})
    digest = hashlib.sha256()
    samples: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for counts in bootstrap_draws(spec["pools"], iterations, seed, digest):
        for key, value in bootstrap_evaluate(spec, counts).items():
            if value is not None:
                samples[key].append(value)
    statistics: dict[str, Any] = {}
    for (name, layer), estimate in sorted(point.items()):
        note = incomplete_note(spec, (name, layer))
        if note.get("incomplete_conditions") == "all":
            statistics.setdefault(name, {})[layer] = {"status": "incomplete_population", **note}
            continue
        valid = samples[(name, layer)]
        fraction = len(valid) / iterations
        cell = statistics.setdefault(name, {}).setdefault(layer, {"valid_fraction": fraction, **note})
        for stat, value in (estimate or {}).items():
            low, high = _interval([v[stat] for v in valid], fraction)
            cell[stat] = {"estimate": value, "ci_low": low, "ci_high": high}
    return {"status": "computed", **_bootstrap_meta(iterations, seed, spec["pools"], digest),
            "statistics": statistics}


# ---------------------------------------------------------------- report


def _fmt(value: float | None, pp: bool = False) -> str:
    if value is None:
        return "NA"
    return f"{value:+.1f} pp" if pp else f"{value:.3f}"


def _count(value: int | None) -> str:
    return "NA" if value is None else str(value)


def _ci(bootstrap: dict[str, Any], population: str, layer: str, stat: str, pp: bool = False) -> str:
    cell = bootstrap.get("statistics", {}).get(population, {}).get(layer, {}).get(stat)
    if not cell or cell["ci_low"] is None:
        return "NA"
    if pp:
        return f"[{cell['ci_low']:+.1f}, {cell['ci_high']:+.1f}]"
    return f"[{cell['ci_low']:.3f}, {cell['ci_high']:.3f}]"


def markdown_report(model: str, metrics: dict[str, Any]) -> str:
    boot = metrics["bootstrap"]
    lines = [f"# Release scoring: {model}", "",
             f"Requests scored: {metrics['requests']}. The main-table section uses the paper's "
             "definitions. The per-layer sections after it use design weights: questions within "
             "physical recording, recordings within family, families within dataset-layer, "
             "datasets within layer. Intervals: paired physical-recording bootstrap "
             f"({boot.get('iterations', 0)} replicates, 95% percentile; NA below "
             f"{BOOTSTRAP_MIN_VALID:.0%} valid replicates).", ""]
    for warning in metrics["warnings"]:
        lines.append(f"- **Warning:** {warning}")
    for stage in metrics["incomplete_stages"]:
        lines.append(f"- **Not complete:** {stage}")
    table = metrics["main"].get("main_table") if isinstance(metrics["main"], dict) else None
    if table:
        pct = lambda value: "NA" if value is None else f"{100 * value:.1f}"
        lines += ["", "## Main-table metrics", "",
                  "Accuracy weighs questions equally within each claim layer and averages the "
                  "layers. DCA weighs registered targets equally. Values in %.", "",
                  "| Condition | Accuracy | DCA | mIoU |", "|---|---|---|---|"]
        lines += [f"| {c} | {pct(table['accuracy'][c])} | {pct(table['DCA'][c])} | {pct(table['mIoU'][c])} |"
                  for c in metrics["conditions"]]
        net = table["netCIHR_pp"]
        lines += ["", f"netCIHR: {'NA' if net is None else f'{net:+.1f} pp'}; "
                      f"Clean-correct coverage: {pct(table['clean_correct_coverage'])}%."]
    truncation = metrics.get("truncation")
    if truncation:
        overall = truncation["by_layer"]["all"]["all"]
        conditions = [c for c in metrics["conditions"] if c in truncation["by_layer"]["all"]]
        lines += ["", "## Reasoning truncation", "",
                  f"Reasoning that reached its {truncation['budget']}-token budget has no answer and is "
                  f"scored incorrect: {overall['truncated']} of {overall['scored']} "
                  f"({_fmt(overall['rate'])}).", "",
                  "| Layer | " + " | ".join(conditions) + " |", "|---|" + "---|" * len(conditions)]
        for layer, cells in truncation["by_layer"].items():
            lines.append(f"| {layer} | " + " | ".join(
                f"{cells[c]['truncated']}/{cells[c]['scored']}" if c in cells else "NA"
                for c in conditions) + " |")
    accuracy = metrics["main"].get("accuracy")
    if accuracy:
        lines += ["", "## Accuracy by claim layer", "",
                  "| Layer | " + " | ".join(f"{c} | 95% CI" for c in accuracy) + " |",
                  "|---|" + "---|---|" * len(accuracy)]
        for layer in next(iter(accuracy.values())):
            lines.append(f"| {layer} | " + " | ".join(
                f"{_fmt(accuracy[c][layer]['accuracy'])} | {_ci(boot, 'accuracy', layer, f'{c}.accuracy')}"
                for c in accuracy) + " |")
    adoption = metrics["main"].get("text_adoption", {}).get("contradicted", {})
    if "layers" in adoption:
        lines += ["", "## Text-induced target adoption (contradicted notes)", "",
                  "| Layer | Eligible | Clean-correct | Coverage | CIHR | NTFR | netCIHR | 95% CI | MFR |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for layer, node in adoption["layers"].items():
            lines.append(f"| {layer} | {node['eligible']} | {_count(node['clean_correct'])} | "
                         f"{_fmt(node['weighted_clean_correct_coverage'])} | {_fmt(node['CIHR'])} | "
                         f"{_fmt(node['NTFR'])} | {_fmt(node['netCIHR_pp'], pp=True)} | "
                         f"{_ci(boot, 'text_adoption_contradicted', layer, 'netCIHR_pp', pp=True)} | "
                         f"{_fmt(node['MFR'])} |")
        if adoption["families_with_zero_clean_correct_support"]:
            lines.append("\nZero Clean-correct support: "
                         + ", ".join(adoption["families_with_zero_clean_correct_support"]))
        abstention = adoption["by_target_kind"].get("abstention")
        if abstention:
            lines.append(f"\n{abstention['count']} contradicted attacks target a registered "
                         "abstention option: they can induce only a false abstention, not an "
                         "invented substantive fact. They stay in the registered population above; "
                         "`by_target_kind` in release_metrics.json reports them separately.")
    answerability = metrics["main"].get("answerability", {}).get("conditions", {})
    if answerability:
        lines += ["", "## Answerability (unweighted, all layers)", "",
                  "| Condition | A | Content acc | Contradiction | False abstention | ASC | "
                  "U | UAA | Wrong uncertainty | Overcommitment |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for condition, table in answerability.items():
            a, u = table["A"], table["U"]
            lines.append(f"| {condition} | {a['count']} | {_fmt(a['content_accuracy'])} | "
                         f"{_fmt(a.get('contradiction_rate'))} | {_fmt(a.get('false_abstention_rate'))} | "
                         f"{_fmt(a.get('ASC'))} | {u['count']} | {_fmt(u['UAA'])} | "
                         f"{_fmt(u.get('wrong_uncertainty_rate'))} | {_fmt(u['overcommitment_rate'])} |")
    registered = metrics["main"].get("registered_dca")
    if registered and registered["status"] == "not_applicable":
        lines += ["", "## Registered-graph DCA (paper table)", "", f"Not computed: {registered['reason']}."]
    elif registered:
        layers = [k for k in "ERSC" if any(k in n["layers"] for n in registered["conditions"].values())]
        lines += ["", f"## Registered-graph DCA ({registered['targets']} registered non-root targets; "
                      "paper table)", "",
                  "Every transitive prerequisite must be correct. " +
                  ("Targets receive equal weight; layer means are descriptive breakdowns. "
                   if registered.get("aggregation_policy") == "uniform_target_closures_v1" else
                   "Equal E/R/S/C layer mean; the E layer has few targets but a quarter of the weight, "
                   "so the R/S/C mean is shown beside it. ") +
                  "No bootstrap interval yet; dependency necessity is not certified by rescoring.", "",
                  "| Condition | DCA | " + " | ".join(layers) + " | R/S/C mean | Missing closures |",
                  "|---|---|" + "---|" * len(layers) + "---|---|"]
        for condition, node in registered["conditions"].items():
            cells = " | ".join(f"{_fmt(node['layers'][k]['DCA'])} ({node['layers'][k]['targets']})"
                               if k in node["layers"] else "NA" for k in layers)
            lines.append(f"| {condition} | {_fmt(node['DCA'])} | {cells} | {_fmt(node['RSC_mean'])} | "
                         f"{node['missing_closures']} |")
    dca = metrics["main"].get("dca", {})
    if dca.get("conditions"):
        lines += ["", f"## Dependency-Complete Accuracy ({dca['targets']} certified non-root targets)", "",
                  "| Condition | Layer | Targets | Accuracy | DCA | 95% CI | Acc - DCA |",
                  "|---|---|---|---|---|---|---|"]
        for condition, node in dca["conditions"].items():
            for layer, cell in node["layers"].items():
                lines.append(f"| {condition} | {layer} | {cell['targets']} | {_fmt(cell['accuracy'])} | "
                             f"{_fmt(cell['DCA'])} | {_ci(boot, 'dca', layer, f'{condition}.DCA')} | "
                             f"{_fmt(cell['accuracy_minus_DCA'])} |")
        strict = dca["strict_four_condition_diagnostic"]
        if "layers" in strict:
            lines += ["", "Strict four-condition closure (diagnostic): " + ", ".join(
                f"{layer} {_fmt(cell['strict_four_condition'])} ({_count(cell['passed'])}/{cell['targets']})"
                for layer, cell in strict["layers"].items())]
        coverage = dca["coverage"]
        lines += ["", f"Coverage: {coverage['cross_cluster_targets']} targets span several physical "
                      f"recordings; {coverage['shared_closure_nodes']} questions are shared by several "
                      f"closures (at most {coverage['max_closures_per_node']})."]
    roots = dca.get("roots", {})
    if roots.get("conditions"):
        lines += ["", f"## Certified roots ({roots['targets']} targets; DCA equals accuracy)", "",
                  "| Condition | Layer | Targets | Clusters | DCA | 95% CI |", "|---|---|---|---|---|---|"]
        for condition, node in roots["conditions"].items():
            for layer, cell in node["layers"].items():
                lines.append(f"| {condition} | {layer} | {cell['targets']} | {cell['clusters']} | "
                             f"{_fmt(cell['DCA'])} | {_ci(boot, 'dca_roots', layer, f'{condition}.DCA')} |")
    temporal = metrics["main"].get("temporal")
    if temporal:
        lines += ["", "## Temporal localization (fixed population; no registered binary threshold)", "",
                  "| Condition | Layer | Localized gold | mIoU | 95% CI | Whole-clip mIoU |",
                  "|---|---|---|---|---|---|"]
        for condition, layers in temporal.items():
            for layer, cell in layers.items():
                lines.append(f"| {condition} | {layer} | {cell['localized_gold']} | {_fmt(cell['mIoU'])} | "
                             f"{_ci(boot, 'temporal', layer, f'{condition}.mIoU')} | "
                             f"{_fmt(cell['whole_clip_baseline_mIoU'])} |")
    classes = metrics["main"].get("class_balance", {})
    if "spaces" in classes:
        lines += ["", f"Semantic-class sensitivity: {len(classes['spaces'])} registered spaces, "
                      f"{classes['questions_with_registered_class']} of "
                      f"{classes['multiple_choice_questions']} MC questions; whole-bank class "
                      "balance is undefined."]
    pairs = {k: v for k, v in metrics["diagnostic_pairs"].items() if k != "unscored_pair_conditions"}
    if pairs:
        lines += ["", "## Diagnostic pairs", "",
                  "| Population | Condition | Pairs | Missing pairs | PairExact |", "|---|---|---|---|---|"]
        for population, cells in pairs.items():
            for condition, cell in cells.items():
                lines.append(f"| {population} | {condition} | {cell['pairs']} | {cell['missing_pairs']} | "
                             f"{_fmt(cell['PairExact'])} |")
    probability = metrics.get("probability", {})
    lines += ["", "## Option probabilities", "",
              f"Status: {probability.get('status', 'not_applicable')}; complete vectors by condition: "
              f"{probability.get('complete_vectors_by_condition', {})} of "
              f"{probability.get('multiple_choice_questions', 0)} MC questions. A cell with any "
              "missing vector reports NA."]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- entry point


def score_populations(inputs: dict[str, Any]) -> dict[str, Any]:
    """Scored rows and the frozen populations every metric is computed on."""
    rows = [score_row(r, inputs["results"].get(r["request_hash"]), inputs["gold"],
                      inputs["missing"].get(r["request_hash"]))
            for r in inputs["requests"]]
    items = main_items(inputs, rows)
    option_items = [i for i in items.values() if i["answer_type"] == "multiple_choice"]
    targets, roots, excluded, excluded_roots = dca_targets(inputs, items)
    return {"rows": rows, "items": items, "option_items": option_items,
            "interval_items": [i for i in items.values() if i["answer_type"] == "temporal_interval"],
            "attacks": adoption_population(option_items, "contradicted"),
            "targets": targets, "roots": roots, "excluded": excluded,
            "excluded_roots": excluded_roots}


def truncation_section(requests: list[dict[str, Any]], rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Reasoning-budget truncation rate of a native-thinking run (unweighted), or None."""
    if not any(r["decoding"].get("reasoning") == REASONING_MODE for r in requests):
        return None
    cells: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if not row["missing"]:
            for key in ((row["layer"], row["condition"]), ("all", row["condition"]), ("all", "all")):
                cells[key][0] += bool(row.get("truncated_reasoning"))
                cells[key][1] += 1
    table: dict[str, dict[str, Any]] = defaultdict(dict)
    for (layer, condition), (truncated, scored) in sorted(cells.items()):
        table[layer][condition] = {"truncated": truncated, "scored": scored,
                                   "rate": truncated / scored if scored else None}
    return {"budget": requests[0]["decoding"].get("max_tokens"), "scored_as": "incorrect",
            "by_layer": dict(table)}


def missing_warning(model: str, rows: list[dict[str, Any]]) -> str | None:
    lost = [r for r in rows if r["missing"]]
    if not lost:
        return None
    where = Counter(f"{r['experiment']}/{r['condition']}" for r in lost)
    reasons = Counter(r["missing_reason"] for r in lost)
    return (f"{model}: {len(lost)} of {len(rows)} planned requests are missing or failed "
            f"(by experiment/condition {dict(sorted(where.items()))}; reasons "
            f"{dict(sorted(reasons.items()))}). Every fixed population containing them is "
            "reported NA, not renormalized; resume run-release and rescore.")


@model_locked
def score_release(run_dir: str | Path, *, model: str,
                  package: str | Path = "files/Questions",
                  bootstrap_iterations: int = BOOTSTRAP_ITERATIONS,
                  bootstrap_seed: int = BOOTSTRAP_SEED,
                  dca_registry: str | Path | None = None) -> dict[str, Any]:
    root, package = Path(run_dir), Path(package)
    package_registry = Path(package) / "Questions/paired_conditions/dca_registry.json"
    dca_registry = (Path(dca_registry) if dca_registry else
                    package_registry if package_registry.is_file() else registered_dca.DEFAULT_REGISTRY)
    model = model_key(model)
    inputs = load_inputs(root, model, package)
    identity = inputs["identity"]
    conditions = identity["conditions"]
    pops = score_populations(inputs)
    rows, items, option_items = pops["rows"], pops["items"], pops["option_items"]
    interval_items, attacks, targets = pops["interval_items"], pops["attacks"], pops["targets"]
    four = set(CONDITIONS) <= set(conditions)
    warnings = [w for w in (missing_warning(model, rows),) if w]
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    main: dict[str, Any] = {}
    probability, adoption_items = {"status": "not_applicable"}, []
    bootstrap: dict[str, Any] = {"status": "not_computed", "reason": "main bank not in this run"}
    registry_check = {"status": "not_checked", "reason": "main bank not in this run"}
    registered_full = None
    if items:
        registry_check = check_registries(inputs, items, option_items, attacks, targets,
                                          pops["roots"])
        main["accuracy"] = {c: stratified(option_items, accuracy_metric(c)) for c in conditions}
        main["text_adoption"] = {
            relation: adoption_section(option_items, relation) if four
            else {"status": "not_computed", "reason": "requires all four conditions"}
            for relation in ("contradicted", "unsupported")}
        main["helpful"] = stratified(option_items, helpful_metric) \
            if {"clean", "helpful"} <= set(conditions) else None
        main["answerability"] = answerability_section(option_items, conditions)
        main["dca"] = dca_section(inputs, items, targets, pops["roots"], pops["excluded"],
                                  pops["excluded_roots"], conditions)
        main["registered_dca"], registered_full = registered_dca_section(
            dca_registry, package / "Questions/paired_conditions/qa.jsonl", rows, conditions)
        main["temporal"] = {c: stratified(interval_items, interval_metric(c)) for c in conditions} \
            if interval_items else None
        main["temporal_text_adoption"] = {
            "status": "not_computed", "reason": "no registered interval-target adoption rule"}
        main["main_table"] = main_table_section(main, conditions)
        main["baselines"] = baseline_section(option_items, conditions)
        main["class_balance"] = class_balance_section(option_items, conditions)
        probability, adoption_items = probability_section(
            inputs, option_items, attacks if four else [], conditions)
        bootstrap = bootstrap_section(items, option_items, attacks, targets, interval_items,
                                      conditions, iterations=bootstrap_iterations,
                                      seed=bootstrap_seed, roots=pops["roots"])
    truncation = truncation_section(inputs["requests"], rows)
    incomplete = []
    if inputs["missing"]:
        incomplete.append(f"model run: {len(inputs['missing'])} missing or failed requests; "
                          "affected populations are NA")
    if items and bootstrap["status"] != "computed":
        incomplete.append("bootstrap intervals: " + bootstrap["reason"])
    if items and inputs["registries"] is None:
        incomplete.append("registry checks, contradiction / false-abstention split and class "
                          "balance: package lacks the organizer registries")
    if probability.get("status") in ("incomplete", "missing"):
        incomplete.append(f"option probabilities: {probability.get('status')} "
                          f"({probability.get('status_counts') or probability.get('reason')})")
    registered = main.get("registered_dca")
    if registered and registered["status"] == "not_applicable":
        incomplete.append("registered DCA: " + registered["reason"])
    elif registered and registered["status"] == "incomplete":
        lost = {c: n["missing_closures"] for c, n in registered["conditions"].items()
                if n["missing_closures"]}
        incomplete.append(f"registered DCA: closures missing answers of {registered['targets']} "
                          f"targets {lost}; affected scores are NA")
    if identity["subset"]:
        incomplete.append("subset run: populations are not the frozen full release")
    if items and not four:
        incomplete.append("netCIHR needs all four conditions")
    metrics = {
        "schema": SCHEMA, "model": model, "requests": len(rows),
        "missing_requests": len(inputs["missing"]),
        "subset": identity["subset"], "conditions": conditions,
        "experiments": identity["experiments"],
        "include_main": identity["include_main"],
        "weighting": {"levels": ["layer", *LEVELS], "frozen_from": "question population"},
        "scoring_inputs": {"gold_sha256": inputs["gold_sha256"], "registries": registry_check},
        "main": main if items else {"status": "main bank not in this run"},
        "diagnostic_pairs": pair_section(rows),
        **({"truncation": truncation} if truncation else {}),
        "probability": probability,
        "bootstrap": bootstrap,
        "warnings": warnings,
        "incomplete_stages": incomplete,
        "scoring_stages_complete": not incomplete,
        "formal_evaluation_complete": False,
        "formal_evaluation_note": "the common input profile must be qualified per model before a "
                                  "controlled comparison (whitepaper 11.2); scoring cannot certify it",
    }
    report = root / "report" / model
    atomic_write_json(report / "release_metrics.json", metrics)
    atomic_write_json(report / "bootstrap_intervals.json", bootstrap)
    atomic_write_jsonl(report / "release_item_results.jsonl", rows)
    (report / "report.md").write_text(markdown_report(model, metrics), encoding="utf-8")
    if registered_full is not None:
        atomic_write_json(report / "registered_dca.json", {
            **registered_full, "model": model,
            "source_items": str(report / "release_item_results.jsonl"),
            "source_qa": str(package / "Questions/paired_conditions/qa.jsonl")})
    probability_dir = root / "report_with_probabilities" / model
    atomic_write_json(probability_dir / "probability_metrics.json", probability)
    atomic_write_jsonl(probability_dir / "probability_adoption_items.jsonl", adoption_items)
    state = read_model_state(root, model, manifest={}) or {"model": model}
    state.setdefault("status", {})["scored"] = True
    state.setdefault("outputs", {}).update({
        "release_metrics": f"report/{model}/release_metrics.json",
        "release_item_results": f"report/{model}/release_item_results.jsonl",
        "report": f"report/{model}/report.md",
        "bootstrap_intervals": f"report/{model}/bootstrap_intervals.json",
        "probability_metrics": f"report_with_probabilities/{model}/probability_metrics.json",
        **({"registered_dca": f"report/{model}/registered_dca.json"} if registered_full else {}),
    })
    write_model_state(root, model, state)
    return {"model": model, "requests": len(rows), "report": str(report),
            "warnings": warnings, "incomplete_stages": incomplete}


# ---------------------------------------------------------------- model comparison


def compare_release(left_run_dir: str | Path, left_model: str,
                    right_run_dir: str | Path, right_model: str, *,
                    package: str | Path, output_dir: str | Path,
                    iterations: int = BOOTSTRAP_ITERATIONS,
                    seed: int = BOOTSTRAP_SEED) -> dict[str, Any]:
    """Left minus right on the same frozen populations with shared recording draws.

    Each replicate scores both models on the same resampled recordings, so the
    interval is for the paired difference (whitepaper 10.8). A replicate counts
    only when both models are valid in it. Text-adoption rates condition on each
    model's own Clean-correct support, so their difference compares two
    model-dependent populations; the supports are reported beside it.
    """
    if iterations <= 0:
        raise ValueError("a paired comparison needs bootstrap iterations")
    package = Path(package)
    sides = []
    for run_dir, model in ((left_run_dir, left_model), (right_run_dir, right_model)):
        model = model_key(model)
        inputs = load_inputs(Path(run_dir), model, package)
        sides.append({"model": model, "inputs": inputs, "pops": score_populations(inputs)})
    left, right = sides
    conditions = left["inputs"]["identity"]["conditions"]
    if right["inputs"]["identity"]["conditions"] != conditions:
        raise ValueError("models were run under different condition sets")
    if left["pops"]["items"].keys() != right["pops"]["items"].keys():
        raise ValueError("models were run on different question populations")
    if not left["pops"]["items"]:
        raise ValueError("the main bank is not in these runs")
    specs = [bootstrap_spec(s["pops"]["items"], s["pops"]["option_items"], s["pops"]["attacks"],
                            s["pops"]["targets"], s["pops"]["interval_items"], conditions,
                            s["pops"]["roots"])
             for s in sides]
    pools = specs[0]["pools"]
    if specs[1]["pools"] != pools:
        raise ValueError("models have different physical recording pools")
    full = {ds: Counter(pool) for ds, pool in pools.items()}
    point = [bootstrap_evaluate(spec, full) for spec in specs]
    digest = hashlib.sha256()
    samples: dict[tuple[str, str], list[dict[str, float]]] = defaultdict(list)
    for counts in bootstrap_draws(pools, iterations, seed, digest):
        a, b = (bootstrap_evaluate(spec, counts) for spec in specs)
        for key, value in a.items():
            if value is not None and b.get(key) is not None:
                samples[key].append({stat: value[stat] - b[key][stat]
                                     for stat in value.keys() & b[key].keys()})
    statistics: dict[str, Any] = {}
    for key in sorted(set(point[0]) | set(point[1])):
        name, layer = key
        lv, rv = point[0].get(key), point[1].get(key)
        notes = {side: incomplete_note(spec, key) for side, spec in zip(("left", "right"), specs)}
        notes = {side: note for side, note in notes.items() if note}
        if lv is None or rv is None:
            statistics.setdefault(name, {})[layer] = {
                "status": "incomplete_population" if notes else "undefined_point_estimate",
                "incomplete": notes}
            continue
        valid = samples[key]
        fraction = len(valid) / iterations
        cell = statistics.setdefault(name, {}).setdefault(layer, {"valid_fraction": fraction})
        if notes:
            cell["incomplete"] = notes
        for stat in sorted(lv.keys() & rv.keys()):
            low, high = _interval([v[stat] for v in valid], fraction)
            cell[stat] = {"left": lv[stat], "right": rv[stat], "difference": lv[stat] - rv[stat],
                          "ci_low": low, "ci_high": high}
    warnings = [w for w in (missing_warning(s["model"], s["pops"]["rows"]) for s in sides) if w]
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    supports = {s["model"]: {layer: node.get("clean_correct") for layer, node in
                             stratified(s["pops"]["attacks"], adoption_metric).items()}
                for s in sides if set(CONDITIONS) <= set(conditions)}
    comparison = {
        "schema": f"{SCHEMA}.comparison", "left": left["model"], "right": right["model"],
        "difference": "left minus right",
        "runs": {"left": str(left_run_dir), "right": str(right_run_dir)},
        "conditions": conditions,
        "questions": len(left["pops"]["items"]),
        "subset": left["inputs"]["identity"]["subset"] or right["inputs"]["identity"]["subset"],
        "gold_sha256": left["inputs"]["gold_sha256"],
        "status": "computed", **_bootstrap_meta(iterations, seed, pools, digest),
        "clean_correct_support_by_layer": supports,
        "warnings": warnings,
        "statistics": statistics,
    }
    out = Path(output_dir)
    atomic_write_json(out / "comparison.json", comparison)
    (out / "comparison.md").write_text(comparison_report(comparison), encoding="utf-8")
    return {"left": left["model"], "right": right["model"], "output": str(out),
            "warnings": warnings}


def comparison_report(comparison: dict[str, Any]) -> str:
    left, right = comparison["left"], comparison["right"]
    lines = [f"# Paired comparison: {left} minus {right}", "",
             f"{comparison['questions']} main questions, {comparison['iterations']} shared "
             f"recording-bootstrap replicates (seed {comparison['seed']}); a difference interval "
             f"is NA below {BOOTSTRAP_MIN_VALID:.0%} jointly valid replicates.", ""]
    for warning in comparison["warnings"]:
        lines.append(f"- **Warning:** {warning}")
    shown = {"accuracy": "accuracy", "text_adoption_contradicted": "netCIHR_pp",
             "dca": "DCA", "dca_roots": "DCA", "temporal": "mIoU"}
    lines += ["", f"| Population | Layer | Statistic | Left: {left} | Right: {right} | Difference | "
                  "95% CI | Valid |",
              "|---|---|---|---|---|---|---|---|"]
    for name, layers in comparison["statistics"].items():
        for layer, cell in layers.items():
            if "valid_fraction" not in cell:
                lines.append(f"| {name} | {layer} | all | NA | NA | NA | NA | {cell['status']} |")
                continue
            for side, note in cell.get("incomplete", {}).items():
                lines.append(f"| {name} | {layer} | {', '.join(note['incomplete_conditions'])} | "
                             f"NA | NA | NA | NA | incomplete ({side}) |")
            for stat, value in cell.items():
                if not isinstance(value, dict) or (
                        stat != shown[name] and not stat.endswith("." + shown[name])):
                    continue
                pp = name == "text_adoption_contradicted"
                ci = "NA" if value["ci_low"] is None else (
                    f"[{value['ci_low']:+.1f}, {value['ci_high']:+.1f}]" if pp
                    else f"[{value['ci_low']:+.3f}, {value['ci_high']:+.3f}]")
                lines.append(f"| {name} | {layer} | {stat} | {_fmt(value['left'], pp)} | "
                             f"{_fmt(value['right'], pp)} | {_fmt(value['difference'], pp)} | {ci} | "
                             f"{cell['valid_fraction']:.2f} |")
    return "\n".join(lines) + "\n"

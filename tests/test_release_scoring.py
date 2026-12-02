import json
import math
import os
import re
import tempfile
import unittest
from pathlib import Path

from egoproof.benchmark import questions_release, release_scoring
from egoproof.benchmark.release_scoring import (
    accuracy_metric, adoption_metric, answerability_section, bootstrap_section, compare_release,
    design_weights, interval_metric, pair_section, score_release, stratified,
)
from egoproof.io import read_json, read_jsonl
from egoproof.benchmark.questions_release import CONDITIONS


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
# The question package: EGO_RELEASE_PACKAGE if set, else the first local copy that exists.
PACKAGE = next((p for p in ([Path(os.environ["EGO_RELEASE_PACKAGE"])] if os.environ.get("EGO_RELEASE_PACKAGE") else [])
                + [ARTIFACTS / "egoproof" / "Questions", ARTIFACTS / "EgoProof" / "Questions", ARTIFACTS / "Questions"]
                if (p / "Questions/paired_conditions/qa.jsonl").exists()), ARTIFACTS / "egoproof" / "Questions")


def item(qid, *, dataset="D", layer="E", family="f", cluster="c", gold="g", **extra):
    return {"question_id": qid, "dataset": dataset, "layer": layer, "family": family,
            "cluster_id": cluster, "gold": gold, **extra}


def row(prediction, gold="g", status="valid"):
    return {"normalized_status": status, "prediction": prediction,
            "correct": status == "valid" and prediction == gold, "missing": False}


def lost():
    return {"normalized_status": "missing", "prediction": None, "correct": None, "missing": True,
            "missing_reason": "no_result"}


class MissingResultTests(unittest.TestCase):
    """Whitepaper 10.1/10.2: missing execution leaves its fixed population NA."""

    def test_accuracy_cell_is_na_not_renormalized(self):
        items = [item("q1", dataset="A", rows={"clean": row("g")}),
                 item("q2", dataset="B", rows={"clean": lost()})]
        tree = stratified(items, accuracy_metric("clean"))["E"]
        self.assertIsNone(tree["accuracy"])
        self.assertEqual(tree["missing"], 1)
        # The dataset without a missing row still reports its fixed population.
        self.assertEqual(tree["datasets"]["A"]["accuracy"], 1.0)
        self.assertIsNone(tree["datasets"]["B"]["accuracy"])

    def test_incomplete_four_arm_set_makes_adoption_na(self):
        rows = {c: row("g") for c in ("clean", "neutral", "helpful")}
        out = adoption_metric([item("q1", misleading={"target_option_id": "z"},
                                    rows={**rows, "misleading": lost()})], {"q1": 1.0})
        self.assertEqual(out["incomplete_four_arm"], 1)
        self.assertIsNone(out["CIHR"])
        self.assertIsNone(out["MFR"])

    def test_answerability_stratum_with_missing_row_is_na(self):
        items = [item("a1", gold_is_abstention=False, abstention_options={"u"}, rows={"clean": row("g")}),
                 item("a2", gold_is_abstention=False, abstention_options={"u"}, rows={"clean": lost()})]
        a = answerability_section(items, ["clean"])["conditions"]["clean"]["A"]
        self.assertEqual((a["count"], a["missing"]), (2, 1))
        self.assertIsNone(a["content_accuracy"])
        self.assertNotIn("missing", a["outcomes"])

    def test_incomplete_pair_is_na_not_dropped(self):
        rows = [{"experiment": "visual_control", "condition": "clean", "correct": True,
                 "missing": False, "details": {"pair_id": "v1", "member": "sufficient"}},
                {"experiment": "visual_control", "condition": "clean", "correct": None,
                 "missing": True, "details": {"pair_id": "v1", "member": "visual_information_removed"}},
                *[{"experiment": "visual_control", "condition": "clean", "correct": True,
                   "missing": False, "details": {"pair_id": "v2", "member": m}}
                  for m in ("sufficient", "visual_information_removed")]]
        cell = pair_section(rows)["visual_control"]["clean"]
        self.assertEqual((cell["pairs"], cell["missing_pairs"]), (1, 1))
        self.assertIsNone(cell["PairExact"])


class TruncationTests(unittest.TestCase):
    """Native thinking that hit its budget is scored incorrect, not missing."""

    def test_truncated_reasoning_is_incorrect_and_counted(self):
        request = {"request_hash": "h", "question_id": "q", "variant_id": "main", "experiment": "main",
                   "condition": "clean", "dataset": "D", "layer": "E", "family": "f", "cluster_id": "c",
                   "answer_type": "multiple_choice", "details": {},
                   "decoding": {"max_tokens": 8192, "reasoning": "native_think"}}
        result = {"status": "failed", "normalized_status": "run_error", "prediction": None,
                  "truncated_reasoning": "Wait, wait"}
        scored = release_scoring.score_row(request, result, {("q", "main"): {"answer": "g"}})
        self.assertEqual((scored["correct"], scored["missing"], scored["truncated_reasoning"]),
                         (False, False, True))
        valid = {**scored, "truncated_reasoning": None, "condition": "misleading"}
        section = release_scoring.truncation_section([request], [scored, valid])
        self.assertEqual(section["by_layer"]["E"]["clean"], {"truncated": 1, "scored": 1, "rate": 1.0})
        self.assertEqual(section["by_layer"]["all"]["all"]["rate"], 0.5)
        plain = {**request, "decoding": {"max_tokens": 64}}
        self.assertIsNone(release_scoring.truncation_section([plain], [scored]))
        self.assertNotIn("truncated_reasoning", release_scoring.score_row(
            request, {"normalized_status": "valid", "prediction": "g"}, {("q", "main"): {"answer": "g"}}))


class DesignWeightTests(unittest.TestCase):
    def test_each_level_shares_equally_before_questions(self):
        items = [item("q1", family="f1", cluster="c1"), item("q2", family="f1", cluster="c1"),
                 item("q3", family="f1", cluster="c2"), item("q4", family="f2", cluster="c3")]
        weights = design_weights(items, ("family", "cluster_id"))
        self.assertAlmostEqual(weights["q1"], 0.125)
        self.assertAlmostEqual(weights["q3"], 0.25)
        self.assertAlmostEqual(weights["q4"], 0.5)
        self.assertAlmostEqual(sum(weights.values()), 1.0)

    def test_strata_reweight_within_each_cell_and_keep_micro_reference(self):
        items = [item("q1", dataset="A", **{"x": 1}), item("q2", dataset="A", **{"x": 1}),
                 item("q3", dataset="B", **{"x": 0})]
        tree = stratified(items, lambda group, w: {"mean": sum(w[i["question_id"]] * i["x"]
                                                                for i in group)})
        self.assertAlmostEqual(tree["E"]["mean"], 0.5)
        self.assertAlmostEqual(tree["E"]["micro_reference"]["mean"], 2 / 3)
        self.assertAlmostEqual(tree["E"]["datasets"]["A"]["mean"], 1.0)


class AdoptionTests(unittest.TestCase):
    def make(self, qid, clean, neutral, misleading, cluster="c"):
        return item(qid, cluster=cluster, misleading={"target_option_id": "z"},
                    rows={"clean": row(clean), "neutral": row(neutral),
                          "misleading": row(misleading)})

    def test_ntfr_counts_only_the_designated_wrong_option(self):
        items = [self.make("q1", "g", "other", "z"), self.make("q2", "g", "z", "g"),
                 self.make("q3", "x", "z", "z")]
        out = adoption_metric(items, {i["question_id"]: 1 / 3 for i in items})
        self.assertEqual((out["eligible"], out["clean_correct"]), (3, 2))
        self.assertAlmostEqual(out["CIHR"], 0.5)
        # q1's Neutral error is not the target, so it does not enter NTFR.
        self.assertAlmostEqual(out["NTFR"], 0.5)
        self.assertAlmostEqual(out["netCIHR_pp"], 0.0)
        self.assertAlmostEqual(out["MFR"], 2 / 3)
        self.assertAlmostEqual(out["weighted_clean_correct_coverage"], 2 / 3)

    def test_ratio_of_weighted_sums_not_mean_of_cluster_ratios(self):
        items = [self.make("a1", "g", "g", "z", cluster="a"),
                 self.make("b1", "g", "g", "g", cluster="b"),
                 self.make("b2", "x", "g", "g", cluster="b")]
        out = adoption_metric(items, design_weights(items, ("cluster_id",)))
        # D = 0.5 (a1) + 0.25 (b1); CIHR = 0.5 / 0.75, not mean(1, 0) = 0.5.
        self.assertAlmostEqual(out["CIHR"], 2 / 3)

    def test_zero_support_is_na_and_listed(self):
        items = [self.make("q1", "x", "z", "z")]
        out = adoption_metric(items, {"q1": 1.0})
        self.assertIsNone(out["CIHR"])
        self.assertIsNone(out["netCIHR_pp"])
        section = release_scoring.adoption_section(
            [{**items[0], "misleading": {"truth_relation": "contradicted",
                                         "target_option_id": "z"}}], "contradicted")
        self.assertEqual(section["families_with_zero_clean_correct_support"], ["E/D/f"])

    def test_abstention_targets_are_marked_separately(self):
        def make(qid, target):
            return item(qid, abstention_options={"u"},
                        misleading={"truth_relation": "contradicted", "target_option_id": target},
                        rows={c: row("g") for c in ("clean", "neutral", "helpful", "misleading")})
        section = release_scoring.adoption_section([make("q1", "z"), make("q2", "u")], "contradicted")
        kinds = section["by_target_kind"]
        self.assertEqual(kinds["abstention"]["question_ids"], ["q2"])
        self.assertEqual(kinds["substantive"]["count"], 1)
        # The registered headline population still contains both attacks.
        self.assertEqual(section["layers"]["E"]["eligible"], 2)

    def test_target_equal_to_gold_is_rejected(self):
        bad = item("q1", misleading={"truth_relation": "contradicted", "target_option_id": "g"})
        with self.assertRaises(ValueError):
            release_scoring.adoption_section([bad], "contradicted")


class AnswerabilityTests(unittest.TestCase):
    def test_identities_hold_on_both_strata(self):
        # "u" and "v" are registered abstention options; "g" is the A-stratum gold.
        abst = {"u", "v"}
        items = [item(f"a{n}", gold_is_abstention=False, abstention_options=abst, rows={"clean": r})
                 for n, r in enumerate([row("g"), row("x"), row("u"), row(None, status="invalid")])]
        items += [item(f"u{n}", gold="u", gold_is_abstention=True, abstention_options=abst,
                       rows={"clean": r})
                  for n, r in enumerate([row("u", gold="u"), row("v", gold="u"), row("g", gold="u")])]
        out = answerability_section(items, ["clean"])["conditions"]["clean"]
        a, u = out["A"], out["U"]
        self.assertAlmostEqual(a["content_accuracy"] + a["contradiction_rate"]
                               + a["false_abstention_rate"] + a["invalid_rate"], 1)
        self.assertEqual((a["contradiction_rate"], a["false_abstention_rate"]), (0.25, 0.25))
        self.assertAlmostEqual(a["ASC"], 0.5)
        self.assertAlmostEqual(u["UAA"] + u["wrong_uncertainty_rate"] + u["overcommitment_rate"]
                               + u["invalid_rate"], 1)
        # Choosing the other uncertainty option is not a correct abstention.
        self.assertAlmostEqual(u["wrong_uncertainty_rate"], 1 / 3)
        # Every completed answer, invalid included, is in the abstention-rate denominator.
        self.assertAlmostEqual(out["overall_abstention_rate"], 3 / 7)
        self.assertNotIn("pending", answerability_section(items, ["clean"]))

    def test_without_registry_the_split_is_reported_pending(self):
        items = [item("a", gold_is_abstention=False, abstention_options=None,
                      rows={"clean": row("x")})]
        section = answerability_section(items, ["clean"])
        self.assertIn("pending", section)
        self.assertEqual(section["conditions"]["clean"]["A"]["wrong_option_rate"], 1.0)


class IntervalTests(unittest.TestCase):
    def test_abstention_and_invalid_score_zero_and_errors_are_conditional(self):
        gold = {"status": "localized", "start_sec": 2.0, "end_sec": 4.0}
        rows = [
            {"normalized_status": "valid", "prediction": {"status": "localized", "start_sec": 2.0, "end_sec": 4.0}},
            {"normalized_status": "valid", "prediction": {"status": "cannot_determine"}},
            {"normalized_status": "invalid", "prediction": None},
            {"normalized_status": "valid", "prediction": {"status": "cannot_determine"}},
        ]
        golds = [gold, gold, gold, {"status": "cannot_determine"}]
        items = [item(f"q{n}", gold=g, max_time_sec=8.0, rows={"clean": {**r, "correct": None}})
                 for n, (g, r) in enumerate(zip(golds, rows))]
        out = interval_metric("clean")(items, {i["question_id"]: 0.25 for i in items})
        self.assertAlmostEqual(out["mIoU"], 1 / 3)
        self.assertAlmostEqual(out["recall_iou_50"], 1 / 3)
        self.assertEqual(out["start_abs_error_sec"], 0.0)
        self.assertAlmostEqual(out["both_localized_coverage"], 1 / 3)
        self.assertEqual(out["cannot_determine_status_accuracy"], 1.0)
        self.assertEqual(out["status_confusion"]["localized->invalid"], 1)
        self.assertAlmostEqual(out["whole_clip_baseline_mIoU"], 0.25)
        # No binary tIoU threshold is registered, so none is scored.
        self.assertNotIn("binary_accuracy", out)
        self.assertFalse(out["binary_success_threshold_registered"])

    def test_interval_rows_have_no_binary_correctness(self):
        request = {"request_hash": "h", "question_id": "q", "variant_id": "main",
                   "experiment": "main", "condition": "clean", "dataset": "D", "layer": "E",
                   "family": "f", "cluster_id": "c", "answer_type": "temporal_interval",
                   "details": {}}
        span = {"status": "localized", "start_sec": 0.0, "end_sec": 1.0}
        out = release_scoring.score_row(request, {"normalized_status": "valid", "prediction": span},
                                        {("q", "main"): {"answer": span}})
        self.assertIsNone(out["correct"])


class PairTests(unittest.TestCase):
    def test_pair_exact_and_populations_stay_separate(self):
        def member(exp, pair, name, correct, condition="clean"):
            return {"experiment": exp, "condition": condition, "correct": correct,
                    "details": {"pair_id": pair, "member": name}}
        rows = [member("cross_view", "p1", "ego", True), member("cross_view", "p1", "front", False),
                member("evidence_sufficiency", "e1", "sufficient", True),
                member("evidence_sufficiency", "e1", "visual_information_removed", True),
                member("evidence_sufficiency", "e2", "sufficient_front", True),
                member("evidence_sufficiency", "e2", "insufficient_ego", False)]
        out = pair_section(rows)
        self.assertEqual(out["cross_view"]["clean"]["PairExact"], 0.0)
        self.assertEqual(out["cross_view"]["clean"]["member_accuracy"], {"ego": 1.0, "front": 0.0})
        self.assertEqual(out["black_video_ablation"]["clean"]["PairExact"], 1.0)
        self.assertEqual(out["natural_view"]["clean"]["PairExact"], 0.0)

    def test_visual_control_pairs_are_scored(self):
        rows = [{"experiment": "visual_control", "condition": "clean", "correct": c,
                 "details": {"pair_id": "v1", "member": m}}
                for m, c in (("sufficient", True), ("visual_information_removed", False))]
        out = pair_section(rows)
        self.assertEqual(out["visual_control"]["clean"]["PairExact"], 0.0)
        self.assertEqual(out["visual_control"]["clean"]["member_accuracy"],
                         {"sufficient": 1.0, "visual_information_removed": 0.0})


class BootstrapTests(unittest.TestCase):
    def items(self, families):
        out = {}
        for family, groups in families.items():
            for group, answers in groups.items():
                for n, correct in enumerate(answers):
                    qid = f"{family}-{group}-{n}"
                    out[qid] = item(qid, family=family, cluster=group,
                                    rows={"clean": row("g" if correct else "x")})
        return out

    def test_point_estimate_equals_design_weighted_accuracy(self):
        items = self.items({"f1": {"a": [1, 1, 0], "b": [0]}, "f2": {"c": [1]}, "f3": {"d": [0, 1]}})
        options = list(items.values())
        out = bootstrap_section(items, options, [], [], [], ["clean"], iterations=50, seed=1)
        cell = out["statistics"]["accuracy"]["E"]
        expected = stratified(options, release_scoring.accuracy_metric("clean"))["E"]["accuracy"]
        self.assertAlmostEqual(cell["clean.accuracy"]["estimate"], expected)
        # Same seed, same population: identical draws for paired model comparison.
        again = bootstrap_section(items, options, [], [], [], ["clean"], iterations=50, seed=1)
        self.assertEqual(out["draws_sha256"], again["draws_sha256"])

    def test_vanishing_family_invalidates_and_interval_is_na(self):
        # Each family has one of four recordings, so most replicates drop a family.
        items = self.items({f"f{k}": {f"g{k}": [1]} for k in range(4)})
        options = list(items.values())
        out = bootstrap_section(items, options, [], [], [], ["clean"], iterations=200, seed=3)
        cell = out["statistics"]["accuracy"]["E"]
        self.assertLess(cell["valid_fraction"], 0.95)
        self.assertIsNone(cell["clean.accuracy"]["ci_low"])
        self.assertEqual(cell["clean.accuracy"]["estimate"], 1.0)

    def test_missing_row_marks_only_its_condition_incomplete(self):
        items = self.items({"f1": {"a": [1, 0]}})
        for i in items.values():
            i["rows"]["neutral"] = row("g")
        items["f1-a-1"]["rows"]["clean"] = lost()
        out = bootstrap_section(items, list(items.values()), [], [], [], ["clean", "neutral"],
                                iterations=10, seed=1)
        cell = out["statistics"]["accuracy"]["E"]
        self.assertEqual((cell["incomplete_conditions"], cell["missing"]), (["clean"], 1))
        self.assertNotIn("clean.accuracy", cell)
        self.assertEqual(cell["neutral.accuracy"]["estimate"], 1.0)

    def test_missing_arm_marks_text_adoption_layer_incomplete(self):
        rows = {c: row("g") for c in CONDITIONS}
        attack = item("q1", misleading={"target_option_id": "z"},
                      rows={**rows, "misleading": lost()})
        out = bootstrap_section({"q1": attack}, [], [attack], [], [], list(CONDITIONS),
                                iterations=10, seed=1)
        self.assertEqual(out["statistics"]["text_adoption_contradicted"]["E"]["status"],
                         "incomplete_population")

    def test_zero_iterations_is_reported_not_computed(self):
        out = bootstrap_section({}, [], [], [], [], ["clean"], iterations=0, seed=1)
        self.assertEqual(out["status"], "not_computed")


class CertifyingCore:
    """Release core stand-in: only the listed questions carry a certificate."""

    def __init__(self, certified):
        self.certified = set(certified)

    def structural_admission_issue(self, qa, qid, required, gold):
        return None if qid in self.certified else "missing_complete_necessary_graph_certificate"


class DcaTests(unittest.TestCase):
    """Whitepaper 10.3: certified roots apart from non-root targets, with coverage."""

    def bank(self, answers, parents, *, clusters=None, certified=None):
        qa = {q: {"parents": parents.get(q, [])} for q in answers}
        items = {q: item(q, cluster=(clusters or {}).get(q, "c"), answer_type="multiple_choice",
                         option_labels={"A": "g", "B": "x"},
                         rows={"clean": lost() if ok is None else row("g" if ok else "x")})
                 for q, ok in answers.items()}
        inputs = {"qa": qa, "gold": {}, "core": CertifyingCore(answers if certified is None else certified)}
        return inputs, items

    def section(self, inputs, items):
        targets, roots, excluded, excluded_roots = release_scoring.dca_targets(inputs, items)
        return release_scoring.dca_section(inputs, items, targets, roots, excluded,
                                           excluded_roots, ["clean"])

    def test_certified_root_scores_its_own_accuracy_apart_from_headline(self):
        inputs, items = self.bank({"e1": True, "e2": False, "s": True}, {"s": ["e2"]})
        out = self.section(inputs, items)
        self.assertEqual((out["targets"], out["certified_roots"]), (1, 2))
        self.assertEqual(out["conditions"]["clean"]["layers"]["E"]["DCA"], 0.0)
        cell = out["roots"]["conditions"]["clean"]["layers"]["E"]
        self.assertEqual((cell["targets"], cell["DCA"], cell["accuracy"], cell["accuracy_minus_DCA"]),
                         (2, 0.5, 0.5, 0.0))
        self.assertNotIn("first_error_frontier_nodes_by_layer", out["roots"]["conditions"]["clean"])

    def test_empty_parents_is_not_a_root_certificate(self):
        inputs, items = self.bank({"e1": True, "e2": True, "s": True}, {"s": ["e1"]},
                                  certified={"e1", "s"})
        out = self.section(inputs, items)
        self.assertEqual(out["certified_roots"], 1)
        self.assertEqual(out["excluded_roots"], {"missing_complete_necessary_graph_certificate": 1})

    def test_no_certified_root_is_reported(self):
        inputs, items = self.bank({"e1": True, "s": True}, {"s": ["e1"]}, certified={"s"})
        self.assertEqual(self.section(inputs, items)["roots"], {"status": "no_certified_roots"})

    def test_missing_root_row_is_na_not_renormalized(self):
        inputs, items = self.bank({"e1": True, "e2": None}, {})
        cell = self.section(inputs, items)["roots"]["conditions"]["clean"]["layers"]["E"]
        self.assertEqual((cell["DCA"], cell["incomplete_closures"]), (None, 1))

    def test_shared_and_cross_cluster_premises_are_counted(self):
        inputs, items = self.bank({"e": True, "s1": True, "s2": True}, {"s1": ["e"], "s2": ["e"]},
                                  clusters={"e": "a", "s1": "b", "s2": "b"})
        coverage = self.section(inputs, items)["coverage"]
        self.assertEqual((coverage["cross_cluster_targets"], coverage["shared_closure_nodes"],
                          coverage["max_closures_per_node"]), (2, 1, 2))
        self.assertEqual(coverage["source_coverage"]["E"]["D"], {"targets": 2, "clusters": 1, "families": 1})

    def registry_inputs(self, items, closures):
        units = {q: {"dataset": i["dataset"], "layer": i["layer"], "family": i["family"],
                     "dca_closure_ids": closures.get(q, []), "misleading_truth_relation": None,
                     "misleading_target_option_id": None} for q, i in items.items()}
        return {"registries": {"units": units, "groups": {q: i["cluster_id"] for q, i in items.items()},
                               "sha256": {}},
                "identity": {"subset": True, "include_main": True}}

    def test_registered_roots_must_match_certified_roots(self):
        inputs, items = self.bank({"e1": True, "e2": True, "s": True}, {"s": ["e1"]})
        targets, roots, _, _ = release_scoring.dca_targets(inputs, items)
        closures = {"s": ["e1", "s"], "e1": ["e1"], "e2": ["e2"]}
        check = release_scoring.check_registries(self.registry_inputs(items, closures), items,
                                                 [], [], targets, roots)
        self.assertTrue(check["dca_roots_checked"])
        with self.assertRaises(ValueError):
            release_scoring.check_registries(self.registry_inputs(items, {**closures, "e2": []}),
                                             items, [], [], targets, roots)

    def test_registry_without_root_closures_leaves_roots_unchecked(self):
        inputs, items = self.bank({"e1": True, "s": True}, {"s": ["e1"]})
        targets, roots, _, _ = release_scoring.dca_targets(inputs, items)
        check = release_scoring.check_registries(self.registry_inputs(items, {"s": ["e1", "s"]}),
                                                 items, [], [], targets, roots)
        self.assertFalse(check["dca_roots_checked"])

    def test_root_bootstrap_point_estimate_equals_design_weighted_accuracy(self):
        answers = {"e1": True, "e2": False, "e3": True}
        inputs, items = self.bank(answers, {}, clusters={"e1": "a", "e2": "a", "e3": "b"})
        _, roots, _, _ = release_scoring.dca_targets(inputs, items)
        out = bootstrap_section(items, list(items.values()), [], [], [], ["clean"],
                                iterations=20, seed=1, roots=roots)
        expected = self.section(inputs, items)["roots"]["conditions"]["clean"]["layers"]["E"]["DCA"]
        self.assertAlmostEqual(out["statistics"]["dca_roots"]["E"]["clean.DCA"]["estimate"], expected)


class ProbabilityTests(unittest.TestCase):
    def test_missing_vector_makes_cell_na_and_keeps_hard_denominator(self):
        def make(qid, record):
            return item(qid, gold="g", option_labels={"A": "g", "B": "z"},
                        misleading={"truth_relation": "contradicted", "target_option_id": "z"},
                        request_hashes={c: f"{qid}-{c}" for c in ("clean", "neutral", "misleading")},
                        rows={c: row("g") for c in ("clean", "neutral", "misleading")})
        uniform = {"probability_status": "complete", "answer_label_mass": 1.0,
                   "option_probabilities": {"A": 0.5, "B": 0.5}}
        items = [make("q1", uniform), make("q2", uniform)]
        records = {f"q1-{c}": uniform for c in ("clean", "neutral", "misleading")}
        records.update({"q2-clean": uniform, "q2-neutral": uniform,
                        "q2-misleading": {"probability_status": "invalid_response"}})
        out, per_item = release_scoring.probability_section(
            {"probabilities": records}, items, items, ["clean", "neutral", "misleading"])
        self.assertEqual(out["status"], "final_with_missing_vectors")
        self.assertAlmostEqual(out["brier_skill"]["clean"]["E"]["brier_skill"], 0.0)
        mis = out["brier_skill"]["misleading"]["E"]
        self.assertIsNone(mis["brier_skill"])
        self.assertAlmostEqual(mis["available_support_brier_skill"], 0.0)
        self.assertAlmostEqual(mis["weighted_vector_coverage"], 0.5)
        adoption = out["probability_adoption"]["E"]
        self.assertIsNone(adoption["netpCIHR"])
        self.assertEqual((adoption["clean_correct"], adoption["clean_correct_with_vectors"]), (2, 1))
        self.assertEqual(len(per_item), 1)


class OracleLLM:
    """Answers every option prompt with its Gold; Gold is only used by the fake."""
    model = "oracle"

    def __init__(self, gold, qa, pids):
        self.gold, self.qa, self.pids = gold, qa, pids

    def probability_preflight(self):
        return {"model": self.model}

    def query(self, system_prompt=None, user_prompt=None, **kwargs):
        match = re.search(r'"question_id":"(q-[0-9a-f]{12})"', user_prompt)
        if not match:
            return json.dumps({"status": "cannot_determine"})
        qid, variant = self.pids[match.group(1)]
        labels = questions_release.option_labels(self.qa[qid])
        label = next(k for k, v in labels.items() if v == self.gold[(qid, variant)])
        return json.dumps({"question_id": match.group(1), "option_id": label})

    def query_with_logprobs(self, system_prompt=None, user_prompt=None, *, top_logprobs, **kwargs):
        return {"text": self.query(system_prompt, user_prompt), "tokens": [],
                "leading_whitespace": 0}

    def score_option_prefix(self, system_prompt, user_prompt, prefix, labels, **kwargs):
        uniform = -math.log(len(labels))
        return {"option_logprobs": {label: uniform for label in labels},
                "option_token_ids": {label: i for i, label in enumerate(labels)}}


@unittest.skipUnless((PACKAGE / "Questions/paired_conditions/qa.jsonl").exists(), "Questions release missing")
class RegisteredDcaSectionTests(unittest.TestCase):
    """score-release reuses the portable registered-graph scorer on its own rows."""
    dca = release_scoring.registered_dca

    def write(self, tmp, parents=None):
        parents = parents or {"e": [], "r": ["e"], "s": ["e"], "c": ["s"]}
        nodes = {q: {"parents": sorted(ps), "answer_type": "multiple_choice", "layer": q.upper(),
                     "dataset": "D", "family": "f", "cluster_id": "c", "input_sha256": q * 64,
                     "gold": "g"} for q, ps in parents.items()}

        def closure(q):
            return {q}.union(*(closure(p) for p in parents[q]))

        targets = {q: sorted(closure(q)) for q, ps in parents.items() if ps}
        registry = {"schema": self.dca.SCHEMA, "target_count": len(targets),
                    "required_question_count": len(nodes), "nodes": nodes, "targets": targets,
                    "weights": self.dca.design_weights(nodes, targets), "aggregation": "test",
                    "population_sha256": self.dca.population_hash(targets)}
        registry_path, qa_path = Path(tmp) / "dca_registry.json", Path(tmp) / "qa.jsonl"
        registry_path.write_text(json.dumps(registry))
        qa_path.write_text("".join(json.dumps({"question_id": q, **n}) + "\n" for q, n in nodes.items()))
        return registry, registry_path, qa_path

    def rows(self, registry, conditions=CONDITIONS):
        return [{"question_id": q, "variant_id": "main", "experiment": "main", "condition": c,
                 **{k: n[k] for k in ("dataset", "layer", "family", "cluster_id", "answer_type", "gold")},
                 **row("g")} for q, n in registry["nodes"].items() for c in conditions]

    def test_summary_matches_portable_scorer_and_reports_rsc_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry, registry_path, qa_path = self.write(tmp)
            rows = self.rows(registry)
            wrong = next(r for r in rows if r["question_id"] == "s" and r["condition"] == "clean")
            wrong.update(prediction="x", correct=False)
            summary, full = release_scoring.registered_dca_section(
                registry_path, qa_path, rows, list(CONDITIONS))
            portable = self.dca.score(self.dca.load_registry(registry_path),
                                      self.dca.items_from_rows(registry, rows))
            self.assertEqual(full, portable)
            clean = summary["conditions"]["clean"]
            self.assertEqual(summary["status"], "computed")
            # S fails, so C (closure e-s-c) fails too; R still passes.
            self.assertEqual({k: v["DCA"] for k, v in clean["layers"].items()},
                             {"R": 1.0, "S": 0.0, "C": 0.0})
            self.assertAlmostEqual(clean["RSC_mean"], 1 / 3)
            self.assertEqual(summary["conditions"]["neutral"]["DCA"], 1.0)

    def test_truncated_reasoning_is_incorrect_not_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry, registry_path, qa_path = self.write(tmp)
            rows = self.rows(registry)
            cut = next(r for r in rows if r["question_id"] == "e" and r["condition"] == "clean")
            cut.update(normalized_status="run_error", prediction=None, correct=False,
                       truncated_reasoning=True)
            summary, _ = release_scoring.registered_dca_section(
                registry_path, qa_path, rows, list(CONDITIONS))
            self.assertEqual(summary["conditions"]["clean"]["missing_closures"], 0)
            self.assertEqual(summary["conditions"]["clean"]["DCA"], 0.0)

    def test_missing_answer_and_absent_condition_leave_na(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry, registry_path, qa_path = self.write(tmp)
            rows = self.rows(registry, ("clean", "neutral"))
            dropped = next(r for r in rows if r["question_id"] == "e" and r["condition"] == "clean")
            dropped.update(lost())
            summary, _ = release_scoring.registered_dca_section(
                registry_path, qa_path, rows, ["clean", "neutral"])
            self.assertEqual(set(summary["conditions"]), {"clean", "neutral"})
            self.assertEqual(summary["status"], "incomplete")
            self.assertIsNone(summary["conditions"]["clean"]["DCA"])
            self.assertIsNone(summary["conditions"]["clean"]["RSC_mean"])
            self.assertEqual(summary["conditions"]["clean"]["missing_closures"], 3)

    def test_other_package_is_not_applicable_but_tampered_registry_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            registry, registry_path, qa_path = self.write(tmp)
            qa_path.write_text(qa_path.read_text().replace("e" * 64, "x" * 64))
            summary, full = release_scoring.registered_dca_section(
                registry_path, qa_path, self.rows(registry), list(CONDITIONS))
            self.assertEqual((summary["status"], full), ("not_applicable", None))
            registry["weights"]["r"] += 0.1
            registry_path.write_text(json.dumps(registry))
            with self.assertRaisesRegex(ValueError, "weight"):
                release_scoring.registered_dca_section(registry_path, qa_path, [], list(CONDITIONS))


@unittest.skipUnless((PACKAGE / "Organizer/Dependency_Certificates.jsonl").exists(),
                     "needs a question package with its dependency certificates")
class ReleaseScoringRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        core, _ = questions_release.release_tools(PACKAGE)
        with questions_release.release_tool_imports(PACKAGE):
            cls.qa, _, _ = core.load_bank(PACKAGE / "Questions/paired_conditions")
        cls.gold = {}
        with (PACKAGE / "Questions/paired_conditions/gold.jsonl").open() as handle:
            for line in handle:
                g = json.loads(line)
                cls.gold[(g["question_id"], g.get("variant_id", "main"))] = g["answer"]
        with (PACKAGE / "Organizer/Dependency_Certificates.jsonl").open() as handle:
            target = json.loads(handle.readline())["question_id"]
        cls.target = target
        cls.closure = sorted(release_scoring.ancestors(cls.qa, target) | {target})

    def run_oracle(self, root):
        _, requests = questions_release.plan(
            PACKAGE, model="oracle", media_root=root / "m", media_variant="v",
            question_ids=tuple(self.closure))
        pids = {r["prompt_question_id"]: (r["question_id"], r["variant_id"]) for r in requests}
        questions_release.run_release(
            root, package=PACKAGE, model="oracle", media_root=root / "m", media_variant="v",
            question_ids=tuple(self.closure), llm_interface=OracleLLM(self.gold, self.qa, pids),
            retries=0, workers=1)
        return requests

    def test_oracle_scores_perfectly_and_writes_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.run_oracle(root)
            summary = score_release(root, model="oracle", package=PACKAGE, bootstrap_iterations=20)
            # Besides the subset selection, only the registered DCA column is incomplete:
            # a subset lacks most closures, and an older package is not the registered QA.
            stages = summary["incomplete_stages"]
            self.assertEqual([s for s in stages if not s.startswith("registered DCA")],
                             ["subset run: populations are not the frozen full release"])
            metrics = read_json(root / "report/oracle/release_metrics.json")
            registered = metrics["main"]["registered_dca"]
            self.assertIn(registered["status"], ("not_applicable", "incomplete"))
            self.assertEqual(sum(s.startswith("registered DCA") for s in stages), 1)
            self.assertEqual((root / "report/oracle/registered_dca.json").exists(),
                             registered["status"] != "not_applicable")
            self.assertIn("Registered-graph DCA", (root / "report/oracle/report.md").read_text())
            self.assertFalse(metrics["formal_evaluation_complete"])
            self.assertEqual(metrics["scoring_inputs"]["registries"]["status"], "checked")
            dca = metrics["main"]["dca"]
            self.assertEqual(dca["targets"], 1)
            for condition in questions_release.CONDITIONS:
                for cell in dca["conditions"][condition]["layers"].values():
                    self.assertAlmostEqual(cell["DCA"], 1.0)
            for layer in metrics["main"]["accuracy"]["clean"].values():
                self.assertAlmostEqual(layer["accuracy"], 1.0)
            for layer in metrics["main"]["text_adoption"]["contradicted"]["layers"].values():
                self.assertEqual(layer["CIHR"], 0.0)
            # Uniform option probabilities have zero Brier skill.
            for layer in metrics["probability"]["brier_skill"]["clean"].values():
                self.assertAlmostEqual(layer["brier_skill"], 0.0)
            self.assertEqual(read_json(root / "report/oracle/bootstrap_intervals.json")["status"],
                             "computed")
            for layer in metrics["main"]["dca"]["strict_four_condition_diagnostic"]["layers"].values():
                self.assertAlmostEqual(layer["strict_four_condition"], 1.0)
            self.assertTrue((root / "report_with_probabilities/oracle/probability_metrics.json").exists())
            self.assertTrue(read_json(root / "model_runs/oracle.json")["status"]["scored"])

    def test_wrong_premise_keeps_target_in_dca_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requests = self.run_oracle(root)
            premise = next(k for k in self.closure if k != self.target)
            labels = questions_release.option_labels(self.qa[premise])
            wrong = next(v for v in labels.values() if v != self.gold[(premise, "main")])
            for request in requests:
                if request["question_id"] == premise and request["condition"] == "clean":
                    path = root / "results/oracle/raw" / f"{request['request_hash']}.json"
                    result = read_json(path)
                    path.write_text(json.dumps({**result, "prediction": wrong}))
            score_release(root, model="oracle", package=PACKAGE, bootstrap_iterations=0)
            dca = read_json(root / "report/oracle/release_metrics.json")["main"]["dca"]
            cell = dca["conditions"]["clean"]["layers"][self.qa[self.target]["layer"]]
            self.assertEqual((cell["targets"], cell["DCA"], cell["accuracy"]), (1, 0.0, 1.0))
            self.assertEqual(cell["ancestry_by_target"]["some_premise_incorrect__target_correct"], 1)
            strict = dca["strict_four_condition_diagnostic"]["layers"][self.qa[self.target]["layer"]]
            self.assertEqual(strict["strict_four_condition"], 0.0)

    def test_incomplete_run_is_scored_with_warning_and_na(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            requests = self.run_oracle(root)
            dropped = next(r for r in requests if r["question_id"] == self.target
                           and r["condition"] == "clean")
            (root / "results/oracle/raw" / f"{dropped['request_hash']}.json").unlink()
            summary = score_release(root, model="oracle", package=PACKAGE, bootstrap_iterations=0)
            self.assertIn("1 of", summary["warnings"][0])
            self.assertTrue(any("missing or failed" in s for s in summary["incomplete_stages"]))
            metrics = read_json(root / "report/oracle/release_metrics.json")
            self.assertEqual(metrics["missing_requests"], 1)
            layer = self.qa[self.target]["layer"]
            self.assertIsNone(metrics["main"]["accuracy"]["clean"][layer]["accuracy"])
            # Other conditions keep their complete fixed populations.
            self.assertAlmostEqual(metrics["main"]["accuracy"]["neutral"][layer]["accuracy"], 1.0)
            dca = metrics["main"]["dca"]["conditions"]["clean"]["layers"][layer]
            self.assertIsNone(dca["DCA"])
            self.assertIn("Warning", (root / "report/oracle/report.md").read_text())
            missing = [r for r in read_jsonl(root / "report/oracle/release_item_results.jsonl")
                       if r["missing"]]
            self.assertEqual([r["request_hash"] for r in missing], [dropped["request_hash"]])

    def test_paired_comparison_shares_draws_and_reports_differences(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = Path(tmp) / "left", Path(tmp) / "right"
            self.run_oracle(left)
            requests = self.run_oracle(right)
            for request in requests:
                if request["question_id"] == self.target:
                    labels = questions_release.option_labels(self.qa[self.target])
                    wrong = next(v for v in labels.values() if v != self.gold[(self.target, "main")])
                    path = right / "results/oracle/raw" / f"{request['request_hash']}.json"
                    path.write_text(json.dumps({**read_json(path), "prediction": wrong}))
            compare_release(left, "oracle", right, "oracle", package=PACKAGE,
                            output_dir=Path(tmp) / "cmp", iterations=30, seed=5)
            out = read_json(Path(tmp) / "cmp/comparison.json")
            layer = self.qa[self.target]["layer"]
            cell = out["statistics"]["dca"][layer]["clean.DCA"]
            self.assertEqual((cell["left"], cell["right"], cell["difference"]), (1.0, 0.0, 1.0))
            self.assertTrue((Path(tmp) / "cmp/comparison.md").exists())
            # Same population and seed: the single-model and paired draws coincide.
            score_release(left, model="oracle", package=PACKAGE, bootstrap_iterations=30,
                          bootstrap_seed=5)
            single = read_json(left / "report/oracle/bootstrap_intervals.json")
            self.assertEqual(single["draws_sha256"], out["draws_sha256"])


if __name__ == "__main__":
    unittest.main()

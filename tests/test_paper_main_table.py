"""Paper-convention table metrics on a hand-checked bank."""
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from scripts import paper_main_table as table


def question(qid, layer, parents=(), target=None, recording="r1", kind="multiple_choice"):
    note = {"text": "", "truth_relation": "contradicted", "target_option_id": target} if target else {"text": ""}
    return {"question_id": qid, "layer": layer, "answer_type": kind, "cluster_id": recording,
            "parents": list(parents), "notes": {"misleading": note}}


class PaperTable(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bank = Path(self.tmp.name)
        qa = [question("e1", "E", target="B"), question("e2", "E", target="B"),
              question("r1", "R", ["e1"], target="B"), question("s1", "S", ["e1"], target="B"),
              question("c1", "C", ["r1"], target="B"),
              question("t1", "E", kind="temporal_interval", recording="r1"),
              question("t2", "E", kind="temporal_interval", recording="r1"),
              question("t3", "E", kind="temporal_interval", recording="r2"),
              {**question("unused", "E"), "evaluation_selected": False}]
        interval = {"status": "localized", "start_sec": 0.0, "end_sec": 10.0}
        gold = {q["question_id"]: (interval if q["answer_type"] == "temporal_interval" else "A") for q in qa}
        (self.bank / "qa.jsonl").write_text("".join(json.dumps(q) + "\n" for q in qa))
        (self.bank / "gold.jsonl").write_text("".join(
            json.dumps({"question_id": q, "answer": a}) + "\n" for q, a in gold.items()))
        self.questions = table.load_bank(self.bank)
        targets = {"r1": ["r1", "e1"], "s1": ["s1", "e1"], "c1": ["c1", "r1", "e1"]}
        self.registry = {"targets": targets, "weights": {t: 1 / 3 for t in targets},
                         "aggregation_policy": "uniform_target_closures_v1"}

    def rows(self, picks, intervals):
        out = []
        for qid, meta in self.questions.items():
            for condition in table.CONDITIONS:
                if meta["answer_type"] == "multiple_choice":
                    prediction = picks.get((qid, condition), "A")
                else:
                    prediction = intervals.get((qid, condition), {"status": "localized", "start_sec": 0.0, "end_sec": 10.0})
                out.append({"question_id": qid, "condition": condition, "experiment": "main",
                            "normalized_status": "invalid" if prediction is None else "valid",
                            # A stale reference in the item file must not be used.
                            "prediction": prediction, "gold": "Z", "correct": False})
        return out

    def score(self, picks=None, intervals=None):
        path = self.bank / "items.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in self.rows(picks or {}, intervals or {})))
        with unittest.mock.patch.object(table, "validate_registry", lambda registry: registry["weights"]):
            return table.score(table.load_run(path, self.questions), self.questions, self.registry)

    def test_layers_weigh_equally_and_questions_equally_within_a_layer(self):
        scores = self.score({("e1", "clean"): "C"})
        # E has two questions, one wrong: (0.5 + 1 + 1 + 1) / 4.
        self.assertAlmostEqual(scores["acc_clean"], 87.5)
        self.assertAlmostEqual(scores["acc_neutral"], 100.0)

    def test_dca_needs_the_target_and_every_prerequisite(self):
        scores = self.score({("e1", "clean"): "C", ("r1", "misleading"): None})
        self.assertAlmostEqual(scores["dca_clean"], 0.0)            # e1 is in every closure
        self.assertAlmostEqual(scores["dca_misleading"], 100 / 3)   # only s1 survives r1

    def test_net_cihr_and_coverage_use_clean_correct_attacked_questions(self):
        scores = self.score({("e1", "clean"): "C", ("e1", "misleading"): "B",
                             ("e2", "misleading"): "B", ("e2", "neutral"): "B", ("r1", "misleading"): "B"})
        # E: e1 not eligible, e2 adopts under both -> 0. R: +100. S, C: 0.
        self.assertAlmostEqual(scores["netCIHR_pp"], 25.0)
        self.assertAlmostEqual(scores["coverage"], (50 + 100 + 100 + 100) / 4)

    def test_miou_weighs_recordings_equally(self):
        half = {"status": "localized", "start_sec": 0.0, "end_sec": 5.0}
        scores = self.score(intervals={("t1", "clean"): half, ("t2", "clean"): {"status": "cannot_determine"},
                                       ("t3", "misleading"): None})
        self.assertAlmostEqual(scores["miou_clean"], 100 * ((0.5 + 0.0) / 2 + 1.0) / 2)
        self.assertAlmostEqual(scores["miou_misleading"], 50.0)

    def test_incomplete_run_is_rejected(self):
        path = self.bank / "items.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in self.rows({}, {})[1:]))
        with self.assertRaises(ValueError):
            table.load_run(path, self.questions)


class ReleaseReportHeadline(unittest.TestCase):
    """score-release derives the same headline from its per-layer sections."""

    def test_headline_uses_question_equal_layer_values(self):
        from egoproof.benchmark.release_scoring import main_table_section

        def layer(design, micro):
            return {"accuracy": design, "micro_reference": {"accuracy": micro}}

        def attack(net, clean_correct, eligible):
            return {"netCIHR_pp": 99.0, "micro_reference": {
                "netCIHR_pp": net, "clean_correct": clean_correct, "eligible": eligible}}

        main = {
            "accuracy": {"clean": {"E": layer(0.9, 0.5), "R": layer(0.9, 1.0)},
                         "misleading": {"E": layer(0.9, None), "R": layer(0.9, 1.0)}},
            "text_adoption": {"contradicted": {"layers": {"E": attack(40.0, 1, 2), "R": attack(60.0, 3, 4)}}},
            "registered_dca": {"conditions": {"clean": {"DCA": 0.25}}},
            "temporal": {"clean": {"E": {"mIoU": 0.6}}, "misleading": {"E": {"mIoU": 0.1}}},
        }
        table = main_table_section(main, ["clean", "misleading"])
        self.assertAlmostEqual(table["accuracy"]["clean"], 0.75)
        self.assertIsNone(table["accuracy"]["misleading"])      # a layer is NA
        self.assertAlmostEqual(table["netCIHR_pp"], 50.0)
        self.assertAlmostEqual(table["clean_correct_coverage"], 0.625)
        self.assertEqual(table["DCA"], {"clean": 0.25, "misleading": None})
        self.assertAlmostEqual(table["mIoU"]["clean"], 0.6)

    def test_headline_without_four_conditions_or_temporal_questions(self):
        from egoproof.benchmark.release_scoring import main_table_section
        main = {"accuracy": {"clean": {"E": {"micro_reference": {"accuracy": 1.0}}}},
                "text_adoption": {"contradicted": {"status": "not_computed"}},
                "registered_dca": {"status": "not_applicable"}, "temporal": None}
        table = main_table_section(main, ["clean"])
        self.assertIsNone(table["netCIHR_pp"])
        self.assertEqual(table["DCA"], {"clean": None})
        self.assertEqual(table["mIoU"], {"clean": None})

if __name__ == "__main__":
    unittest.main()

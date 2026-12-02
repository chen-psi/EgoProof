"""SC port parity with the frozen baseline, prefix location and aggregation."""
import importlib
import json
import math
import random
import sys
import unittest
from pathlib import Path

from egoproof.benchmark import self_consistency as sc

FROZEN = (Path(__file__).resolve().parents[1] / sc.SOURCE).parent


def frozen():
    sys.path.insert(0, str(FROZEN))
    try:
        return importlib.import_module("published_video_baselines_v1")
    finally:
        sys.path.remove(str(FROZEN))


def random_answer(rng, options, maximum):
    roll = rng.random()
    if options:
        if roll < 0.1:
            return None
        if roll < 0.15:
            return {"option_id": "Z"}
        return {"option_id": rng.choice(options)}
    if roll < 0.1:
        return None
    if roll < 0.3:
        return {"status": "cannot_determine"}
    a = rng.choice([0, 1, 2, 5, 7.5, 30]); b = a + rng.choice([0, 1, 3, 10, 80])
    return {"status": "localized", "start_sec": a, "end_sec": b}


@unittest.skipUnless(FROZEN.is_dir(), "frozen baseline source is not in this checkout")
class Parity(unittest.TestCase):
    def test_schema_matches_frozen(self):
        old = frozen()
        from contrastive_evidence import obj  # noqa: imported by the frozen module
        for options in (["A", "B", "C"], None):
            expected = obj(dict(reasoning=dict(type="string"), answer=old.answer_schema(options)))
            self.assertEqual(sc.sample_schema(options), expected)

    def test_output_and_vote_match_frozen(self):
        old = frozen()
        rng = random.Random(7)
        for trial in range(3000):
            options = ["A", "B", "C", "D"] if trial % 2 else None
            maximum = 40.0
            pool = [random_answer(rng, options, maximum) for _ in range(5)]
            mine = [{**sc.output(v, options, maximum), "seed": i} for i, v in enumerate(pool)]
            theirs = [old.output(v, options, maximum) for v in pool]
            self.assertEqual([m["prediction"] for m in mine], [t["prediction"] for t in theirs])
            for k in (3, 5):
                a, b = sc.vote(mine[:k], options), old.vote(theirs[:k], options)
                self.assertEqual(a, b)

    def test_prompt_suffix_is_frozen_text(self):
        captured = []
        old = frozen()
        old.cot(lambda *a: captured.append(a) or {}, "Q", ["A", "B"], 10, seed=3, temperature=.7)
        stage, instruction, payload, schema, max_tokens, sampling = captured[0]
        rendered = instruction + "\nReturn JSON fields in this order: " + ", ".join(schema["properties"])
        request = {"release_prompt": "Q"}
        self.assertEqual(sc.sample_prompt(request), rendered)
        self.assertEqual(max_tokens, sc.MAX_TOKENS)
        self.assertEqual(sampling["temperature"], sc.TEMPERATURE)
        self.assertEqual(sampling["seed"], 3)


class Prefix(unittest.TestCase):
    def test_compact_and_spaced(self):
        raw = json.dumps({"reasoning": "say \"option_id\": \"A\" here", "answer": {"option_id": "C"}},
                         separators=(",", ":"))
        self.assertEqual(sc.sample_answer_prefix(raw, "C"), raw[:-len('C"}}')])
        spaced = '{ "reasoning" : "x" , "answer" : { "option_id" : "B" } }'
        self.assertTrue(sc.sample_answer_prefix(spaced, "B").endswith('"option_id" : "'))
        with self.assertRaises(ValueError):
            sc.sample_answer_prefix(raw, "A")


class Aggregate(unittest.TestCase):
    def test_mean_of_samples(self):
        class Provider:
            def score_option_prefix(self, system, user, prefix, labels, **kw):
                p = {"A": 0.6, "B": 0.3} if prefix.endswith('"') and "first" in prefix else {"A": 0.2, "B": 0.7}
                return {"option_logprobs": {k: math.log(v) for k, v in p.items()},
                        "option_token_ids": {"A": 1, "B": 2}}
        raws = ['{"reasoning":"first","answer":{"option_id":"A"}}',
                '{"reasoning":"second","answer":{"option_id":"B"}}',
                '{"reasoning":"bad"']
        samples = [{"prediction": {"option_id": "A"}, "seed": 0},
                   {"prediction": {"option_id": "B"}, "seed": 1},
                   {"prediction": None, "seed": 2}]
        result = {"sc_samples": samples, "sc_sample_raw": raws, "sc_k": 5, "prediction_label": "A"}
        request = {"option_labels": {"A": "a", "B": "b"}, "system_prompt": None, "release_prompt": "Q"}
        record = sc.score(request, result, Provider(), {}, {"model": "m"},
                          {"scoring_model": {"model": "m"}}, 0)
        self.assertEqual(record["probability_status"], "complete")
        self.assertEqual(record["samples_scored"], 2)
        self.assertAlmostEqual(record["option_probabilities"]["A"], 0.4 / 0.9)
        self.assertAlmostEqual(record["answer_label_mass"], 0.9)


class Pool(unittest.TestCase):
    def test_sc3_reads_sc5_samples_and_scores(self):
        import os
        import tempfile

        class Provider:
            model = "m"
            calls = 0

            def __init__(self):
                self.client = self

            @property
            def chat(self):
                return self

            @property
            def completions(self):
                return self

            def _build_messages(self, system, user, kw):
                return [{"role": "user", "content": user}], kw

            def create(self, **kw):
                Provider.calls += 1
                seed = kw["seed"]
                text = json.dumps({"reasoning": f"r{seed}",
                                   "answer": {"option_id": "AB"[seed % 2 if seed < 4 else 0]}})
                msg = type("M", (), {"content": text})
                choice = type("C", (), {"message": msg, "finish_reason": "stop"})
                return type("R", (), {"choices": [choice], "usage": None})

            def score_option_prefix(self, system, user, prefix, labels, **kw):
                Provider.calls += 1
                return {"option_logprobs": {"A": math.log(.5), "B": math.log(.4)},
                        "option_token_ids": {"A": 1, "B": 2}}

        request = {"request_id": "r", "model": "m", "system_prompt": None, "release_prompt": "Q",
                   "answer_type": "multiple_choice", "option_labels": {"A": "a", "B": "b"},
                   "max_time_sec": 10.0, "media": [], "media_variant": "v",
                   "video_sampling": {}, "prompt_question_id": "q-1"}
        base = {"request_hash": "h"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "self_consistency_5"
            five = sc.execute({**request, "mitigation": "self_consistency_5"}, Provider(), {}, base)
            prob5 = sc.score({**request, "mitigation": "self_consistency_5"}, five, Provider(), {},
                             {"model": "m"}, {"scoring_model": {"model": "m"}}, 0)
            (root / "requests").mkdir(parents=True)
            (root / "requests/m.jsonl").write_text(json.dumps({"request_id": "r", "request_hash": "h5"}))
            for kind, value in (("raw", five), ("probabilities", prob5)):
                (root / f"results/m/{kind}").mkdir(parents=True)
                (root / f"results/m/{kind}/h5.json").write_text(json.dumps(value))
            os.environ[sc.POOL_ENV] = str(root)
            try:
                before = Provider.calls
                three = sc.execute({**request, "mitigation": "self_consistency_3"}, Provider(), {}, base)
                prob3 = sc.score({**request, "mitigation": "self_consistency_3"}, three, Provider(), {},
                                 {"model": "m"}, {"scoring_model": {"model": "m"}}, 0)
            finally:
                del os.environ[sc.POOL_ENV]
        self.assertEqual(Provider.calls, before)  # nothing generated or scored again
        self.assertEqual(three["sc_sample_raw"], five["sc_sample_raw"][:3])
        self.assertEqual(five["sc_vote"]["vote_counts"], {"A": 3, "B": 2})
        self.assertEqual(three["sc_vote"]["vote_counts"], {"A": 2, "B": 1})
        self.assertEqual(prob3["sample_scores_reused"], 3)
        self.assertEqual(prob3["probability_status"], "complete")


if __name__ == "__main__":
    unittest.main()

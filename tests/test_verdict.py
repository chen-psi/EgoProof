import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from egoproof.benchmark import questions_release, verdict
from egoproof.benchmark.questions_release import plan, run_release
from egoproof.io import read_json, read_jsonl


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
# The question package: EGO_RELEASE_PACKAGE if set, else the first local copy that exists.
PACKAGE = next((p for p in ([Path(os.environ["EGO_RELEASE_PACKAGE"])] if os.environ.get("EGO_RELEASE_PACKAGE") else [])
                + [ARTIFACTS / "egoproof" / "Questions", ARTIFACTS / "EgoProof" / "Questions", ARTIFACTS / "Questions"]
                if (p / "Questions/paired_conditions/qa.jsonl").exists()), ARTIFACTS / "egoproof" / "Questions")
PROMPT = "Question:\nWhich?\n\nOptions:\nA. x\nB. y\n\nAnswer with JSON only: {}"


def choice(text, index=0, finish="stop", stop="\n"):
    return SimpleNamespace(index=index, message=SimpleNamespace(content=text),
                           finish_reason=finish, stop_reason=stop)


def response(choices):
    return SimpleNamespace(choices=choices, usage=SimpleNamespace(prompt_tokens=10,
                                                                  completion_tokens=2))


class FakeCompletions:
    """Base calls end after ``steps`` steps; judges score by role from ``scores``."""

    def __init__(self, owner):
        self.owner = owner

    def create(self, **kwargs):
        owner = self.owner
        owner.calls.append(kwargs)
        if owner.fail_after is not None and len(owner.calls) > owner.fail_after:
            raise RuntimeError("server lost")
        messages = kwargs["messages"]
        if messages[0]["role"] == "system":
            role = next(r for r, (s, _) in verdict.PROMPTS.items() if s == messages[0]["content"])
            current = messages[-1]["content"][-1]["text"].split(
                "CURRENT REASONING STEP TO VERIFY:\n")[1].split("\n")[0]
            return response([choice(owner.scores(role, current))])
        assistant = messages[-1]["content"] if messages[-1]["role"] == "assistant" else ""
        t = assistant.count("\n")
        last = t + 1 >= owner.steps
        return response([choice(f"s{t}c{i}", i, stop=None if last else "\n")
                         for i in range(kwargs["n"])])


class FakeProvider:
    model = "fake-model"

    def __init__(self, steps=3, scores=None, fail_after=None):
        self.steps = steps
        self.scores = scores or (lambda role, cand: "0.9" if cand.endswith("c1") else "0.2")
        self.fail_after = fail_after
        self.calls = []
        self.client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions(self)))
        self.answers = []

    def _build_messages(self, system_prompt, user_prompt, kwargs):
        messages = [{"role": "user", "content": [{"type": "text", "text": user_prompt}]}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        return messages, dict(kwargs)

    # Release answering and option_prefix_v1 scoring.
    def probability_preflight(self):
        return {"model": self.model, "base_url": "http://x"}

    def query(self, system_prompt, user_prompt, **kwargs):
        self.answers.append(user_prompt)
        match = re.search(r'"question_id":"(q-[0-9a-f]{12})"', user_prompt)
        if match:
            return json.dumps({"question_id": match.group(1), "option_id": "A"})
        return json.dumps({"status": "localized", "start_sec": 0.5, "end_sec": 1.5})

    def query_with_logprobs(self, system_prompt, user_prompt, *, top_logprobs, **kwargs):
        return {"text": self.query(system_prompt, user_prompt, **kwargs),
                "leading_whitespace": 0, "tokens": []}

    def score_option_prefix(self, system_prompt, user_prompt, prefix, labels, **kwargs):
        return {"option_logprobs": {label: -float(i + 1) for i, label in enumerate(labels)},
                "option_token_ids": {label: i for i, label in enumerate(labels)},
                "scoring_prompt_hash": "h", "used_full_vocabulary": False}


REQUEST = {"prompt": PROMPT, "request_id": "rid", "request_hash": "rh"}


class ConsensusTest(unittest.TestCase):
    def test_paper_examples(self):
        s, mean, disp = verdict.consensus(np.array([0.9, 0.3, 0.9]))
        np.testing.assert_allclose(s, [0.804, 0.545, 0.775], atol=1e-3)
        self.assertAlmostEqual(mean, 0.708, places=3)
        self.assertAlmostEqual(disp, 0.109, places=3)
        self.assertAlmostEqual(verdict.consensus(np.array([0.9, 0.2, 0.9]))[2], 0.127, places=3)
        self.assertAlmostEqual(verdict.consensus(np.array([0.7, 0.6, 0.7]))[2], 0.018, places=3)
        s, mean, disp = verdict.consensus(np.array([0.7, 0.7, 0.7]))
        np.testing.assert_allclose(s, [0.7] * 3)
        self.assertAlmostEqual(disp, 0.0)

    def test_selection(self):
        raw = np.array([[0.7, 0.7, 0.7], [0.9, 0.9, 0.9], [1.0, 0.0, 1.0]])
        self.assertEqual(verdict.select(raw)[0::2], (1, False))
        # Nothing accepted: best mean minus dispersion.
        raw = np.array([[0.5, 0.5, 0.5], [0.9, 0.2, 0.9], [0.4, 0.4, 0.4]])
        chosen, stats, fallback = verdict.select(raw)
        self.assertTrue(fallback)
        self.assertEqual(chosen, int(np.argmax([m - d for _, m, d in stats])))
        # Ties go to the lowest index.
        self.assertEqual(verdict.select(np.array([[0.8] * 3] * 3))[0], 0)

    def test_parse_score(self):
        self.assertEqual(verdict.parse_score("0.8"), 0.8)
        self.assertEqual(verdict.parse_score("Score: 1.0"), 1.0)
        self.assertEqual(verdict.parse_score("-0.2"), 0.0)
        self.assertEqual(verdict.parse_score("7"), 1.0)
        self.assertIsNone(verdict.parse_score("none"))
        self.assertIsNone(verdict.parse_score(None))


NEEDS_TEMPLATE = unittest.skipUnless(
    verdict.TEMPLATE_PATH.is_file(), "set VERDICT_CHAT_TEMPLATE to the served Qwen3.6 chat template")


@NEEDS_TEMPLATE
class TemplateTest(unittest.TestCase):
    def test_only_assistant_trim_is_removed(self):
        template = verdict.base_template()
        self.assertNotIn(verdict.TRIMMED + "\n", template.replace(verdict.UNTRIMMED_ASSISTANT, ""))
        self.assertEqual(template.count(verdict.UNTRIMMED_ASSISTANT), 1)
        self.assertEqual(template.replace(verdict.UNTRIMMED_ASSISTANT, verdict.TRIMMED),
                         verdict.TEMPLATE_PATH.read_text())


@NEEDS_TEMPLATE
class TraceTest(unittest.TestCase):
    def setUp(self):
        self.attempts = verdict.CALL_ATTEMPTS
        verdict.CALL_ATTEMPTS = 1

    def tearDown(self):
        verdict.CALL_ATTEMPTS = self.attempts

    def test_trace_follows_algorithm_one(self):
        llm = FakeProvider(steps=3)
        trace = verdict.build_trace(REQUEST, llm, {})
        self.assertEqual(trace["verdict_steps"], ["s0c0", "s1c1", "s2c1"])
        self.assertEqual(trace["verdict_stop"], "eos")
        self.assertEqual(trace["trace_calls"], 1 + 10 * 2)
        self.assertEqual(len(llm.calls), trace["trace_calls"])
        self.assertEqual(trace["fallback_steps"], 0)
        head = "Question:\nWhich?\n\nOptions:\nA. x\nB. y"
        self.assertEqual(trace["final_prompt"], f"{head}\n\nReasoning:\ns0c0\ns1c1\ns2c1\n\n"
                         "Give the final answer that this reasoning arrives at.\n\n"
                         "Answer with JSON only: {}")
        bases = [c for c in llm.calls if c["messages"][0]["role"] == "user"]
        self.assertEqual(bases[0]["messages"][-1]["content"][0]["text"],
                         head + " Reason step by step.")
        self.assertEqual(bases[2]["messages"][-1], {"role": "assistant",
                                                     "content": "s0c0\ns1c1\n"})
        self.assertTrue(bases[2]["extra_body"]["continue_final_message"])
        self.assertEqual(bases[2]["extra_body"]["chat_template"], verdict.base_template())
        self.assertEqual([c["n"] for c in bases], [1, 3, 3])
        self.assertEqual({c["extra_body"]["top_k"] for c in llm.calls}, {-1})
        self.assertEqual([c["seed"] for c in bases],
                         [verdict.seed_of("rid", t) for t in range(3)])
        judges = [c for c in llm.calls if c["messages"][0]["role"] == "system"]
        self.assertTrue(all("seed" not in c and c["temperature"] == 0.0 for c in judges))
        self.assertIn("PREVIOUS REASONING STEPS (ASSUMED CORRECT):\ns0c0\n\nCURRENT",
                      judges[0]["messages"][-1]["content"][0]["text"])

    def test_seed_ignores_method_identity(self):
        self.assertEqual(verdict.seed_of("rid", 1), verdict.seed_of("rid", 1))
        self.assertNotEqual(verdict.seed_of("rid", 1), verdict.seed_of("rid", 2))
        self.assertNotEqual(verdict.seed_of("rid", 1), verdict.seed_of("other", 1))

    def test_unparsed_scores_are_neutral_and_fallback_is_counted(self):
        llm = FakeProvider(steps=2, scores=lambda role, cand: "n/a")
        trace = verdict.build_trace(REQUEST, llm, {})
        step = trace["verdict_log"][1]
        self.assertEqual(step["raw"], [[0.5] * 3] * 3)
        self.assertTrue(all(step["parse_fail"]) and step["fallback"])
        self.assertEqual(step["chosen"], 0)

    def test_resume_matches_an_uninterrupted_trace(self):
        whole = verdict.build_trace(REQUEST, FakeProvider(steps=4), {})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            with self.assertRaises(RuntimeError):
                verdict.build_trace(REQUEST, FakeProvider(steps=4, fail_after=15), {}, path)
            self.assertEqual(len(read_json(path)["steps"]), 2)
            again = FakeProvider(steps=4)
            resumed = verdict.build_trace(REQUEST, again, {}, path)
            self.assertEqual(len(again.calls), 20)
        strip = lambda t: {k: v for k, v in t.items() if k != "verdict_log"}
        self.assertEqual(strip(resumed), strip(whole))

    def test_safety_cap(self):
        cap = verdict.SAFETY_MAX_STEPS
        verdict.SAFETY_MAX_STEPS = 3
        try:
            trace = verdict.build_trace(REQUEST, FakeProvider(steps=10), {})
        finally:
            verdict.SAFETY_MAX_STEPS = cap
        self.assertTrue(trace["hit_cap"])
        self.assertEqual(len(trace["verdict_steps"]), 3)


@NEEDS_TEMPLATE
@unittest.skipUnless((PACKAGE / "Questions/paired_conditions/qa.jsonl").exists(), "EgoProof release missing")
class ReleaseTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        core, _ = questions_release.release_tools(PACKAGE)
        with questions_release.release_tool_imports(PACKAGE):
            qa, _, _ = core.load_bank(PACKAGE / "Questions/paired_conditions")
        cls.option = min(k for k, q in qa.items() if q["answer_type"] == "multiple_choice")

    def plan(self, **kwargs):
        return plan(PACKAGE, model="fake-model", media_root="/media", media_variant="v",
                    conditions=("clean", "misleading"), question_ids=(self.option,), **kwargs)

    def test_request_ids_are_shared_and_hashes_are_not(self):
        base_identity, base = self.plan()
        identity, ours = self.plan(mitigation="verdict")
        self.assertNotIn("mitigation", base_identity)
        self.assertEqual(identity["mitigation"]["strategy"], "verdict")
        self.assertEqual([r["request_id"] for r in base], [r["request_id"] for r in ours])
        self.assertEqual([r["prompt"] for r in base], [r["prompt"] for r in ours])
        self.assertFalse({r["request_hash"] for r in base} & {r["request_hash"] for r in ours})
        self.assertTrue(all(r["system_prompt"] is None for r in ours))

    def test_run_answers_from_the_trace_and_resumes(self):
        verdict.CALL_ATTEMPTS, attempts = 1, verdict.CALL_ATTEMPTS
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                kwargs = dict(package=PACKAGE, model="fake-model", media_root=root,
                              media_variant="v", conditions=("clean", "misleading"),
                              question_ids=(self.option,), retries=0, mitigation="verdict")
                llm = FakeProvider(steps=2)
                summary = run_release(root, llm_interface=llm, **kwargs)
                self.assertEqual(summary["answer_failures"], 0)
                self.assertEqual(summary["option_probabilities"], "complete")
                rows = read_jsonl(root / "answers/fake-model/answers.jsonl")
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertEqual(row["verdict_steps"], ["s0c0", "s1c1"])
                    self.assertEqual((row["trace_calls"], row["total_calls"]), (11, 12))
                    self.assertIn("Reasoning:\ns0c0\ns1c1\n", row["final_prompt"])
                self.assertEqual(set(llm.answers), {r["final_prompt"] for r in rows})
                self.assertEqual(len(list((root / "results/fake-model/verdict_traces").iterdir())), 2)
                again = FakeProvider(steps=2)
                run_release(root, llm_interface=again, **kwargs)
                self.assertEqual((again.calls, again.answers), ([], []))
        finally:
            verdict.CALL_ATTEMPTS = attempts


if __name__ == "__main__":
    unittest.main()

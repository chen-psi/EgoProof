import json
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from egoproof.benchmark import questions_release
from egoproof.benchmark.local_qwen import LocalQwenInterface
from egoproof.benchmark.questions_release import plan, run_release
from egoproof.benchmark.short_video import MediaInputError
from egoproof.io import read_json, read_jsonl


ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
# The question package: EGO_RELEASE_PACKAGE if set, else the first local copy that exists.
PACKAGE = next((p for p in ([Path(os.environ["EGO_RELEASE_PACKAGE"])] if os.environ.get("EGO_RELEASE_PACKAGE") else [])
                + [ARTIFACTS / "egoproof" / "Questions", ARTIFACTS / "EgoProof" / "Questions", ARTIFACTS / "Questions"]
                if (p / "Questions/paired_conditions/qa.jsonl").exists()), ARTIFACTS / "egoproof" / "Questions")
# Built from two excerpts; the current bank supplies them as one joined video.
TWO_SEGMENT = "egooops_00b0ce08507d9044"


class FakeLLM:
    model = "fake-model"

    def __init__(self, reply=None, fail=(), score_fail=False, merged=False):
        self.calls = []
        self.scores = []
        self.reply = reply
        self.fail = set(fail)
        self.score_fail = score_fail
        self.merged = merged

    def probability_preflight(self):
        return {"model": self.model, "base_url": "http://x", "logprobs_mode": "raw_logprobs"}

    def query(self, system_prompt, user_prompt, **kwargs):
        self.calls.append((system_prompt, user_prompt, kwargs))
        if user_prompt in self.fail:
            raise RuntimeError("server unavailable")
        if self.reply is not None:
            return self.reply
        match = re.search(r'"question_id":"(q-[0-9a-f]{12})"', user_prompt)
        if match:
            return json.dumps({"question_id": match.group(1), "option_id": "A"})
        return json.dumps({"status": "localized", "start_sec": 0.5, "end_sec": 1.5})

    def query_with_logprobs(self, system_prompt, user_prompt, *, top_logprobs, **kwargs):
        text = self.query(system_prompt, user_prompt, **kwargs)
        cut = text.index('"option_id": "') + len('"option_id": "') if '"option_id"' in text else len(text)
        pieces = [text[:cut], text[cut:]] if self.merged else [text[:cut], text[cut:cut + 1], text[cut + 1:]]
        alts = [{"token": label, "logprob": -float(i + 1)} for i, label in enumerate("ABC")]
        return {"text": text, "leading_whitespace": 0,
                "tokens": [{"token": t, "logprob": -0.1, "top_logprobs": alts} for t in pieces if t]}

    def query_with_reasoning(self, system_prompt, user_prompt, **kwargs):
        text = self.query(system_prompt, user_prompt, **kwargs)
        return {"text": text, "reasoning": "\nLook at segment 1.\n", "token_ids": [1, 2, 3]}

    def score_option_prefix(self, system_prompt, user_prompt, prefix, labels, **kwargs):
        self.scores.append((system_prompt, prefix, labels, kwargs))
        if self.score_fail:
            raise RuntimeError("scoring unavailable")
        return {"option_logprobs": {label: -float(i + 1) for i, label in enumerate(labels)},
                "option_token_ids": {label: i for i, label in enumerate(labels)},
                "scoring_prompt_hash": "h", "used_full_vocabulary": False}


class TruncatedProbabilityTests(unittest.TestCase):
    def test_truncated_thinking_has_a_final_probability_status(self):
        request = {"request_hash": "h", "answer_type": "multiple_choice"}
        result = {"status": "failed", "normalized_status": "run_error", "raw_output": "",
                  "truncated_reasoning": "Wait, wait"}
        record = questions_release.score_probability(request, result, None, {"model": "m"}, retries=0)
        self.assertEqual(record["probability_status"], "no_answer_truncated")
        self.assertIn(record["probability_status"], questions_release.FINAL_PROBABILITY_STATUSES)
        failed = questions_release.score_probability(
            request, {k: v for k, v in result.items() if k != "truncated_reasoning"}, None,
            {"model": "m"}, retries=0)
        self.assertEqual(failed["probability_status"], "failed")
        self.assertTrue(questions_release.answer_final(result))
        self.assertFalse(questions_release.answer_final({"status": "failed", "truncated_output": "x"}))
        self.assertTrue(questions_release.answer_final({"status": "complete"}))


@unittest.skipUnless((PACKAGE / "Questions/paired_conditions/qa.jsonl").exists(), "Questions release missing")
class QuestionsReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        core, _ = questions_release.release_tools(PACKAGE)
        with questions_release.release_tool_imports(PACKAGE):
            qa, _, registry = core.load_bank(PACKAGE / "Questions/paired_conditions")
        cls.interval = next(k for k, q in qa.items() if q["answer_type"] == "temporal_interval")
        # A question that also has a diagnostic variant; which experiment it belongs to does not matter.
        cls.diagnostic = next(r["question_id"] for r in registry if r["experiment"] != "reasoning_budget")
        cls.qa = qa

    def run_small(self, root, llm, ids=None, **kwargs):
        return run_release(
            root, package=PACKAGE, model="fake-model", media_root=root / "media",
            media_variant="original", question_ids=ids or (TWO_SEGMENT, self.interval),
            llm_interface=llm, retries=0, **kwargs)

    def test_requests_hide_release_ids_and_keep_release_wording(self):
        _, requests = plan(PACKAGE, model="m", media_root="/media", media_variant="original",
                           question_ids=(TWO_SEGMENT, self.interval, self.diagnostic))
        for request in requests:
            for hidden in [request["question_id"]] + [m["media_id"] for m in request["media"]]:
                self.assertNotIn(hidden, request["prompt"])
            self.assertIsNone(request["system_prompt"])
        pids = {(r["question_id"], r["variant_id"]): r["prompt_question_id"] for r in requests}
        self.assertEqual(len(set(pids.values())), len(pids))
        option = next(r for r in requests if r["question_id"] == TWO_SEGMENT)
        self.assertEqual([m["segment_id"] for m in option["media"]], ["concatenated_video"])
        self.assertTrue(option["prompt"].endswith(
            f'Answer with JSON only: {{"question_id":"{option["prompt_question_id"]}",'
            '"option_id":"<one option label>"}'))
        interval = next(r for r in requests if r["question_id"] == self.interval)
        self.assertIn('{"status":"cannot_determine"}', interval["prompt"])
        self.assertIsNotNone(interval["max_time_sec"])

    @unittest.skipUnless((PACKAGE / "Evaluation_Tool/core.py").exists(), "package carries no tool of its own")
    def test_repository_tool_plans_the_same_requests_as_the_package_tool(self):
        kwargs = dict(model="m", media_root="/media", media_variant="original")
        with tempfile.TemporaryDirectory() as tmp:
            data_only = Path(tmp) / "package"
            (data_only / "Questions").mkdir(parents=True)
            (data_only / "Questions/paired_conditions").symlink_to(PACKAGE / "Questions/paired_conditions")
            identity, requests = plan(data_only, **kwargs)
            own_identity, own_requests = plan(PACKAGE, **kwargs)
            # A run planned with either tool is accepted by a package that holds the same data.
            questions_release.check_release_files(own_identity["release_files"], data_only)
            questions_release.check_release_files(identity["release_files"], PACKAGE)
        self.assertEqual(requests, own_requests)
        self.assertEqual(identity["release_files"],
                         {name: own_identity["release_files"][name] for name in questions_release.DATA_FILES})

    def test_reasoning_budget_is_rejected_and_reported(self):
        with self.assertRaises(ValueError):
            plan(PACKAGE, model="m", media_root="/m", media_variant="v",
                 experiments=("reasoning_budget",))
        identity, _ = plan(PACKAGE, model="m", media_root="/m", media_variant="v",
                           question_ids=(TWO_SEGMENT,))
        self.assertIn("reasoning_budget", identity["not_applicable_experiments"])
        self.assertFalse(identity["gold_read"])

    def test_run_saves_answers_probabilities_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm = FakeLLM()
            summary = self.run_small(root, llm)
            self.assertEqual((summary["processed"], summary["answer_failures"]), (8, 0))
            self.assertEqual(summary["normalized_status_counts"], {"valid": 8})
            self.assertEqual(summary["option_probabilities"], "complete")
            self.assertEqual(summary["probability_counts"], {"complete": 4, "not_applicable": 4})
            system, _, kwargs = llm.calls[0]
            self.assertIsNone(system)
            self.assertEqual(len(kwargs["video_paths"]), len(kwargs["video_labels"]))
            self.assertTrue(all(s[0] is None and s[1].endswith('"option_id": "') for s in llm.scores))
            rows = read_jsonl(root / "answers/fake-model/answers.jsonl")
            option = next(r for r in rows if r["question_id"] == TWO_SEGMENT)
            self.assertEqual(option["prediction_label"], "A")
            self.assertEqual(option["prediction"], self.qa[TWO_SEGMENT]["options"][0]["id"])
            self.assertEqual(option["generation_label_status"], "label_token")
            self.assertEqual(option["generation_option_logprobs"], {"A": -1.0, "B": -2.0, "C": -3.0})
            interval = next(r for r in rows if r["question_id"] == self.interval)
            self.assertEqual(interval["prediction"]["status"], "localized")
            report = root / "report_with_probabilities/fake-model"
            items = read_jsonl(report / "item_results.jsonl")
            item = next(r for r in items if r["question_id"] == TWO_SEGMENT)
            self.assertEqual(item["option_id_logprobs"][self.qa[TWO_SEGMENT]["options"][0]["id"]], -1.0)
            self.assertEqual(item["probability_protocol"], "option_prefix_v1")
            self.assertTrue((report / "option_results.csv").exists())
            self.assertTrue(read_json(report / "probability_summary.json")["complete"])
            state = read_json(root / "model_runs/fake-model.json")["status"]
            self.assertTrue(state["model_run_complete"])
            self.assertEqual(state["option_probabilities"], "complete")
            again = FakeLLM()
            self.assertEqual(self.run_small(root, again)["skipped"], 8)
            self.assertEqual((again.calls, again.scores), ([], []))

    def test_failed_scoring_keeps_answer_and_rescores_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = self.run_small(root, FakeLLM(score_fail=True), ids=(TWO_SEGMENT,))
            self.assertEqual(summary["probability_counts"], {"failed": 4})
            self.assertEqual(summary["option_probabilities"], "incomplete")
            answers = read_jsonl(root / "answers/fake-model/answers.jsonl")
            retry = FakeLLM()
            summary = self.run_small(root, retry, ids=(TWO_SEGMENT,))
            self.assertEqual(retry.calls, [])
            self.assertEqual(len(retry.scores), 4)
            self.assertEqual(summary["option_probabilities"], "complete")
            self.assertEqual(read_jsonl(root / "answers/fake-model/answers.jsonl"), answers)

    def test_preflight_failure_stops_before_inference(self):
        class NoProbabilities(FakeLLM):
            def probability_preflight(self):
                raise ValueError("Start vLLM with --logprobs-mode raw_logprobs")
        with tempfile.TemporaryDirectory() as tmp:
            llm = NoProbabilities()
            with self.assertRaises(ValueError):
                self.run_small(Path(tmp), llm, ids=(TWO_SEGMENT,))
            self.assertEqual(llm.calls, [])
            summary = self.run_small(Path(tmp), llm, ids=(TWO_SEGMENT,),
                                     option_probabilities=False)
            self.assertEqual(summary["option_probabilities"], "skipped_by_request")

    def test_merged_label_token_is_flagged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.run_small(root, FakeLLM(merged=True), ids=(TWO_SEGMENT,))
            row = read_jsonl(root / "answers/fake-model/answers.jsonl")[0]
            self.assertEqual(row["generation_label_status"], "merged_token")
            self.assertIsNone(row["generation_option_logprobs"])

    def test_failures_retry_but_invalid_answers_are_kept(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = self.run_small(root, FakeLLM(reply="not json"), ids=(TWO_SEGMENT,))
            self.assertEqual(summary["normalized_status_counts"], {"invalid": 4})
            self.assertEqual(summary["probability_counts"], {"invalid_response": 4})
            self.assertEqual(self.run_small(root, FakeLLM(), ids=(TWO_SEGMENT,))["skipped"], 4)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, requests = plan(PACKAGE, model="fake-model", media_root=root / "media",
                               media_variant="original", question_ids=(TWO_SEGMENT,))
            broken = FakeLLM(fail={requests[0]["prompt"]})
            summary = self.run_small(root, broken, ids=(TWO_SEGMENT,))
            self.assertEqual(summary["answer_failures"], 1)
            state = read_json(root / "model_runs/fake-model.json")
            self.assertFalse(state["status"]["model_run_complete"])
            retry = FakeLLM()
            summary = self.run_small(root, retry, ids=(TWO_SEGMENT,))
            self.assertEqual((summary["processed"], summary["skipped"]), (1, 3))
            self.assertEqual(len(retry.calls), 1)
            self.assertTrue(read_json(root / "model_runs/fake-model.json")["status"]["model_run_complete"])

    def test_run_directory_rejects_changed_identity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.run_small(root, FakeLLM(), ids=(TWO_SEGMENT,))
            with self.assertRaises(ValueError):
                self.run_small(root, FakeLLM(), ids=(TWO_SEGMENT, self.interval))

    def test_thinking_requests_have_own_identity_and_budget(self):
        _, plain = plan(PACKAGE, model="m", media_root="/m", media_variant="v",
                        question_ids=(TWO_SEGMENT,))
        identity, thinking = plan(PACKAGE, model="m", media_root="/m", media_variant="v",
                                  question_ids=(TWO_SEGMENT,), reasoning_max_tokens=1024)
        self.assertEqual(identity["reasoning"], {"mode": "native_think", "max_tokens": 1024})
        self.assertEqual(thinking[0]["decoding"],
                         {"max_tokens": 1024, "reasoning": "native_think", "temperature": 0.0})
        self.assertIsNone(thinking[0]["generation_top_logprobs"])
        self.assertFalse({r["request_hash"] for r in plain} & {r["request_hash"] for r in thinking})
        self.assertEqual(plain[0]["decoding"], {"max_tokens": 64, "temperature": 0.0})
        with self.assertRaises(ValueError):
            plan(PACKAGE, model="m", media_root="/m", media_variant="v",
                 question_ids=(TWO_SEGMENT,), reasoning_max_tokens=1024,
                 mitigation="verdict")

    def test_thinking_run_keeps_reasoning_and_scores_after_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            llm = FakeLLM()
            summary = self.run_small(root, llm, reasoning_max_tokens=1024)
            self.assertEqual(summary["probability_counts"], {"complete": 4, "not_applicable": 4})
            self.assertEqual(llm.calls[0][2]["max_tokens"], 1024)
            for _, prefix, _, _ in llm.scores:
                self.assertTrue(prefix.startswith("<think>\nLook at segment 1.\n</think>\n\n{"))
                self.assertTrue(prefix.endswith('"option_id": "'))
            row = next(r for r in read_jsonl(root / "answers/fake-model/answers.jsonl")
                       if r["question_id"] == TWO_SEGMENT)
            self.assertEqual(row["reasoning_output"], "\nLook at segment 1.\n")
            self.assertEqual(row["completion_token_ids"], [1, 2, 3])
            self.assertNotIn("generation_label_status", row)
            items = read_jsonl(root / "report_with_probabilities/fake-model/item_results.jsonl")
            item = next(r for r in items if r["question_id"] == TWO_SEGMENT)
            self.assertEqual(item["reasoning_output"], "\nLook at segment 1.\n")
            self.assertIn("reasoning_output_hash", item)
            again = FakeLLM()
            self.assertEqual(self.run_small(root, again, reasoning_max_tokens=1024)["skipped"], 8)
            self.assertEqual((again.calls, again.scores), ([], []))

    def test_baseline_item_results_have_no_reasoning_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.run_small(root, FakeLLM(), ids=(TWO_SEGMENT,))
            items = read_jsonl(root / "report_with_probabilities/fake-model/item_results.jsonl")
            self.assertTrue(all("reasoning_output" not in r and "reasoning_output_hash" not in r
                                for r in items))

    @mock.patch.object(questions_release.time, "sleep")
    def test_truncated_thinking_fails_once_and_keeps_reasoning(self, _sleep):
        from egoproof.benchmark.local_qwen import TruncatedResponseError

        class Truncating(FakeLLM):
            def query_with_reasoning(self, system_prompt, user_prompt, **kwargs):
                self.calls.append(kwargs["max_tokens"])
                raise TruncatedResponseError("", "Wait, wait, wait")

        with tempfile.TemporaryDirectory() as tmp:
            _, requests = plan(PACKAGE, model="fake-model", media_root=Path(tmp),
                               media_variant="original", question_ids=(TWO_SEGMENT,),
                               reasoning_max_tokens=512)
            llm = Truncating()
            result = questions_release.execute_request(requests[0], llm, None, retries=2)
        self.assertEqual(llm.calls, [512])
        self.assertEqual(result["normalized_status"], "run_error")
        self.assertEqual(result["truncated_reasoning"], "Wait, wait, wait")

    @mock.patch.dict("os.environ", {"PROCESS_HALL_TRUNCATION_MAX_TOKENS": "256"})
    @mock.patch.object(questions_release.time, "sleep")
    def test_truncated_failure_keeps_partial_text_and_grows_budget(self, _sleep):
        from egoproof.benchmark.local_qwen import TruncatedResponseError

        class Truncating(FakeLLM):
            def query(self, system_prompt, user_prompt, **kwargs):
                self.calls.append(kwargs["max_tokens"])
                raise TruncatedResponseError(f'{{"start_sec":1.0000{len(self.calls)}')

        with tempfile.TemporaryDirectory() as tmp:
            _, requests = plan(PACKAGE, model="fake-model", media_root=Path(tmp),
                               media_variant="original", question_ids=(self.interval,))
            llm = Truncating()
            result = questions_release.execute_request(requests[0], llm, None, retries=2)
        self.assertEqual(llm.calls, [64, 256, 256])
        self.assertEqual(result["attempt_max_tokens"], [64, 256, 256])
        self.assertEqual(result["normalized_status"], "run_error")
        self.assertEqual(result["raw_output"], "")
        self.assertEqual(result["truncated_output"], '{"start_sec":1.00003')


class LocalQwenLayoutTests(unittest.TestCase):
    def setUp(self):
        self.interface = LocalQwenInterface.__new__(LocalQwenInterface)

    def test_labelled_videos_precede_prompt_without_system_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / "a.mp4", Path(tmp) / "b.mp4"]
            for path in paths:
                path.write_bytes(b"x")
            messages, _ = self.interface._build_messages(
                None, "prompt", {"video_paths": [str(p) for p in paths],
                                 "video_labels": ["Segment 1", "Segment 2"]})
        self.assertEqual([m["role"] for m in messages], ["user"])
        content = messages[0]["content"]
        self.assertEqual([c["type"] for c in content],
                         ["text", "video_url", "text", "video_url", "text"])
        self.assertEqual(content[0]["text"], "Video segment: Segment 1")
        self.assertEqual(content[-1]["text"], "prompt")

    def test_unlabelled_layout_is_unchanged(self):
        messages, _ = self.interface._build_messages("system", "prompt", {})
        self.assertEqual(messages[0], {"role": "system", "content": "system"})
        self.assertEqual(messages[1]["content"], [{"type": "text", "text": "prompt"}])

    def test_query_with_logprobs_requests_and_returns_token_alternatives(self):
        from types import SimpleNamespace as NS
        alt = NS(token="B", logprob=-2.0)
        item = NS(token="A", logprob=-0.5, top_logprobs=[NS(token="A", logprob=-0.5), alt])
        choice = NS(finish_reason="stop", message=NS(content=' {"x":"A"}'),
                    logprobs=NS(content=[item]))
        self.interface.model = "m"
        self.interface.client = mock.Mock()
        self.interface.client.chat.completions.create.return_value = NS(choices=[choice])
        answer = self.interface.query_with_logprobs(None, "prompt", top_logprobs=20)
        sent = self.interface.client.chat.completions.create.call_args.kwargs
        self.assertEqual((sent["logprobs"], sent["top_logprobs"]), (True, 20))
        self.assertEqual(answer["text"], '{"x":"A"}')
        self.assertEqual(answer["leading_whitespace"], 1)
        self.assertEqual(answer["tokens"][0]["top_logprobs"][1], {"token": "B", "logprob": -2.0})
        self.interface.query(None, "prompt")
        self.assertNotIn("logprobs", self.interface.client.chat.completions.create.call_args.kwargs)

    def test_query_with_reasoning_returns_parser_split_and_token_ids(self):
        from types import SimpleNamespace as NS
        message = NS(content=' {"x":"A"}', reasoning="think")
        choice = NS(finish_reason="stop", message=message, token_ids=[5, 6])
        self.interface.model = "m"
        self.interface.client = mock.Mock()
        self.interface.client.chat.completions.create.return_value = NS(choices=[choice])
        answer = self.interface.query_with_reasoning(None, "prompt")
        sent = self.interface.client.chat.completions.create.call_args.kwargs
        self.assertTrue(sent["extra_body"]["return_token_ids"])
        self.assertEqual(answer, {"text": '{"x":"A"}', "reasoning": "think", "token_ids": [5, 6]})
        message.reasoning = None
        with self.assertRaises(ValueError):
            self.interface.query_with_reasoning(None, "prompt")

    def test_truncated_reasoning_is_kept_on_the_error(self):
        from types import SimpleNamespace as NS
        from egoproof.benchmark.local_qwen import TruncatedResponseError
        choice = NS(finish_reason="length", message=NS(content=None, reasoning="partial"))
        self.interface.model = "m"
        self.interface.client = mock.Mock()
        self.interface.client.chat.completions.create.return_value = NS(choices=[choice])
        with self.assertRaises(TruncatedResponseError) as caught:
            self.interface.query_with_reasoning(None, "prompt")
        self.assertEqual((caught.exception.partial_text, caught.exception.partial_reasoning),
                         ("", "partial"))

    def test_missing_video_is_a_media_error(self):
        with self.assertRaises(MediaInputError):
            self.interface._build_messages(
                None, "prompt", {"video_paths": ["/missing.mp4"], "video_labels": ["Segment 1"]})


if __name__ == "__main__":
    unittest.main()

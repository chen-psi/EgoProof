import csv
import io
import json
import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
from urllib.error import HTTPError

from egoproof.benchmark.probabilities import (
    answer_prefix, probability_metrics, score_probabilities,
)
from egoproof.benchmark import probability_provider as backend
from egoproof.benchmark.local_qwen import LocalQwenInterface
from egoproof.io import atomic_write_json, atomic_write_jsonl, read_json, read_jsonl


class MathAndPrefixTest(unittest.TestCase):
    def test_http_error_preserves_endpoint_and_server_detail(self):
        provider = NS(base_url='http://localhost:8001/v1', api_key='EMPTY')
        error = HTTPError('http://localhost:8001/server_info', 400, 'Bad Request',
                          {}, io.BytesIO(b'{"error":"configuration serialization failed"}'))
        with patch.object(backend, 'urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, 'server_info.*HTTP 400.*serialization failed'):
                backend._http(provider, '/server_info?config_format=json')

    def test_probabilities_and_selected_not_argmax(self):
        got = probability_metrics({'A': math.log(.1), 'B': math.log(.3)}, 'A')
        self.assertAlmostEqual(got['option_probabilities']['B'], .75)
        self.assertAlmostEqual(got['selected_answer_probability'], .25)
        self.assertAlmostEqual(got['answer_label_mass'], .4)
        self.assertAlmostEqual(got['probability_margin'], .5)

    def test_underflow_tie(self):
        got = probability_metrics({'A': -1000., 'B': -1000.}, 'A')
        self.assertEqual(got['option_probabilities'], {'A': .5, 'B': .5})
        self.assertEqual(got['probability_margin'], 0)
        self.assertEqual(got['answer_label_mass'], 0)

    def test_invalid_distributions(self):
        for values in ({'A': 0., 'B': 0.}, {'A': float('nan'), 'B': -1.},
                       {'A': float('-inf'), 'B': -1.}):
            with self.assertRaises(ValueError):
                probability_metrics(values, 'A')

    def test_prefix_preserves_order_and_whitespace(self):
        for raw, prefix in [
            (' { "question_id" : "q", "option_id" : "B" } ',
             ' { "question_id" : "q", "option_id" : "'),
            ('{"option_id":"B","question_id":"q"}', '{"option_id":"'),
        ]:
            self.assertEqual(answer_prefix(raw, ['A', 'B'], 'B', 'q'), prefix)

    def test_rejects_ambiguous_or_invalid_json(self):
        for raw in [
            '{"question_id":"q","option_id":"A","option_id":"B"}',
            '{"question_id":"q","nested":{"option_id":"B"}}',
            '{"question_id":"q","option_id":"\\u0042"}',
            '{"question_id":"wrong","option_id":"B"}',
            '{"question_id":"q","option_id":"A"}',
            '```json\n{"question_id":"q","option_id":"B"}\n```',
            '{"question_id":"q","option_id":"B"} trailing',
        ]:
            with self.assertRaises(ValueError, msg=raw):
                answer_prefix(raw, ['A', 'B'], 'B', 'q')


class ProviderTest(unittest.TestCase):
    def setUp(self):
        self.provider = NS(model='qwen', base_url='http://localhost/v1', api_key='test')
        self.messages = [{'role': 'user', 'content': 'question'}]

    def tokenize(self, provider, messages, media):
        suffix = messages[-1]['content']
        return [10, 11] + ([1] if suffix.endswith('A') else [2] if suffix.endswith('B') else [])

    def test_full_vocab_fallback_and_media_forwarding(self):
        media = {'video': {'fps': 2., 'num_frames': 768}}
        with patch.object(backend, '_tokenize', side_effect=self.tokenize) as tokenize, \
             patch.object(backend, '_completion', side_effect=[{1: math.log(.1)},
                          {1: math.log(.1), 2: math.log(.2)}]) as completion:
            got = backend.score_prefix(self.provider, self.messages,
                                       {'media_io_kwargs': media}, '{"option_id":"', ['A', 'B'])
        self.assertTrue(got['used_full_vocabulary'])
        self.assertEqual(got['option_token_ids'], {'A': 1, 'B': 2})
        self.assertEqual([c.args[3] for c in completion.call_args_list], [20, -1])
        self.assertTrue(all(c.args[2] == media for c in tokenize.call_args_list))
        self.assertTrue(all(c.args[2] == media for c in completion.call_args_list))

    def test_refuses_multitoken_labels_and_missing_labels(self):
        with patch.object(backend, '_tokenize', side_effect=[[10], [10, 1, 2]]), \
             patch.object(backend, '_completion') as completion:
            with self.assertRaisesRegex(ValueError, 'not one token'):
                backend.score_prefix(self.provider, self.messages, {}, 'prefix', ['A', 'B'])
            completion.assert_not_called()
        with patch.object(backend, '_tokenize', side_effect=self.tokenize), \
             patch.object(backend, '_completion', return_value={1: -2.}):
            with self.assertRaisesRegex(ValueError, 'missing answer labels'):
                backend.score_prefix(self.provider, self.messages, {}, 'prefix', ['A', 'B'])

    def test_completion_is_unconstrained_and_checks_tokens(self):
        response = NS(prompt_token_ids=[10, 11], choices=[NS(
            token_ids=[1], logprobs=NS(content=[NS(top_logprobs=[
                NS(token='token_id:1', logprob=math.log(.4)),
                NS(token='token_id:2', logprob=math.log(.6)),
            ])]))])
        create = unittest.mock.Mock(return_value=response)
        self.provider.client = NS(chat=NS(completions=NS(create=create)))
        backend._completion(self.provider, self.messages, None, -1, [10, 11])
        args = create.call_args.kwargs
        self.assertNotIn('response_format', args)
        self.assertEqual(args['temperature'], 1.)
        self.assertEqual(args['max_tokens'], 1)
        self.assertTrue(args['extra_body']['continue_final_message'])
        self.assertFalse(args['extra_body']['add_generation_prompt'])
        with self.assertRaisesRegex(ValueError, 'differ'):
            backend._completion(self.provider, self.messages, None, -1, [99])

    def test_preflight_enforces_server_mode_and_all_capabilities(self):
        config = {'vllm_config': {'model_config': {
            'model': '/weights', 'tokenizer': '/weights', 'max_logprobs': -1,
            'logprobs_mode': 'raw_logprobs',
        }}}
        with patch.object(backend, '_http', side_effect=[config, {'version': '0.23.0'}]), \
             patch.object(backend, '_tokenize', return_value=[10]), \
             patch.object(backend, '_completion', return_value={1: -1., 2: -2.}) as completion, \
             patch.object(backend, 'score_prefix') as scoring:
            got = backend.preflight(self.provider)
            self.assertEqual(got['vllm_version'], '0.23.0')
            self.assertEqual(completion.call_args.args[3], -1)
            scoring.assert_called_once()
        # A transient server_info failure is retried; a persistent one still fails closed.
        flaky = RuntimeError('Probability endpoint /server_info: HTTP 400: utf-8 codec')
        with patch.object(backend, '_http', side_effect=[flaky, config, {'version': '0.31.0'}]), \
             patch.object(backend.time, 'sleep'), \
             patch.object(backend, '_tokenize', return_value=[10]), \
             patch.object(backend, '_completion', return_value={1: -1., 2: -2.}), \
             patch.object(backend, 'score_prefix'):
            self.assertEqual(backend.preflight(self.provider)['vllm_version'], '0.31.0')
        with patch.object(backend, '_http', side_effect=flaky), \
             patch.object(backend.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'utf-8'):
                backend.preflight(self.provider)
        config['vllm_config']['model_config']['logprobs_mode'] = 'processed_logprobs'
        with patch.object(backend, '_http', return_value=config):
            with self.assertRaisesRegex(ValueError, 'raw_logprobs'):
                backend.preflight(self.provider)


class FakeProvider:
    def __init__(self):
        self.calls = []
        self.revision = 'one'
        self.fail = False
        self.base_url = 'http://localhost:8001/v1'

    def probability_preflight(self):
        return {'model': 'qwen', 'revision': self.revision, 'tokenizer': 'test',
                'base_url': self.base_url}

    def score_option_prefix(self, system, user, prefix, labels, **kwargs):
        self.calls.append((user, prefix, kwargs))
        if self.fail:
            raise RuntimeError('scoring unavailable')
        return dict(option_logprobs={k: math.log(.1 * (i + 1)) for i, k in enumerate(labels)},
                    option_token_ids={k: i for i, k in enumerate(labels)})


class CollectionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.provider = FakeProvider()
        self.requests = []
        for i in range(4):
            request = dict(request_hash=f'hash{i}', model='qwen', question_id=f'q{i}',
                           answer_format='interval' if i == 3 else 'option',
                           options={'A': 'yes', 'B': 'no'}, system_prompt='system',
                           prompt=f'question {i}', condition='text', prompt_mode='none',
                           media_path=None, media_sampling=None)
            self.requests.append(request)
            raw = dict(request_hash=f'hash{i}', status='complete', parse_status='valid',
                       predicted_option='A', raw_response=json.dumps(
                           {'question_id': f'q{i}', 'option_id': 'A'}),
                       is_correct=True, attempts=9)
            atomic_write_json(self.root / 'results/qwen/raw' / f'hash{i}.json', raw)
        atomic_write_jsonl(self.root / 'requests/qwen.jsonl', self.requests)

    def run_score(self, **kwargs):
        return score_probabilities(self.root, model='qwen', llm_interface=self.provider,
                                   workers=3, retries=0, **kwargs)

    def test_export_and_resume_do_not_mutate_originals(self):
        before = {p: p.read_bytes() for p in (self.root / 'results/qwen/raw').glob('*')}
        summary = self.run_score()
        self.assertEqual(summary['counts'], {'complete': 3, 'not_applicable': 1})
        self.assertEqual(len(self.provider.calls), 3)
        rows = read_jsonl(self.root / 'report_with_probabilities/qwen/item_results.jsonl')
        self.assertEqual([r['attempts'] for r in rows], [9] * 4)
        self.assertTrue(all(r['is_correct'] for r in rows))
        self.assertEqual(rows[-1]['option_probabilities'], None)
        with (self.root / 'report_with_probabilities/qwen/option_results.csv').open() as f:
            csv_rows = list(csv.DictReader(f))
        self.assertEqual(len(csv_rows), 3)
        self.assertEqual(json.loads(csv_rows[0]['option_probabilities']), rows[0]['option_probabilities'])
        self.provider.base_url = 'http://localhost:9001/v1'
        self.assertEqual(self.run_score(resume=True)['skipped'], 4)
        self.assertEqual(len(self.provider.calls), 3)
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.provider.revision = 'two'
        self.assertEqual(self.run_score(resume=True)['skipped'], 0)
        self.assertEqual(len(self.provider.calls), 6)

    def test_changed_response_and_protocol_invalidate_cache(self):
        self.run_score()
        path = self.root / 'results/qwen/raw/hash0.json'
        result = read_json(path)
        result['raw_response'] = '{"option_id":"B","question_id":"q0"}'
        result['predicted_option'] = 'B'
        atomic_write_json(path, result)
        self.assertEqual(self.run_score(resume=True)['skipped'], 3)
        with patch('egoproof.benchmark.probabilities.PROTOCOL', 'v2'):
            self.assertEqual(self.run_score(resume=True)['skipped'], 0)

    def test_failure_retries_only_scoring(self):
        self.provider.fail = True
        got = self.run_score()
        self.assertEqual(got['counts'], {'failed': 3, 'not_applicable': 1})
        self.provider.fail = False
        self.assertEqual(self.run_score(resume=True)['skipped'], 1)
        self.assertEqual(read_json(self.root / 'results/qwen/raw/hash0.json')['attempts'], 9)

    def test_invalid_response_and_subset(self):
        path = self.root / 'results/qwen/raw/hash0.json'
        result = read_json(path)
        result['parse_status'] = 'invalid'
        atomic_write_json(path, result)
        got = self.run_score(question_ids=['q0', 'q3'])
        self.assertEqual(got['counts'], {'invalid_response': 1, 'not_applicable': 1})
        self.assertEqual(self.provider.calls, [])

    def test_protect_existing_report(self):
        with self.assertRaisesRegex(ValueError, 'protected'):
            self.run_score(output_dir=self.root / 'report')



class RunnerIntegrationTest(unittest.TestCase):
    def test_new_run_and_resumed_probability_only_retry(self):
        from test_egoproof_benchmark import EgoProofBenchmarkTest, FakeLLM
        from egoproof.benchmark.runner import run_benchmark
        from egoproof.benchmark.model_state import read_model_state

        class Combined(FakeLLM):
            def probability_preflight(self):
                return {'model': 'qwen', 'revision': 'test'}

            def score_option_prefix(self, system, user, prefix, labels, **kwargs):
                return {'option_logprobs': {label: math.log(.1) for label in labels},
                        'option_token_ids': {label: i for i, label in enumerate(labels)}}

        with tempfile.TemporaryDirectory() as tmp:
            run = EgoProofBenchmarkTest().prepare(Path(tmp))
            provider = Combined()
            first = run_benchmark(run, model='qwen', conditions=('text',), workers=2,
                                  llm_interface=provider, collect_option_probabilities=True)
            self.assertEqual(first['probabilities']['counts'], {'complete': first['completed']})
            calls = provider.calls
            state = read_model_state(run, 'qwen')
            self.assertTrue(state['status']['model_run_complete'])
            with patch.object(provider, 'probability_preflight', side_effect=ValueError('capability')):
                with self.assertRaisesRegex(ValueError, 'capability'):
                    run_benchmark(run, model='qwen', conditions=('text',), workers=2,
                                  llm_interface=provider, collect_option_probabilities=True,
                                  resume=True)
            self.assertEqual(read_model_state(run, 'qwen'), state)
            # Remove a probability sidecar: inference is reused, scoring is repaired.
            next((run / 'results/qwen/probabilities').glob('[0-9a-f]' * 64 + '.json')).unlink()
            second = run_benchmark(run, model='qwen', conditions=('text',), workers=2,
                                   llm_interface=provider, collect_option_probabilities=True,
                                   resume=True)
            self.assertEqual(provider.calls, calls)
            self.assertEqual(second['probabilities']['skipped'], first['completed'] - 1)


if __name__ == '__main__':
    unittest.main()

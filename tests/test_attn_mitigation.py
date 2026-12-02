import json
import os
import unittest
from pathlib import Path

try:
    import torch
except ImportError:  # the API venv has no torch
    torch = None

from egoproof.diagnostics import attn_mitigation as am

THINKING = Path(os.environ.get('BENCHMARK_HF_HOME', '')) / 'Qwen3-VL-32B-Thinking'


def sdpa(module, query, key, value, mask, *args, scaling=None, **kwargs):
    groups = query.shape[1] // key.shape[1]
    key, value = key.repeat_interleave(groups, 1), value.repeat_interleave(groups, 1)
    causal = query.shape[2] > 1 and mask is None
    out = torch.nn.functional.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scaling,
                                                           is_causal=causal)
    return out.transpose(1, 2).contiguous(), None


def reference_attnreal(q, k, v, visual, source, alpha, T, scaling):
    """Eqs. 4-6 for one query row of one head, in float64."""
    a = torch.softmax((k @ q) * scaling, dim=-1)
    n = a.numel()
    sink = source & (a > T / n)
    removed = ((1 - alpha) * a * sink).sum()
    a = torch.where(sink, alpha * a, a)
    a[visual] += removed / len(visual)
    return a @ v, a


@unittest.skipUnless(torch is not None, 'torch missing')
class ReallocationTests(unittest.TestCase):
    H, KV, D = 4, 2, 8

    def setUp(self):
        torch.manual_seed(0)
        self.module = object()

    def make(self, config, layer=5):
        r = am.Reallocation(torch, config, {id(self.module): layer})
        r.original = sdpa
        return r

    def qkv(self, length, n):
        q = torch.randn(1, self.H, length, self.D)
        k = torch.randn(1, self.KV, n, self.D)
        v = torch.randn(1, self.KV, n, self.D)
        return q, k, v

    def call(self, r, q, k, v):
        return r._wrapped(self.module, q, k, v, None, scaling=self.D ** -0.5)[0]

    def test_validate_writes_defaults_and_rejects_bad_configs(self):
        self.assertEqual(am.validate({'method': 'attnreal', 'alpha': 0.5}),
                         {'method': 'attnreal', 'alpha': 0.5, 'T': 1.0})
        fhi = am.validate({'method': 'fhi', 'l_perc': 16, 'l_reas': 7, 'tau_perc': 0.3, 'tau_reas': 0.01,
                           'g_perc': 1.2, 'g_reas': 1.3})
        self.assertEqual(fhi['sv_rows'], 'last')
        for bad in ({'method': 'x'}, {'method': 'attnreal', 'alpha': 0}, {'method': 'none', 'alpha': 1},
                    {**fhi, 'tau_reas': 0.5}, {'method': 'fhi', 'l_perc': 1}):
            with self.assertRaises(ValueError):
                am.validate(bad)

    def test_identity_configs_return_sdpa_output_bit_for_bit(self):
        q, k, v = self.qkv(6, 6)
        expected = sdpa(None, q, k, v, None, scaling=self.D ** -0.5)[0]
        for config in ({'method': 'none'}, {'method': 'attnreal', 'alpha': 1.0},
                       {'method': 'fhi', 'l_perc': 63, 'l_reas': 0, 'tau_perc': 0.5, 'tau_reas': 0.1,
                        'g_perc': 1.0, 'g_reas': 1.0}):
            r = self.make(config)
            r.begin([0, 1, 2], [], output_start=4)
            self.assertTrue(torch.equal(self.call(r, q, k, v), expected), config)
            r.end()

    def test_attnreal_decode_row_matches_the_paper_equations(self):
        n, visual, start = 12, [1, 2, 3, 4], 7
        q, k, v = self.qkv(1, n)
        k[0, :, 8] *= 0  # keep some output keys low, others become sinks
        r = self.make({'method': 'attnreal', 'alpha': 0.4, 'T': 1.0})
        r.begin(visual, [], output_start=start)
        out = self.call(r, q, k, v)
        stats = r.end()
        source = torch.arange(n) >= start
        for h in range(self.H):
            kv = h // (self.H // self.KV)
            want, weights = reference_attnreal(q[0, h, 0].double(), k[0, kv].double(), v[0, kv].double(),
                                               visual, source, 0.4, 1.0, self.D ** -0.5)
            self.assertAlmostEqual(float(weights.sum()), 1.0, places=9)
            torch.testing.assert_close(out[0, 0, h].double(), want, atol=1e-5, rtol=1e-5)
        self.assertEqual(stats['modified_rows'], 1)

    def test_attnreal_leaves_prompt_prefill_and_first_token_unchanged(self):
        q, k, v = self.qkv(10, 10)
        r = self.make({'method': 'attnreal', 'alpha': 0.3})
        r.begin([0, 1, 2], [], output_start=10)  # prefill of the prompt yields the first token
        self.assertTrue(torch.equal(self.call(r, q, k, v), sdpa(None, q, k, v, None, scaling=self.D ** -0.5)[0]))
        self.assertEqual(r.end()['modified_rows'], 0)

    def test_attnreal_prefix_rows_equal_decode_steps(self):
        """A re-scored prefix modifies exactly the output rows a decode loop would."""
        n, start, visual = 14, 9, [1, 2, 3]
        q, k, v = self.qkv(n, n)
        r = self.make({'method': 'attnreal', 'alpha': 0.5})
        r.begin(visual, [], output_start=start)
        prefill = self.call(r, q, k, v); r.end()
        for p in range(visual[-1] + 1, n):  # decode only ever follows the whole prompt
            r.begin(visual, [], output_start=start)
            step = self.call(r, q[:, :, p:p + 1], k[:, :, :p + 1], v[:, :, :p + 1]); r.end()
            torch.testing.assert_close(prefill[0, p], step[0, 0], atol=1e-5, rtol=1e-5)

    def test_note_variant_takes_note_mass_after_the_note_only(self):
        n, visual, note = 16, [1, 2, 3, 4], [6, 7, 8]
        q, k, v = self.qkv(n, n)
        base = sdpa(None, q, k, v, None, scaling=self.D ** -0.5)[0]
        r = self.make({'method': 'attnreal_note', 'alpha': 0.2, 'T': 0.01})
        r.begin(visual, note, output_start=14)
        out = self.call(r, q, k, v); stats = r.end()
        self.assertTrue(torch.equal(out[0, :9], base[0, :9]))
        self.assertFalse(torch.allclose(out[0, 9:], base[0, 9:]))
        self.assertEqual(stats['modified_rows'], n - 9)
        r.begin(visual, [], output_start=14)  # clean: no note, no change
        self.assertTrue(torch.equal(self.call(r, q, k, v), base)); r.end()

    def test_fhi_scales_only_labelled_heads_within_layer_bounds(self):
        n, visual = 8, [0, 1, 2, 3]
        q, k, v = self.qkv(1, n)
        k[0, 0, visual] = q[0, 0, 0] * 6  # KV group 0 (heads 0-1) looks at video
        k[0, 1, visual] = -q[0, 2, 0] * 6  # heads 2-3 avoid it
        base = sdpa(None, q, k, v, None, scaling=self.D ** -0.5)[0]
        config = {'method': 'fhi', 'l_perc': 10, 'l_reas': 3, 'tau_perc': 0.6, 'tau_reas': 0.2,
                  'g_perc': 1.5, 'g_reas': 2.0}
        r = self.make(config, layer=5)
        r.begin(visual, [], output_start=6)
        out = self.call(r, q, k, v); stats = r.end()
        sv = torch.softmax(torch.einsum('hd,hnd->hn', q[0, :, 0], k[0].repeat_interleave(2, 0)) * self.D ** -0.5,
                           -1)[:, visual].sum(-1)
        for h in range(self.H):
            gain = 1.5 if sv[h] >= 0.6 else 2.0 if sv[h] <= 0.2 else 1.0
            torch.testing.assert_close(out[0, 0, h], base[0, 0, h] * gain)
        self.assertGreater(stats['perception_heads']['5'], 0)
        deep = self.make(config, layer=20)  # beyond l_perc: perception gain no longer applies
        deep.begin(visual, [], output_start=6)
        out = self.call(deep, q, k, v); deep.end()
        for h in range(self.H):
            gain = 2.0 if sv[h] <= 0.2 else 1.0
            torch.testing.assert_close(out[0, 0, h], base[0, 0, h] * gain)

    def test_fhi_prefix_rows_equal_prefill_then_decode_steps(self):
        """A re-scored prefix gets each output row's own labels and the prompt rows the prefill's."""
        n, start, visual = 14, 9, [1, 2, 3]
        q, k, v = self.qkv(n, n)
        config = {'method': 'fhi', 'l_perc': 10, 'l_reas': 3, 'tau_perc': 0.3, 'tau_reas': 0.2,
                  'g_perc': 1.5, 'g_reas': 2.0}
        r = self.make(config)
        r.begin(visual, [], output_start=start)
        whole = self.call(r, q, k, v); r.end()
        r.begin(visual, [], output_start=start)
        prefill = self.call(r, q[:, :, :start], k[:, :, :start], v[:, :, :start]); r.end()
        torch.testing.assert_close(whole[0, :start], prefill[0])
        gains = set()
        for p in range(start, n):
            r.begin(visual, [], output_start=start)
            step = self.call(r, q[:, :, p:p + 1], k[:, :, :p + 1], v[:, :, :p + 1]); r.end()
            torch.testing.assert_close(whole[0, p], step[0, 0], atol=1e-5, rtol=1e-5)
            base = sdpa(None, q[:, :, p:p + 1], k[:, :, :p + 1], v[:, :, :p + 1], None, scaling=self.D ** -0.5)[0]
            gains.add(tuple(round(float(x), 3) for x in (step[0, 0] / base[0, 0]).mean(-1)))
        self.assertGreater(len(gains), 1)  # rows really are labelled differently

    def test_record_sv_stores_prefill_last_row(self):
        q, k, v = self.qkv(5, 5)
        r = am.Reallocation(torch, {'method': 'none'}, {id(self.module): 0}, record_sv=True)
        r.original = sdpa
        r.begin([0, 1], [], output_start=5)
        self.call(r, q, k, v)
        sv = r.end()['sv_prefill']['0']
        self.assertEqual(len(sv), self.H)
        self.assertTrue(all(0 <= x <= 1 for x in sv))


class KeyingTests(unittest.TestCase):
    def test_hf_requests_are_rekeyed_by_intervention(self):
        from egoproof.diagnostics import hf_release as hr
        requests = [{'request_hash': 'a'}, {'request_hash': 'b'}]
        none = hr.keyed(requests, hr.engine_identity({'method': 'none'}))
        real = hr.keyed(requests, hr.engine_identity({'method': 'attnreal', 'alpha': 0.5}))
        self.assertEqual([r['source_request_hash'] for r in none], ['a', 'b'])
        self.assertFalse({r['request_hash'] for r in none} & {r['request_hash'] for r in real})
        self.assertEqual(none, hr.keyed(requests, hr.engine_identity({'method': 'none'})))

    def test_resume_skips_truncated_reasoning_but_retries_unscored_answers(self):
        import tempfile
        from egoproof.diagnostics import hf_release as hr
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for sub in ('raw', 'probabilities'):
                (root / 'results' / 'm' / sub).mkdir(parents=True)

            def save(name, result, probability):
                (root / 'results' / 'm' / 'raw' / f'{name}.json').write_text(json.dumps(result))
                (root / 'results' / 'm' / 'probabilities' / f'{name}.json').write_text(
                    json.dumps({'probability_status': probability}))
            save('loop', {'status': 'failed', 'truncated_reasoning': 'x'}, 'failed')
            save('ok', {'status': 'complete'}, 'complete')
            save('unscored', {'status': 'complete'}, 'failed')
            self.assertTrue(hr.done(root, 'm', {'request_hash': 'loop'}))
            self.assertTrue(hr.done(root, 'm', {'request_hash': 'ok'}))
            self.assertFalse(hr.done(root, 'm', {'request_hash': 'unscored'}))
            self.assertFalse(hr.done(root, 'm', {'request_hash': 'missing'}))


class FrameManifestTests(unittest.TestCase):
    def test_padding_matches_the_probe_rule(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            'egoproof_frame_manifest', Path(__file__).resolve().parents[1] / 'scripts/egoproof_frame_manifest.py')
        fm = importlib.util.module_from_spec(spec); spec.loader.exec_module(fm)
        self.assertEqual(fm.pad([0, 5, 9], 32)[:3], [0, 0, 0])
        padded = fm.pad(list(range(29)), 32)
        self.assertEqual((len(padded), padded[0], padded[-1]), (32, 0, 28))
        self.assertEqual(fm.pad(list(range(40)), 32), list(range(40)))

    def test_manifest_rows_read_as_probe_frames(self):
        import tempfile
        from egoproof.diagnostics import hf_release as hr
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'm.jsonl'
            path.write_text(json.dumps({'path': '/v.mp4', 'frame_indices': [0, 3],
                                        'metadata': {'fps': 30.0, 'duration': 1.0, 'total_num_frames': 30}}) + '\n')
            self.assertEqual(hr.manifest_frames(path),
                             {'/v.mp4': ([0, 3], {'fps': 30.0, 'duration': 1.0, 'total_num_frames': 30})})


@unittest.skipUnless(torch is not None and THINKING.is_dir(), 'Qwen3-VL-32B-Thinking tokenizer missing')
class ThinkingTokenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(THINKING, local_files_only=True)

    def meta(self):
        prompt = self.tok.apply_chat_template([{'role': 'user', 'content': 'Q?'}], tokenize=False,
                                              add_generation_prompt=True)
        return {'prompt_ids': self.tok(prompt, add_special_tokens=False)['input_ids'], 'prompt_text': prompt,
                'reasoning': True}

    def test_scoring_tokens_follow_the_generated_sequence(self):
        from egoproof.benchmark import questions_release as qr
        from egoproof.diagnostics import hf_release as hr
        meta = self.meta()
        generated = self.tok('Look.\n\nThen pick.\n</think>\n\n{"question_id":"q-1","option_id":"B"}',
                             add_special_tokens=False)['input_ids']
        prefix = qr.reasoning_prefix('Look.\n\nThen pick.') + '{"question_id":"q-1","option_id":"'
        ids, labels = hr.scoring_tokens(self.tok, meta, prefix, ['A', 'B', 'C'])
        k = len(ids) - len(meta['prompt_ids'])
        self.assertEqual(ids, meta['prompt_ids'] + generated[:k])
        self.assertEqual(generated[k], labels['B'])

    def test_split_generation_matches_the_reasoning_parser(self):
        from egoproof.diagnostics import hf_release as hr
        end = self.tok.convert_tokens_to_ids('</think>'); eos = [self.tok.convert_tokens_to_ids('<|im_end|>')]
        body = self.tok('Look.\n</think>\n\n{"a":1}', add_special_tokens=False)['input_ids']
        self.assertEqual(hr.split_generation(self.tok, body + eos, end, eos, True), ('Look.\n', '\n\n{"a":1}', True))
        self.assertEqual(hr.split_generation(self.tok, body, end, eos, True)[2], False)
        stuck = self.tok('Wait wait', add_special_tokens=False)['input_ids']
        self.assertEqual(hr.split_generation(self.tok, stuck + eos, end, eos, True), ('Wait wait', '', True))

    def test_grammar_applies_only_after_think_end(self):
        import xgrammar as xgr
        from egoproof.diagnostics import hf_release as hr
        vocab = 151936
        compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(self.tok, vocab_size=vocab))
        schema = {'type': 'object', 'properties': {'option_id': {'type': 'string', 'enum': ['A', 'B']}},
                  'required': ['option_id'], 'additionalProperties': False}
        compiled = compiler.compile_json_schema(json.dumps(schema), any_whitespace=True)
        end = self.tok.convert_tokens_to_ids('</think>')
        c = hr.Constrain(torch, xgr, compiled, end, 3, {}, vocab)
        scores = torch.zeros(1, vocab)
        free = c(torch.tensor([[1, 2, 3, 50]]), scores.clone())
        self.assertTrue(torch.equal(free, scores))
        masked = c(torch.tensor([[1, 2, 3, 50, end]]), scores.clone())
        allowed = torch.isfinite(masked[0]) & (masked[0] > -1e30)
        self.assertLess(int(allowed.sum()), vocab // 10)
        self.assertTrue(bool(allowed[self.tok('{', add_special_tokens=False)['input_ids'][0]]))


if __name__ == '__main__':
    unittest.main()

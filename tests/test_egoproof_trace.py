"""EgoProof trace helpers; CPU only, no model weights."""
import json
import tempfile
import unittest
from pathlib import Path

from egoproof.diagnostics.egoproof_trace import REGIONS, eligible, load_trace, probe_frames, prompt_parts, write_gz

PROMPT = ('Task:\nSelect.\n\nSupplied video:\nSegment 1.\n\nTask requirements and naming conventions:\nRules.'
          '{note}\n\nQuestion:\nWhat?\n\nOptions:\nA. x\nB. y\n\nAnswer with JSON only: {{"question_id":"q-1","option_id":"<one option label>"}}')


def request(condition='misleading', answer_type='multiple_choice'):
    note='' if condition=='clean' else '\n\nAdditional note:\nThe worker loosens it.'
    return dict(request_hash='h'+condition,condition=condition,answer_type=answer_type,prompt=PROMPT.format(note=note),
                media=[dict(segment_id='Segment 1',path='/v.mp4')])


class PromptPartsTests(unittest.TestCase):
    def test_note_and_clean(self):
        parts=dict(prompt_parts(request(),'{"x":"'))
        self.assertTrue(parts['note'].startswith('\n\nAdditional note:\n'))
        self.assertTrue(parts['question_options'].startswith('\n\nQuestion:\n'))
        self.assertEqual(parts['segment_label'],'Video segment: Segment 1')
        self.assertNotIn('note',dict(prompt_parts(request('clean'),'{"x":"')))

    def test_interval_prompt_uses_release_answer_line(self):
        interval=request(answer_type='interval')
        interval['prompt']=interval['prompt'].split('\n\nOptions:')[0]+'\n\nReply with JSON only: {"status":"localized"}'
        parts=dict(prompt_parts(interval,''))
        self.assertTrue(parts['instruction'].startswith('\n\nReply with JSON only:'))
        self.assertTrue(parts['note'].startswith('\n\nAdditional note:\n'))

    def test_rejects_missing_note(self):
        broken=request(); broken['prompt']=PROMPT.format(note='')
        with self.assertRaises(ValueError):
            prompt_parts(broken,'')

    def test_regions_cover_template(self):
        self.assertEqual(REGIONS[-1],'other')
        self.assertEqual(len(set(REGIONS)),len(REGIONS))


class FileTests(unittest.TestCase):
    def test_probe_frames_consistency(self):
        with tempfile.TemporaryDirectory() as d:
            logs=Path(d)/'logs'/'m'/'vllm_1.inputs.2'; logs.mkdir(parents=True)
            event=dict(event='video_input',passed=True,source='file:///v.mp4',frame_indices=[0,1],
                       metadata=dict(fps=30.0,duration=1.0,total_num_frames=30,video_backend='opencv'))
            (logs/'video-input-1.jsonl').write_text(json.dumps(event)+'\n'+json.dumps({**event,'passed':False,'frame_indices':[5]})+'\n')
            self.assertEqual(probe_frames(d,'m')['/v.mp4'][0],[0,1])
            (logs/'video-input-2.jsonl').write_text(json.dumps({**event,'frame_indices':[0,2]})+'\n')
            with self.assertRaises(ValueError):
                probe_frames(d,'m')

    def test_eligible_skips_intervals_and_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)/'results'/'m'
            (base/'raw').mkdir(parents=True); (base/'probabilities').mkdir()
            r=request()
            (base/'raw'/f"{r['request_hash']}.json").write_text(json.dumps(dict(normalized_status='valid')))
            (base/'probabilities'/f"{r['request_hash']}.json").write_text(json.dumps(dict(probability_status='failed')))
            self.assertIsNone(eligible(d,'m',r))
            self.assertIsNone(eligible(d,'m',request(answer_type='temporal_interval')))
            (base/'probabilities'/f"{r['request_hash']}.json").write_text(json.dumps(dict(probability_status='complete')))
            self.assertIsNotNone(eligible(d,'m',r))

    def test_gz_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'t'/'x.json.gz'; write_gz(path,{'a':[1.5]})
            self.assertEqual(load_trace(path),{'a':[1.5]})
            self.assertFalse(path.with_name('x.json.gz.tmp').exists())


class CaptureTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
        except ImportError:
            self.skipTest('Requires torch')
        self.torch=torch

    def capture(self, mask):
        from egoproof.diagnostics.egoproof_trace import Capture
        torch=self.torch; torch.manual_seed(0)
        n=12; meta=dict(token_ids=list(range(n)),video_groups=[[2,3],[4,5]],
                        regions={k:[] for k in REGIONS})
        meta['regions'].update(video=[2,3,4,5],note=[7,8],question_options=[9],answer_prefix=[10,11],other=[0,1,6])
        module=torch.nn.Identity(); module.num_key_value_groups=2
        q=torch.randn(1,4,n,8); k=torch.randn(1,2,n,8); v=torch.randn(1,2,n,8)
        with Capture(torch,{id(module):3},meta,None) as capture:
            from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
            out,_=ALL_ATTENTION_FUNCTIONS['sdpa'](module,q,k,v,mask,scaling=8**-.5)
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        ref,_=sdpa_attention_forward(module,q,k,v,mask,scaling=8**-.5)
        self.assertTrue(torch.equal(out,ref))
        return capture

    def test_rows_sum_to_one_and_frames(self):
        try:
            capture=self.capture(None)
        except ImportError:
            self.skipTest('Requires transformers')
        a=capture.attention[3]
        self.assertEqual(tuple(a.shape),(4,len(REGIONS)))
        self.assertTrue(self.torch.allclose(a.sum(-1),self.torch.ones(4),atol=1e-5))
        self.assertTrue(self.torch.allclose(capture.frames[3].sum(-1),a[:,REGIONS.index('video')],atol=1e-6))
        self.assertEqual(capture.selected,{})

    def test_sparse_mask(self):
        torch=self.torch
        mask=torch.ones(1,1,12,12,dtype=torch.bool).tril()
        mask[0,0,-1,2:6]=False
        try:
            capture=self.capture(mask)
        except ImportError:
            self.skipTest('Requires transformers')
        self.assertEqual(capture.attention[3][:,REGIONS.index('video')].abs().max().item(),0.0)
        self.assertEqual(capture.selected[3]['video'],0.0)
        self.assertEqual(capture.selected[3]['note'],1.0)


if __name__=='__main__':
    unittest.main()

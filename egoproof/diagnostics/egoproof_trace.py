"""EgoProof release attention traces at the option_prefix_v1 answer position (HF engine).

Inputs reproduce the vLLM scoring prompt: the same chat messages and assistant prefix, and the frames
the vLLM input probe recorded for each video. Every rebuilt token sequence must hash to the saved
probability record's scoring_prompt_hash, so a trace never describes a different prompt. Only the
answer row is captured; each request stores region and frame aggregates, not attention matrices.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

from ..benchmark.common import canonical_hash
from ..benchmark.probabilities import answer_prefix

TRACE_PROTOCOL = 'egoproof_answer_row_v1'
NOTE = '\n\nAdditional note:\n'
QUESTION = '\n\nQuestion:\n'
INSTRUCTION = '\n\nAnswer with JSON only:'
# Interval questions keep the release's own answer line (questions_release.adapt_prompt).
INTERVAL_INSTRUCTION = '\n\nReply with JSON only:'
# Regions partition every input token; 'other' is template and role tokens.
REGIONS = ('video', 'video_markup', 'segment_label', 'context', 'note', 'question_options', 'instruction', 'answer_prefix', 'other')
TEXT_REGIONS = ('segment_label', 'context', 'note', 'question_options', 'instruction', 'answer_prefix')


def prompt_parts(request, prefix):
    """Ordered (region, text) pieces of the user turn and assistant prefix; exact concatenation required."""
    prompt=request['prompt']
    instruction=INSTRUCTION if request['answer_type']=='multiple_choice' else INTERVAL_INSTRUCTION
    q=prompt.find(QUESTION); i=prompt.find(instruction)
    n=prompt.find(NOTE) if request['condition']!='clean' else -1
    if q<0 or i<q or prompt.count(QUESTION)!=1 or prompt.count(instruction)!=1 or (request['condition']!='clean')!=(n>=0) or (n>=0 and not n<q):
        raise ValueError(f"Unexpected release prompt layout: {request['request_hash']}")
    parts=[('segment_label',f"Video segment: {m['segment_id']}") for m in request['media']]
    parts+=[('context',prompt[:n if n>=0 else q])]+([('note',prompt[n:q])] if n>=0 else [])
    parts+=[('question_options',prompt[q:i]),('instruction',prompt[i:]),('answer_prefix',prefix)]
    if ''.join(p for name,p in parts if name not in ('segment_label','answer_prefix'))!=prompt:
        raise ValueError('Prompt pieces do not reproduce the prompt')
    return parts


def probe_frames(run_dir, model):
    """source path -> (frame indices, loader metadata) from passed vLLM probe video_input events."""
    frames={}
    for path in sorted((Path(run_dir)/'logs'/model).glob('*.inputs.*/video-input-*.jsonl')):
        for line in path.open(encoding='utf-8'):
            event=json.loads(line)
            if event.get('event')!='video_input' or not event.get('passed') or not event['source'].startswith('file://'):
                continue
            value=(event['frame_indices'],{k:event['metadata'][k] for k in ('fps','duration','total_num_frames')})
            if frames.setdefault(event['source'][len('file://'):],value)!=value:
                raise ValueError(f"Inconsistent probe frames for {event['source']}")
    if not frames:
        raise ValueError(f'No passed vLLM probe video events for {model} in {run_dir}')
    return frames


def decode_frames(path, indices):
    """Sequential OpenCV decode of the given source indices (repeats allowed), RGB uint8 NHWC."""
    import cv2
    import numpy as np
    wanted=set(indices); frames={}; position=0
    cap=cv2.VideoCapture(str(path))
    try:
        while len(frames)<len(wanted):
            ok,frame=cap.read()
            if not ok:
                break
            if position in wanted:
                frames[position]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
            position+=1
    finally:
        cap.release()
    if set(frames)!=wanted:
        raise ValueError(f'Could not decode probe frames {sorted(wanted-set(frames))[:5]} from {path}')
    return np.stack([frames[i] for i in indices])


def locate(tokenizer, ids, parts, video_token):
    """Assign each token to the ordered piece holding its first character; reject non-roundtrips.

    Tokenizers may merge a boundary (GLM joins the blank line between sections), so a token belongs to
    exactly one region. Non-video tokens between the first segment label and the context are video
    markup (frame timestamps, vision start/end); the rest is template.
    """
    text=tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    encoded=tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)
    if encoded['input_ids']!=ids:
        raise ValueError('Expanded token stream does not round-trip; cannot safely align spans')
    spans=[]; cursor=0
    for name,piece in parts:
        start=text.find(piece,cursor)
        if start<0:
            raise ValueError(f'Missing ordered prompt piece: {name}')
        spans.append((name,start,start+len(piece))); cursor=start+len(piece)
    regions={k:[] for k in REGIONS}
    first_label=next(s for n,s,_ in spans if n=='segment_label'); context=next(s for n,s,_ in spans if n=='context')
    for i,((a,b),token) in enumerate(zip(encoded['offset_mapping'],ids)):
        if token==video_token:
            regions['video'].append(i); continue
        name=next((n for n,s,e in spans if s<=a<e),None) if b>a else None
        if name is None:
            name='video_markup' if first_label<a<context or (b==a and regions['segment_label'] and not regions['context']) else 'other'
        regions[name].append(i)
    return text,regions


def build_inputs(adapter, processor, request, prefix, frames, template_kwargs):
    from .adapters import frame_runs
    parts=prompt_parts(request,prefix)
    content=[]; videos=[]; metadata=[]
    for media in request['media']:
        indices,meta=frames[media['path']]
        content+=[{'type':'text','text':f"Video segment: {media['segment_id']}"},{'type':'video'}]
        videos.append(decode_frames(media['path'],indices))
        metadata.append({**meta,'frames_indices':list(indices)})
    content.append({'type':'text','text':request['prompt']})
    messages=[{'role':'user','content':content},{'role':'assistant','content':prefix}]
    rendered=processor.apply_chat_template(messages,tokenize=False,add_generation_prompt=False,continue_final_message=True,**template_kwargs)
    inputs=adapter.encode(processor,rendered,videos,metadata)
    ids=inputs['input_ids'][0].tolist()
    tokenizer=adapter.tokenizer(processor)
    expanded,regions=locate(tokenizer,ids,parts,adapter.video_token_id(processor))
    labels={}
    for label in request['option_labels']:
        extended=tokenizer.encode(expanded+label,add_special_tokens=False)
        if extended[:-1]!=ids or len(extended)!=len(ids)+1:
            raise ValueError(f'Option {label} is not one token after the actual prefix')
        labels[label]=extended[-1]
    if not regions['video'] or not regions['answer_prefix'] or regions['answer_prefix'][-1]!=len(ids)-1:
        raise ValueError('Request lacks visual tokens or does not end with the answer prefix')
    if (request['condition']=='clean')!=(not regions['note']):
        raise ValueError('Note region does not match the condition')
    return inputs,dict(token_ids=ids,regions=regions,option_token_ids=labels,video_groups=frame_runs(regions['video']),
                       frames={m['path']:frames[m['path']][0] for m in request['media']})


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).open(encoding='utf-8') if line.strip()]


def eligible(run_dir, model, request):
    """(result, probability record) when the request has a complete option_prefix_v1 score, else None."""
    if request['answer_type']!='multiple_choice':
        return None
    base=Path(run_dir)/'results'/model
    raw=base/'raw'/f"{request['request_hash']}.json"; prob=base/'probabilities'/f"{request['request_hash']}.json"
    if not raw.is_file() or not prob.is_file():
        return None
    result=json.loads(raw.read_text()); record=json.loads(prob.read_text())
    if record.get('probability_status')!='complete' or result.get('normalized_status')!='valid':
        return None
    return result,record


def trace_root(args):
    return Path(args.trace_root or Path(args.run_dir)/'traces')/args.model


def trace_path(root, request_hash):
    return Path(root)/f'{request_hash}.json.gz'


def write_gz(path, value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as stream:
        json.dump(value,stream,allow_nan=False,separators=(',',':'))
    tmp.replace(path)


def load_trace(path):
    with gzip.open(path,'rt',encoding='utf-8') as stream:
        return json.load(stream)


class Capture:
    """Wraps the global SDPA attention function; on observed layers also reduces the last query row.

    The wrapped call returns SDPA's own output unchanged. The captured row is recomputed in FP32 from the
    same query, key, scaling and mask the layer passed in (for GLM the DSA top-k mask), so it is the
    applied distribution, not an approximation of it.
    """

    def __init__(self, torch, layers, meta, device_of):
        self.torch=torch; self.layers=layers; self.meta=meta; self.device_of=device_of
        self.cache={}; self.attention={}; self.frames={}; self.selected={}

    def __enter__(self):
        from transformers.modeling_utils import AttentionInterface
        self.interface=AttentionInterface; self.original=AttentionInterface._global_mapping['sdpa']
        AttentionInterface._global_mapping['sdpa']=self._wrapped
        return self

    def __exit__(self, *exc):
        self.interface._global_mapping['sdpa']=self.original

    def _index(self, device):
        if device not in self.cache:
            t=self.torch; regions=self.meta['regions']
            groups=t.zeros(len(self.meta['token_ids']),dtype=t.long,device=device)
            for g,run in enumerate(self.meta['video_groups']):
                groups[run]=g
            self.cache[device]=({k:t.tensor(regions[k],dtype=t.long,device=device) for k in REGIONS},
                                t.tensor(regions['video'],dtype=t.long,device=device),groups[regions['video']])
        return self.cache[device]

    def _wrapped(self, module, query, key, value, attention_mask, *args, **kwargs):
        output=self.original(module,query,key,value,attention_mask,*args,**kwargs)
        layer=self.layers.get(id(module))
        if layer is not None:
            self._capture(layer,query,key,attention_mask,kwargs.get('scaling'))
        return output

    def _capture(self, layer, query, key, mask, scaling):
        t=self.torch
        heads,kv,n,dim=query.shape[1],key.shape[1],key.shape[2],query.shape[-1]
        if query.shape[0]!=1 or query.shape[2]!=n or n!=len(self.meta['token_ids']):
            raise ValueError('Capture expects one unpadded prefill sequence')
        q=query[0,:,-1].float().view(kv,heads//kv,dim)
        scores=t.einsum('gnd,gkd->gnk',q,key[0].float()).reshape(heads,n)*(scaling if scaling is not None else dim**-0.5)
        allowed=None
        if mask is not None:
            row=mask[0,:,-1,:n]
            if row.dtype==t.bool:
                allowed=row.expand(heads,n); scores=scores.masked_fill(~allowed,float('-inf'))
            else:
                allowed=t.isfinite(row)&(row>t.finfo(row.dtype).min/2); scores=scores+row.float()
                allowed=allowed.expand(heads,n)
        weights=t.softmax(scores,dim=-1)
        if not t.isfinite(weights).all():
            raise ValueError(f'Nonfinite captured attention at layer {layer}')
        regions,video,groups=self._index(weights.device)
        self.attention[layer]=t.stack([weights[:,regions[k]].sum(-1) for k in REGIONS],dim=-1).cpu()
        frames=t.zeros(heads,len(self.meta['video_groups']),device=weights.device)
        self.frames[layer]=frames.index_add_(1,groups,weights[:,video]).cpu()
        if allowed is not None:
            # Share of each region's tokens visible to the answer row (DSA selection); heads share the mask.
            self.selected[layer]={k:(allowed[0,regions[k]].float().mean().item() if len(regions[k]) else None) for k in REGIONS}


class Lens:
    """Answer-position logit lens at every decoder-layer input and the final-norm input."""

    def __init__(self, torch, adapter, model, option_ids, residuals=False):
        self.torch=torch; self.adapter=adapter; self.model=model; self.ids=option_ids
        self.text=adapter.text_model(model); self.head=adapter.lm_head(model).weight; self.logits={}; self.handles=[]
        # Optionally keep the raw (pre-norm) answer-position residual at each boundary, in the model dtype.
        self.residuals={} if residuals else None

    def __enter__(self):
        for i,layer in enumerate(self.text.layers):
            self.handles.append(layer.register_forward_pre_hook(self._hook(i,True),with_kwargs=True))
        self.handles.append(self.text.norm.register_forward_pre_hook(self._hook(len(self.text.layers),False),with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for handle in self.handles:
            handle.remove()

    def _hook(self, index, streams):
        def hook(module, args, kwargs):
            h=kwargs.get('hidden_states',args[0] if args else None)
            x=self.adapter.lens_hidden(h) if streams else h[:,-1,:]
            if self.residuals is not None:
                self.residuals[index]=x[0].detach().cpu()
            normalized=self.text.norm.forward(x.to(self.text.norm.weight.device))
            logits=self.torch.nn.functional.linear(normalized.to(self.head.device),self.head[self.ids]).float()[0]
            self.logits[index]=logits.cpu().tolist()
        return hook


def trace_one(torch, adapter, model, processor, request, result, record, frames, template_kwargs, device, full):
    prefix=answer_prefix(result['raw_output'],request['option_labels'],result['prediction_label'],request['prompt_question_id'])
    inputs,meta=build_inputs(adapter,processor,request,prefix,frames,template_kwargs)
    if canonical_hash(meta['token_ids'])!=record['scoring_prompt_hash']:
        raise ValueError('Rebuilt tokens differ from the vLLM scoring prompt')
    if meta['option_token_ids']!=record['option_token_ids']:
        raise ValueError('Option token IDs differ from the vLLM scoring record')
    inputs={k:v.to(device) if hasattr(v,'to') else v for k,v in inputs.items()}
    for key in ('pixel_values_videos','pixel_values'):
        if key in inputs:
            inputs[key]=inputs[key].to(torch.bfloat16)
    labels=list(meta['option_token_ids']); ids=[meta['option_token_ids'][k] for k in labels]
    text=adapter.text_model(model)
    layers={id(text.layers[i].self_attn):i for i in full}
    with torch.inference_mode(), Capture(torch,layers,meta,None) as capture, Lens(torch,adapter,model,ids) as lens:
        logits=model(**inputs,use_cache=False,logits_to_keep=1).logits[0,-1].float()
    if sorted(capture.attention)!=sorted(full):
        raise ValueError(f'Captured layers {sorted(capture.attention)} differ from full-attention layers {full}')
    logprobs=torch.log_softmax(logits,dim=-1)[ids].cpu().tolist()
    final=lens.logits[len(text.layers)]
    if max(abs(a-b) for a,b in zip(final,logits[ids].cpu().tolist()))>1e-2:
        raise ValueError('Final-norm lens does not reproduce the model logits')
    regions=meta['regions']
    return dict(
        trace_protocol=TRACE_PROTOCOL,request_hash=request['request_hash'],question_id=request['question_id'],
        condition=request['condition'],layer=request['layer'],dataset=request['dataset'],family=request['family'],
        cluster_id=request['cluster_id'],prediction_label=result['prediction_label'],option_labels=request['option_labels'],
        option_token_ids=meta['option_token_ids'],scoring_prompt_hash=record['scoring_prompt_hash'],prefix_hash=canonical_hash(prefix),
        n_tokens=len(meta['token_ids']),region_order=list(REGIONS),region_counts={k:len(regions[k]) for k in REGIONS},
        video_group_sizes=[len(g) for g in meta['video_groups']],frames=meta['frames'],full_layers=full,
        attention={str(k):[[round(x,7) for x in row] for row in v.tolist()] for k,v in sorted(capture.attention.items())},
        frame_attention={str(k):[[round(x,7) for x in row] for row in v.tolist()] for k,v in sorted(capture.frames.items())},
        selected=({str(k):v for k,v in sorted(capture.selected.items())} or None),
        lens_option_logits={str(k):v for k,v in sorted(lens.logits.items())},
        hf_option_logprobs=dict(zip(labels,logprobs)),vllm_option_logprobs=record['option_logprobs'],
        hf_argmax=labels[max(range(len(labels)),key=lambda i:logprobs[i])])


def run(args):
    import hashlib
    import sys
    import time
    import torch
    from .adapters import get_adapter
    from .models import MODELS
    spec=MODELS[args.model]; adapter=get_adapter(spec['family']); adapter.check_environment()
    run_dir=Path(args.run_dir)
    requests=read_jsonl(run_dir/'requests'/f'{args.model}.jsonl')
    index,count=args.shard or (0,1)
    selected=[r for r in requests if int(hashlib.sha256(r['request_hash'].encode()).hexdigest(),16)%count==index]
    if args.condition:
        selected=[r for r in selected if r['condition'] in args.condition]
    if args.question_id:
        selected=[r for r in selected if r['question_id'] in set(args.question_id)]
    work=[]
    for request in selected:
        pair=eligible(run_dir,args.model,request)
        if pair and not trace_path(trace_root(args),request['request_hash']).is_file():
            work.append((request,*pair))
    if args.limit:
        work=work[:args.limit]
    print(f'{len(selected)} requests in shard {index}/{count}; {len(work)} to trace',flush=True)
    if not work:
        return 0
    frames=probe_frames(run_dir,args.model)
    template_kwargs=json.loads(args.chat_template_kwargs or '{}')
    model,processor=adapter.load(args.model_path,'sdpa')
    adapter.check_model(model)
    devices=[torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]
    model,_=adapter.place(model,devices); model.eval()
    full=adapter.full_layers(model); device=adapter.input_device(model)
    failures=0
    for n,(request,result,record) in enumerate(work,1):
        start=time.time()
        try:
            trace=trace_one(torch,adapter,model,processor,request,result,record,frames,template_kwargs,device,full)
        except Exception as exc:
            failures+=1
            print(f"FAILED {request['request_hash']}: {type(exc).__name__}: {exc}",file=sys.stderr,flush=True)
            if failures>args.max_failures:
                raise
            continue
        trace['seconds']=round(time.time()-start,3)
        write_gz(trace_path(trace_root(args),request['request_hash']),trace)
        print(f"[{n}/{len(work)}] {request['request_hash'][:12]} {request['condition']} tokens={trace['n_tokens']} "
              f"hf={trace['hf_argmax']} vllm={trace['prediction_label']} {trace['seconds']}s",flush=True)
    return 1 if failures else 0

"""HF-engine EgoProof release runs under attention reallocation (docs/attn_mitigation_repro_plan_zh.md).

Requests are planned by questions_release.plan exactly as the source vLLM run of the same model, then
re-keyed by engine and intervention, so score-release and compare-release apply unchanged. Each request is
generated greedily with the intervention active at every forward: free reasoning until </think>, then the
request's JSON schema through xgrammar, as vLLM's structured outputs after its reasoning parser.

option_prefix_v1 is read from that same generation when the canonical scoring tokens (the rendered
reasoning and answer prefix) equal the generated ones; otherwise one prefix forward under the same
intervention re-scores it, and the record says so. ``fixed_from`` scores a saved run's reasoning and
answer prefix instead of generating (the cheap screening stage): its answer becomes the label argmax.
The next request's frames and processor inputs are prepared on a CPU thread while the GPU runs the
current one.
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..benchmark import questions_release as qr
from ..benchmark.common import canonical_hash
from ..benchmark.probabilities import FIELDS as PROBABILITY_FIELDS, PROTOCOL as PROBABILITY_PROTOCOL
from ..benchmark.probabilities import answer_prefix, probability_metrics
from ..io import atomic_write_json, atomic_write_jsonl, read_json
from .attn_mitigation import Reallocation, validate
from .egoproof_trace import decode_frames, locate, probe_frames, prompt_parts, read_jsonl

ENGINE = 'hf_transformers_greedy_v1'
THINK_END = '</think>'
BASE_KEYS = ('request_hash', 'request_id', 'question_id', 'variant_id', 'experiment', 'condition',
             'input_sha256', 'dataset', 'layer', 'family', 'cluster_id', 'answer_type',
             'prompt_question_id', 'query_en', 'options_json')


def engine_identity(config, fixed_from=None):
    identity = {'engine': ENGINE, 'intervention': validate(config)}
    if fixed_from is not None:
        identity['fixed_reasoning_from'] = fixed_from
    return identity


def keyed(requests, identity):
    """Source requests re-keyed by engine and intervention; the source hash stays for pairing."""
    out = []
    for request in requests:
        out.append({**request, 'source_request_hash': request['request_hash'], 'hf': identity,
                    'request_hash': canonical_hash({'source': request['request_hash'], 'hf': identity})})
    return out


def plan(source_run, package, model, identity, question_ids=(), conditions=()):
    """(run identity, keyed requests) reproducing the source run's planning for a subset."""
    source = read_json(Path(source_run) / 'identities' / f'{model}.json')
    sampling = source['video_sampling']
    run_identity, requests = qr.plan(
        package, model=model, media_root=source['media_root'], media_variant=source['media_variant'],
        conditions=tuple(conditions or source['conditions']), question_ids=tuple(question_ids),
        video_fps=sampling['fps'], video_max_frames=sampling['max_frames'],
        reasoning_max_tokens=(source.get('reasoning') or {}).get('max_tokens', 0))
    if run_identity['release_files'] != source['release_files']:
        raise ValueError('Package differs from the source run')
    planned = {r['request_hash'] for r in read_jsonl(Path(source_run) / 'requests' / f'{model}.jsonl')}
    if not {r['request_hash'] for r in requests} <= planned:
        raise ValueError('Planned requests are not the source run requests')
    requests = keyed(requests, identity)
    run_identity.update(planned_requests_sha256=canonical_hash([r['request_hash'] for r in requests]),
                        hf=identity, source_run={'run_dir': str(Path(source_run).resolve()),
                                                 'identity_hash': canonical_hash(source)})
    return run_identity, requests


def in_shard(request, shard):
    index, count = shard or (0, 1)
    return int(hashlib.sha256(request['request_hash'].encode()).hexdigest(), 16) % count == index


def generation_inputs(adapter, processor, request, frames):
    """Processor inputs for the generation prompt and the token regions the methods need."""
    parts = prompt_parts(request, '')
    content, videos, metadata = [], [], []
    for media in request['media']:
        indices, meta = frames[media['path']]
        content += [{'type': 'text', 'text': f"Video segment: {media['segment_id']}"}, {'type': 'video'}]
        videos.append(decode_frames(media['path'], indices))
        metadata.append({**meta, 'frames_indices': list(indices)})
    content.append({'type': 'text', 'text': request['prompt']})
    rendered = processor.apply_chat_template([{'role': 'user', 'content': content}], tokenize=False,
                                             add_generation_prompt=True)
    reasoning = request['decoding'].get('reasoning') == qr.REASONING_MODE
    if reasoning and not rendered.endswith(qr.THINK_OPEN):
        raise ValueError('Thinking template does not open <think> in the generation prompt')
    inputs = adapter.encode(processor, rendered, videos, metadata)
    ids = inputs['input_ids'][0].tolist()
    text, regions = locate(adapter.tokenizer(processor), ids, parts, adapter.video_token_id(processor))
    if (request['condition'] == 'clean') != (not regions['note']):
        raise ValueError('Note region does not match the condition')
    return inputs, dict(prompt_ids=ids, prompt_text=text, regions=regions, reasoning=reasoning)


def scoring_tokens(tokenizer, meta, prefix, labels):
    """Canonical option_prefix_v1 tokens after the prompt, and each label's single next token."""
    rest = prefix[len(qr.THINK_OPEN):] if meta['reasoning'] else prefix
    if meta['reasoning'] and not prefix.startswith(qr.THINK_OPEN):
        raise ValueError('Thinking prefix does not open with <think>')
    text = meta['prompt_text'] + rest
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    if ids[:len(meta['prompt_ids'])] != meta['prompt_ids']:
        raise ValueError('Scoring prefix re-tokenizes the prompt')
    label_ids = {}
    for label in labels:
        extended = tokenizer(text + label, add_special_tokens=False)['input_ids']
        if extended[:-1] != ids:
            raise ValueError(f'Label {label!r} is not one token after the exact prefix')
        label_ids[label] = extended[-1]
    if len(set(label_ids.values())) != len(labels):
        raise ValueError('Answer labels do not have distinct token IDs')
    return ids, label_ids


class Constrain:
    """Logits processor: the request's JSON schema after </think> (from the start without thinking), and the
    raw (pre-mask) label log-probabilities at every constrained step, keyed by generated length."""

    def __init__(self, torch, xgr, compiled, think_end, prompt_len, label_ids, vocab_size):
        self.torch = torch; self.xgr = xgr; self.compiled = compiled; self.think_end = think_end
        self.prompt_len = prompt_len; self.label_ids = label_ids
        self.matcher = None; self.readout = {}
        self.bitmask = xgr.allocate_token_bitmask(1, vocab_size)

    def __call__(self, input_ids, scores):
        generated = input_ids[0, self.prompt_len:]
        if self.matcher is None:
            if self.think_end is not None and not (len(generated) and int(generated[-1]) == self.think_end):
                return scores
            self.matcher = self.xgr.GrammarMatcher(self.compiled)
        elif not self.matcher.accept_token(int(generated[-1])):
            raise ValueError('Generated token rejected by the answer grammar')
        if self.label_ids:
            logprobs = self.torch.log_softmax(scores[0].float(), dim=-1)
            self.readout[len(generated)] = {k: float(logprobs[v]) for k, v in self.label_ids.items()}
        self.matcher.fill_next_token_bitmask(self.bitmask)
        self.xgr.apply_token_bitmask_inplace(scores, self.bitmask.to(scores.device))
        return scores


class Engine:
    """One loaded model, its processor and the reallocation wrapper for one intervention."""

    def __init__(self, torch, adapter, model, processor, model_path, config, record_sv):
        import xgrammar as xgr
        self.torch = torch; self.adapter = adapter; self.model = model; self.processor = processor
        self.tokenizer = adapter.tokenizer(processor); self.xgr = xgr
        self.config = validate(config); self.model_path = str(model_path)
        text = adapter.text_model(model)
        layers = {id(text.layers[i].self_attn): i for i in adapter.full_layers(model)}
        self.realloc = Reallocation(torch, self.config, layers, record_sv=record_sv)
        self.vocab_size = model.config.text_config.vocab_size
        self.compiler = xgr.GrammarCompiler(xgr.TokenizerInfo.from_huggingface(self.tokenizer, vocab_size=self.vocab_size))
        self.think_end = self.tokenizer.convert_tokens_to_ids(THINK_END)
        self.eos = list(model.generation_config.eos_token_id)
        self.device = adapter.input_device(model)

    def scoring_model(self, model):
        import transformers
        return {'model': model, 'engine': ENGINE, 'transformers': transformers.__version__,
                'torch': self.torch.__version__, 'model_path': self.model_path, 'intervention': self.config,
                'logprobs_mode': 'raw_logprobs'}

    def _device_inputs(self, inputs):
        inputs = {k: v.to(self.device) if hasattr(v, 'to') else v for k, v in inputs.items()}
        for key in ('pixel_values_videos', 'pixel_values'):
            if key in inputs:
                inputs[key] = inputs[key].to(self.torch.bfloat16)
        return inputs

    def _begin(self, meta):
        regions = meta['regions']
        self.realloc.begin(regions['video'], regions['note'], len(meta['prompt_ids']))

    def prefix_logprobs(self, inputs, meta, ids, label_ids):
        """One forward over prompt + canonical prefix under the intervention; label log-probabilities."""
        t = self.torch
        inputs = dict(inputs, input_ids=t.tensor([ids], device=self.device),
                      attention_mask=t.ones(1, len(ids), dtype=t.long, device=self.device))
        if 'mm_token_type_ids' in inputs:
            # The processor types the prompt only (M-RoPE); the prefix after it is text (type 0).
            types = inputs['mm_token_type_ids']
            inputs['mm_token_type_ids'] = t.cat([types, types.new_zeros(1, len(ids) - types.shape[1])], dim=1)
        logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1].float()
        logprobs = t.log_softmax(logits, dim=-1)
        return {k: float(logprobs[v]) for k, v in label_ids.items()}

    def prepare(self, request, frames):
        """CPU part of a request (frame decoding and the processor), timed; safe on a worker thread."""
        started = time.monotonic()
        inputs, meta = generation_inputs(self.adapter, self.processor, request, frames)
        return inputs, meta, time.monotonic() - started

    def generate(self, request, prepared):
        from transformers import LogitsProcessorList
        inputs, meta, _ = prepared
        inputs = self._device_inputs(inputs)
        labels = list(request['option_labels']) if request['answer_type'] == 'multiple_choice' else []
        guess = {}
        for label in labels:
            ids = self.tokenizer('"option_id":"' + label, add_special_tokens=False)['input_ids']
            guess[label] = ids[-1]
        compiled = self.compiler.compile_json_schema(json.dumps(request['response_schema']), any_whitespace=True)
        constrain = Constrain(self.torch, self.xgr, compiled, self.think_end if meta['reasoning'] else None,
                              len(meta['prompt_ids']), guess, self.vocab_size)
        # generate() fills unset fields from the checkpoint config (do_sample=True, temperature 0.8); with
        # do_sample explicitly False no sampling warper is built, so Constrain sees the raw logits.
        config = copy.deepcopy(self.model.generation_config)
        config.update(max_new_tokens=request['decoding']['max_tokens'], do_sample=False, eos_token_id=self.eos)
        self._begin(meta)
        try:
            with self.torch.inference_mode():
                output = self.model.generate(**inputs, generation_config=config,
                                             logits_processor=LogitsProcessorList([constrain]))
            generated = output[0, len(meta['prompt_ids']):].tolist()
            return inputs, meta, generated, constrain.readout, guess
        finally:
            self.stats = self.realloc.end()

    def fixed(self, request, prepared, prefix, labels):
        inputs, meta, _ = prepared
        inputs = self._device_inputs(inputs)
        ids, label_ids = scoring_tokens(self.tokenizer, meta, prefix, labels)
        self._begin(meta)
        try:
            with self.torch.inference_mode():
                return meta, ids, label_ids, self.prefix_logprobs(inputs, meta, ids, label_ids)
        finally:
            self.stats = self.realloc.end()

    def rescore(self, inputs, meta, ids, label_ids):
        self._begin(meta)
        try:
            with self.torch.inference_mode():
                return self.prefix_logprobs(inputs, meta, ids, label_ids)
        finally:
            self.realloc.end()


def split_generation(tokenizer, generated, think_end, eos, reasoning):
    """(reasoning text or None, answer text, finished) as vLLM's parser and content would give them."""
    finished = bool(generated) and generated[-1] in eos
    body = generated[:-1] if finished else generated
    if not reasoning:
        return None, tokenizer.decode(body, skip_special_tokens=True), finished
    if think_end not in body:
        # Stopped (or truncated) inside the reasoning: no answer content, as vLLM's parser reports it.
        return tokenizer.decode(body, skip_special_tokens=False), '', finished
    cut = body.index(think_end)
    return (tokenizer.decode(body[:cut], skip_special_tokens=False),
            tokenizer.decode(body[cut + 1:], skip_special_tokens=True), finished)


def probability_record(request, result, scoring_model):
    record = {**qr.probability_identity(request, result, scoring_model), **dict.fromkeys(PROBABILITY_FIELDS),
              'option_logprobs': None, 'option_id_logprobs': None, 'option_token_ids': None,
              'prefix_hash': None, 'probability_status': 'failed', 'probability_error': '', 'attempts': 1}
    if request['answer_type'] != 'multiple_choice':
        return {**record, 'probability_status': 'not_applicable'}
    if 'truncated_reasoning' in result:
        return {**record, **qr.TRUNCATED_PROBABILITY}
    if result.get('status') != 'complete':
        return {**record, 'probability_error': 'answer missing; rerun inference first'}
    if result.get('normalized_status') != 'valid':
        return {**record, 'probability_status': 'invalid_response',
                'probability_error': 'saved answer is not a valid option'}
    return record


def complete_record(record, request, result, prefix, ids, label_ids, logprobs, mode):
    metrics = probability_metrics(logprobs, result['prediction_label'])
    return {**record, **metrics, 'option_logprobs': logprobs, 'option_token_ids': label_ids,
            'option_id_logprobs': {request['option_labels'][k]: v for k, v in logprobs.items()},
            'prefix_hash': canonical_hash(prefix), 'scoring_prompt_hash': canonical_hash(ids),
            'used_full_vocabulary': True, 'scoring_mode': mode,
            'probability_status': 'complete', 'probability_error': ''}


def run_generate(engine, request, prepared, temporal, scoring_model):
    started = time.monotonic()
    base = {key: request[key] for key in BASE_KEYS}
    base.update(model_requested=request['model'], source_request_hash=request['source_request_hash'])
    budget = request['decoding']['max_tokens']
    inputs, meta, generated, readout, guess = engine.generate(request, prepared)
    reasoning, content, finished = split_generation(engine.tokenizer, generated, engine.think_end,
                                                    engine.eos, meta['reasoning'])
    timing = {'prepare_sec': round(prepared[2], 2), 'generate_sec': round(time.monotonic() - started, 2),
              'prompt_tokens': len(meta['prompt_ids'])}
    common = {'attempts': 1, 'attempt_max_tokens': [budget], 'latency_sec': time.monotonic() - started,
              'completion_token_ids': generated, 'intervention_stats': engine.stats, 'timing': timing}
    if not finished:
        result = {**base, 'normalized_status': 'run_error', 'prediction': None, 'prediction_label': None,
                  'exact_format': False, 'parse_status': 'provider_error', 'raw_output': '',
                  'truncated_output': content, 'termination_status': 'run_error', 'status': 'failed',
                  'error': 'RuntimeError: output-token limit was reached', **common}
        if meta['reasoning']:
            result['truncated_reasoning'] = reasoning
        return result, probability_record(request, result, scoring_model)
    raw = content.strip()
    result = {**base, **qr.parse_answer(raw, request, temporal), 'raw_output': raw,
              'termination_status': 'complete', 'status': 'complete', 'error': '', **common}
    if meta['reasoning']:
        result['reasoning_output'] = reasoning
    record = probability_record(request, result, scoring_model)
    if record['probability_status'] != 'failed' or result['answer_type'] != 'multiple_choice':
        return result, record
    try:
        prefix = qr._option_prefix(result, request)
        ids, label_ids = scoring_tokens(engine.tokenizer, meta, prefix, list(request['option_labels']))
        prompt_len = len(meta['prompt_ids']); k = len(ids) - prompt_len
        if ids == meta['prompt_ids'] + generated[:k] and k in readout and label_ids == guess:
            logprobs, mode = readout[k], 'in_generation'
        else:
            scored = time.monotonic()
            logprobs, mode = engine.rescore(inputs, meta, ids, label_ids), 'rescored_prefix'
            timing['rescore_sec'] = round(time.monotonic() - scored, 2)
        record = complete_record(record, request, result, prefix, ids, label_ids, logprobs, mode)
    except Exception as exc:  # the answer is kept; the record says why scoring failed
        record['probability_error'] = f'{type(exc).__name__}: {exc}'
    return result, record


def run_fixed(engine, request, prepared, temporal, scoring_model, source):
    """Score the source answer's reasoning and prefix under the intervention; answer = label argmax."""
    started = time.monotonic()
    base = {key: request[key] for key in BASE_KEYS}
    base.update(model_requested=request['model'], source_request_hash=request['source_request_hash'])
    copied = {k: v for k, v in source.items() if k not in base and k not in ('request_hash',)}
    result = {**copied, **base, 'answer_source': 'fixed_copy'}
    record = probability_record(request, result, scoring_model)
    if record['probability_status'] != 'failed' or request['answer_type'] != 'multiple_choice':
        return result, record
    labels = list(request['option_labels'])
    prefix = qr._option_prefix(source, request)
    meta, ids, label_ids, logprobs = engine.fixed(request, prepared, prefix, labels)
    label = max(labels, key=lambda x: logprobs[x])
    selected = source['prediction_label']
    head = answer_prefix(source['raw_output'], labels, selected, request['prompt_question_id'])
    raw = head + label + source['raw_output'][len(head) + len(selected):]
    result = {**copied, **base, **qr.parse_answer(raw, request, temporal), 'raw_output': raw,
              'answer_source': 'fixed_argmax', 'source_prediction_label': selected,
              'latency_sec': time.monotonic() - started, 'intervention_stats': engine.stats}
    record = probability_record(request, result, scoring_model)
    if qr._option_prefix(result, request) != prefix:
        raise ValueError('Fixed answer changed the scored prefix')
    return result, complete_record(record, request, result, prefix, ids, label_ids, logprobs, 'fixed_prefix')


def manifest_frames(path):
    """scripts/egoproof_frame_manifest.py output, in probe_frames' shape: path -> (indices, metadata)."""
    frames = {}
    for row in read_jsonl(path):
        frames[row['path']] = (row['frame_indices'], row['metadata'])
    return frames


def done(root, model, request):
    raw = root / 'results' / model / 'raw' / f"{request['request_hash']}.json"
    prob = root / 'results' / model / 'probabilities' / f"{request['request_hash']}.json"
    if not raw.is_file() or not prob.is_file():
        return False
    result = read_json(raw)
    # Greedy thinking that exhausted its budget would only repeat itself; it has no answer to score.
    # Records saved before no_answer_truncated existed say 'failed'; finalize rewrites them.
    if 'truncated_reasoning' in result:
        return True
    return qr.answer_final(result) and \
        read_json(prob).get('probability_status') in qr.FINAL_PROBABILITY_STATUSES


def run(args):
    import torch
    from .adapters import get_adapter
    from .models import MODELS
    spec = MODELS[args.model]; adapter = get_adapter(spec['family']); adapter.check_environment()
    config = validate(json.loads(Path(args.config).read_text()) if Path(args.config).is_file() else json.loads(args.config))
    fixed_from = str(Path(args.fixed_from).resolve()) if args.fixed_from else None
    identity = engine_identity(config, fixed_from)
    qids = [line.strip() for line in Path(args.question_ids).read_text().splitlines() if line.strip()] \
        if args.question_ids else []
    root = Path(args.run_dir)
    run_identity, requests = plan(args.source_run, args.package, args.model, identity, qids, args.condition)
    qr._bind_identity(root, args.model, run_identity)
    atomic_write_jsonl(root / 'requests' / f'{args.model}.jsonl', requests)
    if args.finalize:
        return finalize(root, args.model, requests, args.model_path, config)
    sources = {}
    if fixed_from:
        for path in (Path(fixed_from) / 'results' / args.model / 'raw').glob('*.json'):
            result = read_json(path)
            sources[result.get('source_request_hash', result['request_hash'])] = result
    work = [r for r in requests if in_shard(r, args.shard) and not done(root, args.model, r)]
    if fixed_from:
        missing = [r['request_hash'] for r in work if r['source_request_hash'] not in sources]
        if missing:
            raise ValueError(f'{len(missing)} requests lack a fixed-reasoning source result')
    if args.limit:
        work = work[:args.limit]
    print(f'{len(requests)} planned; {len(work)} to run in shard {args.shard or (0, 1)}', flush=True)
    if not work:
        return {'planned': len(requests), 'ran': 0, 'failed': 0}
    if args.frames_manifest:
        frames = manifest_frames(args.frames_manifest)
    else:
        frames = probe_frames(args.frames_run or args.source_run, args.frames_model or args.model)
    lacking = {m['path'] for r in work for m in r['media']} - set(frames)
    if lacking:
        raise ValueError(f'{len(lacking)} videos have no frame record, e.g. {sorted(lacking)[0]}')
    _, temporal = qr.release_tools(args.package)
    devices = [torch.device(f'cuda:{i}') for i in range(torch.cuda.device_count())]
    model, processor = adapter.load(args.model_path, 'sdpa', device=devices[0])
    adapter.check_model(model)
    if len(devices) > 1:
        model, _ = adapter.place(model, devices)
    model.eval()
    engine = Engine(torch, adapter, model, processor, args.model_path, config, args.record_sv)
    scoring_model = engine.scoring_model(args.model)
    raw_dir = root / 'results' / args.model / 'raw'; prob_dir = root / 'results' / args.model / 'probabilities'
    failures = 0
    with engine.realloc, ThreadPoolExecutor(max_workers=1) as pool:
        upcoming = pool.submit(engine.prepare, work[0], frames)
        for n, request in enumerate(work, 1):
            start = time.time()
            engine.realloc.record_sv = args.record_sv and (not args.record_sv_condition
                                                           or request['condition'] in args.record_sv_condition)
            try:
                prepared = upcoming.result()
            except Exception as exc:
                prepared = exc
            if n < len(work):
                upcoming = pool.submit(engine.prepare, work[n], frames)
            try:
                if isinstance(prepared, Exception):
                    raise prepared
                if fixed_from:
                    result, record = run_fixed(engine, request, prepared, temporal, scoring_model,
                                               sources[request['source_request_hash']])
                else:
                    result, record = run_generate(engine, request, prepared, temporal, scoring_model)
            except Exception as exc:
                failures += 1
                print(f"FAILED {request['request_hash']}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                if failures > args.max_failures:
                    raise
                continue
            atomic_write_json(raw_dir / f"{request['request_hash']}.json", result)
            atomic_write_json(prob_dir / f"{request['request_hash']}.json", record)
            print(f"[{n}/{len(work)}] {request['request_hash'][:12]} {request['condition']} "
                  f"{result['normalized_status']} label={result.get('prediction_label')} "
                  f"gen={len(result.get('completion_token_ids') or [])} prob={record['probability_status']}"
                  f"/{record.get('scoring_mode')} {time.time() - start:.1f}s {result.get('timing', {})}", flush=True)
    return {'planned': len(requests), 'ran': len(work) - failures, 'failed': failures}


def finalize(root, model, requests, model_path, config):
    """Answers and the probability report for every saved shard; score-release runs separately."""
    import transformers
    import torch
    from ..benchmark.model_state import write_model_state
    scoring_model = {'model': model, 'engine': ENGINE, 'transformers': transformers.__version__,
                     'torch': torch.__version__, 'model_path': str(model_path), 'intervention': config,
                     'logprobs_mode': 'raw_logprobs'}
    for request in requests:
        raw = root / 'results' / model / 'raw' / f"{request['request_hash']}.json"
        prob = root / 'results' / model / 'probabilities' / f"{request['request_hash']}.json"
        if raw.is_file() and 'truncated_reasoning' in (result := read_json(raw)) and prob.is_file():
            record = read_json(prob)
            if record.get('probability_status') not in qr.FINAL_PROBABILITY_STATUSES:
                atomic_write_json(prob, probability_record(request, result, record['scoring_model']))
    counts = qr.export_answers(root, model, requests)
    summary = qr.export_probabilities(root, model, requests, scoring_model)
    complete = sum(1 for r in requests if (root / 'results' / model / 'raw' / f"{r['request_hash']}.json").is_file()
                   and qr.answer_final(read_json(root / 'results' / model / 'raw' / f"{r['request_hash']}.json")))
    write_model_state(root, model, {
        'identity': f'identities/{model}.json', 'model': model,
        'outputs': {'requests': f'requests/{model}.jsonl', 'results_dir': f'results/{model}/raw',
                    'probabilities_dir': f'results/{model}/probabilities',
                    'answers': f'answers/{model}/answers.jsonl', 'probability_report': f'report_with_probabilities/{model}'},
        'status': {'model_run_complete': complete == len(requests), 'scored': False,
                   'option_probabilities': 'complete' if summary['complete'] else 'incomplete'},
        'normalized_status_counts': counts, 'probability_counts': summary['counts']})
    return {'requests': len(requests), 'complete_answers': complete, 'normalized_status_counts': counts,
            'probability_counts': summary['counts'],
            'failed': int(not (complete == len(requests) and summary['complete']))}

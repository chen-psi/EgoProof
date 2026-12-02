"""Versioned option scoring, independent sidecars, and shareable exports."""
from __future__ import annotations

import csv
import io
import json
import math
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from egoproof.io import (
    atomic_write_json, atomic_write_jsonl, read_json, read_jsonl, _atomic_write_text,
)
from .common import canonical_hash, discover_model_requests, result_path_for
from .model_state import model_key, model_locked

PROTOCOL = 'option_prefix_v1'
FIELDS = ('option_probabilities', 'selected_answer_probability',
          'answer_label_mass', 'probability_margin')
NOTE = ('Unconstrained re-scoring at the original answer prefix, not probabilities '
        'from the original constrained generation. Historical weight identity is '
        'unverified unless independently established.')


def _reject_constant(value):
    raise ValueError(f"Invalid JSON constant {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'Duplicate JSON field: {key}')
        result[key] = value
    return result


def answer_prefix(raw, labels, selected, question_id):
    """Parse the entire object, then walk top-level values without regex matching."""
    decoder = json.JSONDecoder(object_pairs_hook=_unique_object,
                               parse_constant=_reject_constant)
    obj = decoder.decode(raw)
    if not isinstance(obj, dict) or set(obj) != {'question_id', 'option_id'}:
        raise ValueError('Expected exactly question_id and option_id')
    if obj['question_id'] != question_id or obj['option_id'] != selected or selected not in labels:
        raise ValueError('Original answer does not match the stored question/selection')
    pos = len(raw) - len(raw.lstrip()) + 1
    while True:
        while raw[pos].isspace():
            pos += 1
        key, pos = decoder.raw_decode(raw, pos)
        while raw[pos].isspace():
            pos += 1
        if raw[pos] != ':':
            raise ValueError('Missing JSON colon')
        pos += 1
        while raw[pos].isspace():
            pos += 1
        start = pos
        _, pos = decoder.raw_decode(raw, pos)
        if key == 'option_id':
            if raw[start:pos] != '"' + selected + '"':
                raise ValueError('Escaped answer labels are unsupported')
            return raw[:start + 1]
        while raw[pos].isspace():
            pos += 1
        if raw[pos] != ',':
            raise ValueError('Missing option_id')
        pos += 1


def probability_metrics(logprobs, selected):
    if len(logprobs) < 2 or selected not in logprobs:
        raise ValueError('Need all labels and the selected label')
    if any(not math.isfinite(v) or v > 1e-6 for v in logprobs.values()):
        raise ValueError('Invalid full-vocabulary label logprobs')
    peak = max(logprobs.values())
    if peak == -math.inf:
        raise ValueError('All labels have zero probability')
    weights = {k: math.exp(v - peak) for k, v in logprobs.items()}
    total = math.fsum(weights.values())
    mass = math.exp(peak + math.log(total))
    if mass > 1 + 2e-4:
        raise ValueError('Label probability mass exceeds one')
    probabilities = {k: v / total for k, v in weights.items()}
    ranked = sorted(probabilities.values(), reverse=True)
    return dict(option_probabilities=probabilities,
                selected_answer_probability=probabilities[selected],
                answer_label_mass=min(mass, 1.0),
                probability_margin=ranked[0] - ranked[1])


def _media_kwargs(root, request):
    media = request.get('media_path')
    audit = request.get('media_sampling')
    if media and not audit:
        raise ValueError('Cannot reconstruct video sampling without its audit')
    return dict(video_paths=[str(root / media)] if media else [], media_sampling=audit,
                media_io_kwargs={'video': {**({'fps': audit['requested_fps']}
                                           if audit.get('requested_fps') is not None else {}),
                                          'num_frames': audit['max_frames'],
                                          'max_frames': audit['max_frames']}} if media else None)


def _identity(request, result, provider_identity):
    return dict(request_hash=request['request_hash'],
                request_content_hash=canonical_hash(request),
                raw_response_hash=canonical_hash(result.get('raw_response', '')),
                result_content_hash=canonical_hash(result),
                probability_protocol=PROTOCOL,
                scoring_model={k: v for k, v in provider_identity.items() if k != 'base_url'})


def _score_one(root, request, result, provider, identity, retries):
    record = {**identity, **dict.fromkeys(FIELDS), 'option_logprobs': None,
              'option_token_ids': None, 'prefix_hash': None,
              'probability_status': 'failed', 'probability_error': '', 'attempts': 0}
    if request.get('answer_format', 'option') != 'option':
        return {**record, 'probability_status': 'not_applicable'}
    try:
        if result.get('status') != 'complete' or result.get('parse_status') != 'valid':
            raise ValueError('Original response is missing, failed, or unparseable')
        if result.get('request_hash') != request['request_hash']:
            raise ValueError('Raw result request hash mismatch')
        prefix = answer_prefix(result['raw_response'], request['options'],
                               result['predicted_option'], request['question_id'])
        record['prefix_hash'] = canonical_hash(prefix)
        media_kwargs = _media_kwargs(root, request)
    except (ValueError, KeyError, TypeError) as exc:
        return {**record, 'probability_status': 'invalid_response',
                'probability_error': f'{type(exc).__name__}: {exc}'}
    for attempt in range(1, retries + 2):
        record['attempts'] = attempt
        try:
            scores = provider.score_option_prefix(
                request['system_prompt'], request['prompt'], prefix,
                list(request['options']), **media_kwargs,
            )
            if set(scores['option_logprobs']) != set(request['options']):
                raise ValueError('Provider returned incomplete answer labels')
            metrics = probability_metrics(scores['option_logprobs'], result['predicted_option'])
            return {**record, **scores, **metrics, 'probability_status': 'complete',
                    'probability_error': ''}
        except Exception as exc:
            record['probability_error'] = f'{type(exc).__name__}: {exc}'
            if attempt <= retries:
                time.sleep(min(0.5 * attempt, 2.0))
    return record


def _cache_complete(existing, identity, request, result):
    if any(existing.get(k) != v for k, v in identity.items()):
        return False
    if request.get('answer_format', 'option') != 'option':
        return existing.get('probability_status') == 'not_applicable'
    if existing.get('probability_status') != 'complete':
        return False
    try:
        labels = set(request['options'])
        if set(existing['option_logprobs']) != labels or set(existing['option_token_ids']) != labels:
            return False
        prefix = answer_prefix(result['raw_response'], labels, result['predicted_option'],
                               request['question_id'])
        if existing.get('prefix_hash') != canonical_hash(prefix):
            return False
        token_ids = list(existing['option_token_ids'].values())
        if any(type(t) is not int or t < 0 for t in token_ids) or len(set(token_ids)) != len(labels):
            return False
        metrics = probability_metrics(existing['option_logprobs'], result['predicted_option'])
        return all(existing.get(k) == v for k, v in metrics.items())
    except (KeyError, TypeError, ValueError):
        return False


def _export(root, model, requests, results, records, output_dir):
    rows = []
    for request, result, record in zip(requests, results, records):
        row = {**result, **{k: request.get(k) for k in (
            'question_id', 'model', 'template_id', 'video_id', 'condition', 'prompt_mode',
            'answer_format', 'options', 'gold_option', 'request_hash',
        )}, 'question_prompt': request['prompt']}
        # Keep original runtime metadata (notably attempts/error/status) intact.
        row.update({k: v for k, v in record.items() if k not in ('attempts', 'request_hash')})
        row['probability_attempts'] = record['attempts']
        rows.append(row)
    destination = Path(output_dir) if output_dir else root / 'report_with_probabilities'
    destination = destination / model
    destination.mkdir(parents=True, exist_ok=True)
    atomic_write_jsonl(destination / 'item_results.jsonl', rows)
    fields = ['question_id', 'model', 'template_id', 'video_id', 'condition', 'prompt_mode',
              'question_prompt', 'options', 'gold_option', 'predicted_option', 'is_correct',
              'raw_response', *FIELDS, 'probability_status', 'probability_error',
              'probability_protocol', 'request_hash']
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
    writer.writeheader()
    for row in rows:
        if row['answer_format'] != 'option':
            continue
        writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                         if isinstance(v, (dict, list)) else v for k, v in row.items()})
    _atomic_write_text(destination / 'option_results.csv', stream.getvalue())
    summary = dict(model=model, probability_protocol=PROTOCOL, note=NOTE,
                   counts=dict(Counter(r['probability_status'] for r in records)),
                   total=len(records), output_dir=str(destination))
    atomic_write_json(destination / 'probability_summary.json', summary)
    return summary


def _validate_destination(root, output_dir):
    destination = (Path(output_dir) if output_dir else root / 'report_with_probabilities').resolve()
    # An explicit export path must not overwrite source data or existing reports.
    for protected in ('report', 'results', 'requests', 'model_runs', 'media'):
        path = (root / protected).resolve()
        if destination == root.resolve() or destination == path or path in destination.parents:
            raise ValueError(f'Output directory overlaps protected run data: {destination}')


def _collect(run_dir, *, model, base_url='http://localhost:8001/v1', api_key='not-needed',
             workers=4, retries=2, resume=False, output_dir=None, question_ids=None,
             llm_interface=None, provider_identity=None):
    root = Path(run_dir)
    model_key(model)
    if workers <= 0 or retries < 0:
        raise ValueError('workers must be positive and retries non-negative')
    _validate_destination(root, output_dir)
    requests = discover_model_requests(root, model).get(model)
    if not requests:
        raise ValueError(f'No saved requests for {model}')
    if question_ids:
        wanted = set(question_ids)
        if wanted - {r['question_id'] for r in requests}:
            raise ValueError('Unknown question ID in selection')
        requests = [r for r in requests if r['question_id'] in wanted]
    if len({r['request_hash'] for r in requests}) != len(requests):
        raise ValueError('Duplicate request hashes')
    if any(not r['request_hash'].isalnum() or r['model'] != model for r in requests):
        raise ValueError('Invalid request identity')
    results = []
    for request in requests:
        path = result_path_for(root, model, request['request_hash'])
        results.append(read_json(path) if path.exists() else {})
    if any(r.get('answer_format', 'option') == 'option' for r in requests):
        if llm_interface is None:
            from .local_qwen import LocalQwenInterface
            llm_interface = LocalQwenInterface(api_key=api_key, model=model, base_url=base_url)
        if provider_identity is None:
            provider_identity = llm_interface.probability_preflight()
        if provider_identity.get('model') != model:
            raise ValueError('Probability provider model does not match saved requests')
    else:
        provider_identity = {'model': model, 'probability_status': 'not_applicable'}
    directory = root / 'results' / model / 'probabilities'
    records = [None] * len(requests)
    skipped = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {}
        for index, (request, result) in enumerate(zip(requests, results)):
            identity = _identity(request, result, provider_identity)
            path = directory / (request['request_hash'] + '.json')
            if resume and path.exists():
                try:
                    existing = read_json(path)
                    if _cache_complete(existing, identity, request, result):
                        records[index] = existing
                        skipped += 1
                        continue
                except (ValueError, TypeError):
                    pass
            future = pool.submit(_score_one, root, request, result, llm_interface, identity, retries)
            pending[future] = (index, path)
        for future in as_completed(pending):
            index, path = pending[future]
            records[index] = future.result()
            atomic_write_json(path, records[index])
    summary = _export(root, model, requests, results, records, output_dir)
    summary['skipped'] = skipped
    # Own state, independent from model_runs' inference/scoring status.
    atomic_write_json(directory / 'state.json', {**summary, 'scoring_model': provider_identity,
                      'complete': all(r['probability_status'] in ('complete', 'not_applicable')
                                      for r in records)})
    return summary


@model_locked
def score_probabilities(run_dir, *, model, base_url='http://localhost:8001/v1',
                        api_key='not-needed', workers=4, retries=2, resume=False,
                        output_dir=None, question_ids=None, llm_interface=None):
    return _collect(run_dir, model=model, base_url=base_url, api_key=api_key,
                    workers=workers, retries=retries, resume=resume, output_dir=output_dir,
                    question_ids=question_ids, llm_interface=llm_interface)

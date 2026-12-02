"""Prepare a bounded probability smoke snapshot; never regenerates answers."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from egoproof.benchmark.common import discover_model_requests, result_path_for
from egoproof.benchmark.model_state import model_key
from egoproof.io import atomic_write_json, atomic_write_jsonl, read_json


def prepare(source: Path, destination: Path, model: str):
    model_key(model)
    if destination.exists():
        raise ValueError('Smoke destination must be new')
    requests = discover_model_requests(source, model).get(model, [])
    groups = {}
    for row in requests:
        groups.setdefault(row['question_id'], []).append(row)
    expected = {(c, p) for c in ('text', 'video') for p in (
        'none', 'neutral_irrelevant', 'helpful', 'targeted_misleading')}
    choices = {}
    for question, rows in groups.items():
        if len(rows) != 8 or {(r['condition'], r['prompt_mode']) for r in rows} != expected:
            continue
        bucket = len(rows[0]['options']) if rows[0].get('answer_format', 'option') == 'option' else 'interval'
        if bucket not in (3, 5, 'interval'):
            continue
        if any(not result_path_for(source, model, r['request_hash']).exists() for r in rows):
            continue
        if bucket != 'interval' and any(read_json(result_path_for(source, model, r['request_hash'])).get('parse_status') != 'valid' for r in rows):
            continue
        cost = max((r.get('media_sampling') or {}).get('input_frame_count', 0) for r in rows)
        candidate = (cost, question)
        if bucket not in choices or candidate < choices[bucket]:
            choices[bucket] = candidate
    if set(choices) != {3, 5, 'interval'}:
        raise ValueError('Need complete matched 3-option, 5-option, and interval questions')
    selected = {v[1] for v in choices.values()}
    rows = [r for r in requests if r['question_id'] in selected]
    destination.mkdir(parents=True)
    (destination / 'media').symlink_to((source / 'media').resolve(), target_is_directory=True)
    # Resolve each individual media path, so nonstandard media layouts work too.
    for row in rows:
        if row.get('media_path'):
            row['media_path'] = str((source / row['media_path']).resolve())
        atomic_write_json(destination / 'results' / model / 'raw' / (row['request_hash'] + '.json'),
                          read_json(result_path_for(source, model, row['request_hash'])))
    atomic_write_jsonl(destination / 'requests' / (model + '.jsonl'), rows)
    summary = {'source': str(source.resolve()), 'model': model,
               'questions': {str(k): v[1] for k, v in choices.items()},
               'request_counts': dict(Counter(r['answer_format'] for r in rows))}
    atomic_write_json(destination / 'smoke_selection.json', summary)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--model', required=True)
    args = parser.parse_args()
    print(prepare(args.source, args.out, args.model))

"""Export and score saved HF attention results without model loading or inference.

Raw answers and per-request probability records are read only. An audit records
strict completeness separately from the runner's terminal-status convention.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil

from egoproof.io import read_json, read_jsonl, atomic_write_json
from egoproof.benchmark import questions_release as qr
from egoproof.benchmark.model_state import model_lock, write_model_state
from egoproof.benchmark.release_scoring import score_release, compare_release


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--model', default='qwen3-vl-32b-thinking')
    parser.add_argument('--copy-to', type=Path)
    parser.add_argument('--dca-registry', type=Path,
                        default=Path('evaluation_records/paper_main_table/dca_registry.json'))
    args = parser.parse_args()
    root, model = args.run, args.model
    identity = read_json(root / 'identities' / f'{model}.json')
    for rel, expected in identity['release_files'].items():
        if hashlib.sha256((args.package / rel).read_bytes()).hexdigest() != expected:
            raise ValueError(f'Package hash mismatch: {rel}')
    requests = read_jsonl(root / 'requests' / f'{model}.jsonl')
    expected = {r['request_hash'] for r in requests}
    if len(expected) != len(requests):
        raise ValueError('Duplicate request hashes')
    receipts = []
    probability_counts = Counter()
    raw_counts = Counter()
    missing = Counter()
    scoring_model = None
    with model_lock(root, model):
        for index, request in enumerate(requests):
            for kind in ('raw', 'probabilities'):
                path = root / 'results' / model / kind / f"{request['request_hash']}.json"
                if not path.is_file():
                    missing[kind] += 1
                    continue
                data = path.read_bytes()
                row = json.loads(data)
                if row.get('request_hash') != request['request_hash']:
                    raise ValueError(f'Request identity mismatch: {path}')
                receipts.append({'path': str(path.relative_to(root)), 'bytes': len(data),
                                 'sha256': hashlib.sha256(data).hexdigest()})
                if kind == 'raw':
                    raw_counts[row.get('normalized_status', 'unknown')] += 1
                else:
                    probability_counts[row['probability_status']] += 1
                    if request['answer_type'] == 'interval' and row['probability_status'] != 'not_applicable':
                        raise ValueError(f'Interval probability status mismatch: {path}')
                    if row['probability_status'] == 'complete':
                        if row.get('probability_protocol') != 'option_prefix_v1':
                            raise ValueError(f'Probability protocol mismatch: {path}')
                        scoring_model = row['scoring_model']
            if (index + 1) % 2000 == 0:
                print(f'Validated {index + 1}/{len(requests)} saved request pairs', flush=True)
        if scoring_model is None:
            raise ValueError('No completed probability record supplies scoring identity')
        print('Exporting existing answers and probabilities', flush=True)
        counts = qr.export_answers(root, model, requests)
        summary = qr.export_probabilities(root, model, requests, scoring_model)
        write_model_state(root, model, {
            'identity': f'identities/{model}.json', 'model': model,
            'outputs': {'requests': f'requests/{model}.jsonl',
                        'results_dir': f'results/{model}/raw',
                        'probabilities_dir': f'results/{model}/probabilities',
                        'answers': f'answers/{model}/answers.jsonl',
                        'probability_report': f'report_with_probabilities/{model}'},
            'status': {'model_run_complete': not missing['raw'], 'scored': False,
                       'option_probabilities': 'complete' if summary['complete'] else 'incomplete'},
            'normalized_status_counts': counts, 'probability_counts': summary['counts'],
        })
    print('Computing standard release report and bootstrap intervals', flush=True)
    score_release(root, model=model, package=args.package, dca_registry=args.dca_registry)
    metrics = read_json(root / 'report' / model / 'release_metrics.json')
    print('Computing paired release comparison against none', flush=True)
    compare_release(root, model, args.baseline, model, package=args.package,
                    output_dir=root / 'full_vs_none')
    incomplete = []
    if raw_counts.get('valid', 0) != len(requests):
        incomplete.append('answer_validation: non-valid or missing answers remain')
    if probability_counts.get('complete', 0) + probability_counts.get('not_applicable', 0) != len(requests):
        incomplete.append('option_probabilities: applicable vectors unavailable for some requests')
    incomplete.extend(metrics.get('incomplete_stages', []))
    audit = {'schema': 'egoproof.attn_summary.v1',
             'created_at_utc': datetime.now(timezone.utc).isoformat(),
             'source_run': str(root.resolve()), 'model': model,
             'dca_registry': str(args.dca_registry),
             'dca_registry_sha256': hashlib.sha256(args.dca_registry.read_bytes()).hexdigest(),
             'planned_requests': len(requests), 'raw_status_counts': dict(raw_counts),
             'probability_status_counts': dict(probability_counts),
             'missing_record_counts': dict(missing), 'probability_protocol': 'option_prefix_v1',
             'strict_evaluation_complete': not incomplete, 'incomplete_stages': incomplete,
             'raw_answers_and_probability_records_modified': False,
             'source_file_receipts': receipts}
    atomic_write_json(root / 'summary_audit.json', audit)
    if args.copy_to:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        for name in ('report', 'report_with_probabilities', 'full_vs_none', 'identities', 'model_runs'):
            shutil.copytree(root / name, args.copy_to / name, dirs_exist_ok=True)
        shutil.copy2(root / 'summary_audit.json', args.copy_to / 'summary_audit.json')
    print({k: v for k, v in audit.items() if k != 'source_file_receipts'}, flush=True)


if __name__ == '__main__':
    main()

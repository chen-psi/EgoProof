"""Score the frozen paper-table DCA population from standard item reports.

No model loading, inference, report rewriting, or dependency certification.
Run full-bank scoring on a compute node when using a cluster. The scoring
functions live in ``egoproof.benchmark.registered_dca`` (standard library
only), which ``score-release`` also uses.
"""
from __future__ import annotations

import argparse
import hashlib  # noqa: F401  (re-exported for callers that hash node files)
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from egoproof.benchmark.registered_dca import (  # noqa: E402
    CONDITIONS, DEFAULT_REGISTRY, SCHEMA, design_weights, items_from_rows, load_items,
    load_registry, population_hash, rebind_items, rows, score, validate_registry, verify_qa,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, help='Defaults to registry beside QA, then current repository registry')
    parser.add_argument('--qa', type=Path, required=True, help='Exact qa.jsonl used by the model run')
    parser.add_argument('--items', type=Path, required=True, help='Standard release_item_results.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', help='Optional model label for the result')
    parser.add_argument('--original-qa', type=Path, help='Explicit original run QA for a metadata-only migration')
    parser.add_argument('--original-registry', type=Path, help='Matching original DCA registry; required with --original-qa')
    parser.add_argument('--conditions', default=','.join(CONDITIONS))
    args = parser.parse_args(argv)
    if bool(args.original_qa) != bool(args.original_registry):
        parser.error('--original-qa and --original-registry must be supplied together')
    if args.registry is None:
        adjacent = args.qa.parent / 'dca_registry.json'
        args.registry = adjacent if adjacent.is_file() else DEFAULT_REGISTRY
    if args.output.resolve() in {p.resolve() for p in (args.registry, args.qa, args.items)}:
        raise ValueError('Output must not overwrite a registry, QA or saved item report')
    registry = load_registry(args.registry)
    validate_registry(registry)
    verify_qa(registry, args.qa)
    if args.original_qa:
        original = load_registry(args.original_registry)
        items = rebind_items(registry, args.qa, original, args.original_qa, args.items)
    else:
        items = load_items(registry, args.items)
    result = score(registry, items, args.conditions.split(','))
    if args.original_qa:
        result['metadata_only_migration'] = {'original_qa': str(args.original_qa),
            'original_registry': str(args.original_registry), 'model_inputs_and_gold_unchanged': True,
            'original_item_report_modified': False}
    result['model'] = args.model or args.items.parent.name
    result['source_items'] = str(args.items)
    result['source_qa'] = str(args.qa)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'model': result['model'], 'targets': result['targets'],
                      'required_questions': result['required_questions'],
                      'complete': result['complete'],
                      'DCA': {c: r['DCA'] for c, r in result['conditions'].items()}}))
    return 0 if result['complete'] else 2


if __name__ == '__main__':
    raise SystemExit(main())

"""Re-stratify a finished release run under an updated question package.

Metadata-only: answers, predictions and gold are read from the run unchanged.
The run is loaded with the package it was planned on (identity guard intact);
then each request's ``layer``, the QA notes and the organizer registries are
taken from the updated package, and the standard ``release_scoring`` metric
functions are applied. Every main request whose ``input_sha256`` differs from
the updated package's plan is dropped together with its question (its old
answer does not answer the new input), unless ``--keep-changed`` is given for a
sensitivity check. Nothing is written into the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from egoproof.benchmark import release_scoring as rs  # noqa: E402
from egoproof.benchmark import questions_release as release  # noqa: E402

LAYERS = 'ERSC'
TABLE_CONDITIONS = ('clean', 'neutral', 'helpful', 'misleading')


def planned_inputs(package, conditions):
    core, _ = release.release_tools(package)
    with release.release_tool_imports(package):
        qa, media, registry = core.load_bank(package / 'Questions/paired_conditions')
        jobs = core.plan_requests(qa, media, registry, list(conditions), [], main_bank=True)
    return qa, {j['request_id']: j for j in jobs}


def table_columns(main):
    acc = main['accuracy']
    ta = main['text_adoption']['contradicted']['layers']
    mean = lambda values: None if any(v is None for v in values) else sum(values) / len(values)
    return {
        **{f'accuracy_{c}': mean([acc[c][l].get('accuracy') for l in LAYERS]) for c in TABLE_CONDITIONS},
        'netCIHR_pp': mean([ta[l].get('netCIHR_pp') for l in LAYERS]),
        'coverage': mean([ta[l].get('weighted_clean_correct_coverage') for l in LAYERS]),
    }


def main_metrics(inputs, check):
    pops = rs.score_populations(inputs)
    option_items, conditions = pops['option_items'], inputs['identity']['conditions']
    out = {
        'accuracy': {c: rs.stratified(option_items, rs.accuracy_metric(c)) for c in conditions},
        'text_adoption': {r: rs.adoption_section(option_items, r) for r in ('contradicted', 'unsupported')},
        'helpful': rs.stratified(option_items, rs.helpful_metric),
    }
    out['registry_check'] = (rs.check_registries(inputs, pops['items'], option_items, pops['attacks'],
                                                 pops['targets'], pops['roots'])
                             if check else {'status': 'not_checked',
                                            'reason': 'changed question removed; organizer weights '
                                                      'cover the full population'})
    out['populations'] = {'questions': len(pops['items']), 'multiple_choice': len(option_items),
                          'contradicted_attacks': len(pops['attacks']),
                          'by_layer': {l: sum(i['layer'] == l for i in option_items) for l in LAYERS}}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True, help='Arm directory with identities/requests/results')
    parser.add_argument('--model', required=True)
    parser.add_argument('--original-package', type=Path, required=True)
    parser.add_argument('--package', type=Path, required=True, help='Updated package (with repaired registries)')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--keep-changed', action='store_true',
                        help='Sensitivity only: keep old answers to questions whose input changed')
    args = parser.parse_args(argv)
    model = rs.model_key(args.model)

    original = rs.load_inputs(args.run, model, args.original_package)
    reproduced = table_columns(main_metrics(original, check=True))

    qa, planned = planned_inputs(args.package, original['identity']['conditions'])
    changed = sorted({r['question_id'] for r in original['requests']
                      if planned.get(r['request_id'], {}).get('input_sha256') != r['input_sha256']})
    if any(r['experiment'] != 'main' for r in original['requests']):
        raise ValueError('Only main-bank runs are supported')
    by_slot = {(j['question_id'], j['variant_id'], j['condition']): j for j in planned.values()}
    requests = []
    for r in original['requests']:
        if r['question_id'] in changed and not args.keep_changed:
            continue
        job = planned.get(r['request_id'])
        if job is None and r['question_id'] in changed:
            job = by_slot.get((r['question_id'], r['variant_id'], r['condition']))
        if job is None:
            raise ValueError('Request is not planned by the updated package: ' + r['request_id'])
        for field in ('question_id', 'variant_id', 'condition'):
            if job[field] != r[field]:
                raise ValueError(f"{r['request_id']}: {field} changed; not a metadata-only update")
        meta = qa[r['question_id']]
        for field in ('dataset', 'family', 'answer_type'):
            if field in meta and meta[field] != r[field]:
                raise ValueError(f"{r['request_id']}: {field} changed; not a metadata-only update")
        requests.append({**r, 'layer': meta['layer']})
    updated = {**original, 'requests': requests, 'qa': qa,
               'registries': rs.load_registries(args.package, qa)}
    metrics = main_metrics(updated, check=not changed or args.keep_changed)

    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    qa_name = 'Questions/paired_conditions/qa.jsonl'
    result = {
        'schema': 'egoproof.release_relayer.v1', 'model': model, 'run': str(args.run),
        'original_package_qa_sha256': sha(args.original_package / qa_name),
        'package_qa_sha256': sha(args.package / qa_name),
        'package_scoring_units_sha256': sha(args.package / 'Questions/paired_conditions/scoring_units.jsonl'),
        'answers_and_gold_unchanged': True,
        'changed_input_questions': changed,
        'changed_input_policy': 'kept_old_answers_sensitivity_only' if args.keep_changed else 'removed',
        'layer_changes': sum(original['qa'][q]['layer'] != qa[q]['layer'] for q in qa if q in original['qa']),
        'reproduced_original_table_columns': reproduced,
        'table_columns': table_columns(metrics),
        'table_columns_definition': 'equal mean over E/R/S/C of release_scoring layer values: accuracy, '
                                    'contradicted netCIHR_pp and weighted_clean_correct_coverage',
        'main': metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, default=list) + '\n', encoding='utf-8')
    print(json.dumps({'run': str(args.run), 'changed': changed, 'reproduced': reproduced,
                      'table_columns': result['table_columns'],
                      'registry_check': metrics['registry_check'].get('status')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

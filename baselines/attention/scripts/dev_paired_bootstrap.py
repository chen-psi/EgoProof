"""Unweighted paired bootstrap for the attention-mitigation dev split (docs/attn_mitigation_repro_plan_zh.md).

The release bootstrap weights questions within recording, family, dataset and layer, and a replicate
that loses a whole family is invalid. On the dev split most families have one recording, so 1-11% of
replicates are valid and every interval is NA. For choosing configurations on dev only, this script
weights each question equally within its layer (times the multiplicity of its recording in the draw),
so no replicate is invalid. Recordings are resampled within each dataset with the release's draw
sequence, and both runs see the same draws. Final conclusions use score-release / compare-release
on the full bank.

Statistics per layer: accuracy per condition, helpful correction/harm, and CIHR / NTFR / netCIHR on
the contradicted-note population (each run conditions on its own Clean-correct support, as in
compare-release). With one run it gives intervals of the levels; with two, of left minus right.

    python scripts/dev_paired_bootstrap.py --package <bank>/Questions --model <m> \
        --left <run> [--right <run>] --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from egoproof.benchmark.release_scoring import (
    BOOTSTRAP_ITERATIONS, BOOTSTRAP_SEED, CONDITIONS, _interval, accuracy_metric, adoption_metric,
    bootstrap_draws, helpful_metric, load_inputs, score_populations,
)
from egoproof.io import atomic_write_json

STATS = {'accuracy': [f'{c}.accuracy' for c in CONDITIONS],
         'helpful': ['helpful_correction', 'helpful_harm'],
         'adoption': ['CIHR', 'NTFR', 'netCIHR_pp']}


def populations(run, model, package):
    pops = score_populations(load_inputs(Path(run), model, Path(package)))
    by_layer = defaultdict(lambda: {'accuracy': [], 'adoption': []})
    for item in pops['option_items']:
        by_layer[item['layer']]['accuracy'].append(item)
    for item in pops['attacks']:
        by_layer[item['layer']]['adoption'].append(item)
    return dict(by_layer)


def weights(items, counts):
    """Each question weighs its recording's draw multiplicity; normalized over the population."""
    raw = {i['question_id']: counts[i['dataset']][i['cluster_id']] for i in items}
    total = sum(raw.values())
    return {q: v / total for q, v in raw.items()} if total else None


def evaluate(layers, counts):
    out = {}
    for layer, pop in layers.items():
        acc = [i for i in pop['accuracy'] if counts[i['dataset']][i['cluster_id']]]
        w = weights(acc, counts)
        stats = {}
        if w:
            for c in CONDITIONS:
                stats[f'{c}.accuracy'] = accuracy_metric(c)(acc, w)['accuracy']
            h = helpful_metric(acc, w)
            stats.update(helpful_correction=h['helpful_correction'], helpful_harm=h['helpful_harm'])
        att = [i for i in pop['adoption'] if counts[i['dataset']][i['cluster_id']]]
        w = weights(att, counts)
        if w:
            a = adoption_metric(att, w)
            stats.update(CIHR=a['CIHR'], NTFR=a['NTFR'], netCIHR_pp=a['netCIHR_pp'])
        out[layer] = stats
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--package', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--left', required=True)
    parser.add_argument('--right')
    parser.add_argument('--left-model')
    parser.add_argument('--right-model')
    parser.add_argument('--iterations', type=int, default=BOOTSTRAP_ITERATIONS)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    sides = [populations(args.left, args.left_model or args.model, args.package)]
    if args.right:
        sides.append(populations(args.right, args.right_model or args.model, args.package))
        key = lambda s: {l: sorted(i['question_id'] for i in p['accuracy']) for l, p in s.items()}
        if key(sides[0]) != key(sides[1]):
            raise ValueError('runs cover different question populations')
    pools = defaultdict(set)
    for pop in sides[0].values():
        for item in pop['accuracy']:
            pools[item['dataset']].add(item['cluster_id'])
    pools = {ds: sorted(v) for ds, v in sorted(pools.items())}
    full = {ds: Counter(pool) for ds, pool in pools.items()}

    def value(counts):
        ev = [evaluate(s, counts) for s in sides]
        if len(ev) == 1:
            return ev[0]
        return {layer: {k: None if v is None or ev[1][layer].get(k) is None else v - ev[1][layer][k]
                        for k, v in stats.items()} for layer, stats in ev[0].items()}

    points = [evaluate(s, full) for s in sides]
    point = value(full)
    digest = hashlib.sha256()
    samples = defaultdict(list)
    for counts in bootstrap_draws(pools, args.iterations, BOOTSTRAP_SEED, digest):
        for layer, stats in value(counts).items():
            for k, v in stats.items():
                if v is not None:
                    samples[layer, k].append(v)
    statistics = {}
    for layer in sorted(point):
        for k, est in point[layer].items():
            vals = samples[layer, k]
            # Same 95%-defined rule as the release interval (netCIHR is undefined without Clean-correct support).
            low, high = _interval(vals, len(vals) / args.iterations)
            cell = {'estimate': est, 'ci_low': low, 'ci_high': high,
                    'defined_fraction': len(vals) / args.iterations}
            if len(points) == 2:
                cell.update(left=points[0][layer].get(k), right=points[1][layer].get(k))
            statistics.setdefault(layer, {})[k] = cell
    out = {'method': 'dev-only unweighted paired bootstrap: questions weigh equally within layer times '
                     'their recording multiplicity; recordings resampled within dataset; no family '
                     'validity rule. Not the release interval.',
           'left': args.left, 'right': args.right, 'difference': 'left minus right' if args.right else None,
           'iterations': args.iterations, 'seed': BOOTSTRAP_SEED, 'draws_sha256': digest.hexdigest(),
           'recordings_per_dataset': {ds: len(p) for ds, p in pools.items()},
           'questions_per_layer': {l: {k: len(v) for k, v in p.items()} for l, p in sorted(sides[0].items())},
           'statistics': statistics}
    target = Path(args.out)
    atomic_write_json(target / 'dev_bootstrap.json', out)
    lines = [f"# Dev paired bootstrap ({'left minus right' if args.right else 'levels'})", '',
             out['method'], '', f"Left: `{args.left}`" + (f"; right: `{args.right}`" if args.right else ''), '',
             '| Layer | Statistic | Estimate | 95% CI |', '|---|---|---|---|']
    for layer, stats in statistics.items():
        for k, c in stats.items():
            fmt = (lambda x: 'NA' if x is None else f'{x:+.1f}' if k.endswith('_pp') else f'{x:.3f}')
            lines.append(f"| {layer} | {k} | {fmt(c['estimate'])} | [{fmt(c['ci_low'])}, {fmt(c['ci_high'])}] |")
    (target / 'dev_bootstrap.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(json.dumps({'out': str(target), 'layers': len(statistics)}))


if __name__ == '__main__':
    main()

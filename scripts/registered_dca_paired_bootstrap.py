"""Paired recording bootstrap for the registered (uniform-target) DCA.

Left minus right on the same frozen registry. Both arms are loaded through
``egoproof.benchmark.registered_dca`` (including the optional verified
metadata-only migration), so the point estimates equal
``scripts/score_registered_dca.py``. No inference and no report rewriting.

Resampling: physical recordings (``cluster_id``) are drawn with replacement
within each dataset, using the recordings that carry registered nodes. Every
target moves with its recording; a replicate's DCA is the equal-weight mean
over the drawn target copies (the uniform_target_closures_v1 estimand). Both
arms see identical draws, so the interval is for the paired difference.
Registered closures must not cross recordings; this is checked.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from egoproof.benchmark.registered_dca import (  # noqa: E402
    CONDITIONS, load_items, load_registry, rebind_items, score, validate_registry, verify_qa,
)

ITERATIONS = 2000
SEED = 20261021  # release_scoring.BOOTSTRAP_SEED
PERCENTILES = (0.025, 0.975)


def quantile(values, p):
    values = sorted(values)
    pos = (len(values) - 1) * p
    lo = int(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def successes(registry, items, condition):
    out = {}
    for t, closure in registry['targets'].items():
        rows = [items.get(k, {}).get(condition) for k in closure]
        if any(r is None or r['missing'] for r in rows):
            raise ValueError('Incomplete closure; paired bootstrap needs complete arms: ' + t)
        out[t] = float(all(r['correct'] for r in rows))
    return out


def load_arm(registry, args, item_path):
    if args.original_qa:
        return rebind_items(registry, args.qa, load_registry(args.original_registry),
                            args.original_qa, item_path)
    return load_items(registry, item_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--registry', type=Path, required=True)
    parser.add_argument('--qa', type=Path, required=True)
    parser.add_argument('--original-registry', type=Path)
    parser.add_argument('--original-qa', type=Path)
    parser.add_argument('--left-items', type=Path, required=True)
    parser.add_argument('--right-items', type=Path, required=True)
    parser.add_argument('--left-label', required=True)
    parser.add_argument('--right-label', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--iterations', type=int, default=ITERATIONS)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args(argv)
    if bool(args.original_qa) != bool(args.original_registry):
        parser.error('--original-qa and --original-registry must be supplied together')
    if args.iterations <= 0:
        parser.error('--iterations must be positive')

    registry = load_registry(args.registry)
    validate_registry(registry)
    verify_qa(registry, args.qa)
    nodes, targets = registry['nodes'], registry['targets']
    for t, closure in targets.items():
        if len({(nodes[k]['dataset'], nodes[k]['cluster_id']) for k in closure}) != 1:
            raise ValueError('Closure crosses recordings; this bootstrap does not apply: ' + t)

    arms = [load_arm(registry, args, p) for p in (args.left_items, args.right_items)]
    points = [score(registry, items) for items in arms]
    succ = [{c: successes(registry, items, c) for c in CONDITIONS} for items in arms]

    by_cluster = defaultdict(list)
    for t in sorted(targets):
        by_cluster[(nodes[t]['dataset'], nodes[t]['cluster_id'])].append(t)
    pools = defaultdict(set)
    for n in nodes.values():
        pools[n['dataset']].add(n['cluster_id'])
    pools = {ds: sorted(g) for ds, g in sorted(pools.items())}

    def replicate(counts):
        total = 0
        sums = [[0.0] * len(CONDITIONS) for _ in arms]
        for ds, counter in counts.items():
            for cluster, k in counter.items():
                for t in by_cluster.get((ds, cluster), ()):
                    total += k
                    for a in range(len(arms)):
                        for j, c in enumerate(CONDITIONS):
                            sums[a][j] += k * succ[a][c][t]
        if not total:
            return None
        return [[s / total for s in arm] for arm in sums]

    full = replicate({ds: Counter(p) for ds, p in pools.items()})
    for a, point in enumerate(points):
        for j, c in enumerate(CONDITIONS):
            if abs(full[a][j] - point['conditions'][c]['DCA']) > 1e-12:
                raise AssertionError('Bootstrap point estimate differs from registered score')

    rng = random.Random(args.seed)
    digest = hashlib.sha256()
    samples = []
    for _ in range(args.iterations):
        counts = {}
        for ds, pool in pools.items():
            picked = rng.choices(pool, k=len(pool))
            digest.update(json.dumps(picked).encode())
            counts[ds] = Counter(picked)
        value = replicate(counts)
        if value is not None:
            samples.append(value)
    fraction = len(samples) / args.iterations

    def interval(values):
        return [quantile(values, p) for p in PERCENTILES]

    stats = {}
    for j, c in enumerate(CONDITIONS):
        left, right = full[0][j], full[1][j]
        lo, hi = interval([s[0][j] - s[1][j] for s in samples])
        llo, lhi = interval([s[0][j] for s in samples])
        rlo, rhi = interval([s[1][j] for s in samples])
        stats[c] = {'left': left, 'left_ci': [llo, lhi], 'right': right, 'right_ci': [rlo, rhi],
                    'difference': left - right, 'ci_low': lo, 'ci_high': hi}

    result = {
        'schema': 'egoproof.registered_dca.paired_bootstrap.v1',
        'left': args.left_label, 'right': args.right_label, 'difference': 'left minus right',
        'registry': str(args.registry), 'population_sha256': registry['population_sha256'],
        'aggregation_policy': registry.get('aggregation_policy'),
        'targets': len(targets), 'required_questions': len(nodes),
        'qa': str(args.qa),
        'metadata_only_migration': ({'original_qa': str(args.original_qa),
                                     'original_registry': str(args.original_registry)}
                                    if args.original_qa else None),
        'items': {'left': str(args.left_items), 'right': str(args.right_items)},
        'items_sha256': {side: hashlib.sha256(p.read_bytes()).hexdigest()
                         for side, p in (('left', args.left_items), ('right', args.right_items))},
        'method': 'paired physical-recording bootstrap within dataset; targets move with their '
                  'recording; equal weight per drawn target copy; identical draws for both arms',
        'iterations': args.iterations, 'seed': args.seed, 'rng': 'python random.Random.choices',
        'percentiles': list(PERCENTILES), 'valid_fraction': fraction,
        'recordings_per_dataset': {ds: len(p) for ds, p in pools.items()},
        'draws_sha256': digest.hexdigest(),
        'statistics': stats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({'left': args.left_label, 'right': args.right_label,
                      'DCA_difference_pp': {c: [round(100 * s[k], 1) for k in
                                                ('difference', 'ci_low', 'ci_high')]
                                            for c, s in stats.items()}}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

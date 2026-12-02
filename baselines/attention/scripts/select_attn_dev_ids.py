"""Dev split for the attention-reallocation grid (docs/attn_mitigation_repro_plan_zh.md).

500 multiple-choice questions. Release metrics are reported per layer, so layers get near-equal shares
(at most 45% of a layer) and datasets within a layer are proportional. No recording (cluster_id) is in both
dev and held-out: the other questions of a dev recording are quarantined (see ``select``).

    python -I scripts/select_attn_dev_ids.py --qa <bank>/Questions/Questions/paired_conditions/qa.jsonl \
        --requests <run>/requests/<model>.jsonl --out docs/egoproof_attn_dev_ids.txt

``--requests`` limits the draw to questions the release planner schedules (it skips a few).
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261027
TOTAL = 500
LAYER_SHARE_CAP = 0.45


def targets(questions, total):
    layers = Counter(q['layer'] for q in questions)
    caps = {k: int(v * LAYER_SHARE_CAP) for k, v in layers.items()}
    share = {k: 0 for k in layers}
    left = total
    while left:
        open_ = [k for k in sorted(layers) if share[k] < caps[k]]
        if not open_:
            raise ValueError('Layer caps leave the total unreachable')
        for k in open_:
            if left and share[k] < caps[k]:
                share[k] += 1; left -= 1
    out = {}
    for layer, count in share.items():
        cells = Counter(q['dataset'] for q in questions if q['layer'] == layer)
        raw = {d: count * n / layers[layer] for d, n in cells.items()}
        cell = {d: int(v) for d, v in raw.items()}
        for d in sorted(raw, key=lambda d: raw[d] - cell[d], reverse=True)[:count - sum(cell.values())]:
            cell[d] += 1
        out.update({(layer, d): n for d, n in cell.items()})
    return out


def select(questions, total=TOTAL, seed=SEED):
    """(dev IDs, dev clusters, quarantined IDs, targets, counts).

    C/R/S questions sit in recordings with several E questions each (about 50 recordings for 100 C
    questions carry about 550 E), so whole recordings cannot give balanced layers at this size. Recordings
    are drawn to fill the C/R/S cells; E cells are filled from the E questions of those recordings first,
    then from E-only recordings. Every other question of a drawn recording is quarantined: in neither dev
    nor held-out, which stays recording-disjoint.
    """
    goal = targets(questions, total)
    clusters = defaultdict(list)
    for q in questions:
        clusters[q['cluster_id']].append(q)
    rng = random.Random(seed)
    order = sorted(clusters); rng.shuffle(order)
    cells = {c: Counter((q['layer'], q['dataset']) for q in clusters[c]) for c in order}
    taken, counts = [], Counter()

    def gain(cluster):
        fill = over = 0
        for k, v in cells[cluster].items():
            if k[0] == 'E':
                continue
            need = max(goal[k] - counts[k], 0)
            fill += min(v, need); over += max(v - need, 0)
        return fill - 2 * over

    # The seeded order breaks ties among equally useful recordings.
    while True:
        best = max((c for c in order if c not in taken), key=gain, default=None)
        if best is None or gain(best) <= 0:
            break
        taken.append(best); counts.update({k: v for k, v in cells[best].items() if k[0] != 'E'})
    dev = [q for c in taken for q in clusters[c] if q['layer'] != 'E']
    for cell in sorted(k for k in goal if k[0] == 'E'):
        pool = [q for c in taken for q in clusters[c] if (q['layer'], q['dataset']) == cell]
        extra = [c for c in order if c not in taken and set(cells[c]) == {cell}]
        while len(pool) < goal[cell] and extra:
            c = extra.pop(0); taken.append(c); pool += clusters[c]
        rng.shuffle(pool)
        dev += pool[:goal[cell]]; counts[cell] = len(pool[:goal[cell]])
    ids = {q['question_id']: q['cluster_id'] for q in dev}
    quarantined = sorted(q['question_id'] for c in taken for q in clusters[c] if q['question_id'] not in ids)
    # Questions of one recording are listed together.
    return sorted(ids, key=lambda i: (ids[i], i)), taken, quarantined, goal, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--qa', required=True)
    parser.add_argument('--requests', required=True, help='A release run request manifest')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    rows = [json.loads(line) for line in Path(args.qa).read_text().splitlines() if line.strip()]
    planned = {json.loads(line)['question_id'] for line in Path(args.requests).read_text().splitlines()
               if line.strip()}
    questions = [r for r in rows if r['answer_type'] == 'multiple_choice' and r['question_id'] in planned]
    ids, clusters, quarantined, goal, counts = select(questions)
    out = Path(args.out)
    out.write_text(''.join(f'{i}\n' for i in ids))
    summary = {'seed': SEED, 'total': len(ids), 'clusters': sorted(clusters),
               'cells': {f'{k[0]}/{k[1]}': {'target': goal[k], 'selected': counts[k]} for k in sorted(goal)},
               'layers': dict(sorted(Counter(k[0] for k in counts.elements()).items())),
               'quarantined_question_ids': quarantined,
               'held_out': 'multiple-choice questions of every other cluster',
               'qa': str(Path(args.qa)), 'planned_from': str(Path(args.requests))}
    out.with_suffix('.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps({k: summary[k] for k in ('total', 'layers')}), len(clusters), 'clusters',
          len(quarantined), 'quarantined', len(questions) - len(ids) - len(quarantined), 'held out')


if __name__ == '__main__':
    main()

"""S_v profile of the G2 run, used to set FHI's layer bounds and thresholds (docs/attn_mitigation_repro_plan_zh.md).

Reads ``intervention_stats`` of the requests run with ``--record-sv`` (clean dev): ``sv_prefill`` is the
prompt's last row, ``sv_decode`` the mean over decode steps, each [layer][head]. FHI labels heads per step,
so decode counts from request means only approximate what an FHI run logs.

    python scripts/attn_sv_profile.py --run <run> --model qwen3-vl-32b-thinking --out <json>
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

CANDIDATES = [  # (l_perc, l_reas, tau_perc, tau_reas)
    (16, 7, 0.22, 0.01),
    (26, 32, 0.22, 0.01),
    (26, 32, 0.15, 0.005),
    (1, 44, 0.22, 0.01),
]


def load(run, model):
    prefill, decode, datasets = [], [], []
    for path in sorted((Path(run) / 'results' / model / 'raw').glob('*.json')):
        row = json.loads(path.read_text())
        stats = row.get('intervention_stats') or {}
        if not stats.get('sv_prefill') or not stats.get('sv_decode'):
            continue
        layers = range(len(stats['sv_prefill']))
        prefill.append([stats['sv_prefill'][str(k)] for k in layers])
        decode.append([stats['sv_decode'][str(k)] for k in layers])
        datasets.append(row['dataset'])
    return np.array(prefill), np.array(decode), np.array(datasets)


def labels(x, l_perc, l_reas, tau_perc, tau_reas):
    """Mean labelled heads per request (eq. 8)."""
    layer = np.arange(x.shape[1])[None, :, None]
    perc = ((x >= tau_perc) & (layer <= l_perc)).sum((1, 2))
    reas = ((x <= tau_reas) & (layer >= l_reas)).sum((1, 2))
    return {'perception': round(float(perc.mean()), 1), 'reasoning': round(float(reas.mean()), 1)}


def profile(x, datasets):
    mean = x.mean(0)
    top = sorted(((float(mean[k, h]), k, h) for k, h in np.argwhere(mean >= 0.15)), reverse=True)
    return {
        'layers': [{'layer': k, 'mean': round(float(mean[k].mean()), 4), 'median_head': round(float(np.median(mean[k])), 4),
                    'max_head': round(float(mean[k].max()), 4), 'heads_ge_0.22': int((mean[k] >= 0.22).sum()),
                    'heads_le_0.01': int((mean[k] <= 0.01).sum())} for k in range(mean.shape[0])],
        'head_mean_quantiles': {str(q): round(float(np.quantile(mean, q)), 5) for q in (0.1, 0.2, 0.5, 0.8, 0.9, 0.95, 0.99)},
        'top_heads': [{'layer': int(k), 'head': int(h), 'mean': round(m, 4),
                       'share_ge_0.22': round(float((x[:, k, h] >= 0.22).mean()), 3),
                       'by_dataset': {d: round(float(x[datasets == d, k, h].mean()), 4) for d in sorted(set(datasets))}}
                      for m, k, h in top[:30]],
        'candidates': [{'l_perc': c[0], 'l_reas': c[1], 'tau_perc': c[2], 'tau_reas': c[3], **labels(x, *c)}
                       for c in CANDIDATES],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--run', required=True)
    parser.add_argument('--model', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    prefill, decode, datasets = load(args.run, args.model)
    if not len(prefill):
        raise SystemExit('No requests with recorded S_v')
    out = {'requests': len(prefill), 'datasets': {d: int((datasets == d).sum()) for d in sorted(set(datasets))},
           'prefill': profile(prefill, datasets), 'decode': profile(decode, datasets),
           'head_mean_corr_prefill_decode': round(float(np.corrcoef(prefill.mean(0).ravel(), decode.mean(0).ravel())[0, 1]), 3)}
    Path(args.out).write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('requests', 'datasets', 'head_mean_corr_prefill_decode')}))
    for phase in ('prefill', 'decode'):
        for c in out[phase]['candidates']:
            print(phase, c)


if __name__ == '__main__':
    main()

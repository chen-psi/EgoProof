# Registered dependency-complete accuracy

`score-release` and the standalone scorer prefer the registry shipped beside the selected
QA and fall back to the repository registry. The current bank has **989 targets / 1,838
required questions** and uses `uniform_target_closures_v1` (equal weight per target).

DCA scores each registered dependent target once. A target earns one point only
when its answer and every registered transitive prerequisite answer are correct
under the same prompt condition. Shared ancestors are counted once within that
closure. ER, ES and other partial chains are included; a complete ERSC chain is
not required. Independent roots are checked as prerequisites, not added as
standalone DCA targets.

The current registry is
[`metadata/primary_classification/dca_registry.json`](../metadata/primary_classification/dca_registry.json).
It uses `uniform_target_closures_v1`: every eligible target has weight
`1 / target_count`. E/R/S/C columns are descriptive breakdowns; their mean is
not the headline score. This prevents a layer with only a few targets from
receiving a quarter of the total weight.

| Current registered population | Count |
| --- | ---: |
| Targets | 989 |
| E / R / S / C targets | 3 / 273 / 503 / 210 |
| Unique required questions | 1,838 |

The current exact-predicate review covers 616 disputed edges on 614 targets:
276 edges were retained and 340 unnecessary or mismatched gates were removed.
The preceding registration had 1,321 targets. Questions and gold were retained;
targets without a registered prerequisite remain atomic probes in ordinary
accuracy, rather than being forced into DCA. A missing parent list does not
certify complete decomposition. The other proposed additions remain frozen.
Rescoring does not certify the necessity of unreviewed edges. The registry identifies its exact nodes, closures,
weights and source snapshot; use that version when reporting a result.

## Scoring

`score-release` uses the same module as the standalone command:

```bash
python scripts/score_registered_dca.py \
  --qa /path/to/current/qa.jsonl \
  --items /path/to/current/release_item_results.jsonl \
  --output /path/to/new/registered_dca.json
```

`conditions.clean.DCA` is the single Clean DCA score in [0, 1]. All four prompt
conditions are computed by default; `--conditions clean` selects Clean only.
Missing prerequisite or target responses retain the fixed population and make
the affected score `null`, rather than making the denominator smaller. A
completed invalid answer is incorrect. Duplicate responses, mismatched gold,
changed question inputs, inconsistent parent lists and incorrect weights are
rejected. Temporal responses remain outside binary DCA because this registry
does not define their success tolerance.

The module uses the Python standard library. It does not load models or run
inference, and it applies to every model with standard scored-item output. On
a cluster, run full-bank scoring on a compute node in an existing allocation.
Registry metadata is organizer scoring information and must not enter prompts.

## Historical results

`evaluation_records/paper_main_table/dca_registry.json` preserves the previous
layer-balanced registration for reproduction. It is no longer the default.
Select it explicitly with `--registry` and its matching archived QA and items
to reproduce a historical table. Historical tables are not current results.

Archived item reports carry their original primary labels. They must not be
silently relabelled or mixed with a new QA snapshot. A metadata-only rescore
requires an explicit, verified mapping: unchanged model input, unchanged gold,
and documented classification or graph changes. Preserve the original reports
and write revised results separately. An active run must resume with its exact
frozen runner and bank; do not bypass its package-identity guard.

For a verified metadata-only migration, supply the original registration and QA
explicitly. The script checks the original item metadata, unchanged question and
condition text, media IDs, input identities and gold before rebinding labels:

```bash
python scripts/score_registered_dca.py \
  --registry metadata/primary_classification/dca_registry.json \
  --qa /path/to/current/qa.jsonl \
  --original-registry evaluation_records/paper_main_table/dca_registry.json \
  --original-qa /path/to/original-run/qa.jsonl \
  --items /path/to/original-run/release_item_results.jsonl \
  --output /path/to/new/registered_dca.json
```

This writes a new score and migration receipt. It does not rewrite predictions,
change saved correctness, or permit changed inference inputs to reuse answers.

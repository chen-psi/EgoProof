# Metrics

Two sets of numbers are produced from the same saved answers.

- **Main-table metrics** follow the paper's definitions and are the numbers to report.
- **Per-layer design-weighted metrics** are the detailed breakdown in the release report.

`python -m egoproof benchmark score-release` writes both. Its report opens with the
main-table metrics. `scripts/paper_main_table.py` computes the main-table metrics for
several runs at once from their item results and the question bank.

## Main-table metrics

Questions belong to one of four claim layers: Entity/Event (E), Role (R), State/Outcome (S)
and Contract (C). Each question is asked under four text conditions: Clean, Neutral,
Helpful and Misleading.

| Metric | Definition |
|---|---|
| Accuracy | Multiple-choice questions weigh equally within a layer; the four layer scores are averaged. Invalid answers are errors. |
| DCA | Dependency-Complete Accuracy: share of registered targets whose own answer and every registered prerequisite answer are correct under the same condition. Targets weigh equally. See `registered_dca.md`. |
| netCIHR | On questions answered correctly under Clean whose Misleading instruction is contradicted by the evidence: rate of choosing the designated wrong answer under Misleading minus the same rate under Neutral. Computed per layer and averaged, in percentage points. |
| Coverage | Those eligible questions as a share of all contradicted-instruction questions, per layer, averaged. |
| mIoU | Temporal intersection-over-union on the localization questions. Recordings weigh equally and questions equally within a recording. Invalid or non-localized outputs score zero. |

Accuracy and DCA use different populations and weights on purpose. Accuracy keeps the
large E layer from dominating. DCA counts each dependent target once, so a layer with few
targets does not receive a quarter of the weight.

## Per-layer design-weighted metrics

The release report also gives, for each layer, accuracy and text-adoption rates with
hierarchical weights: questions within a physical recording, recordings within a question
family, families within a dataset, datasets within the layer. This removes the influence of
recordings and families that contribute many questions. There is no cross-layer score in
this weighting, and its layer values differ from the question-equal values behind the main
table. Each layer entry in `release_metrics.json` carries both: the design-weighted value
and `micro_reference`, the question-equal one.

## Intervals

The paper reports 95% Bayesian-bootstrap intervals from 5,000 replicates. Each replicate
draws Dirichlet(1, ..., 1) weights for the physical recordings within a dataset. All
questions of a recording, all conditions and both runs of a paired comparison share that
recording's weight, and the full estimator is recomputed. `scripts/current_bank_ci.py`
does this for multiple-choice metrics and `scripts/temporal_bank_ci.py` for mIoU. Both use
the design-weighted estimator.

## Option probabilities (`option_prefix_v1`)

For multiple-choice questions the scorer can record a probability for each option. The
model is re-scored once, without output constraints, at the actual assistant prefix just
before the answer label of its saved response, with the same question, video and sampling
settings. The original generation was schema-constrained, so these values are not the
probabilities of the original generation and are not a measure of correctness. Saved
answers and their correctness never change. Interval questions are `not_applicable`.

With `l_i` the log probability of answer label `i` over the full vocabulary:

- `option_probabilities[i] = exp(l_i) / sum_j exp(l_j)`
- `selected_answer_probability`: the within-options probability of the saved answer
- `answer_label_mass = sum_j exp(l_j)`: share of the vocabulary on valid labels
- `probability_margin`: highest minus second-highest within-options probability

Labels must be single tokens at that prefix and share one prefix token sequence; otherwise
the record fails explicitly. A failed request is stored as `failed` and a response that
cannot be parsed as `invalid_response`, both with null probabilities.

```bash
python -m egoproof benchmark score-probabilities --run-dir RUN \
  --model MODEL --base-url http://127.0.0.1:8001/v1 --resume
```

The server must return token IDs and full-vocabulary log probabilities
(`--logprobs-mode raw_logprobs --max-logprobs -1` in vLLM).

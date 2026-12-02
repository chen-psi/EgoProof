# Attention-reallocation baselines: AttnReal and FHI

Two training-free attention interventions evaluated on Qwen3-VL-32B-Thinking:

- **AttnReal**, Attention Reallocation (Tu et al., arXiv 2503.08342, Eqs. 4-6).
- **FHI**, Functional Head Identification with class-conditioned rescaling
  (Lu et al., arXiv 2510.10285, Eqs. 7-9).

Implementation: `baselines/attention/implementation/attn_mitigation.py`, also importable
as `egoproof.diagnostics.attn_mitigation`. Runner:
`baselines/attention/implementation/hf_release.py`
(`python -m egoproof diagnostics egoproof-hf-release --help`).

## Why a separate backbone

Both methods change attention inside the model, so they run on a Hugging Face executor
instead of the vLLM server used for the benchmark panel. Their control is the same
executor with no intervention (`none`), which is the "Qwen3-VL-32B-Thinking" backbone row
of the mitigation block in the main table. It is a different run from the vLLM row of the
benchmark panel, and the two differ slightly.

Requests are planned exactly as in the vLLM run of the same model and re-keyed by engine
and intervention, so the standard scorer applies unchanged. Each request is generated
greedily with the intervention active in every forward pass: free reasoning until
`</think>`, then the request's JSON schema enforced through xgrammar. The reasoning budget
is 8,192 tokens; a request that exhausts it has no answer and is scored incorrect.

## How the intervention is applied

One wrapper replaces the scaled-dot-product attention call. Every layer keeps the original
output except where a method changes it. Rows are recomputed in FP32 from the query, key,
value, scaling and mask the layer passed in. With a method at its identity setting
(gains 1, or alpha 1) the output equals the original bit for bit.

Visual keys are the video placeholder positions only. Frame timestamps and vision markers
count as text.

### AttnReal

Applied to query rows at output positions, that is, decode steps after the first generated
token. Prompt rows are untouched. In each such row, source keys whose attention exceeds
`T / n` are scaled by `alpha`, the removed mass is spread uniformly over the visual keys,
and the row's output is recomputed.

Full-run setting: `alpha = 0.7`, `T = 10`, chosen on the development split from
`alpha` in {0.5, 0.7, 0.9}. At `alpha = 0.5`, 36% of development requests exhausted the
reasoning budget, so that setting was not used.

### FHI

Applied in every forward pass. For each query head, the share of attention on visual keys,
`S_v`, is taken from the last query row (Eq. 7). Heads are labelled by layer and threshold
(Eq. 8) and their output is multiplied by a gain before the output projection (Eq. 9):

| Class | Condition | Gain |
|---|---|---|
| Perception | layer <= `l_perc` and `S_v` >= `tau_perc` | `g_perc` |
| Reasoning | layer >= `l_reas` and `S_v` <= `tau_reas` | `g_reas` |
| Other | otherwise | 1 |

Full-run setting: `l_perc = 26`, `l_reas = 32`, `tau_perc = 0.22`, `tau_reas = 0.01`,
`g_perc = 1.16`, `g_reas = 1.30`, `S_v` from the last row.

## Full runs

Each run has 21,008 requests (5,252 questions under four text conditions).

| Run | Requests that exhausted the reasoning budget |
|---|---:|
| none (control) | 151 (0.72%) |
| AttnReal | 530 (2.52%) |
| FHI | 127 (0.60%) |

Scores are in `results/main_table.csv`. Changes against the control use paired intervals
over physical recordings.

## Development split

Settings were selected on a fixed development split of 498 questions (1,992 requests per
configuration). The split is part of the full bank, so the full-run rows are not an
independent validation of the selection.

## Tests

`tests/test_attn_mitigation.py` checks the reallocation arithmetic, the identity settings
and the head labelling on CPU. Tests that need the model tokenizer read it from
`$BENCHMARK_HF_HOME/Qwen3-VL-32B-Thinking` and are skipped when it is absent.

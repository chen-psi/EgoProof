# Diagnostics

Local Hugging Face runs on benchmark inputs: answer-row attention traces, and the executor
used by the attention-reallocation baselines. Entry point:

```bash
python -m egoproof diagnostics --help
```

## Scope

These commands run local `transformers` models directly. They do not go through the vLLM
API and never modify stored requests or results of the source run.

Nothing is installed or downloaded automatically. On out-of-memory the tools stop; they do
not reduce frames or resolution.

## Supported models

Each model in `MODELS` (`models.py`) has a family adapter under `adapters/`. The adapter
loads the model, rebuilds the input the vLLM run used and tells the caller where the
decoder layers are.

| Model | Family | Layers | Notes |
|---|---|---:|---|
| qwen3-vl-32b-thinking | `qwen3_vl_t5` | 64 | every decoder layer is softmax attention |
| qwen3.6-27b | `qwen3_5` | 64 | every fourth layer is softmax attention; only those are observed |
| glm-5.3-flash | `glm5_next` | 45 | every fourth layer is sparse softmax attention; only those are observed |

All adapters were run with `transformers` 5.17.0, the version of the vLLM 0.31 runtime that
produced the source runs. An adapter checks the installed version and refuses to run on
another one.

## Commands

`egoproof-trace` records answer-row attention at the `option_prefix_v1` prefix of benchmark
requests. `egoproof-hf-release` runs the bank on the Hugging Face executor under AttnReal or
FHI; see `docs/baselines/attention.md`.

## Tests

```bash
python -m unittest tests.test_attn_mitigation tests.test_egoproof_trace
```

Tests that need local model files read them from `$BENCHMARK_HF_HOME` and are skipped when
they are absent.

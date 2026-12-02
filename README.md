# EgoProof

Benchmark tooling for **process-claim hallucination** in egocentric procedural video:
does a multimodal model's judgment about what happened in a video stay consistent with the
visual evidence when the accompanying text instruction is neutral, helpful or misleading?

EgoProof has 5,252 questions (5,010 multiple-choice, 242 temporal-localization) built from
EgoOops, IMPACT and HoloAssist. Every question is asked under four text conditions
(Clean, Neutral, Helpful, Misleading), which gives 21,008 requests per model. Questions
belong to four claim categories: Entity/Event, Role, State/Outcome and Contract.

This repository contains the evaluation code, the registry behind Dependency-Complete
Accuracy (DCA), the mitigation baselines, the main-table results, and the question
generators and prompts (`construction/README.md`). The question bank
and the videos are distributed separately.

## Data

The question bank and the videos are in the Hugging Face dataset
[zhhchen/EgoProof](https://huggingface.co/datasets/zhhchen/EgoProof), about 72 GB:

```bash
hf download zhhchen/EgoProof --repo-type dataset --local-dir EgoProof
```

The download directory holds the question bank in `Questions/paired_conditions/` and the
videos in `videos/`. It is both `PACKAGE` and `MEDIA` in the commands below.

## Contents

| Path | Content |
|---|---|
| `egoproof/` | Python package: EgoOops question generation, request planning, model runner, scoring, DCA, diagnostics |
| `scripts/` | Main-table metrics, intervals, and runners for the mitigation baselines |
| `baselines/attention/` | AttnReal and FHI implementation |
| `baselines/self_refine/` | Self-Refine algorithm and prompts as run |
| `metadata/primary_classification/` | DCA registry (989 targets) and layer reassignments |
| `results/main_table.csv` | Scores of the 17 models and seven mitigation configurations |
| `docs/` | Metric definitions and baseline descriptions |
| `construction/` | Question construction for HoloAssist and IMPACT: generators, and the editing and checking prompts |
| `tests/` | Unit tests |

## Install

Python 3.11 or newer.

```bash
pip install -e .            # scoring only
pip install -e ".[run]"     # also run models through an OpenAI-compatible server
pip install -e ".[hf]"      # Hugging Face executor: attention baselines, diagnostics
```

Also needed, outside `pip install -e`:

- **vLLM** for the model server. The open-weight models of the main table were served by
  vLLM 0.31.0, installed in its own environment (`pip install vllm==0.31.0`).
- **ffmpeg and ffprobe** only to cut clips from source recordings. Running models on the
  released videos and scoring do not use them. They are looked up on `PATH`, or in the
  directory named by `BENCHMARK_FFMPEG_ROOT`.

`requirements-tested.txt` lists the exact versions the published results were produced
with (Python 3.12, Linux).

## Score a set of saved answers

The main-table metrics need only the question bank and each run's item results:

```bash
python scripts/paper_main_table.py --bank BANK \
  --run "My model=RUN/report/MODEL/release_item_results.jsonl" --out table.csv
```

`BANK` is the directory of the question bank that holds `qa.jsonl` and `gold.jsonl`
(`Questions/paired_conditions/` inside the released package).
The columns are DCA, netCIHR and its coverage, accuracy under the four conditions, and
temporal mIoU. `docs/metrics.md` defines them.

The script needs a complete run: it stops if an evaluated question lacks an answer under
one of the four conditions. For a run on selected questions (`--question-id`, `--dataset`),
read the report that `score-release` writes instead.

## Evaluate a model

Models are queried through an OpenAI-compatible endpoint. The reference setup is vLLM
serving a local checkpoint.

```bash
# 1. Start the server, in the vLLM environment, with this repository on PYTHONPATH.
#    LOGS is a new directory for each start.
VLLM_SERVER_DEV_MODE=1 python -m egoproof.benchmark.vllm_probe serve \
  --log-dir LOGS --model-label MODEL \
  --max-frames 32 --pad-to 32 --label-frame-times --video-codec opencv \
  -- serve CHECKPOINT --served-model-name MODEL --host 127.0.0.1 --port 8001 \
  --trust-remote-code --max-model-len 65536 --gpu-memory-utilization 0.90 \
  --allowed-local-media-path MEDIA --limit-mm-per-prompt '{"video": 2}' \
  --media-io-kwargs '{"video": {"num_frames": 32, "max_frames": 32, "fps": 30, "frame_sample_mode": "uniform_last_frame", "max_fps": 30}}' \
  --trust-request-mm-kwargs --logprobs-mode raw_logprobs --max-logprobs -1

# 2. Generate answers and option probabilities for all 21,008 requests.
python -m egoproof benchmark run-release \
  --run-dir RUN --package PACKAGE --model MODEL \
  --media-root MEDIA --media-variant LABEL \
  --base-url http://127.0.0.1:8001/v1

# 3. Score.
python -m egoproof benchmark score-release --run-dir RUN --model MODEL --package PACKAGE
```

`egoproof.benchmark.vllm_probe serve` passes everything after `--` to `vllm` and records
the frames each video is decoded to. What the server flags are for:

| Flags | Purpose |
|---|---|
| `--allowed-local-media-path MEDIA` | Requests name each video by its local path. `MEDIA` is the absolute path given to `run-release`. |
| `--max-frames 32 --pad-to 32`, `--media-io-kwargs`, `--trust-request-mm-kwargs` | Every video is given to the model as 32 frames. |
| `--label-frame-times` | Adds the time of each frame to the frame labels of InternVL. No effect on other models. |
| `VLLM_SERVER_DEV_MODE=1`, `--logprobs-mode raw_logprobs --max-logprobs -1` | Option probabilities: the server reports its configuration and returns full-vocabulary log probabilities. |

Add the flags a model needs, for example `--tensor-parallel-size` for several GPUs.
Qwen3.6-27B needs two: `--default-chat-template-kwargs '{"enable_thinking":false}'`, since
it was evaluated without thinking, and `--max-num-seqs 128`, since the server does not
start on one GPU with vLLM's default of 1024 sequences.

`PACKAGE` is the released question package and `MEDIA` the directory its video paths
resolve against: both are the download directory of the dataset. `LABEL` is any label for
the video version, for example `original`; a run directory keeps the label it was started
with. The report in `RUN/report/MODEL/report.md` opens with the main-table
metrics and continues with per-layer breakdowns; `release_item_results.jsonl` beside it is
the input for `scripts/paper_main_table.py`. Repeating the command with the same run
directory continues an interrupted run; saved answers are not regenerated.

Pass `--skip-option-probabilities` to `run-release` to leave the option probabilities out;
the server then needs neither `VLLM_SERVER_DEV_MODE` nor the two log-probability flags.

## Mitigation baselines

| Baseline | Backbone | Entry point | Description |
|---|---|---|---|
| Zero-shot CoT | Qwen3.6-27B | `scripts/zero_shot_cot_interval.py` | `egoproof/benchmark/zero_shot_cot.py` |
| Self-consistency (3, 5) | Qwen3.6-27B | `scripts/self_consistency_full.py` | `egoproof/benchmark/self_consistency.py` |
| VERDICT | Qwen3.6-27B | `scripts/verdict_full.py` | `docs/baselines/verdict.md` |
| Self-Refine | Qwen3.6-27B | algorithm and prompts only: `baselines/self_refine/self_refine_v1.py` | `docs/baselines/self_refine.md` |
| AttnReal, FHI | Qwen3-VL-32B-Thinking | `python -m egoproof diagnostics egoproof-hf-release` | `docs/baselines/attention.md` |

The runner scripts read the package and media locations from `EGO_RELEASE_PACKAGE` and
`EGO_MEDIA_ROOT`. Two steps reuse the saved answers of a completed direct run instead of
generating them again and need its directory: `SC_DIRECT_SOURCE` for the `direct` step of
`scripts/self_consistency_full.py`, and `VERDICT_DEVSUB_DIRECT_SOURCE` or `--source` for the
`direct-ref` step of `scripts/verdict_devsub.py`. Self-Refine is published as the code that produced its answers, without
a runner for this repository.

## Results

`results/main_table.csv` holds the main-table scores, computed from saved answers with
`scripts/paper_main_table.py`. See `results/README.md` for the columns.

## Tests

```bash
python -m unittest discover -s tests
```

Tests that need the question bank, source datasets, model files or ffmpeg are skipped when
those are absent. Set `EGO_RELEASE_PACKAGE` to the question package to run the tests that
plan and score requests on it.

The Hugging Face code (`egoproof/diagnostics/`) was run with `transformers` 5.17.0, and
its model adapters refuse to run on another version.

## License

Code: MIT, see `LICENSE`. Data files in this repository, the question bank and the videos
keep the terms of the dataset each part comes from: CC BY-SA 4.0 for the parts derived from
EgoOops and HoloAssist, and CC BY-NC-SA 4.0 (non-commercial) for the part derived from
IMPACT. See `LICENSE-DATA.md`.

## Citation

```bibtex
@misc{egoproof,
  title = {Did It Actually Happen? Benchmarking Hallucinations in Instruction-Guided Procedural Video Understanding},
  note  = {Citation details will be added on publication.}
}
```

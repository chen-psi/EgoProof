# Self-Refine baseline

Video adaptation of Self-Refine (Madaan et al., "Self-Refine: Iterative Refinement with
Self-Feedback", 2023) used as a mitigation baseline on Qwen3.6-27B, with one refinement
iteration. Code: `baselines/self_refine/self_refine_v1.py`.

This baseline is published as the algorithm and its prompts, taken from the code that
produced the answers behind the main table. It is not wired into
`python -m egoproof benchmark run-release`, and the runner that batched the calls on
the cluster is not part of this release.

## Procedure

Each request takes three calls to the same model. Every call receives the video.

1. **Initial answer** (`cot`). The request text, followed by an instruction to reason
   step by step and return the reasoning and the answer as JSON.
2. **Feedback** (`self_refine_one`, stage `self_refine_feedback`). The model reviews the
   initial response, which is passed back as JSON, and returns feedback on mistakes or
   omissions, or says that the response is correct.
3. **Refinement** (stage `self_refine_update`). The model receives the initial response and
   the feedback and returns its reasoning and the final answer as JSON.

The answer of the third call is scored. An answer that is not a displayed option, or an
interval that is not inside the clip, counts as invalid; it is not repaired or clamped.

The text of a call is `render(...)`: the instruction, the JSON input when there is one,
and a sentence naming the order of the output fields.

## Settings

| | |
|---|---|
| Model | Qwen3.6-27B, bfloat16, thinking off |
| Calls per request | 3 |
| Output limit | 768, 512 and 768 tokens |
| Sampling | temperature 0, seed 0, top-p 1, repetition penalty 1 |
| Output format | JSON constrained to the schema of each call |
| Refinement iterations | 1 |

## Adaptations

- **Video input.** The video is supplied in all three calls, not only in the first.
- **One model.** The same model generates, gives feedback and refines.
- **Initial answer.** The first call is the `cot` function of the same file. It is not the
  Zero-shot CoT baseline in `egoproof/benchmark/zero_shot_cot.py`, which is a separate
  implementation.
- **No task-specific guidance.** The feedback and refinement prompts do not mention the
  claim categories or the text conditions of the benchmark.

## Run behind the main table

All 21,008 requests were run: 20,040 multiple-choice and 968 temporal localization. Five
multiple-choice outputs and no interval outputs were invalid.

Option probabilities were not recorded for this baseline. The columns of
`results/main_table.csv` are computed from the answers and do not need them.

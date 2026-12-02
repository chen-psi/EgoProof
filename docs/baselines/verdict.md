# VERDICT baseline

Video adaptation of VERDICT (Sinha et al., arXiv 2608.10665, Algorithm 1) used as a
mitigation baseline on Qwen3.6-27B. Implementation: `egoproof/benchmark/verdict.py`.
Strategy name `verdict`, version `v0.4`.

## Procedure

For each request the base model writes its reasoning one newline-delimited step at a time.
The same model acts as generator and as all three judges, and every call sees the video.

1. **First step.** One sampled continuation of the release prompt (without its answer
   instruction) followed by `" Reason step by step."`. It is taken as is.
2. **Later steps.** Three candidates are sampled for the next step. Each candidate is
   scored between 0 and 1 by a Visual, a Logical and a Contextual judge, which receive the
   question, the accepted steps and the candidate.
3. **Consensus.** For each candidate the three raw scores are turned into consensus scores
   by Eq. (3) of the paper with weights λ = (1.5, 1.0, 0.8) and clipped to [0, 1]. Their
   mean and their mean absolute deviation (dispersion) are computed.
4. **Selection, Eq. (4).** A candidate is accepted when dispersion < 0.1 and mean > 0.6.
   Among accepted candidates the highest mean wins. If none is accepted, the candidate
   with the highest mean minus dispersion is taken and the step is counted as a fallback.
   Ties go to the lowest candidate index.
5. **End.** The trace ends when the chosen candidate ends with the model's end-of-sequence
   token instead of the newline stop.
6. **Readout.** The model answers once more from the release prompt, the finished trace
   and the release's own answer instruction, in the release's JSON answer format. Parsing
   and the `option_prefix_v1` option probabilities are therefore the same as for the
   direct baseline.

A step after the first costs 10 calls: one generation call returning three candidates and
nine judge calls.

## Settings

| | |
|---|---|
| Candidates per step | 3 (1 for the first step) |
| Generation | temperature 0.8, top-p 0.6, at most 1,000 tokens, stop at newline |
| Judges | temperature 0, at most 16 tokens |
| Sampler overrides | `top_k=-1`, `min_p=0`, `repetition_penalty=1.0`, so the server does not apply the model's `generation_config` |
| λ (Visual, Logical, Contextual) | 1.5, 1.0, 0.8 |
| Acceptance | mean > 0.6 and dispersion < 0.1 |
| Unparsed judge output | scored 0.5 |
| Step cap | 128 |
| Seeds | derived from a fixed run seed, the request id and the step index |

The judge prompts are in `verdict.py` (`VISUAL_*`, `LOGICAL_*`, `CONTEXTUAL_*`). All of the
above enters the request identity, so a change gives different request hashes.

## Adaptations

- **Video input.** The paper evaluates on images. Here the generator and every judge
  receive the same video input as the direct baseline. In the Visual judge prompt "image"
  becomes "video frames" in three places; the Logical and Contextual prompts are unchanged.
- **One model.** The paper uses Qwen2.5-VL-7B-Instruct as generator and judges and
  Gemma-3-12B to extract the answer. Here Qwen3.6-27B does all of it, with thinking off.
- **Answer format.** The paper extracts the answer from the trace with a text-only model
  and string matching, and does not publish the extraction prompt. Here a readout call
  with the video returns the benchmark's structured answer; the readout sentence is ours.
  Parsing and probabilities are therefore the same as for the direct baseline.
- **Unspecified in the paper.** Judge decoding (temperature 0, 16 tokens), the score for
  unparsed judge output (0.5), tie-breaking (lowest index), the sampler overrides and the
  step cap of 128 are our choices.
- **Continuing a turn.** Accepted steps continue the same assistant turn. Qwen3.6's chat
  template trims message content, which would remove the newline that ends each accepted
  step, so generation calls send the served template with that one trim removed for
  assistant messages. The server must run with `--trust-request-chat-template`, and the
  template file is given by `VERDICT_CHAT_TEMPLATE`.
- **Failure handling.** If the linear system of Eq. (3) is singular, the raw scores are
  used. If the trace no longer fits the model context or reaches the step cap, it stops
  there and the readout uses the steps so far.

## Checks before a run

`verdict.preflight` verifies on the serving stack that the patched template renders the
first-step prompt exactly as the served template does, that a continuation extends that
prompt and keeps its newlines. It also reports whether a seeded generation call repeats.

## Resuming

Each step is written to a per-request checkpoint. A stopped job resumes at the last
finished step, and a failed final answer is retried without rebuilding the trace. Step
seeds do not depend on anything that happened earlier in the run.

## Recorded per request

Accepted steps, every candidate with its finish reason, raw judge text and parsed scores,
consensus scores, mean and dispersion, the chosen index, whether the step was a fallback,
token usage, and the reason the trace stopped (`eos`, `context_limit` or
`safety_max_steps`).

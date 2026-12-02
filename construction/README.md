# Question construction

The generators and the editing and checking prompts used to build the question bank.

| Source dataset | Where |
|---|---|
| EgoOops | `egoproof/` in this repository: the dataset adapter in `egoproof/adapters/egooops/` and the generator in `egoproof/generator.py`, run with `python -m egoproof convert`, `generate` and `validate` |
| HoloAssist, IMPACT | `generators/` in this directory |
| All three: English rewrite and text conditions | `english_rewrite/` in this directory |

## Status of the files in this directory

They are the scripts and prompts as they were used, kept as a record of how the questions
were built. They are not a pipeline that rebuilds the released bank with one command:

- Several versions of a stage are kept side by side (for example `v0_2` to `v0_6` of the
  HoloAssist content review). A later version replaces the earlier one.
- The scripts expect the directory layout they were written in and read inputs that are
  not in this repository: the source datasets, intermediate packages, and the returns of
  human review.
- Counts stated in the scripts and documents describe the candidate pool at that stage.
  The released bank is smaller; its counts are in the top-level `README.md`.
- Outputs of these scripts are candidates. The released bank was fixed after
  source-annotation checks, targeted human verification and semantic validation. The
  records of those steps are not in these files.
- The scripts cover more than was released. `build_impact_industreal_ego_v1.py` also builds
  candidate questions from IndustReal, and the HoloAssist source audit lists question
  families planned at that stage, including a streaming protocol. The released bank has
  questions from EgoOops, IMPACT and HoloAssist only and no streaming questions.

Two changes were made for publication. Absolute paths of the machine the code was written
on were replaced: the `ffmpeg` locations in five generators became
`/path/to/envs/<name>/bin/ffmpeg`, and the `source` field of `TERM_LOCKS.json` was made
relative. In `audit_holoassist_source.py`, the function that wrote a narrative report in
Chinese now returns a short notice; the counts it summarized are in the JSON the script
writes.

## `generators/`

| Files | Stage |
|---|---|
| `audit_holoassist_source.py` | Inventory of the HoloAssist labels, splits and media; other HoloAssist scripts import its constants and helpers |
| `build_holoassist_candidates.py`, `build_holoassist_stage_a_pilot.py` | Candidate correction chains from the HoloAssist annotations |
| `build_holoassist_best_stage_a*.py`, `validate_holoassist_best_stage_a*.py` | Answer-free selection of chains for review, and its validation |
| `build_holoassist_exact_media_v0_3.py`, `validate_holoassist_exact_media_v0_3.py` | Rendering and checking of the exact video clips |
| `build_holoassist_*_review*.py`, `finalize_holoassist_content_review_v0_2.py` | Packages handed to human reviewers |
| `build_impact_industreal_ego_v1.py`, `validate_impact_industreal_ego_v1.py` | Consolidation of the IMPACT and IndustReal candidates into one candidate bank, and its audit; the released bank has no IndustReal questions |
| `revise_impact_lexicon_v1_1.py`, `test_impact_lexicon_v1_1.py` | Vocabulary and wording revision of the IMPACT questions |

The scripts use the Python standard library and import each other by file name.

## `english_rewrite/`

Language editing and its check were done with Mistral-Large-Instruct-2411, a text-only
model that is not among the evaluated models. It never saw video. When editing and
checking questions, context and options it had no answer key. Writing the Neutral, Helpful
and Misleading sentences is a separate stage that is given the reference option and the
designated wrong option, since a Helpful sentence must state the first and a Misleading
sentence the second.

| File | Content |
|---|---|
| `BASE_WRITER_PROMPT.txt` | Editing prompt: three wording variants of a question, its context and its options |
| `BASE_JUDGE_PROMPT.txt` | Checking prompt: whether each variant keeps the meaning and the option set |
| `NOTE_WRITER_PROMPT.txt` | Writing prompt for the Neutral, Helpful and Misleading sentences |
| `NOTE_JUDGE_PROMPT.txt` | Checking prompt for those sentences |
| `english_prompts.py` | The same four prompts as Python strings, showing the base text and the clauses added later |
| `ENGLISH_EXECUTION_STANDARDS.txt` | The rules the rewrite followed |
| `TERM_LOCKS.json` | Terms that had to be kept verbatim, including the Chinese terms of earlier review material |

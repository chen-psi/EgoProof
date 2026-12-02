# Data license

The code in this repository is under the MIT License (`LICENSE`). The files below are data
derived from the EgoProof question bank:

| Path | Content |
|---|---|
| `metadata/primary_classification/` | DCA registry, its nodes, and the layer reassignment table with question text |
| `results/` | Scores computed from model answers on the question bank |

EgoProof is built from three datasets, and its data keeps the terms of the dataset each
part comes from. This applies to the files above, to the question bank and to the videos,
which are distributed separately.

| Source dataset | License of the source | EgoProof material derived from it |
|---|---|---|
| EgoOops | CC BY-SA 4.0 | CC BY-SA 4.0 |
| HoloAssist | CDLA-Permissive-2.0, <https://cdla.dev/permissive-2-0/> | CC BY-SA 4.0 |
| IMPACT | CC BY-NC-SA 4.0 | CC BY-NC-SA 4.0: **non-commercial use only** |

- CC BY-SA 4.0: <https://creativecommons.org/licenses/by-sa/4.0/legalcode>
- CC BY-NC-SA 4.0: <https://creativecommons.org/licenses/by-nc-sa/4.0/legalcode>

Each question names its source in the `dataset` field of the question bank's `qa.jsonl`;
a row of the files above belongs to the source of its `question_id`. `results/` holds
aggregate scores over all three sources and is under CC BY-SA 4.0.

## What was changed

Question text, options and reference answers were written or adapted for EgoProof from the
annotations of the three datasets. Video clips were cut from their recordings and
re-encoded without audio; some EgoOops clips carry an added marker overlay.

## When you share this data

Give credit to EgoProof and to the source dataset, link to the license, and indicate your
changes. Share material derived from EgoOops or HoloAssist under CC BY-SA 4.0, and material
derived from IMPACT under CC BY-NC-SA 4.0 and for non-commercial purposes only. Include the
CDLA-Permissive-2.0 text with HoloAssist data.

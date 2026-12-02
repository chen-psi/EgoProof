# Results

`main_table.csv` holds the paper's main table: 17 models and seven mitigation
configurations with their two backbones. Every row is computed from saved item-level
answers by `scripts/paper_main_table.py`, which also documents each metric.

| Column | Meaning |
|---|---|
| `dca_clean`, `dca_misleading` | Dependency-Complete Accuracy over the 989 registered targets (%) |
| `netCIHR_pp`, `coverage` | Net contradiction-induced hallucination rate (pp) and its eligible share (%) |
| `acc_*` | Multiple-choice accuracy per text condition, E/R/S/C averaged equally (%) |
| `miou_clean`, `miou_misleading` | Temporal-localization mIoU over 242 questions (%) |

All rows are scored against the reference answers of the released question bank. Twelve
IMPACT reference answers were revised before the bank was released. Scores computed against
the earlier references differ from this table by 0.1 in 43 of the 260 cells after rounding
to one decimal; DCA and mIoU are the same in every row.

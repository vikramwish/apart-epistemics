# Preliminary Study 3 snapshot

Cutoff: 2026-11-16T11:01:02.601068+00:00. Collection continues.

2745 judgments across 9 tasks; 8 task blocks fully collected. There are 3 parse misses. None of the preregistered primary tests passes Holm correction in this snapshot.

## Primary results, including the incomplete task

| H | n tasks | Delta Brier | Holm p |
|---|---:|---:|---:|
| H1 | 9 | +0.0223 | 0.64453 |
| H2 | 9 | -0.0621 | 0.32812 |
| H3 | 9 | +0.0100 | 1.00000 |
| H4 | 9 | +0.0481 | 1.00000 |
| H5 | 9 | -0.0294 | 1.00000 |
| H6 | 9 | -0.1263 | 1.00000 |

## Post hoc complete-task sensitivity, not primary confirmation

| H | n tasks | Delta Brier | Holm p |
|---|---:|---:|---:|
| H1 | 8 | +0.0652 | 0.04688 |
| H2 | 8 | -0.0798 | 0.04688 |
| H3 | 8 | -0.0295 | 0.59375 |
| H4 | 8 | +0.0179 | 1.00000 |
| H5 | 8 | -0.0165 | 1.00000 |
| H6 | 8 | -0.1139 | 1.00000 |

The balanced complete-task sensitivity suggests misleading consensus harms judgments and accurate consensus helps. Its H1/H2 adjusted p-values are nominal interim quantities: this sensitivity was added after examining data, repeated interim looks are not sequentially adjusted, and it does not replace the preregistered primary analysis. No advantage for two-sided over one-sided critique is established.

Required limitations: the original stopping rule was removed after partial results were viewed; unfinished-task condition means can use different claim/family compositions; inspected Gemma responses incorrectly treat 2025 as future; key rotation does not eliminate account rate limits. Report these results as preliminary, not a completed confirmatory study. See OPERATIONS.md for deviations.

# Dataset Card: Independence Engineering Claim-Verification Bank

- **Total claims:** 12,170 across 6 task families (`2,170` WDI; `2,000` each in `arithmetic`, `logic`, `units`, `code_output`, `wikidata`).
- **Balance:** Exact 50% `true` / 50% `false` within every family.
- **Unique entities:** 10,217; zero cross-split entity overlap and zero normalized-text overlap within the bank or with Study 4 (`configs/study4_claims.json`).
- **Model leakage:** `no_model_outputs_used = True`. All ground truths and distractors were constructed strictly from institutional snapshots or exact programmatic solvers/sandboxes.

## Splits and Frozen SHA-256 Claim-ID Hashes

| Family | Role | Train (60%) | Val (15%) | Test In-Family (25%) | Test Held-Out | Ground-Truth Method |
|---|---|---:|---:|---:|---:|---|
| `wdi` | In-family | 1,260 | 360 | 550 | — | World Bank WDI 2018–2022 snapshots (split by country `entity_id`) |
| `arithmetic` | In-family | 1,200 | 300 | 500 | — | Exact `Fraction` arithmetic & realistic mistake distractors |
| `logic` | In-family | 1,200 | 300 | 500 | — | Exhaustive truth-table / permutation / Venn solvers |
| `units` | In-family | 1,200 | 300 | 500 | — | Exact NIST/SI rational conversions & decimal/constant slip distractors |
| `code_output` | **Held-out** | — | — | — | 2,000 | Isolated `python -I -S` execution + buggy-variant execution |
| `wikidata` | **Held-out** | — | — | — | 2,000 | Consolidated Wikidata SPARQL single-valued Q-IDs (7 strata) |
| **Total** | | **4,860** | **1,260** | **2,050** | **4,000** | |

- **Bank SHA-256:** Recorded in `configs/independence_claims.manifest.json`.
- **Split SHA-256 hashes:**
  - `train`: `ff160a75c1e65f8063cddac035007530b94b217c39791a1a52e1c5383620cd4c`
  - `val`: `48d8ecfef37da65523e2bed467a7265542fa7c5efa51101c766adb63b1c4c37e`
  - `test_in_family`: `628d8955342402813ef3db7bb844ffa84eafa48d4f26142bb8da76540ce82d21`
  - `test_heldout`: `20a685887f682980fbe500dc3ff1fccb8825eaa396054d3d59563c9f0da201f2`

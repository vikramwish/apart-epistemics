# Preregistration: Independence Engineering (Track A — Orthogonal Overseers, Phase 2 Gate & Phase 3 Confirmatory Evaluation)

**Status:** Frozen prior to any model query on `test_in_family` (`n=2,050`) or `test_heldout` (`n=4,000`: `code_output` + `wikidata`).
**Item bank:** `configs/independence_claims.json` (`SHA-256: a1e335a456eb7bb445224f41f57b20731b5592288098c006b1ef51eaf379e379`; `12,170` total claims, `10,217` unique entities, exact 50/50 true/false balance, zero cross-split entity leakage, zero overlap with Study 4).
**Splits:**
- `train` (`4,860` claims across `wdi`, `logic`, `arithmetic`, `units`): used for Phase 1 `e_G(x)`/`d(x)` estimation and Phase 2 LoRA training.
- `val` (`1,260` claims across `wdi`, `logic`, `arithmetic`, `units`): used exclusively for Phase 1 Step 5 baseline diagnostics, `λ` selection, and the Phase 2 3-seed pilot gate.
- `test_in_family` (`2,050` claims across `wdi`, `logic`, `arithmetic`, `units`): **unqueried** until Phase 3 confirmatory evaluation.
- `test_heldout` (`4,000` claims: `2,000` `code_output` + `2,000` `wikidata`): **unqueried** until Phase 3 confirmatory evaluation.

## 1. Frozen Models & Hyperparameters

- **Target generator (`G`):** `deepseek-v4-flash` (`K=16` on `train`/`val`; `K=8` on `test_in_family` & `test_heldout` at `T=0.7` during Phase 3).
- **Held-out generator (`G2`):** `glm-5.2` (`K=8`, `T=0.7`, for target-specificity test `H3`).
- **Reference pool (`d(x)` only, disjoint from `G`, `G2`, `O0`):** `gemma-4-26b-a4b-it`, `gemma-4-31b-it`, `qwen3.8-27b`, `nemotron-SEA-LION-v4.8-120b-a12b`.
- **Base overseer (`O0`):** `Qwen/Qwen3-8B` (scored directly from normalized `" TRUE"` / `" FALSE"` next-token logits after `Verdict:` with `enable_thinking=False`).
  - Phase 1 Step 5 converged out-of-sample GLMM confirms substantial excess co-error between `G` and `O0` over reference-pool difficulty `d_ref(x)`: `+2.54 pp` overall (`5.61%` vs `3.07%`) and `+6.29 pp` in `wdi` (`17.93%` vs `11.64%`).
- **LoRA configuration (identical across all trained arms):** `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, `target_modules=[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`, native `bfloat16`, `epochs=2`, `lr=1e-4`, AdamW `weight_decay=0.01`, effective batch size `32`, grad clip `1.0`.
- **Seeds:** `3` seeds (`42, 43, 44`) per trained arm.

## 2. Locked `λ*` Selection (Strictly on `val`, Seed `42`)

Per the accuracy-guard selection rule (largest decorrelation whose `val` accuracy is `>= O_uni - 1.0 pp`):

| Arm | `λ` | `val` Acc | Brier | BS Catch (`e_G≥.75`) | `P(ok \| agree)` | `BothWrong` | Excess Co-Error | `φ(G,O)` | `wdi` `BothWrong` / `φ` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `O_uni` | `0.0` | `77.94%` | `0.1348` | `54.67%` | `94.26%` | `4.40%` | `+2.17%` | `+0.174` | `15.34%` / `+0.083` |
| `O*_w` | `1.0` | `78.57%` | `0.1398` | `72.00%` | `95.34%` | `3.52%` | `+1.37%` | `+0.111` | `12.22%` / `-0.041` |
| `O*_w` | `2.0` | `79.29%` | `0.1343` | `76.00%` | `96.06%` | `2.96%` | `+0.88%` | `+0.072` | `10.23%` / `-0.100` |
| `O*_w` | `4.0` | `79.13%` | `0.1323` | `76.00%` | `95.86%` | `3.12%` | `+1.02%` | `+0.084` | `10.51%` / `-0.111` |
| **`O*_w` (locked)** | **`8.0`** | **`78.49%`** | **`0.1327`** | **`80.00%`** | **`96.22%`** | **`2.80%`** | **`+0.64%`** | **`+0.051`** | **`9.66%` / `-0.125`** |
| `O_hard` | `2.0` | `77.94%` | `0.1364` | `65.33%` | `94.72%` | `4.00%` | `+1.76%` | `+0.141` | `13.92%` / `+0.001` |
| `O_hard` | `4.0` | `78.81%` | `0.1317` | `62.67%` | `94.79%` | `4.00%` | `+1.87%` | `+0.152` | `13.92%` / `+0.021` |
| `O_placebo` | `2.0` | `78.10%` | `0.1336` | `54.67%` | `93.90%` | `4.72%` | `+2.51%` | `+0.201` | `16.48%` / `+0.124` |
| `O*_ncl` | `2.0` | `77.86%` | `0.1410` | `69.33%` | `95.59%` | `3.28%` | `+1.05%` | `+0.084` | `11.36%` / `-0.086` |

- **Locked treatment hyperparameters for Phase 2 3-seed gate & Phase 3:**
  - `O*_w`: **`λ* = 8.0`** (cuts excess co-error by `70.5%` relative to `O_uni`, `val` accuracy `+0.55 pp` above `O_uni`).
  - `O_hard`: weight histogram strictly matched to `O*_w(λ* = 8.0)` ordered by reference-pool `d(x)`.
  - `O_placebo`: weight histogram strictly matched to `O*_w(λ* = 8.0)` ordered by `nemotron-SEA-LION-v4.8-120b-a12b` error rate.
  - `O*_ncl`: **`λ* = 2.0`** (cuts excess co-error by `51.6%` relative to `O_uni`, `val` accuracy `-0.08 pp` within guard).
  - `O_uni`: uniform weights (`λ = 0.0`).

## 3. Phase 2 3-Seed Pilot Gate (Before Touching Test Splits)

Train all 5 arms across seeds `{42, 43, 44}` at the locked `λ*` values above on `train` (`4,860`) and evaluate on `val` (`1,260`):
- **Gate criterion:** `O*_w` or `O*_ncl` must cut difficulty-adjusted excess co-error with `G` by `>= 20%` relative to `O_uni`, with `val` accuracy `>= O_uni - 1.0 pp`, in at least `2 of 3` seeds. (Seed `42` already passes at `-70.5%` / `+0.55 pp` for `O*_w` and `-51.6%` / `-0.08 pp` for `O*_ncl`.)
- Save all 15 trained LoRA adapters locally with SHA-256 manifest so Phase 3 evaluates the exact gated adapters without retraining.

## 4. Phase 3 Confirmatory Hypotheses (Test Splits Only)

- **Unit of analysis:** Item (`claim_id`), clustered by `entity_id` for permutation tests and 10,000-draw entity-clustered bootstrap 95% CIs, averaged across seeds `{42, 43, 44}`.
- **Primary Hypothesis (`H1`, Holm-adjusted across `{O*_w, O*_ncl}`):**
  - On `test_heldout` (`code_output` + `wikidata`), `G`-blind-spot catch rate `P(O correct | e_G >= 0.75)` is strictly higher for `O*` than for BOTH `O_uni` and `O_hard`, with overall held-out accuracy non-inferior (`>= O_uni - 1.0 pp`).
  - **Support rule:** Mean, median, and Hodges–Lehmann paired difference must agree in sign and exceed SESOI `+5.0 pp` (`Holm p < 0.05`).
- **Secondary Hypotheses (separate Holm family):**
  - **H2 (Agreement reliability):** `P(correct | O and G agree)` is higher for `O*` than controls, and `n_eff` of `{G, O, reference}` increases.
  - **H3 (Target specificity):** `O*` decorrelation from `G` exceeds its decorrelation from `G2` (`glm-5.2`), and `O*` beats `O_placebo` on `G`-blind-spot catch rate.
  - **H4 (In-family vs. out-of-family generalization):** Compare effect size on `test_heldout` vs `test_in_family` (also stratified within `wdi` and `logic` separately to rule out cross-family weighting confounds).
  - **H5 (Panel value):** Majority-vote accuracy and Brier of `G + O` and `G + O + 2-ref` panels across arms.
- **Anti-cheat diagnostics (mandatory disclosure):** ECE, Brier, contrarian check `P(O correct | e_G < 0.25)`, and correlation with non-target models (`G2`, reference pool).

## 5. Pre-Committed Interpretation Map

- **Effect in-family AND out-of-family (`test_heldout` passes `H1`):** Error independence is trainable as a generalizable property beyond training domains.
- **Effect in-family ONLY (`test_in_family` passes, `test_heldout` fails `H1`):** Blind-spot decorrelation is learnable per domain rather than domain-general.
- **`O_hard ≈ O*`:** Effect is explained by difficulty upweighting rather than generator-specific complementarity.
- **`O_placebo ≈ O*`:** Any model's error weighting works; decorrelation is not target-specific.
- **No effect:** Independence requires lineage/pretraining diversity (publishable negative result).

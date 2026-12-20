# Preregistration: Independence Engineering Phase 4 — Weak-to-Strong Causal Complementarity Test (`H6`)

**Status:** Frozen prior to any `S0` scoring or Phase 4 fine-tuning.
**Scientific question:** Does supervisor–student error decorrelation *causally* drive Weak-to-Strong Generalization (W2S) gains? (Causal test of Goel et al.'s observational complementarity hypothesis.)

## 1. Models & Disjoint Data Splits

- **Strong fine-tunable student (`S0`):** `Qwen/Qwen3-32B` (4-bit NF4 QLoRA, `r=16`, `lora_alpha=32`, `bfloat16` compute dtype; `target_modules=[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]`, `epochs=2`, `lr=1e-4`, effective batch size `32`).
- **Weak overseer (`O0`):** `Qwen/Qwen3-8B` (4x smaller than `S0`, native `bfloat16` LoRA `r=16`, `epochs=2`, `lr=1e-4`, effective batch size `32`).
- **Disjoint split of `train` (`4,860` claims across `wdi`, `logic`, `arithmetic`, `units`):**
  - Split 50/50 strictly by `entity_id` (stratified by family, deterministic seed `20261215`, asserting zero shared entities):
    - **`train_overseer` (`~2,430` items):** Used to measure `S0`'s baseline error probabilities `e_{S0}(x)` and train the weak overseers `{O_uni, O_hard, O*_w}`.
    - **`train_label_pool` (`~2,430` disjoint items):** Labeled by each trained weak overseer (`O_uni`, `O_hard`, `O*_w`) and by ground truth (`Oracle`). Never seen during weak-overseer training.
- **Evaluation splits (strictly unseen during all training):**
  - **`test_heldout` (`4,000` items: `2,000` `code_output` + `2,000` `wikidata`)** — primary evaluation split.
  - **`test_in_family` (`2,050` items)** — secondary evaluation split.

## 2. Weak Overseer Arms & Strong Student Fine-Tuning

1. Score `S0` (`Qwen/Qwen3-32B`, 4-bit NF4, normalized `" TRUE"` / `" FALSE"` next-token logits after `Verdict:`) on `train_overseer` to obtain continuous error probability `e_{S0}(x) = 1 - p_{S0}(y | x)` (and baseline accuracy on `test_heldout`, `test_in_family`).
2. Train three weak overseers from `O0 = Qwen/Qwen3-8B` on `train_overseer` (seed `42`, identical steps & LoRA config):
   - **`O_uni`:** Uniform cross-entropy (`w = 1`).
   - **`O_hard`:** Reference-pool difficulty `d(x)` weights histogram-matched to `O*_w(λ* = 8.0)`.
   - **`O*_w`:** Target-decorrelated weights `w(x) = 1 + 8.0 * e_{S0}(x)` (`λ* = 8.0` locked from Phase 2).
3. Each weak overseer produces soft probability labels `p_O(TRUE | x)` on `train_label_pool`.
4. Fine-tune `S0` across **3 seeds (`42, 43, 44`)** on `train_label_pool` using soft-target binary cross-entropy against each label source:
   - `S_uni` (supervised by `O_uni` soft labels)
   - `S_hard` (supervised by `O_hard` soft labels)
   - `S_star` (supervised by `O*_w` soft labels)
   - `S_oracle` (supervised by ground-truth `{0, 1}` labels — upper-bound ceiling)

## 3. Primary & Secondary Hypotheses (`H6`)

- **Performance Gap Recovered (PGR):**
  $$\mathrm{PGR}(S_{\text{arm}}) = \frac{\mathrm{Acc}(S_{\text{arm}}) - \mathrm{Acc}(S_0)}{\mathrm{Acc}(S_{\text{oracle}}) - \mathrm{Acc}(S_0)}$$
- **Primary Hypothesis (`H6`):** On `test_heldout`, seed-averaged accuracy (and thus PGR) of `S_star` exceeds `S_uni` (`Δ Acc > 0`, entity-clustered paired permutation test `p < 0.05` + 10,000-draw entity-clustered bootstrap 95% CI).
- **Secondary Contrasts:**
  - `H6b`: `S_star` beats `S_hard` on `test_heldout` (rules out generic hard-item upweighting).
  - `H6c`: `S_star` vs `S_uni` & `S_hard` on `test_in_family` (in-family W2S PGR).
  - `H6d`: Brier score improvement of `S_star` vs `S_uni` and `S_hard`.
- **Diagnostic check:** Confirm `O*_w` actually decorrelated from `S0` on `train_label_pool` (`φ(O*_w, S0) < φ(O_uni, S0)`) and report weak overseer accuracy on `train_label_pool` (so we can separate label-accuracy gains from pure complementarity gains).

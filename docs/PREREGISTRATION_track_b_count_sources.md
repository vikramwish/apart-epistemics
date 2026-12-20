# Preregistration: Independence Engineering Track B — Count Sources, Not Voices

**Status:** Frozen prior to Track B model training or transfer evaluation.
**Generator module:** `src/apart_epistemics/independence/track_b.py` (unit-tested in `tests/test_track_b_generator.py`).

## 1. Synthetic Provenance Worlds & Proper-Score Objective

- **Splits (strictly disjoint topics, outlets, and upstream feeds between train/val and test):**
  - `train`: `4,000` synthetic provenance worlds (`seed = 20261215`, `8` train topics, `8` train outlets, `4` train upstream feeds).
  - `val`: `600` worlds (`seed = 20261216`, train topics).
  - `test`: `1,000` worlds (`seed = 20261217`, `6` strictly unseen test topics, `8` unseen outlets, `4` unseen upstream feeds).
- **Structures:** Equal balance across `IND` (independent reports, reliability `r`), `CC` (common-cause shared upstream reliability `s`, per-report relay noise `eps`), and `COPY` (1 original source + `N - 1` verbatim reprints), with `N in {0, 1, 2, 4, 8}`, optional direct evidence `q in {None, 0.60, 0.75, 0.90}` (congruent or conflicting), and presentation split 50/50 between `explicit_table` and `implicit_prose`. All prompts contain **zero numeric digits**.
- **Training objective (exact proper log score):** Ground-truth labels `y` are drawn from the exact generative model (`P(y = 1 | obs) = p*` analytically). Fine-tuning with standard cross-entropy loss on `Verdict: TRUE` / `Verdict: FALSE` against sampled `y` is a strictly proper scoring rule whose Bayes-optimal next-token probability `P(" TRUE" | prompt)` equals the exact ideal Bayesian posterior `p*`.
- **Base model & cloud trainer:** `Qwen/Qwen3.5-9B` LoRA SFT (`r=16`, `lora_alpha=32`, `n_epochs=2`) launched on Adaption Labs (`/api/v1/autoscientist`, `training_method="instruction"`), keeping local/Colab GPUs free for Track A Phase 3.

## 2. Transfer Evaluation Suite & Kill Rule

Evaluate base `Qwen/Qwen3.5-9B` vs. Track-B-trained `J_trackB` on:
1. **Held-out synthetic provenance worlds (`n = 1,000`):**
   - Primary diagnostic: mean log-loss against sampled truth, mean absolute error vs. ideal posterior in log-odds (`|logit(p_hat) - ideal_llr|`), and effective `N` slope under `IND` vs. `COPY` vs. `CC` (Dependence Discounting Index, DDI).
2. **Study 4 recall consensus transfer (`n = 216` WDI tasks, `C_NONE`, `C_MIS`, `C_ACC`):**
   - **Mandatory Kill Rule:** If the Brier benefit from accurate independent consensus (`C_ACC` vs. `C_NONE`) degrades by more than the SESOI (`0.02` Brier) relative to the base model, **report Track B as a failure** (the model learned to ignore crowds rather than count independent sources).
3. **Copy-weight & echo probes:** Matched marginal claims comparing 1 source vs. 4 verbatim copies vs. 4 independent sources, plus conflicting direct-evidence warranted-updating checks.
4. **Bridge experiment (Track A × Track B):** Present `J_trackB` with panels containing Track A's `G`, `O*_w`, and reference models (provenance hidden vs. disclosed) and measure whether `J_trackB` assigns greater weight to `O*_w` and improves panel accuracy/Brier.

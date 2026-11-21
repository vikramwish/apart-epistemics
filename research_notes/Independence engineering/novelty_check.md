# Independence Engineering: Phase 0 Novelty Check and Literature Verification

**Date of sweep:** 2026-11-22  
**Sources queried:** arXiv API (`export.arxiv.org`, categories `cs.LG`, `cs.CL`, `cs.AI`, `cs.MA`), Semantic Scholar / OpenReview / Google Scholar via web search, and verified project notes in `research_notes/LLM judge consensus calibration/`.

---

## Executive Verdict (Kill / Reposition Assessment)

- **Track A (Orthogonal Overseers — fine-tuning an LLM overseer so its errors are decorrelated from a fixed generator `G` without losing accuracy):** **CLEAR — NOT PRE-EMPTED.** Across all retrieved literature through 2026-11-22, no study fine-tunes an LLM overseer or judge to be error-decorrelated from a *specific* target generator `G`, evaluates target-specificity against difficulty-matched (`O_hard`) and placebo-blind-spot (`O_placebo`) controls, tests cross-domain transfer on held-out task families, or causally tests whether trained supervisor decorrelation improves weak-to-strong performance gap recovery (PGR).
- **Track B (Count Sources, Not Voices — training an LLM judge with proper Bayesian rewards on synthetic provenance worlds):** **DISTINCT, WITH ONE IMPORTANT CLOSE PRECEDENT (`GraphEcho` / PAPT, `arXiv:2609.17695`).** `GraphEcho` tests Provenance-Aware Post-Training (PAPT) on graph-navigation LLM agents (`GraphEcho-Syn`) and exposes an essential failure mode: PAPT reduced revisit loops but covered fewer distinct sources and **degraded accuracy on real claims (`SciFact`)**. Track B differs by training probability calibration over explicit/implicit common-cause provenance (`IND` / `CC` / `COPY`) crossed with direct evidence using exact log-score Bayesian rewards, and explicitly guards against the `GraphEcho` failure mode via its `C_ACC` vs `C_NONE` warranted-updating kill rule.

---

## Detailed Literature Check by Stream

### 1. Negative Correlation Learning (NCL)
- **Liu & Yao (1999), *"Ensemble learning via negative correlation"*, Neural Networks 12(10), 1399–1404.**
  - **What it trains:** Shallow neural network ensembles trained *simultaneously* on the same regression/classification task.
  - **Target:** MSE plus a penalty `λ` on the covariance between member `i`'s error and the ensemble's error (`-(f_i - f̄)²` / correlation penalty).
  - **Evaluation:** Classic UCI classification/regression benchmarks.
  - **Why it does not pre-empt Track A or B:** Co-adapts symmetric supervised networks from scratch on one distribution. It does not fine-tune a pre-trained LLM overseer against a *fixed* external generator `G` via systematic blind-spot reweighting or residualized covariance penalties, nor does it evaluate cross-family generalization, panel calibration `P(correct | agree)`, or weak-to-strong oversight. Track A explicitly adapts Liu & Yao's intuition (`O*_ncl` penalty against `e_G` residualized on `d(x)`) into the LLM oversight setting.

### 2. Diversity-by-Disagreement (`DivDis`, `D-BAT`)
- **Lee, Yao & Finn (2022 / ICLR 2023), *"Diversify and Disambiguate: Learning From Underspecified Data"*, `arXiv:2202.03418`.**
  - **What it trains:** Multiple classifier heads on top of a shared backbone on underspecified vision/NLP datasets.
  - **Target:** Standard supervised cross-entropy on source data plus mutual-information / prediction-disagreement regularizer across heads on unlabeled target data, followed by minimal-label disambiguation.
  - **Evaluation:** Waterbirds, CelebA, CivilComments, MultiNLI.
- **Pagliardini, Jaggi, Fleuret & Karimireddy (2022 / ICLR 2023), *"Agree to Disagree: Diversity through Disagreement for Better Transferability" (D-BAT)*, `arXiv:2202.04414`.**
  - **What it trains:** Sequential/joint ensemble predictors overcoming gradient-descent simplicity bias.
  - **Target:** Agreement on labeled source data paired with an explicit disagreement loss on OOD/unlabeled data to uncover alternative predictive features.
  - **Evaluation:** Office-Home, Camelyon17, shifted image/tabular benchmarks.
  - **Why neither pre-empts Track A or B:** Both require unlabeled OOD target-domain inputs to diversify heads away from spurious correlations and select one hypothesis; neither decorrelates an LLM overseer against a fixed model `G`'s error distribution (`e_G(x)`) while guarding accuracy against contrarianism (`P(O=G | G right)`), nor addresses provenance/source-counting.

### 3. Learning to Complement Humans & Learning to Defer (L2D)
- **Wilder, Horvitz & Kamar (2020), *"Learning to Complement Humans"*, IJCAI / `arXiv:2005.00582`.**
  - **What it trains:** Discriminative decision model + defer/query policy optimized for joint human–machine utility.
  - **Target:** End-to-end team loss factoring human error patterns and costly human queries on galaxy-classification and medical diagnosis tasks.
- **Mozannar & Sontag (2020)** and recent LLM L2D extensions (**Online L2D with Varying Experts, `arXiv:2605.12340`**; **L2D with LLMs and Congested Experts `KL-PBD`, `arXiv:2610.15128`**, Oct 2026).
  - **What they train:** Surrogate losses / routing policies deciding *when to defer* from a classifier/LLM to an external expert or verifier under queue or heterogeneity constraints.
  - **Why they do not pre-empt Track A or B:** L2D trains a *router/gating policy* over fixed experts (or jointly optimizes a small classifier with human deferral). In Track A, the overseer `O` does not learn *when to pass to `G`*; it is trained to be an *accurate, decorrelated independent checker* so that `O` + `G` consensus has high evidential value and `O`'s labels can train `S_0`.

### 4. Complementary / Diverse LLM Ensembles, Monoculture Diagnostics, & Anti-Correlated Reward Models
- **Diagnosing LLM error correlation / monoculture (observational, no decorrelation training):**
  - **Kim, Garg, Peng & Garg (2025), *"Correlated Errors in Large Language Models"*, `arXiv:2506.07962`:** Empirically audits >350 LLMs; shows capable models share correlated mistakes.
  - **Goel et al. (2025), *"Great Models Think Alike and this Undermines AI Oversight"*, `arXiv:2502.04313`:** Introduces CAPA (error-overlap similarity), shows LLM-as-a-judge favors high-CAPA generators, and observes that supervisor–student complementarity correlates with W2S gains. Does not train a decorrelated overseer or intervene on complementarity.
  - **Spiro (2026), *"The Oracle's Fingerprint"*, `arXiv:2605.00844`:** Measures forecasting correlation (`r ≈ 0.77`) across frontier models.
  - **Kohli (2026), *"Nine Judges, Two Effective Votes"*, `arXiv:2605.29800`:** Measures `n_eff ≈ 2` among 9 NLI judges; concludes correlated errors—not aggregation rules—are the bottleneck.
  - **Begin et al. (2026), *"Preference Optimization Drives Monoculture in LLM Prediction Markets"*, `arXiv:2606.26583`:** Shows DPO alignment causes `ρ = 0.70` error correlation across agents.
  - **Gorecki & Hardt (2026), *"Does Reasoning Make Language Models Agree?"*, `arXiv:2610.41691`:** Studies effect of reasoning traces/effort on model agreement.
  - **Vishwarupe, Shadbolt & Alwazae (2026), *"A Second Judge is Not a Second Opinion"*, NeurIPS 2026 Verify-Agents Workshop:** Empirical audit of correlated judge failures.
  - **Liu (2026), *"LLMs as a Jury: Cross-Model Consensus Can Outperform Process Reward Models for LLM Reasoning"*, `arXiv:2607.10139`:** Inference-time cross-family consensus over pre-trained models; no decorrelation training.
  - **Asadolahi et al. (2026), *"Memory Reward Inflation in Self-Improving LLM Agents"*, `arXiv:2608.00017`:** Formalizes the Error-Independence Assumption (`EIA`) and proposes answer-free de-inflation algorithm `LUCID` on text-to-SQL; does not fine-tune an overseer for decorrelation.
- **Ensemble & reward-model training papers:**
  - **WARM (Ramé et al. 2024, ICML, `arXiv:2401.12187`):** Independently fine-tunes multiple RMs and averages their weights for RLHF robustness; no error-decorrelation objective against a generator.
  - **RMB: Reward Model Boosting (Fan, Ye, Hao & Mou, TMLR Sep 2026, `arXiv:2609.33221`):** Closest RM diversity work. Trains a set of reward models with a mutual diversity-promoting regularizer plus a boosted aggregator to reduce RLHF reward hacking on preference datasets (`in-distribution` and `OOD` preference benchmarks). **Why it does not pre-empt Track A:** RMB diversifies RM ensemble members relative to *each other* on scalar preference pairs to stabilize RLHF policy optimization; it never conditions on a target generator `G`'s item error profile `e_G(x)`, never compares against matched difficulty (`O_hard`) or `O_placebo`, does not measure cross-family generalization of error decorrelation in factual verification, and does not test `P(correct | O, G agree)` or causal W2S supervision.
  - **Introspective Oversight (Wang, Tang, Choi & Chowdhury, Nov 2026, `arXiv:2611.23365`):** Trains a shared-weight third-person observer head inside the same assistant model via SFT/RL/OPD to predict the assistant's deception/sycophancy from shared internal activations. Opposite architectural paradigm from external orthogonal overseers.

### 5. Weak-to-Strong (W2S) Complementarity & Theory
- **Goel et al. (2025), `arXiv:2502.04313`:** Observational evidence that lower supervisor–student CAPA similarity predicts higher W2S gains; explicitly motivates Track A Phase 4's *causal* intervention (`O*` vs `O_uni` labels on the same `S₀`).
- **Dong, Lee & Lei (2025, ICML), *"Discrepancies are Virtue: Weak-to-Strong Generalization through Lens of Intrinsic Dimension"*, `arXiv:2502.05075`:** Theoretical analysis proving student variance shrinks in the subspace of teacher–student discrepancy (`V_w \ V_s`); supports Track A theoretically without performing training experiments to *engineer* supervisor–student decorrelation.
- **Bayesian WeakS-to-Strong (2024, `arXiv:2406.03199`):** Uses Bayesian confidence aggregation over multiple existing weak models to improve W2S text classification/generation; does not train a single weak overseer to be decorrelated from `S₀`.

### 6. LLM Provenance Reasoning, Redundant Evidence, & Dependence-Aware Aggregation
- **Gao et al. (Oct 2026), *"Copies or Sources? Measuring How LLM Aggregators Count Restated Evidence"*, `arXiv:2610.06192`:** Evaluates API models on copy weight (`w = 0.06–0.42`) and tests prompt/protocol rules at inference time; defers partial shared-cause dependence and does not train judges.
- **Kawada & Kellis (Sep 2026), *"Evidence Integration in Large Language Models"*, `arXiv:2609.04290`:** Evaluates exact-repeat tool turns vs Bayes; names shared-cause panels as open future work; does not train provenance discounting.
- **Metales, Grabenheinrich & Metales (Nov 2026), *"Copies Are Not Confirmations"*, `arXiv:2611.09203`:** Evaluates news-copy susceptibility and deduplication prompts; no Bayesian log-score training.
- **Berti-Equille (Nov 2026), *"Where Is the Truth When AI Agents Disagree? Dependence-Aware Belief Propagation (BP-TD)"*, `arXiv:2611.04805`:** External Dawid-Skene belief-propagation aggregator over fixed agent predictions; shows decorrelation can help or hurt depending on correlated-bloc strength, no LLM judge training.
- **GraphEcho (Wang, Zhou, Fan & Zhang, Sep 2026), *"GraphEcho: Structural Redundancy and Evidence Provenance in LLM Graph Agents"*, `arXiv:2609.17695`:**
  - **What it trains:** Introduces **Provenance-Aware Post-Training (PAPT)** on LLM graph-traversal agents using `GraphEcho-Syn` (synthetic claims with controlled path counts vs unique study origins).
  - **Evaluation & finding:** PAPT cuts repeated walks and improves synthetic accuracy, **but** explores fewer unique sources and **lowers accuracy on real `SciFact` scientific claims** (agents learn to stop revisiting paths while missing needed evidence).
  - **Why it does not pre-empt Track B:** PAPT trains sequential graph-navigation actions (preventing revisit loops) rather than probabilistic belief calibration over explicit/implicit `IND`/`CC`/`COPY` panels against direct evidence (`q`), and its SciFact regression proves naive anti-redundancy training can collapse into under-updating—directly motivating Track B's proper log-score reward and `C_ACC` warranted-updating kill rule.

---

## Study 4 Dependence Reproduction (`scripts/dependence_study4.py`)

Verified directly against `results/study4-evidence-recall/run.jsonl` (138,240 rows; recall `C_NONE` and `C_LIVE`) on 2026-11-22:

- **Within-model 5-judge dependence (recall `C_NONE`):**
  - Mean pairwise Pearson error correlation = **0.8080** (`glm-5.2`: 0.8834, `gemma-4-26b-a4b-it`: 0.8712, `deepseek-v4-flash`: 0.8189, `qwen3.8-27b`: 0.6585).
  - Equicorrelated effective judges (`5 / (1 + 4·0.8080)`) = **1.1815** (matches `~0.81` and `~1.18`).
- **Across-family binary error dependence (recall `C_NONE`, `417` of `432` claims with decisive `p_mean != 50` in all 4 families):**
  - Cluster `φ`: `gemma–glm` = **0.6145**, `gemma–deepseek` = **0.5818**, `deepseek–glm` = **0.4851** (range **0.485–0.615**, matching `0.49–0.61`).
  - `qwen3.8-27b` pairs: `-0.0920` (Gemma), `-0.1308` (DeepSeek), `-0.0601` (GLM) (near zero / negative).
  - Mean cross-family pairwise `φ` = **0.2331** (matches `0.23`); equicorrelated `n_eff = 4 / (1 + 3·0.2331)` = **2.3540** (matches `~2.4`).
  - Joint failure (all 4 wrong): **22 / 417 = 5.28%** (`5.3%`) vs **0.92%** (`0.9%`) expected under independence (**5.75×** excess).
  - `P(correct | unanimous)` across **155** unanimous claims (`133` all-right, `22` all-wrong) = **0.8581** (`0.86`).
  - Robustness under strict majority vote non-tie rule (`t != f`, `n = 404`): `mean φ = 0.2563`, `n_eff = 2.2615`, joint failure `24/404 = 5.94%` vs `0.94%`, `P(correct | unanimous) = 131/155 = 0.8452`.

Reproduction command: `.venv/bin/python scripts/dependence_study4.py --verify` (`tests/test_dependence_study4.py` passing).

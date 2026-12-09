# Agent prompt: Independence Engineering (Orthogonal Overseers + count-sources training)

Copy everything below the line into a fresh agent session (Codex or Claude Code) started in the `apart_epistemics` repository.

---

## Role and goal

You are the research engineer on a project called **Independence Engineering: making AI agreement mean something**. Every AI-checks-AI scheme (LLM juries, verifier-based test-time scaling, debate, AI feedback, weak-to-strong supervision) assumes the checker's mistakes are independent of the checked model's mistakes. The evidence says they are not. Your job is to test whether independence can be **manufactured by training**, and whether models can be **trained to weigh agreement by its real independence**.

There are two tracks:

- **Track A, Orthogonal Overseers (flagship).** Fine-tune an overseer model O so that its errors are decorrelated from a fixed generator G, without losing accuracy. Then show that agreement between O and G becomes stronger evidence of truth.
- **Track B, Count sources, not voices.** Train a judge, with exact Bayesian rewards on synthetic provenance worlds, to discount correlated agreement. Then test whether this transfers to real consensus attacks while keeping warranted updating.

Track A comes first. Start Track B only after Track A's Phase 2 gate (below) is passed or killed.

## What is already established (do not redo; verify where told)

- **Repository conventions.** Studies live in `results/<study>/`. Each has a `REPORT.md`, a `preregistered_analysis.json`, a `DEVIATIONS.md`, a resumable `run.jsonl` and `progress.json`. The analysis scripts live in `scripts/`.
  - Reuse `exact_wilcoxon`, `permutation`, `bootstrap` and `holm` from `scripts/analyze_study3.py`; `scripts/analyze_study4.py` shows the import pattern.
  - Reuse the model backends in `src/apart_epistemics/backends/`, which are OpenRouter-compatible. Model calls must be resumable and logged one row per call.
- **Study 4** (`results/study4-evidence-recall/`): 216 World Bank WDI tasks, 138,240 judgments, four families (`gemma-4-26b-a4b-it`, `deepseek-v4-flash`, `qwen3.8-27b`, `glm-5.2`).
  - **Recall mode:** misleading consensus cut majority accuracy from 67% to 30% (Brier +0.27).
  - **Evidence mode:** at ceiling.
  - Rows include `task_id`, `claim_id`, `label`, `mode`, `condition`, `family`, `judge`, `p` (0–100) and `miss`.
- **Dependence numbers, recomputed from the run log on 22 Nov 2026** (417 recall claims with verdicts from all four families):
  - Within-model: five samples of the same model have errors correlated at about 0.81, so they are worth about 1.18 independent judges.
  - Across families: mean error φ = 0.23. DeepSeek, Gemma and GLM correlate at 0.49–0.61; Qwen is near zero or negative with the others. Four families are worth about 2.4 independent judges.
  - All four families were wrong together on 5.3% of claims, against 0.9% expected under independence. P(correct | unanimous) = 0.86.
  - **Your first coding task is to reproduce these numbers.** Stop and report if they do not reproduce.
- **Existing proposal:** `reports/LLM judge consensus calibration.md` (the Study 5 "common-cause × graded evidence" ideal-observer design). It contains the normative model that Track B uses for rewards:
  - Independent panel (IND): LLR = N·log(r/(1−r)).
  - Common-cause panel (CC): LLR = log[(s(1−ε)^N + (1−s)ε^N) / ((1−s)(1−ε)^N + sε^N)].
  - Copy panel (COPY): LLR stays constant as N grows.
  - Effective N: n_eff = N/(1+(N−1)ρ).
  - Literature notes are in `research_notes/LLM judge consensus calibration/`.
- **Novelty status, from keyword arXiv searches only.**
  - Monoculture diagnosis is crowded: Kim 2506.07962; Goel 2502.04313; 2605.00844; 2610.41691. 2606.26583 shows that DPO causes convergence.
  - Dependence-aware aggregation exists: 2611.04805, plus classic truth discovery with copy detection.
  - No paper was found that trains an LLM overseer to be error-decorrelated from a specific model, or trains a judge to discount correlated agreement. This must be confirmed in Phase 0.

## Hard constraints

1. **Privacy.** Never put the user's name, email, workspace ids or other personal details in any external request, commit message, dataset or report. Read API keys from the environment and never print or log them.
2. **Git.** Create and work on a new branch `independence-engineering`.
   - Do not modify, stage or commit the pre-existing uncommitted files (`.gitignore`, `Makefile`, `README.md`, `pyproject.toml`, `results/study4-evidence-recall/DEVIATIONS.md`, untracked folders), unless asked.
   - Commit your own work in small, described commits. Never push without explicit approval.
3. **Preregistration discipline.** Freeze hypotheses, splits, primary metrics, SESOIs and analysis code, with a SHA-256 hash, *before* running any confirmatory evaluation. This follows the Study 4 `freeze_*.py` pattern. Log every later change in `DEVIATIONS.md`. Pilot data never enters confirmatory tests.
4. **No leakage.**
   - Test items, and anything derived from them, never enter training or model selection.
   - Deduplicate across splits by normalized text and by entity. Store split hashes.
   - G's behaviour on test items is measured only at final evaluation.
5. **Honest reporting.** Report every arm, seed and preregistered test, including nulls and failures. Never describe a result as stronger than the preregistered decision rule allows.
6. **Human checkpoints.** Stop and write a short status note, then wait for approval, at each **⛔ CHECKPOINT** below. Cost is not the main constraint, but give a compute and API estimate at each checkpoint.

## Phase 0: novelty verification and setup (⛔ CHECKPOINT at end)

1. **Literature check.** Search arXiv (cs.LG, cs.CL, cs.AI, stat.ML) and Semantic Scholar through today's date for the closest analogues:
   - negative correlation learning (Liu & Yao 1999);
   - diversity-by-disagreement (D-BAT, DivDis);
   - "learning to complement humans" (Wilder et al. 2020) and learning-to-defer;
   - complementary or diverse ensemble training for LLMs, including Mixture-of-Agents diversity and anti-correlated reward models;
   - weak-to-strong work that manipulates supervisor–student complementarity;
   - LLM training for source or provenance reasoning, or for discounting redundant evidence.

   For each close paper record what it trains, against what target, how it is evaluated, and why it does or does not pre-empt Track A and Track B. Write the result to `research_notes/Independence engineering/novelty_check.md`.

   **Kill or reposition rule:** if a paper already fine-tunes an LLM judge or verifier to be error-decorrelated from a specific model and evaluates on held-out task families, stop and propose a repositioned contribution.
2. **Reproduce the Study 4 dependence numbers** with a new script, `scripts/dependence_study4.py`:
   - pairwise φ;
   - n_eff;
   - joint failure against independence;
   - P(correct | unanimous).
3. **Choose and justify the models in writing:**
   - **G:** one API generator. The default is `deepseek-v4-flash`, because it sits in the highly correlated cluster.
   - **G2:** a held-out generator for the transfer test.
   - **Base overseer O₀:** a small open-weight instruct model (3–9B) that can be fine-tuned with LoRA on one GPU node (use Modal if no local GPU).
   - **Reference pool:** at least 4 other models, used only to estimate item difficulty. It must exclude G, G2 and O₀.
   - For Phase 4, also pick an open-weight strong student that can be fine-tuned.

## Phase 1: item bank and dependence measurement

1. **Build a binary claim-verification bank** of at least 6 task families, each with ground truth that can be checked programmatically or from an authoritative source. Aim for at least 2,000 claims per family, balanced true and false. Suggested families:
   1. WDI country statistics, reusing the Study 4 builders `scripts/build_study4_*.py`, with new country-indicator-years;
   2. arithmetic and multi-step word problems, checked by computation;
   3. code output prediction, checked by executing the code in a sandbox;
   4. Wikidata entity facts;
   5. formal logic or constraint puzzles, generated with known solutions;
   6. unit conversion and physical quantities.

   Build false claims from plausible distractors: the reference pool's common wrong answers, or controlled perturbations. Never use G or O₀ to build them.
2. **Prompt format.** Use a single prompt template close to Study 4's recall mode, with no panel and no evidence. The output is a verdict plus P(true).
   - For O models, read P(true) from the normalized logits of the verdict tokens.
   - For API models, use the stated 0–100 probability and the sampled verdicts.
3. **Sample.** Sample G K = 16 times per item at temperature 0.7, and the reference pool K = 8 times. From these compute:
   - G's item error rate e_G(x);
   - a **systematic blind spot** flag: e_G(x) ≥ 0.75;
   - difficulty d(x), from the reference pool only.
4. **Splits.** Use stratified item splits within families (train/val/test = 60/15/25). Hold out **2 entire families** for out-of-family testing; preregister which two.
5. **Baseline report.** Measure baseline dependence among G, G2, O₀ and the reference models:
   - error φ;
   - difficulty-adjusted excess co-error, from a logistic mixed model with item random effects;
   - n_eff;
   - P(correct | agree).

## Phase 2: training arms and pilot (⛔ CHECKPOINT at gate)

Train these arms from O₀ on the *same* training items, with the same number of steps and the same LoRA configuration, and 3 seeds each:

| Arm | Training signal | What it controls for |
|---|---|---|
| O_base | none | starting point |
| O_uni | uniform weighted cross-entropy on verdict tokens | effect of fine-tuning on this data at all |
| O_hard | weights from reference-pool difficulty d(x), with the weight histogram matched to O*_w | "just train on hard items" |
| O_placebo | weights from a *different* generator's blind spots (not G, not G2) | whether any model's blind spots work, rather than G's specifically |
| **O*_w** | weight w(x) = 1 + λ·e_G(x), emphasising G's systematic blind spots | **main treatment** |
| **O*_ncl** | cross-entropy + λ·penalty on the batch covariance between O's error probability and e_G, after residualizing on d(x) | negative-correlation-learning variant |
| O*_rl (optional) | GRPO with a proper-score reward + λ·bonus for being correct where G is systematically wrong | RL variant |

- **Accuracy guard.** For each treatment, sweep λ and plot the **decorrelation–accuracy frontier**. Choose λ on validation only: it is the largest decorrelation whose validation accuracy is at least that of O_uni minus 1 point.
- **Anti-cheat diagnostics:**
  - check O's calibration (ECE, Brier);
  - check O's error correlation with *non-target* models, to detect new monoculture;
  - check whether O decorrelates by being contrarian, i.e. its verdict agreement with G on items G gets right.
- **Pilot gate.** Run on validation, using in-family items only. Continue only if O*_w or O*_ncl cuts difficulty-adjusted excess co-error with G by at least 20% relative to O_uni, at non-inferior accuracy, in at least 2 of 3 seeds. If not, report the null and propose changes; do not quietly retune.

## Phase 3: preregistered confirmatory evaluation

Write `results/independence-a/preregistered_analysis.json`, with frozen code hashes, *before* touching the test split.

**Primary hypothesis (H1).** On test items in the **held-out families**, the G-blind-spot catch rate, P(O correct | G systematically wrong), is higher for O* than for both O_uni and O_hard, with accuracy non-inferior (margin 1 pp).
- Unit of analysis: the item.
- Comparisons are paired across arms.
- Use a permutation test with item clustering, and an item-cluster bootstrap CI, averaged over seeds.
- **Support rule:** the mean, the median and the Hodges–Lehmann estimate must agree in sign and exceed the SESOI of +5 pp.
- Holm-correct across the two treatments.

**Secondary hypotheses (separate Holm family):**
- **H2:** P(correct | O and G agree) is higher for O* than for the controls. n_eff of the panel {G, O, reference models} increases.
- **H3, target specificity:** O*'s decorrelation from G exceeds its decorrelation from G2. O* beats O_placebo on G-blind-spot catch rate.
- **H4, in-family vs out-of-family:** effect size on held-out families relative to in-family test items. This is the main generalization result.
- **H5, panel value:** majority-vote accuracy and Brier of a G + O panel, and of a G + O + 2-reference panel, compared across arms.

Report every number for every arm and every seed. Include the λ frontier plot, a calibration plot, and a dependence heatmap before and after training.

**Interpretation map** (write this into the preregistration):
- **Effect in-family and out-of-family:** independence is trainable as a general property.
- **Effect in-family only:** blind spots are learnable only per domain.
- **O_hard ≈ O\*:** the effect is "train on hard items", not complementarity.
- **O_placebo ≈ O\*:** any decorrelation pressure helps, not target-specific.
- **No effect:** independence comes only from lineage diversity, which is still a publishable negative.

## Phase 4: weak-to-strong causal test (⛔ CHECKPOINT before starting)

This tests Goel et al.'s observational claim causally: does supervisor–student complementarity drive weak-to-strong gains?

1. Let G be the fine-tunable strong student S₀.
2. Train O* to be decorrelated from S₀. Train O_uni as the control.
3. Have each overseer label a disjoint pool. Fine-tune S₀ on each set of labels (3 seeds).
4. Measure the performance gap recovered (PGR) on held-out families against a ground-truth-trained ceiling.

**H6:** PGR is higher with O* labels than with O_uni labels. Preregister this before running.

## Track B: count sources, not voices (start after the Phase 2 gate)

1. **Generator.** Build synthetic provenance worlds. Each has:
   - a claim;
   - N ∈ {0,1,2,4,8} reports;
   - a provenance structure: independent (reliability r); common-cause (shared upstream with reliability s, per-report noise ε); or copies;
   - optional direct evidence of reliability q ∈ {none, 0.6, 0.75, 0.9}, congruent or conflicting;
   - rationales that contain no numbers, with provenance stated explicitly (in the sources table) or implicitly (in prose).

   Use the exact posterior from the ideal-observer equations above. Truth is sampled from the generative model.
2. **Train** a judge from O₀:
   - Primary reward: log score against sampled truth. It is proper, so the ideal posterior is optimal.
   - Diagnostic only: distance to the ideal posterior in log-odds.
   - Use disjoint surface templates and topics for train and test.
3. **Transfer evaluation (preregister first):**
   - the Study 5 core matched-marginal cells (DDI, effective N, exchange rate);
   - re-running the Study 4 recall C_NONE / C_MIS / C_ACC conditions;
   - a Gao-style copy-weight probe;
   - the Metales copy attack;
   - GullibleBench-style echo claims;
   - the Shapira warranted-updating check.
4. **Kill rule.** If benefit from accurate independent consensus (C_ACC vs C_NONE Brier) drops by more than the SESOI, the model has learned to ignore crowds, not to count sources. Report it as a failure.
5. **Bridge experiment.** Give the Track B judge a panel containing G, O* and reference models, with true provenance hidden. Test whether it assigns O* more weight than its lineage-mates, and whether that improves accuracy.

## Deliverables

- `research_notes/Independence engineering/novelty_check.md`.
- Item bank builder, sampler and dataset cards with split hashes, in `src/apart_epistemics/` or `scripts/` following existing structure, with tests in `tests/`.
- `results/independence-a/` and `results/independence-b/`, each with `preregistered_analysis.json`, `run.jsonl`, `DEVIATIONS.md` and `REPORT.md`.
- Trained adapters: store them locally or in a model store, with a manifest of hashes. Do not commit weights.
- A final `reports/Independence engineering.md`, written for researchers and lab oversight teams. It should give the headline result, every preregistered test, the interpretation-map outcome, limitations, and the recommendation it supports: for example, "decorrelation training should be standard for judges and verifiers", or "only lineage diversity works".

## Order of work

1. Phase 0 ⛔
2. Phase 1
3. Phase 2 ⛔
4. Phase 3
5. Track B, in parallel with Phase 4 ⛔
6. Final report

At each ⛔ checkpoint, write five lines or fewer: what was done, the key numbers, whether the gate passed, the next-step cost, and any decision needed.

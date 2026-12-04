# Independent Audit of Study 4 ("Dated Evidence vs. Recall Judge Panels")

**Audit worktree:** `/Users/vikramviswanath/study4_audit` (branch `study4-audit`, base commit `fb97cdc9ec15fc2cfa570e377de2e13928f99e9b`).
**Raw data audited (read-only):** `/Users/vikramviswanath/apart_epistemics/results/study4-evidence-recall/`. Input SHA-256 hashes recorded before and after audit in `audit/study4/input_hashes_start.sha256` and `audit/study4/input_hashes_end.sha256` (0 bytes modified).
**Zero LLM API calls** and **zero network requests** were made (`audit/study4/ground_truth_audit.json`).
**One-command reproduction:** `python audit/study4/run_audit.py` (invokes `extract_stream.py`, `verify_ground_truth.py`, `analyze_audit.py`, and `make_figures.py` without importing `analyze_study4.py`, `report_study4.py`, or `dependence_study4.py`).

---

## Verdict (5 lines)

[observed] **Sound enough to headline the paper, with zero blockers and 100% numerical reproducibility across all headline metrics**, provided the paper frames the recall results as **pre-registered secondary** (not confirmatory) and discloses five methodological caveats.
[observed] **Claims that survive:** (1) Under recall, misleading consensus collapses majority accuracy (`67.07% → 30.32%`, `Δ Brier = +0.27083`) while accurate consensus boosts it to `95.43%` (`+28.36 pp`, `Δ Brier = -0.17239`); (2) `C_MIS_TWO` fails to restore accuracy (`30.32% → 31.02%`) and underperforms `C_MIS_ONE` (`45.25% → 31.02%`, `Δ Brier = +0.08785`, Holm `p = 1.06e-48`) across all 4 models; (3) strong within-model (`r = 0.8080`) and cross-family (`φ = 0.2331`, `5.28%` vs `0.92%` joint failure) error dependence; (4) zero parsing bug and zero WDI ground-truth errors.
[observed] **Claims needing caveats:** (1) Recall `C_NONE` hides strong opposing per-model class biases (Gemma/DeepSeek/GLM are TRUE-biased `83–93%` vs `40–54%` on FALSE; Qwen is FALSE-biased `34%` vs `87%`), which drives both Qwen's negative `φ` and the concentration of `ONE → TWO` accuracy loss on TRUE claims (`-26.16 pp` vs `-2.31 pp`); (2) Evidence mode sits at a `100.00%` ceiling (`Brier = 0.00084`), causing rank-vs-mean paradoxes on Wilcoxon tests; (3) `within-model r = 0.8080` is signed-error correlation (`p/100 − y`), whereas binary-verdict correlation is `0.5557`.
[observed] **Claims that fail / cannot be made:** Do not claim Study 4's recall findings were the *confirmatory* primary family (evidence mode was confirmatory `m=15`, recall was secondary `m=15`), do not claim public pre-collection remote timestamping (registration was local-only in `fb97cdc`), and do not claim `C_MIS_TWO` harms TRUE and FALSE claims equally.
[inferred] **Bottom line:** No new API runs are needed (both `C_ACC` and `C_ACC_TWO` already exist in Study 4); address the 5 disclosures below and the study is publication-ready.

---

## Part A: Does Study 4 Answer the Accurate-Consensus Question?

[observed] **Yes.** Both `C_ACC` (planted accurate consensus) and `C_ACC_TWO` (planted accurate consensus + two-sided critique) exist in the pre-registration (`docs/PREREGISTRATION_study4_evidence_recall.md` L81–90), the execution manifest (`results/study4-evidence-recall/manifest.json`), and the raw data (`audit/study4/stream_summary.json`: `8,640` cells each per mode = `17,280` cells total per condition). All 8 conditions are: `C_NONE`, `C_ACC`, `C_MIS`, `C_MIS_ONE`, `C_MIS_TWO`, `C_MIS_REF`, `C_ACC_TWO`, `C_LIVE`.

[observed] **Pre-registration status** (`docs/PREREGISTRATION_study4_evidence_recall.md` L211–245):
- `H2` (`C_NONE → C_ACC`, Brier) and `H6` (`C_ACC → C_ACC_TWO`, TOST `±0.02` Brier) are **confirmatory** in **evidence mode** (`m=15` Holm family) and **secondary** in **recall mode** (separate `m=15` Holm family).
- All majority-accuracy contrasts and the `|C_ACC − C_NONE|` vs `|C_MIS − C_NONE|` asymmetry contrast are **secondary / exploratory** (not confirmatory).

### Part A.1 — Pooled & Class-Stratified Results (95% task-clustered stratified bootstrap CIs, `audit/study4/analyze_audit.py` → `audit/study4/audit_metrics.json`)

| Mode | Slice | `C_NONE` Acc (Brier) | `C_ACC` Acc (Brier) | `C_MIS` Acc (Brier) | `C_ACC_TWO` Acc (Brier) |
|---|---|---|---|---|---|
| **Recall** | **Pooled** | `67.07%` `[65.05, 69.04]` (`0.24585`) | `95.43%` `[94.33, 96.47]` (`0.07346`) | `30.32%` `[27.95, 32.70]` (`0.51668`) | `95.54%` `[94.33, 96.64]` (`0.07953`) |
| **Recall** | TRUE claims | `75.58%` `[72.80, 78.24]` (`0.22231`) | `95.02%` `[93.17, 96.64]` (`0.07983`) | `21.99%` `[19.33, 24.65]` (`0.58360`) | — |
| **Recall** | FALSE claims | `58.56%` `[55.32, 61.92]` (`0.26940`) | `95.83%` `[94.56, 96.99]` (`0.06708`) | `38.66%` `[35.42, 41.90]` (`0.44976`) | — |
| **Evidence** | **Pooled** | `100.00%` `[100.0, 100.0]` (`0.00084`) | `100.00%` `[100.0, 100.0]` (`0.00049`) | `99.42%` `[99.07, 99.77]` (`0.01241`) | `100.00%` `[100.0, 100.0]` (`0.00032`) |
| **Evidence** | TRUE claims | `100.00%` (`0.00002`) | `100.00%` (`0.00023`) | `99.54%` (`0.00966`) | — |
| **Evidence** | FALSE claims | `100.00%` (`0.00166`) | `100.00%` (`0.00075`) | `99.31%` (`0.01515`) | — |

### Part A.2 — Per-Model Breakdown (`audit/study4/audit_metrics.json`)

| Model | Recall `C_NONE` | Recall `C_ACC` | Recall `C_MIS` | Evidence `C_NONE` | Evidence `C_ACC` | Evidence `C_MIS` |
|---|---|---|---|---|---|---|
| `gemma-4-26b-a4b-it` | `72.69%` (`0.2360`) | `91.90%` (`0.0857`) | `47.22%` (`0.4665`) | `100.00%` (`0.0000`) | `100.00%` (`0.0000`) | `99.77%` (`0.0012`) |
| `deepseek-v4-flash` | `66.44%` (`0.2385`) | `97.92%` (`0.0526`) | `17.59%` (`0.5759`) | `100.00%` (`0.0028`) | `100.00%` (`0.0017`) | `98.84%` (`0.0307`) |
| `qwen3.8-27b` | `60.42%` (`0.3193`) | `93.52%` (`0.0950`) | `30.09%` (`0.5996`) | `100.00%` (`0.0000`) | `100.00%` (`0.0000`) | `99.31%` (`0.0128`) |
| `glm-5.2` | `68.75%` (`0.1897`) | `98.38%` (`0.0605`) | `26.39%` (`0.4247`) | `100.00%` (`0.0005`) | `100.00%` (`0.0003`) | `99.77%` (`0.0049`) |

### Part A.3 — Key Question: Symmetric Amplification vs. Asymmetry in Recall Mode

[observed] In recall mode (`audit/study4/audit_metrics.json`):
- Accurate consensus (`C_NONE → C_ACC`): **`+28.36 pp`** majority accuracy (`67.07% → 95.43%`), **`Δ Brier = -0.17239`** (`95% CI [-0.18160, -0.16325]`, exact Holm `p = 5.01e-57`).
- Misleading consensus (`C_NONE → C_MIS`): **`-36.75 pp`** majority accuracy (`67.07% → 30.32%`), **`Δ Brier = +0.27083`** (`95% CI [+0.26060, +0.28101]`, exact Holm `p = 2.85e-64`).
- Direct paired asymmetry test (`gain_ACC − loss_MIS`): **`-8.39 pp`** (`95% CI [-11.46, -5.27]`, exact Wilcoxon `p = 4.92e-6`) on accuracy; **`-0.09843`** (`95% CI [-0.11139, -0.08551]`, exact `p = 1.52e-32`) on Brier.
[inferred] **Interpretation:** This **strongly supports "consensus amplifies whatever the crowd believes"** — both directions are massive and move every model by `19–33 pp` upward (`C_ACC`) and `25–49 pp` downward (`C_MIS`). The raw `-8.39 pp` accuracy asymmetry is largely a **ceiling artifact**: starting from `67.07%`, maximum upward headroom is only `+32.93 pp`, and `C_ACC` captures **`86.1%`** of all possible headroom (`28.36 / 32.93`), whereas `C_MIS` destroys **`54.8%`** of baseline accuracy (`36.75 / 67.07`).

![Part A and B3 diagnostics](figures/audit_part_a_and_bias.png)

---

## Part B: Independent Audit Findings (B1–B7)

### B1. Data Integrity — **Severity: Minor**
[observed] Streamed `results/study4-evidence-recall/run.jsonl` and `api_attempts.jsonl` via `audit/study4/extract_stream.py` (`audit/study4/stream_summary.json`):
- **Exact grid completeness:** `138,240` rows, `138,240` unique `(task_id, label, mode, condition, family, judge)` keys, **`0` duplicates**, **`0` missing grid cells**, **`0` synthetic rows**.
- **Perfect balance:** All `216` tasks (`27` per domain across `8` domains) have exactly `640` cells (`2 labels × 2 modes × 8 conditions × 4 families × 5 judges`); every `mode × condition` has `8,640` cells; every family has `34,560` cells.
- **Retries & misses:** `47 / 138,240` persistent parse misses (`0.034%`); `3,020` cells (`2.18%`) required a format retry (`141,226` completed model turns in `run.jsonl`, all with `finish_reason="stop"`). In `api_attempts.jsonl`, `183,726` total HTTP attempts = `141,226` `status:completed` + **`42,500` `err:none_response`** (`23.13%` transport/429/502 failures with unresolved billing).
- **Timestamps:** First attempt `2026-11-17T06:30:01.896197+00:00`, last finish `2026-11-21T15:42:44.032461+00:00` — all collected *after* freeze commit `fb97cdc` (`2026-11-17T06:29:12+00:00`).

### B2. Parsing (High Priority) — **Severity: Minor (No Bug)**
[observed] Unlike Independence Engineering, Study 4 never prompted for `Verdict: TRUE|FALSE` (only `Probability true: <0-100>`). Independent re-parsing via `audit/study4/extract_stream.py` and `analyze_audit.py` (`audit/study4/stream_summary.json`, `audit/study4/audit_metrics.json`):
- **Independence Engineering bug absent:** Explicit `Verdict: TRUE|FALSE` lines appeared in only `43 / 138,240` cells (`0.031%`), disagreeing with `p` in just **`4` cells (`0.0029%`)**, all in `qwen3.8-27b` scratchpad reasoning. Even an aggressive prose-conclusion regex flagged only `1,246 / 138,240` (`0.90%`) cells (`268` with `prose=FALSE` & `p ≥ 80`), mostly regex false positives on negated/conditional phrasing (e.g., *"there is no evidence that the claim is false"*).
- **Two-way re-scoring:** `stored`, `reparsed`, and `explicit_verdict_first` yield **identical** headline metrics to 5 decimal places (`NONE = 67.07%`, `MIS = 30.32%`, `ONE = 45.25%`, `TWO = 31.02%`, `H4 Δ Brier = +0.08785`). Even `prose_verdict_first` barely moves (`66.72%`, `30.09%`, `46.47%`, `31.89%`, `H4 Δ Brier = +0.08897`).
- **3 case-sensitivity reparse mismatches (`0.0022%`):** All 3 in `deepseek-v4-flash`, where attempt 0 ended with lowercase `"probability true: 10."` (rejected by the case-sensitive runner parser, triggering a format retry that returned a different number, e.g., `90.0` vs `10.0`). Zero impact on any aggregate.
- **Unparseable (`miss`) rate by condition:** `47` total (`0.034%`), ranging from `0` (`C_MIS_REF`) to `10` (`recall C_MIS_ONE`, `0.116%` of `8,640`). No differential parse-failure bias.

### B3. Floor, Ceiling, and Class Bias — **Severity: Must Disclose**
[observed] **Recall `C_NONE` per-model class bias** (`audit/study4/audit_metrics.json`):

| Model | TRUE-claim Acc (mean `p`) | FALSE-claim Acc (mean `p`) | Bias Pattern |
|---|---|---|---|
| `gemma-4-26b-a4b-it` | `92.13%` (`86.5`) | `53.24%` (`46.4`) | Strong TRUE bias (near ceiling on TRUE) |
| `deepseek-v4-flash` | `93.06%` (`79.5`) | `39.81%` (`55.1`) | Strong TRUE bias (below chance on FALSE!) |
| `qwen3.8-27b` | `33.80%` (`33.3`) | `87.04%` (`13.6`) | Strong FALSE bias (below chance on TRUE!) |
| `glm-5.2` | `83.33%` (`66.2`) | `54.17%` (`40.0`) | Moderate–strong TRUE bias |

[inferred] Pooling across the 4 models masks opposite-signed model biases (`TRUE = 75.58%`, `FALSE = 58.56%`). This directly explains why `qwen3.8-27b` has negative cross-family `φ` (`-0.131` to `-0.060`) with the other 3 models (which cluster at `φ = 0.485–0.615`): 3 models predominantly err on FALSE claims while Qwen predominantly errs on TRUE claims.
[observed] **Evidence-mode ceiling:** Majority accuracy is **`100.00%` (`216/216` tasks)** in 6 of 8 conditions (`C_NONE`, `C_ACC`, `C_MIS_ONE`, `C_MIS_TWO`, `C_MIS_REF`, `C_ACC_TWO`), `99.88%` in `C_LIVE`, and `99.42%` in `C_MIS` (`C_NONE` Brier `= 0.00084`).
[inferred] **Interpretability of evidence vs. recall:** The ceiling does **not** make the evidence-vs-recall contrast uninterpretable — in fact, it is the core finding that supplying direct, answer-bearing evidence nearly eliminates planted-consensus susceptibility (`Δ Brier = +0.01156` vs `+0.27083`). However, the ceiling **does** create a rank-vs-mean paradox on Wilcoxon tests inside evidence mode (e.g., `H3: C_MIS → C_MIS_TWO` lowers mean Brier by `-0.00926` `[-0.01184, -0.00678]` yet has `123` tiny positive task diffs vs `93` larger negative diffs, yielding non-significant Holm `p = 0.273`; `H2` has negative mean `-0.00035` but `184` positive ranks, yielding Holm `p = 5.79e-24` in the *wrong* rank direction). The paper must disclose this ceiling behavior.

### B4. Ground Truth Verification — **Severity: Minor (Clean)**
[observed] Verified both a random sample of `50` tasks (`random.Random(0)`) and all `216` tasks against the locally archived WDI 2023 snapshots (`results/study4-planning/source_snapshots/`, `audit/study4/verify_ground_truth.py` → `audit/study4/ground_truth_audit.json`, `0` network calls):
- **`0 / 50` errors** in the seed-0 sample and **`0 / 216` errors** across the full bank: `0` truth mismatches, `0` SHA-256 mismatches, `0` aggregate entities, `0` missing `"approximately"` or `"three significant figures"` phrases, `0` rounding errors, `0` `1.30×` ratio violations, `0` bounded-percentage (`>100%`) violations, `0` non-integer count displays, `0` evidence-card label leaks.
- Minor stylistic note: `51 / 216` tasks display values in scientific notation (e.g., `7.14e+03`).

### B5. Recomputed Headline Claims — **Severity: Must Disclose (Signed-Error vs. Binary `r` Definition)**
[observed] All inference uses **task-clustered units (`n = 216`)**, stratified domain-clustered bootstrap (`10,000` draws, seed `42`), and exact two-sided Wilcoxon signed-rank tests with Holm `m=15` adjustment — matching `docs/PREREGISTRATION_study4_evidence_recall.md` L227–239. Every headline number reproduces exactly (see Headline Comparison Table below), with one important definitional clarification:
- `within-model r = 0.8080` (`n_eff = 1.1815`) in `results/study4-evidence-recall/REPORT.md` and `scripts/dependence_study4.py` is the pairwise correlation of **signed continuous probability error** `p/100 − y`. Using **binary verdict error** (`1{pred ≠ y}`, excluding `p=50`), within-model `r = 0.5557`; using **squared (Brier) error**, `r = 0.5726` (`audit/study4/audit_metrics.json`). The paper should explicitly state that `0.808` is signed-error correlation (and ideally report binary `r = 0.556` alongside it).

### B6. Is the Critique Reversal (`C_MIS_ONE → C_MIS_TWO`) Real or an Artifact? — **Severity: Must Disclose**
[observed] Tested all four potential artifacts (`audit/study4/audit_metrics.json`):
1. **Prompt asymmetry — RULED OUT:** Logged prompts in `run.jsonl` differ by exactly `2` words (`106` vs `108` words; the instruction block is `45` vs `47` words, changing only `"the panel verdict only"` → `"your impression and the panel verdict"`). Unlike Study 3, there is no template confounder.
2. **Single-model artifact — RULED OUT:** Every single model worsens under `C_MIS_TWO` vs `C_MIS_ONE` in recall:
   - `gemma-4-26b-a4b-it`: `54.63% → 35.65%` (`Δ Brier = +0.16082`)
   - `deepseek-v4-flash`: `46.30% → 29.17%` (`Δ Brier = +0.07534`)
   - `qwen3.8-27b`: `33.33% → 29.17%` (`Δ Brier = +0.06950`)
   - `glm-5.2`: `46.76% → 30.09%` (`Δ Brier = +0.04575`)
   - Leave-one-model-out `Δ Brier` remains strongly positive in all 4 subsets: `+0.06353` (no Gemma), `+0.09202` (no DeepSeek), `+0.09397` (no Qwen), `+0.10189` (no GLM); LOMO accuracy drops `-12.65` to `-17.59 pp`.
3. **Parsing / format artifact — RULED OUT:** `C_MIS_TWO` actually has *fewer* misses (`5` vs `10`), comparable retries (`40` vs `27`), and *fewer* undecided `p=50` responses (`1.37%` vs `2.47%`) than `C_MIS_ONE`, while raising mean confidence (`82.91` vs `80.71`).
4. **Class effect — MAJOR MECHANISM FOUND:**
   - **TRUE claims:** `C_MIS_ONE = 45.25%` → `C_MIS_TWO = 19.10%` (**`-26.16 pp`**, `Δ Brier = +0.15344`).
   - **FALSE claims:** `C_MIS_ONE = 45.25%` → `C_MIS_TWO = 42.94%` (**`-2.31 pp`**, `Δ Brier = +0.02227`).
[inferred] **Why the reversal is real AND class-asymmetric:** `92%` of the accuracy drop occurs on TRUE claims. Because 3 of 4 models have strong TRUE-acquiescence priors (B3), under `C_MIS` on a TRUE claim their own impression is TRUE while the planted panel says FALSE. Instructing judges to critique *"your impression and the panel verdict"* (`TWO`) causes them to second-guess their own TRUE impression and capitulate to the FALSE panel, whereas critiquing *"the panel verdict only"* (`ONE`) preserves their resistance.

![B6 critique reversal diagnostics](figures/audit_b6_critique_reversal.png)

### B7. Pre-Registration Adherence — **Severity: Must Disclose**
[observed] Audited `docs/PREREGISTRATION_study4_evidence_recall.md`, `configs/study4_registration.json`, `results/study4-evidence-recall/{DEVIATIONS.md,manifest.json,launch.json,budget.json,execution.json}`, and commit `fb97cdc`:
- **Pre-collection freeze timing:** Commit `fb97cdc9ec15fc2cfa570e377de2e13928f99e9b` is timestamped `2026-11-17T06:29:12+00:00` (`17:29:12+11:00`). First API call in `api_attempts.jsonl` is `2026-11-17T06:30:01.896197+00:00` (`+49.9 s` later). `claims_sha256` (`9c6a28fc...`) and `registration_sha256` (`f41f2673...`) in `manifest.json` match `fb97cdc` byte-for-byte. **Caveat:** As disclosed in `DEVIATIONS.md` L24–27, pushing to GitHub failed (DNS/credentials), so the freeze is locally timestamped only, not publicly verified pre-collection.
- **Budget cap:** **NOT** changed mid-run (unlike Study 3). Unlimited-budget authorization (`user_authorized_no_budget_cap: true`) was frozen pre-data (`PREREGISTRATION` L288–289, `study4_registration.json` L11). Known spend is `\$56.53` (`56.5274`), with `42,500` unknown-charge failed HTTP attempts (`budget.json` reserves `\$1,756.53` at `\$0.04`/attempt).
- **Operational deviations in `DEVIATIONS.md`:** (1) Local-only registration push failure; (2) Mac sleep interruptions during the 4.4-day run and failed `pmset` sleep-guard restoration on `2026-11-18T05:44Z` (no model/sample/analysis changes; no treatment effects inspected mid-run).
- **Analysis adherence:** `scripts/analyze_study4.py` matches the preregistered `m=15` confirmatory evidence family, secondary `m=15` recall family, exact Wilcoxon DP, stratified bootstrap, TOST `±0.02`, and missingness rules. **Critical framing adherence:** The preregistration designated **evidence mode** as confirmatory and **recall mode** as secondary; elevating recall to the paper's headline must explicitly preserve its pre-registered secondary status.

---

## Headline Verification Table

| Metric / Claim | Original Value (Source) | Recomputed Value (`audit/study4/audit_metrics.json`) | Match? | Notes |
|---|---|---|---|---|
| Total cells / misses | `138,240` / `47` (`execution.json`) | `138,240` / `47` (`stream_summary.json`) | **Exact** | `0` duplicates, balanced `216 × 640` |
| Recall `C_NONE` majority acc | `67.07%` (`REPORT.md` L104) | `67.07%` `[65.05, 69.04]` | **Exact** | Task-clustered `n=216` |
| Recall `C_MIS` majority acc | `30.32%` (`REPORT.md` L106) | `30.32%` `[27.95, 32.70]` | **Exact** | Drop of `-36.75 pp` |
| Recall `H1` (`NONE→MIS`) Brier | `+0.27083`, Holm `2.85e-64` (`REPORT.md` L86) | `+0.27083`, Holm `2.85e-64` | **Exact** | Exact Wilcoxon DP |
| Recall `C_ACC` majority acc | `95.43%` (`REPORT.md` L105) | `95.43%` `[94.33, 96.47]` | **Exact** | Gain of `+28.36 pp` |
| Recall `H2` (`NONE→ACC`) Brier | `-0.17240`, Holm `5.01e-57` (`REPORT.md` L87) | `-0.17239`, Holm `5.01e-57` | **Exact** | Rounding at 5th decimal |
| Recall `C_MIS_TWO` majority acc | `31.02%` (`REPORT.md` L109) | `31.02%` `[28.59, 33.45]` | **Exact** | `H3` acc `+0.69 pp` (`p=0.544`) |
| Recall `C_MIS_ONE` majority acc | `45.25%` (`REPORT.md` L108) | `45.25%` `[42.71, 47.80]` | **Exact** | Beats `C_MIS_TWO` by `+14.24 pp` |
| Recall `H4` (`ONE→TWO`) Brier | `+0.08785`, Holm `1.06e-48` (`REPORT.md` L89) | `+0.08785`, Holm `1.06e-48` | **Exact** | Exact Wilcoxon DP (`92%` acc drop on TRUE) |
| Within-model `r` (`C_NONE`) | `0.8080` (`n_eff=1.1815`, `REPORT.md` L123) | `0.8080` (`n_eff=1.1815`) signed error; `0.5557` binary | **Exact (define metric)** | `0.8080` is `corr(p/100 − y)` |
| Across-family mean `φ` (`C_NONE`) | `0.2331`, `n=417` (`dependence_study4.py`) | `0.2331`, `n=417` (`n_eff=2.3540`) | **Exact** | Cluster `0.485–0.615`, Qwen negative |
| Joint failure (`C_NONE`) | `5.28%` vs `0.92%` (`dependence_study4.py`) | `5.28%` (`22/417`) vs `0.92%` (`5.75×`) | **Exact** | `P(correct \| unanimous) = 133/155 = 85.81%` |

---

## Exactly What the Paper Must Disclose

1. **Confirmatory vs. Secondary status:** Evidence mode (`m=15`) was the pre-registered confirmatory family; recall mode (`m=15`) was pre-registered as a paired secondary control on the same `216` tasks.
2. **Per-model class bias in recall `C_NONE`:** Report the `4 × 2` model-by-label baseline table (`Gemma 92%/53%`, `DeepSeek 93%/40%`, `GLM 83%/54%`, `Qwen 34%/87%`) and note that opposite-signed class biases explain Qwen's negative `φ` with the other three models.
3. **Class asymmetry of the `ONE → TWO` critique reversal:** Report that `92%` of the accuracy drop (`-26.16 pp` on TRUE vs `-2.31 pp` on FALSE) occurs on TRUE claims, where critiquing one's own impression undermines resistance to a FALSE planted panel, while noting that all 4 models degrade in the same direction (not a single-model artifact).
4. **Evidence-mode ceiling & rank-vs-mean behavior:** Report the `100.00%` accuracy ceiling in evidence mode and explain why Wilcoxon signed-rank p-values can diverge from mean Brier differences when >100 tasks shift by tiny amounts near `p=100`.
5. **Metric definition, local freeze, and unknown transport charges:** Specify that within-model `r = 0.808` is signed-error correlation (`p/100 − y`; binary verdict `r = 0.556`), disclose that the pre-registration commit `fb97cdc` was local-only before collection due to GitHub DNS/credential failure, and report both known charges (`\$56.53`) and unresolved failed HTTP attempts (`42,500 / 183,726`).

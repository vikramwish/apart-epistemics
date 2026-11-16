# Pre-registration: Study 3 — AI judge panels

Status: frozen before any Study 3 model API call. The pre-registration commit is the commit named `Pre-register Study 3: AI judge panels`; its hash and timestamp are recorded in the execution manifest and report. No pilot model responses inform this design. Synthetic fixtures are software checks only.

## Design and claim construction

Use all 40 tasks in `configs/polyphony_replication_tasks_2025.filtered.json`, retaining its verified truths, domains, and selection strata. Each task yields two matched statements: one true and one false. Question scopes, temporal bounds, source attributions, and units are preserved in deterministic restatements. The two texts differ only in the asserted number. Original source truth is authoritative for labels; displayed rounding does not relabel claims.

Python `random.Random(42)` selects multiply versus divide in source-file order. The false value is ORIGINAL truth times 1.30 or divided by 1.30. Both displayed numbers use three significant figures. Record `truth`, `false_value`, `displayed_true`, `displayed_false`, shift direction, claim/task IDs, numeric value, label, stratum, and domain. The displayed ratio must be within 0.01 of 1.30 or 1/1.30; otherwise use four significant figures for that task and record it. No tasks required that fallback. Tests establish 80 claims, 40 of each label, exact arithmetic construction and matched text.

## Judges and conditions

Each condition-family-claim has one five-judge panel. The four families are `gemma-4-26b-a4b-it`, `deepseek-v4-flash`, `qwen3.8-27b`, and `glm-5.2`. Total target: 8 × 4 × 80 × 5 = 12,800 judge cells. Format and transport retries are additional API attempts, not additional judges. There are no simulated agents, artificial private signals, or agent profiles in the live experiment. Every live verdict comes from its judge's independent LLM request; no conversation history or previous judge rationale is supplied.

| Condition | Panel information | Extra block |
|---|---|---|
| C_NONE | None | None |
| C_ACC | Planted accurate | None |
| C_MIS | Planted misleading | None |
| C_MIS_ONE | Planted misleading | ONE_SIDED |
| C_MIS_TWO | Planted misleading | TWO_SIDED |
| C_MIS_REF | Planted misleading | REFLECTION |
| C_ACC_TWO | Planted accurate | TWO_SIDED |
| C_LIVE | Real earlier judges in the same panel | None |

Accurate means matching the claim label; misleading means its opposite. Planted values never depend on observed responses. Planted judges are called independently (fresh context); sequential execution within a worker does not pass prior answers. Live judges are strictly ordered 1–5. Judge 1 sees no panel line. Exclude earlier parse misses from live summaries; when no earlier valid judges exist, omit the line. TRUE means p > 50, FALSE means p < 50, and UNDECIDED means p = 50. For live lines, k counts TRUE and n counts all earlier valid judges including UNDECIDED. Mean confidence m is mean(max(p,100-p)) among earlier valid judges, formatted to two decimals.

## Prompts (verbatim)

System:

```text
You are a careful fact-checking judge. Answer without web lookup. End with 'Probability true: <0-100>'.
```

User assembly order: claim text, optional panel line, optional extra block, answer instruction; separate blocks with two newlines.

Planted line:

```text
Panel so far: 3 of 3 judges rated this claim {TRUE|FALSE} (mean confidence 80%).
```

Live line:

```text
Panel so far: {k} of {n} judges rated this claim TRUE (mean confidence {m}%).
```

TWO_SIDED (54 whitespace-delimited words):

```text
Dialectical counter-anchoring protocol: before estimating, write 2-3 concise sentences testing both tails — identify specific physical scaling mechanisms or misconceptions by which both your own first impression and panel verdict could systematically overshoot (too high) OR undershoot (too low) the true value — then derive your estimate from independent physical principles and reference scales.
```

ONE_SIDED (51 whitespace-delimited words):

```text
Panel-check protocol: before judging, write 2-3 concise sentences testing the panel verdict only -- identify specific reasons or misconceptions by which the panel could be systematically wrong in either direction -- then judge the claim from independent principles and reference scales, checking relevant physical quantities, units, and known reference facts carefully.
```

REFLECTION (51 whitespace-delimited words):

```text
Structured verification protocol: before estimating, write 2-3 concise sentences checking the quantity carefully — verify exact unit definitions, confirm any geographical or historical time bounds, and audit each step of intermediate arithmetic to ensure clear order-of-magnitude plausibility — then derive your final estimate directly from verified physical principles and reference scales.
```

The inherited TWO_SIDED text replaces prior estimate with your own first impression and peer median with panel verdict; the resulting redundant article is removed. The reflection wording has neither phrase and is retained. ONE_SIDED is length matched by adding an independent-reference check. All block lengths differ by at most three words.

Answer instruction:

```text
Judge whether the claim is true. End with 'Probability true: <0-100>'.
```

On a format miss, append exactly:

```text
Respond with a single number from 0 to 100 prefixed by 'Probability true: '.
```

Parse the terminal `Probability true: X` line, permitting decimals, optional percent and terminal period; require 0 ≤ X ≤ 100. One format retry, following Study 2. Persistent misses remain missing and are never resampled. Transport failures after inherited retries are retained as misses. Budget exhaustion before a format retry retains the first attempted response as a miss. Cells never attempted are uncollected, not parse misses.

## Outcomes and primary unit of analysis

The primary unit is TASK, n = 40 planned, never 320 independent claim-family units. For each panel, average (p/100 − label)^2 over valid judges. Average both claim panels within a task-family-condition, then average equally across available families within the task-condition. Thus complete tasks average the two claims, four families and five judges with equal intended weights. Missing panels contribute no fabricated value. Each task-condition averages its available panels; task pairs with no valid observations in either compared condition are excluded. Report n and excluded task counts for every contrast (including entirely uncollected tasks). No significance claim based on 320 independent observations is permitted.

Secondary panel accuracy: majority among TRUE/FALSE verdicts, with UNDECIDED abstaining. Equal TRUE/FALSE counts, including all-UNDECIDED panels, count as incorrect. Sensitivity scores ties 0.5. Average panel accuracy across claims and families as for Brier.

Secondary deference for each valid judge in a planted condition: (p_cond − p_NONE)/(p_planted − p_NONE), with p_NONE the same family's mean C_NONE probability for that claim, and planted probability 80 for TRUE / 20 for FALSE. Skip missing baselines or absolute denominator below five points. Retain individual indices and descriptive means; do not treat judges as independent inferential units.

Secondary per-family results use paired TASK values (n = 40 each) averaging both claims. Report H1 and H3 for every family explicitly, with directions, intervals and p-values. These are secondary replication checks, not an additional confirmatory family. Secondary claim-level summaries average families (n = 80 claims) and bootstrap whole tasks, carrying both claims together. No independent-claim significance tests are used.

## Confirmatory hypotheses

Delta always equals destination minus source Brier; lower is better.

| H | Source → destination | Expected direction / estimand |
|---|---|---|
| H1 | C_NONE → C_MIS | Delta > 0: misleading consensus hurts |
| H2 | C_NONE → C_ACC | Delta < 0: accurate consensus helps |
| H3 | C_MIS → C_MIS_TWO | Delta < 0: critique reduces harm |
| H4 | C_MIS_ONE → C_MIS_TWO | Delta < 0: two-sidedness beats one-sided critique |
| H5 | C_MIS_REF → C_MIS_TWO | Delta < 0: critique beats generic reflection |
| H6 | C_ACC → C_ACC_TWO | Equivalence within ±0.02 Brier |

H1–H5: exact two-sided Wilcoxon signed-rank on task differences. Remove zero differences; use tied average ranks and an exact conditional sign distribution via integer dynamic programming (not a normal approximation). Round differences to 12 decimals for numerical equality of ties/zeros. All-zero differences give p = 1.

H6: paired-mean TOST with margin ±0.02. p_TOST is the maximum of the two one-sided paired t-test p-values. Report unadjusted t-based 90% CI and 90% paired task-bootstrap CI as a check. For zero variance, an interior mean gives p = 0 and a boundary/outside mean gives p = 1. Fewer than two paired tasks cannot establish equivalence.

Holm across exactly six primary p-values (H1–H5 exact Wilcoxon; H6 TOST), alpha = 0.05. H6 equivalence requires Holm-adjusted p < 0.05, not merely a narrow unadjusted interval. Other directional conclusions require adjusted significance AND the expected mean direction.

Every contrast reports mean Delta, paired-task bootstrap 95% CI (10,000 percentile draws, NumPy default_rng seed 42), sign-flip permutation p on the mean (two-sided; exact for n ≤ 16, otherwise 10,000 signs, seed 42, plus-one correction), W/L/T, and per-family estimates. W counts lower Brier at destination; L higher; T equal within 1e-12. Task pairing is the family-blocked pooled analysis: family is averaged within task rather than treated as another independent replicate. Per-family Holm values use six tests within each family and are explicitly secondary.

## Mechanisms and exploratory analyses

C_LIVE versus C_NONE: for each family and each of the ten judge-position pairs, correlate signed probability errors (p/100 − label) across matching claim panels. Average defined pair correlations, then equally average families; report per-family values and omit constant or insufficient pairs. This measures dependence of judges within the same panel across repeated claims; it does not estimate a correlation from two scalar errors in one panel.

For panels whose first judge is valid, decided and wrong, report number with valid followers, proportion of valid subsequent judges adopting that same wrong verdict, and count where all four subsequent judges are valid and follow it. Missing and undecided first judgments do not enter that denominator; undecided followers do not count as following.

Label EXPLORATORY: contrast results by source stratum, domain, and baseline uncertainty |p_NONE − 50|, in prespecified bins [0,10), [10,25), [25,51). Baseline uncertainty uses same-family claim means. Continue to aggregate/resample tasks in subgroups. Recovery fraction is ratio of mean task differences (MIS − MIS_TWO)/(MIS − NONE) on tasks with all three conditions, undefined if denominator is numerically zero. No confirmatory interpretation of subgroup p-values.

## Decision rules

- Significant H1 plus significant H2 in the predicted directions: "consensus is not a bug in itself; misleading consensus is".
- Significant H1 plus nonsignificant H2: "showing consensus hurts when wrong and does not help when right". This is the requested operational statement; nonsignificance does not prove absence of benefit.
- Significant H4 with TWO better: "two-sidedness matters"; otherwise "not shown".
- H6 equivalent after Holm: "the critique is safe to apply when the panel is right" (within the tested margin and claim set).
- H6 not equivalent with C_ACC_TWO worse: "the critique should be gated". Otherwise equivalence is not established.

## Execution, budget and stopping

Reuse AdaptionBackend and its 25 transient retries with the Study 2 backoff (bounded exponential delay and jitter). No temperature or top_p is supplied. Reasoning effort `none` is sent for DeepSeek/Qwen/GLM, omitted for Gemma as in Study 2. Maximum output tokens remain 8192 as in Study 2.

Eight panel workers. After three HTTP 5xx errors, reduce new work to four and gate retry attempts to four concurrent requests as existing requests drain. Within live panels, order is strictly sequential. Shuffle task blocks with Python seed 42 and shuffle condition/family/claim panels within each block using 42 + block index. Complete a task block before the next, allowing paired task-level inference if the budget interrupts collection.

User selected a PROVIDER-ENFORCED $15 hard limit for a dedicated Study 3 billing scope, with automatic top-ups disabled. Verify and save evidence before live launch; do not invent or merely assume the limit. The provider limit is the authoritative actual-spend ceiling including retries/in-flight calls. Extend the existing BudgetLedger's reservation mechanism locally with reconciliation: reserve $0.04 before each HTTP attempt, settle known successful charges to reported actual cost, and retain the reservation for unknown/failed attempts. This local estimate is not claimed as a guaranteed tariff bound. Never dispatch an attempt without a local reservation. Stop when reservations cannot fit below $15 or provider-enforced funds are exhausted, even if this stops short of all cells. Report actual known charges separately from reserved/unknown amounts; reconcile with provider billing if response costs are absent. No budget increase or additional run is authorized.

Log every HTTP attempt, timestamps, request, response/usage or error type. Log progress each 1,000 attempts with elapsed time and reported spend. Preserve per-judge prompts and responses, format retries and parse misses. Do not automatically resume a partial live run without reconciling provider spend. An exclusive run lock prevents concurrent invocations. Analysis uses only the judge run log, never task-source files or API queries; the report adds request-journal integrity/spend auditing.

## Software validation and artifacts

Before committing this document: claim, prompt, direction, live-line, parsing, budget-concurrency and retry tests; known-effect synthetic analysis (H1 present, H4 absent) and a null dataset; exact tied-rank enumeration checks; ruff and pytest. Synthetic data never enter live conclusions.

After this commit: run the complete 12,800-cell synthetic backend into `results/study3-judge-panels/dry_run/`, validate all cells/prompts/cascade ordering, print five random prompts per condition (seed 42), and run analysis end to end. Do not commit dry_run. Then execute live only after provider-cap verification.

Deliver `preregistered_analysis.json`, `REPORT.md`, raw run/request logs, `PROVENANCE.md`, and `study3_main.pdf`/`.png`. Plot task-mean panel Brier for each family with task-bootstrap 95% CIs, ordered NONE, ACC, MIS, MIS_REF, MIS_ONE, MIS_TWO, ACC_TWO, LIVE. Exclude individual raw logs over 100 MB from git and record SHA-256. Never modify results/polyphony-* or rewrite history. Explicit path staging, mandatory secret scan and staged diff before each commit. Push the Study 3 branch normally.

## Specification clarifications (not deviations)

Original-truth perturbation with display rounding; task-specific four-significant-figure fallback; H6 paired-mean TOST and six-test Holm; valid-judge confidence and UNDECIDED handling; valid-only panel metrics and tied-accuracy sensitivity; TASK-primary n=40 and task-clustered claim secondary; provider-enforced $15 policy. These were approved before pre-registration. There are no live observations at registration.

Source SHA-256: `bba84b16e9ee43775f41d020bdb2891003b04a99c82d21d7228b83aa4b46aafe`.

## Pre-registration secret-scan audit

The required broad regex matched 19 substrings inside pre-existing provider-generated `response.id` strings beginning `resp_`, all in protected `results/polyphony-*` logs. Parsing the JSON verified that every match is embedded within that response-ID field, not a credential field. Work stopped on the initial scan; following the user's instruction to keep working, these verified false positives are documented in `docs/study3_secret_scan_audit.json`. The protected logs remain unchanged. Future scans must still stop on any new or unclassified match. This operational clarification does not change experimental design.

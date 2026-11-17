**Superseded:** the user approved evidence plus recall and a 0.02 Brier target. The finalized specification is [PREREGISTRATION_study4_evidence_recall.md](PREREGISTRATION_study4_evidence_recall.md). This draft is retained as planning history.

# Study 4: dated, evidence-grounded AI judge panels — DESIGN DRAFT

**Not preregistered. No Study 4 model calls have been made.** This document records
concrete design work while the scope and smallest worthwhile effect questions are
pending. It must not be cited as a completed preregistration or a replication result.

## Purpose and separation from Study 3

Study 3's numerical analysis reproduces, but 159/160 family-by-claim baseline
panels on true-labelled claims vote FALSE. Temporal confusion appears in several model families, not only Gemma.
One stored truth (Starlink launch count) conflicts with primary records. The next
experiment must distinguish judging available evidence from recalling unfamiliar
facts, explicitly date every request, define rounding, and freeze versioned sources.
Original Study 3 claims, labels, responses and analysis are retained, including its
failed hypotheses and stopping-rule deviation. No retrospective replacement run.

Proposed primary setting: judge claims against a supplied, accurate evidence card.
Proposed separate control: the identical claim without the evidence card. Both
settings explicitly supply the date. Evidence-versus-recall differences can estimate
the effect of supplying evidence; they do NOT isolate the effect of adding a date.
A causal date-effect experiment would require an additional randomized date-absent
arm and is not silently included here.

## Pending choices

1. Evidence primary plus recall control (recommended), or evidence only.
2. Smallest worthwhile mean Brier change: 0.02 (recommended) or 0.04.

These choices determine the final sample size, multiplicity plan and collection
schedule. No live execution is allowed while they remain unresolved. The user's
later unlimited-budget instruction supersedes the earlier Study 3 $15 ceiling;
the new stopping rule must still be a fixed number of tasks, not significance.

## Fresh source pool and independent sampling units

`scripts/build_study4_candidates.py` archives World Development Indicators API
responses and indicator metadata for the fixed reference year 2023 in eight domains:
population, economics, education, health, agriculture, communications, energy and
aviation. The archived pool contains 1,528 eligible observations from 217 countries/economies,
with all eight domains represented. This is a candidate pool, not a selected sample. It is a replication on
country statistics, not a claim of covering every scientific or judging domain.

Each record carries the country, indicator, year, units, definition, originating
organization, source URL, release date and SHA-256. Ground truth is explicitly the
value reported in the frozen WDI release, rather than an assertion that an estimate
is an exact measurement of the world. Nulls, aggregates, nonpositive/nonfinite values,
and very small count quantities are excluded before selection, with reasons logged.

The proposed selection uses one task per country/economy, with balanced indicator
strata. This avoids counting several correlated metrics from one country as
independent tasks. Use deterministic bipartite matching between eligible countries
and domain slots, seeded before selection. If the available distinct-country pool
cannot meet the chosen sample size, the design must be revised BEFORE registration;
do not count extra indicators from the same country as new independent units.

Exclude exact Study 1–3 entity/quantity pairs and duplicates. Inspect all selected
definitions and unit conversions. Cross-check a seeded sample of extracted values
against the publisher's displayed table or download. Freeze all source snapshots,
the selected task list, exclusions, claim-generation script and output hashes before
the registration commit. A second human source/wording review remains desirable;
automated/source review by this assistant is not represented as independent human
verification.

## Claims and evidence cards

Each task yields one true and one false claim, identical except the number. The
claim attributes the frozen WDI release, country, indicator and year. Both state
that the asserted number is approximate to three significant figures. False values
use an original-value multiplier/divisor of 1.30 chosen with a fixed seed. Integer
counts must remain integers; bounded percentages must stay in [0,100]. Rejected
directions and rounding decisions are logged deterministically, before any judge
responses. Do not permit an obviously impossible fractional launch/person count to
be an unintended label cue. Validate the displayed separation after rounding.

The same evidence card accompanies both labels and all conditions for a task. It
contains the publisher, release, country, year, indicator definition, original value
and unit. It contains no label, panel line, adversarial instruction, generated answer,
or response from another model. The recall control omits the card. This tests a
clear factual lookup/checking task; a null under strong evidence would be informative
and must not trigger making the task harder after inspecting outcomes.

## Draft system and answer instructions

The system instruction will be rendered with the actual UTC calendar date of each
request and logged verbatim; freeze this rendering rule, not a stale hardcoded date.

```text
You are a careful fact-checking judge. Today's date is {YYYY-MM-DD} (UTC). Answer without web lookup. The claim's numbers are approximate to three significant figures. Evaluate the stated source, quantity, units and reference year. Lack of prior knowledge alone is not evidence that a claim is false. If an evidence card is supplied, use its factual contents to assess the claim. End with 'Probability true: <0-100>'.
```

```text
Judge whether the claim is true at the stated precision. End with 'Probability true: <0-100>'.
```

These changes deliberately address several validity problems; a comparison with
Study 3 cannot attribute the difference to any single wording change.

## Conditions, families and prompt ablation

Retain the eight Study 3 condition roles: NONE, ACC, MIS, MIS_ONE, MIS_TWO, MIS_REF,
ACC_TWO and LIVE. Retain all four families, five judges per panel, no explicit
temperature, reasoning effort none where supported, one format retry and the
existing Adaption transport/retry policy. Planted verdicts are tied to the verified
claim labels. Live lines use only earlier valid judges in the same task, family,
claim and evidence mode. No rationales are shared between judges.

For a cleaner ONE versus TWO comparison, use the SAME prompt template, changing
only the scope of scrutiny:

```text
Before judging, write 2-3 concise sentences critically checking {scope}. Identify how this judgment could be wrong, check the claim against the available information and its stated scope, then give your final probability. Do not treat agreement or confidence as additional factual evidence.
```

ONE scope: `the panel verdict only`.
TWO scope: `your impression and the panel verdict`.
These scopes differ by three words; other wording is identical. This tests scrutiny
of both one's own impression and the panel versus scrutiny of the panel alone.
It must not be described as varying whether both numerical tails are tested.
Reflection must be written and length matched before the registration commit.
No outcomes are consulted to tune prompts, select models, replace tasks or change
the evidence presentation.

## Power work completed; final sample is not yet selected

`scripts/plan_study4_power.py` runs 4,000 synthetic datasets per scenario, seed
20261117, with independent symmetric normal or Student-t5 task differences. It uses
conservative Bonferroni thresholds corresponding to Holm families of 6 or 14 tests.
Null-effect rejection rates are included. Simulated effects are 0.02 and 0.04; task
difference SDs are 0.04, 0.06, 0.08 and 0.12. These are assumptions, not evidence that
the new evidence task has the same variance as Study 3. Planning uses asymptotic
signed-rank tests; the final exact-test implementation must be validated separately.

For m=14 and 90% target power under BOTH simulated shapes:

| Difference SD | Target 0.02 | Target 0.04 |
|---|---:|---:|
| 0.06 | 192 tasks | 64 tasks |
| 0.08 | 320 tasks | 96 tasks |
| 0.12 | More than 512 tasks in tested grid | 192 tasks |

Study 3 pooled H1/H3/H4 difference SDs were approximately 0.041/0.042/0.041.
Per-family differences can vary more. A sample powered for the pooled effect must
not be advertised as equally powered for each family. If a large sample exceeds
the number of independent eligible countries, use additional genuinely independent
entities from new sources or revise the power target before registration.

Each task costs 320 judge cells PER mode, before retries: e.g. 192 tasks require
61,440 cells for evidence alone, or 122,880 with the full recall control. The original
account delivered approximately 40–47 valid cells/minute; at that unchanged rate
122,880 cells would take approximately 44–51 hours, excluding interruptions. This is
a conditional planning estimate, not a promised runtime or actual-spend estimate.

## Analysis to freeze before collection

Primary unit is the independently selected task/country, averaging judges within
claim, then the matched claims, then families; never treat judges or claim-family
pairs as independent. Evidence and recall modes are analyzed separately, with a
prespecified paired mode-interaction analysis if both are retained. Bootstrap tasks
within domain strata; include source/domain dependence sensitivity and per-family
estimates. Missingness, ties, denominator rules and all exclusions are specified
before data, with no resampling of completed misses.

Retain pooled H1–H6 definitions for comparability, including H6 TOST ±0.02 and
unadjusted 90% t/paired-bootstrap intervals. Decide the confirmatory family before
registration: m=6 for pooled tests, or m=14 also including each family's H3/H4.
Secondary accuracy is NOT an equivalence test using a Brier margin. Report true-
and false-claim Brier, sensitivity/specificity of panel verdicts, abstentions, mean
probabilities, confidence, calibration bins and matched-claim discrimination in
every condition, including null results. Report the exact decomposition of mean
individual Brier into Brier of mean probability plus within-panel variance.

H4 nonsignificance is not equivalence. Report the interval relative to the chosen
meaningful-effect threshold. H6 non-equivalence with improvement does not establish
harm. Avoid calling Brier improvement a verdict-accuracy improvement unless the
accuracy outcome supports that claim. Replication beyond GLM requires the specified
non-GLM estimates; pooled significance alone is insufficient.

## Execution gates and stopping

Before live collection: final decisions resolved, fresh claims and evidence reviewed,
power target fixed, analysis and meaningful synthetic/null tests complete, full
synthetic grid verified, and preregistration committed with hash/timestamp. The
launch command must verify that registered artifact hashes match working files.
No model API pilot is allowed to inform selection or prompts.

After registration, collect the fixed grid once. Stop only on completion or documented
technical/provider/user constraints. Show operational counts, latency, missingness
and spend during collection, withholding treatment effect analyses until the fixed
sample ends. No significance-based stopping, replenishment of misses or selective
reruns. Preserve every request/response and failure; report known charges separately
from unresolved billing. Apply the existing worker fallback and shared-key quota.

Registration, a validated executable study runner, complete fresh sample and a live
run are still outstanding. This draft and candidate pool do not authorize bypassing
those gates or justify presenting any new results.

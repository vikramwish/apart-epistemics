# Study 3 — preliminary submission snapshot

Cutoff: 2026-11-16T10:45:03.505603+00:00 (16 November 2026, approximately 9:45 pm AEDT). Collection continues; this file and its accompanying outputs are a frozen snapshot, not the final study.

## Paste-ready results paragraph

We preregistered an eight-condition experiment in which four LLM families independently judged matched true and false factual claims, manipulating displayed panel consensus and critique prompts. At the submission snapshot, 2,048 of 12,800 planned judge observations had been collected across seven of 40 tasks; six task blocks were complete and the seventh was incomplete. There were two parse misses. The task-level analysis estimated that misleading consensus increased Brier score by 0.067 relative to no consensus (95% task-bootstrap CI 0.044 to 0.092; Holm-adjusted p = 0.094). None of the six preregistered primary tests passed the multiplicity-adjusted threshold. The incomplete task produced substantial instability in the estimated benefits of accurate consensus and critique. These results are preliminary and do not establish the confirmatory hypotheses.

## Required limitations and deviations paragraph

Collection was constrained by provider rate limits. The original $15 stopping rule was reached by conservative reservations for failed requests; after partial results had been examined, the user authorized removing that cap and continuing collection, including rotation across four API keys. This is a post-registration stopping-rule deviation, not a prospectively registered amendment. The planned task sample, claims, conditions, prompts and analysis definitions were retained. A model-specific validity concern was also observed: Gemma assigned 0% probability to all 60 baseline judgments in the initial six-task snapshot, and inspected explanations incorrectly treated December 2025 as future. Therefore some apparent effects may reflect temporal confusion rather than sensitivity to panel information. Partial-task estimates can additionally compare different available claim/family compositions across conditions. No claim of successful replication, established two-sidedness, or demonstrated equivalence is made.

## Primary results at the fixed cutoff

Delta = destination minus source Brier; lower is better. All seven tasks contribute to each contrast, but the seventh is incomplete. Confidence intervals are unadjusted task-bootstrap intervals; hypothesis decisions use Holm-adjusted p-values. H6 uses TOST, so its p-value tests equivalence, not improvement.

| H | Contrast | Delta Brier | 95% bootstrap CI | Holm p |
|---|---|---:|---|---:|
| H1 | C_NONE → C_MIS | +0.0668 | [+0.0438, +0.0922] | 0.0938 |
| H2 | C_NONE → C_ACC | -0.0142 | [-0.1021, +0.1229] | 1.0000 |
| H3 | C_MIS → C_MIS_TWO | +0.0575 | [-0.0547, +0.2241] | 1.0000 |
| H4 | C_MIS_ONE → C_MIS_TWO | +0.0645 | [+0.0003, +0.1456] | 0.7812 |
| H5 | C_MIS_REF → C_MIS_TWO | +0.0546 | [-0.0395, +0.1951] | 1.0000 |
| H6 | C_ACC → C_ACC_TWO | -0.0807 | [-0.1691, +0.0170] | 1.0000 |

## Additional complete-task sensitivity (not the preregistered primary analysis)

This diagnostic excludes the unfinished seventh task to compare balanced, fully collected task blocks. Each of the six complete blocks has all 320 planned judge cells, while the original parse-miss rules remain in force. This analysis was added after seeing the partial results and must be labelled a sensitivity analysis.

| H | Delta Brier, six complete tasks | Holm p |
|---|---:|---:|
| H1 | +0.0719 | 0.1875 |
| H2 | -0.0790 | 0.1875 |
| H3 | -0.0201 | 1.0000 |
| H4 | +0.0286 | 1.0000 |
| H5 | -0.0095 | 1.0000 |
| H6 | -0.1221 | 1.0000 |

## Figure caption

**Preliminary Study 3 results at the 16 November 2026, 9:45 pm AEDT snapshot.** Task-averaged panel Brier score by condition and model family; lower is better. Intervals are 95% percentile bootstrap confidence intervals resampling tasks (10,000 draws, seed 42). Seven tasks have data, with six complete and one incomplete; condition/family availability varies within the incomplete task. The planned study includes 40 tasks. These are interim descriptive estimates and must not be read as confirmatory evidence.

## Files to submit

- `SUBMISSION_READY.md`: this results text, limitations, primary table, sensitivity table and caption.
- `study3_submission_main.pdf` / `.png`: explicitly labelled preliminary figure.
- `preregistered_analysis.json`: frozen primary analysis of this snapshot.
- `complete_task_sensitivity.json`: labelled post hoc diagnostic.
- `OPERATIONS.md`: operational changes and deviations.
- Pre-registration commit: `b2ffa95953a96178a0ac0f4ba59f658cfc3f298f`, timestamp `2026-11-16T19:54:45+11:00`.

Before the 11 pm deadline, a later fixed-cutoff snapshot may replace this one; do not combine counts or estimates from different cutoffs, and do not select the cutoff based on significance. Suggested final cutoff: 10:40 pm AEDT, leaving 20 minutes to upload.

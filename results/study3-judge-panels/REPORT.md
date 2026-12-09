# Study 3: AI judge panels

Live LLM judge results.

## Integrity

```json
{
  "judge_cells": 12800,
  "expected_cells": 12800,
  "misses": 8,
  "tasks_observed": 40,
  "first_judge_started_at": "2026-11-16T09:01:56.842617+00:00",
  "last_judge_finished_at": "2026-11-16T15:26:05.557672+00:00",
  "synthetic": false,
  "stopped_budget": false,
  "api_attempts": 15861,
  "reported_spend_usd": 6.8468742859399905,
  "unknown_charges": 2575,
  "final_workers": 4,
  "budget_cap_usd": null,
  "elapsed_s": 15547.197785208991,
  "first_api_call": "2026-11-16T09:01:56.843047+00:00",
  "last_api_call": "2026-11-16T15:26:05.556155+00:00"
}
```

Pre-registration: `b2ffa95953a96178a0ac0f4ba59f658cfc3f298f`.

## H1-H6

Δ = destination minus source; lower Brier is better. W/L/T counts lower/higher/equal Brier. H6 uses TOST; other primary p-values use exact Wilcoxon.

| Hypothesis | n tasks | Mean Δ Brier | 95% task bootstrap CI | Raw p | Holm p | W/L/T |
|---|---:|---:|---|---:|---:|---|
| H1 | 40 | 0.037929812499999986 | [0.026051635937499984, 0.05091482031249998] | 3.48027e-08 | 1.74014e-07 | 6/34/0 |
| H2 | 40 | -0.0584439375 | [-0.07172007500000001, -0.04578942031250001] | 2.54659e-11 | 1.52795e-10 | 39/1/0 |
| H3 | 40 | -0.03275746874999999 | [-0.045334666406249974, -0.019592351562499995] | 4.15331e-06 | 1.66133e-05 | 33/7/0 |
| H4 | 40 | -0.0014269062499999957 | [-0.013492803124999996, 0.01198519921875] | 0.571704 | 1 | 21/19/0 |
| H5 | 40 | -0.02358921874999999 | [-0.03538510468749999, -0.011632698437499997] | 0.000107966 | 0.000323899 | 31/9/0 |
| H6 | 40 | -0.09117454625 | [-0.10859010249999997, -0.07256347885937502] | 1 | 1 | 38/2/0 |

H6 intervals: {"p": 0.9999999986579572, "ci90_t": [-0.10682442422274868, -0.07552466827725132], "ci90_bootstrap": [-0.10596209556249998, -0.07590183924999999]}

## Secondary per-family H1/H3

| Family | H | n tasks | Δ | 95% CI | p | Holm p (within family) |
|---|---|---:|---:|---|---:|---:|
| deepseek-v4-flash | H1 | 40 | 0.052457499999999976 | [0.026779256249999998, 0.08337755625] | 0.00010459158875164576 | 0.0005229579437582288 |
| deepseek-v4-flash | H3 | 40 | -0.01085775 | [-0.02867902499999998, 0.006144724999999986] | 0.1423485195809917 | 0.4270455587429751 |
| gemma-4-26b-a4b-it | H1 | 40 | 0.0 | [0.0, 0.0] | 1.0 | 1.0 |
| gemma-4-26b-a4b-it | H3 | 40 | 0.00998774999999999 | [-0.005049906250000004, 0.03353141249999999] | 0.1240234375 | 0.744140625 |
| glm-5.2 | H1 | 40 | 0.043343249999999986 | [0.022412837499999984, 0.06643711875000001] | 0.00014039414600119926 | 0.0004211824380035978 |
| glm-5.2 | H3 | 40 | -0.11154137499999998 | [-0.13635606875, -0.084868190625] | 7.839844329282641e-09 | 4.703906597569585e-08 |
| qwen3.8-27b | H1 | 40 | 0.0559185 | [0.035343106250000006, 0.0781938] | 9.856157703325152e-07 | 4.928078851662576e-06 |
| qwen3.8-27b | H3 | 40 | -0.0186185 | [-0.04553747499999999, 0.009275012500000002] | 0.11836901579226833 | 0.4734760631690733 |

## Mechanisms

```json
{
  "C_NONE": {
    "mean_pairwise_error_correlation": 0.947771157194568,
    "per_family_correlation": {
      "deepseek-v4-flash": 0.9633219389193177,
      "glm-5.2": 0.9097979715724464,
      "gemma-4-26b-a4b-it": 1.0,
      "qwen3.8-27b": 0.9179647182865078
    },
    "wrong_first_panels_with_valid_followers": 151,
    "all_four_follow_wrong_first": 133,
    "follower_fraction": 0.9668874172185431,
    "valid_followers": 604
  },
  "C_LIVE": {
    "mean_pairwise_error_correlation": 0.9648415497353383,
    "per_family_correlation": {
      "glm-5.2": 0.9496595890129675,
      "deepseek-v4-flash": 0.9634849665657219,
      "qwen3.8-27b": 0.9462459553225344,
      "gemma-4-26b-a4b-it": 0.9999756880401295
    },
    "wrong_first_panels_with_valid_followers": 155,
    "all_four_follow_wrong_first": 140,
    "follower_fraction": 0.9629032258064516,
    "valid_followers": 620
  }
}
```

## Decision rules

not shown

consensus is not a bug in itself; misleading consensus is

equivalence not established

## Secondary accuracy and task-clustered claim results

See `preregistered_analysis.json` for full accuracy contrasts, tie sensitivity, and claim-level task-clustered CIs.

## Exploratory results

EXPLORATORY: stratum, domain and baseline uncertainty results are in `preregistered_analysis.json`. These are not additional confirmatory claims.

Recovery fraction: 0.8636338170667204

## Prompt word counts

TWO_SIDED: 54; ONE_SIDED: 51; REFLECTION: 51 (whitespace-delimited).

## Deviations

Some request charges are unknown; reported spend is a lower bound. Provider billing reconciliation is required for actual total spend.

# Operational deviations and diagnostics

- Pre-registration commit: b2ffa95953a96178a0ac0f4ba59f658cfc3f298f (2026-11-16T19:54:45+11:00).
- Provider-enforced $15 cap is user-attested in this thread, not independently verified in provider UI. Evidence source is recorded in provider_limit_evidence.json.
- Local DNS configuration was unavailable. A process-local DNS-over-HTTPS resolver through 1.1.1.1 supplies addresses while retaining the original HTTPS hostname and certificate verification. No system DNS settings or model request parameters were changed. Wrapper source is preserved alongside this note.
- The initial request journal recorded exception types without HTTP status. After the user authorized diagnosing/fixing the failures, the run was interrupted gracefully: active panels drained and all successful responses were verified present in saved judge records.
- Resumed at 2026-11-16T09:08:50.803953+00:00 after 402 HTTP attempts. Known reported charges: $0.14350323178. All 146 unknown-charge attempts retained the original $0.04 reservation; no failed request was assumed free. Total retained reservations: $5.98350323178. See resume_reconciliation.json.
- Operational code now records redacted error messages and HTTP statuses, and permits restart only when journal attempts match ledger attempts, every successful response is saved, and known charges plus full unknown allowances reconcile to the ledger. Completed judges are never resampled.
- Because pre-resume statuses were absent, restart conservatively counted old transient failures toward the four-worker fallback. This extends the fallback beyond confirmed 5xx errors and is an operational deviation. Models, prompts, claims, number of judges, outcome definitions and analysis remain unchanged.
- Post-resume diagnostics identified HTTP 429 with: "Inference rate limit reached for this user; retry after 60 seconds". Of the first 50 post-resume attempts, 49 succeeded and one hit this quota. Account rate limits, not generation latency, are the bottleneck. Existing Adaption retry/backoff policy is retained.
- Broad secret scan produced 19 pre-existing response-ID false positives, audited in docs/study3_secret_scan_audit.json. No protected polyphony result file was modified.
- GitHub push was attempted but authentication was unavailable. No history rewrite or force-push was attempted.
- User subsequently created three additional keys, configured locally as ADAPTION_API_KEY2, ADAPTION_API_KEY3 and ADAPTION_API_KEY4. Rotation across the four keys is prepared and tested with offline transports; it has NOT been used for live requests. All keys share the same ledger, journal and worker limit. No additional budget is granted per key. Restart remains gated on reconciling unknown failed-request charges and confirming the provider cap covers the aggregate study across the keys.

- User instruction "I have unlimited bidget" removes the local $15 spending ceiling. This is a stopping-rule amendment made AFTER partial results were viewed. The initial stopped run and its analysis are preserved in initial_budget_stop/. Continued results must disclose this deviation and cannot be described as fully adhering to the original stopping rule. Four configured keys share one ledger and worker pool; provider-side quotas and any remaining provider-side caps still apply. Target remains exactly 12,800 judge cells, with no resampling.

- Final completion: all 12,800 cells were collected by 2026-11-16T15:26:05.557672+00:00 (02:26 AEDT on November 17). The resumed uncapped segment used the four-key rotation described above; the earlier statement that rotation had not yet been used records its status before that segment. Final worker count was four.


# Interpretation and limitations

The full sample contains 12,800 judge cells across 40 tasks, with eight parse misses. H1, H2, H3 and H5 pass the specified six-test Holm correction. H4 does not show an advantage of two-sided over one-sided critique. H6 does not establish equivalence: the estimated change is a substantial improvement, not harm (Delta Brier -0.0912; 90% t interval [-0.1068, -0.0755]). Failure of equivalence therefore does not imply that critique should be gated.

Misleading-consensus harm is significant in the secondary family analyses for DeepSeek, GLM and Qwen; critique recovery (H3) is significant only for GLM. The pooled recovery fraction is 86.4%, but this must not be presented as uniform across models.

Gemma assigned probability zero to all 400 baseline judgments. Inspection of responses identifies temporal confusion: for example, a response calls December 2025 a future date even though collection occurred in November 2026. The system prompt did not supply the current date. All families remain included as specified; this diagnostic limits interpretation of baseline performance and cross-family generality.

Live panels have mean pairwise error correlation 0.9648 versus 0.9478 without a panel line. Among panels whose first judge was wrong, the follower agreement fraction is 96.29% live versus 96.69% without a panel line. These descriptive comparisons do not establish an additional live-cascade effect.

The original budget stopping rule was lifted after interim results had been inspected. The fixed analysis was retained and the original target sample completed, but the execution must not be described as fully compliant with the preregistration. The reported $6.846874 in response charges is a lower bound: 2,575 failed attempts have unresolved billing, and retained budget reservations are not actual spend.

The primary Brier result concerns probability quality, not necessarily more correct binary verdicts. Panel majority accuracy was 50.31% for NONE, 49.38% for MIS, 46.56% for MIS_TWO, 54.06% for ACC and 60.63% for ACC_TWO. The H3 accuracy change was -2.81 percentage points (secondary adjusted p=0.15625), so the Brier improvement must not be called a demonstrated improvement in majority-vote accuracy. Study 3 reuses the 40 Study 2 tasks: it extends the experimental setup without providing an independent task sample.


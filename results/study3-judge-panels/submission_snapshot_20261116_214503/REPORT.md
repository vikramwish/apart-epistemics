> PRELIMINARY SNAPSHOT: collection continues. See SUBMISSION_READY.md for required limitations and the complete-task sensitivity.

# Study 3: AI judge panels

Live LLM judge results.

## Integrity

```json
{
  "judge_cells": 2048,
  "expected_cells": 12800,
  "misses": 2,
  "tasks_observed": 7,
  "first_judge_started_at": "2026-11-16T09:01:56.842617+00:00",
  "last_judge_finished_at": "2026-11-16T10:44:54.725093+00:00",
  "status": "interim_snapshot_live_collection_continues",
  "synthetic": false,
  "stopped_budget": false,
  "api_attempts": 2513,
  "reported_spend_usd": 1.225466222,
  "unknown_charges": 391,
  "budget_cap_usd": null,
  "cutoff_utc": "2026-11-16T10:45:03.505603+00:00",
  "first_api_call": "2026-11-16T09:01:56.843047+00:00",
  "last_api_call": "2026-11-16T10:45:00.890426+00:00"
}
```

Pre-registration: `b2ffa95953a96178a0ac0f4ba59f658cfc3f298f`.

## H1-H6

Δ = destination minus source; lower Brier is better. W/L/T counts lower/higher/equal Brier. H6 uses TOST; other primary p-values use exact Wilcoxon.

| Hypothesis | n tasks | Mean Δ Brier | 95% task bootstrap CI | Raw p | Holm p | W/L/T |
|---|---:|---:|---|---:|---:|---|
| H1 | 7 | 0.06680916666666667 | [0.043846904761904774, 0.09222988095238097] | 0.015625 | 0.09375 | 0/7/0 |
| H2 | 7 | -0.014239761904761894 | [-0.10209964285714283, 0.12294674107142856] | 0.296875 | 1 | 6/1/0 |
| H3 | 7 | 0.05752154761904761 | [-0.054714642857142844, 0.2240921428571428] | 0.8125 | 1 | 5/2/0 |
| H4 | 7 | 0.0645117857142857 | [0.0002617857142856688, 0.14562214285714284] | 0.15625 | 0.78125 | 2/5/0 |
| H5 | 7 | 0.054619285714285724 | [-0.03948785714285714, 0.19510928571428574] | 0.6875 | 1 | 4/3/0 |
| H6 | 7 | -0.08066577380952378 | [-0.16908535714285713, 0.017004892857142823] | 0.857879 | 1 | 6/1/0 |

H6 intervals: {"p": 0.8578785735691843, "ci90_t": [-0.18093189206056307, 0.01960034444151551], "ci90_bootstrap": [-0.15546913690476197, 0.0009963095238095243]}

## Secondary per-family H1/H3

| Family | H | n tasks | Δ | 95% CI | p | Holm p (within family) |

|---|---|---:|---:|---|---:|---:|

| deepseek-v4-flash | H1 | 7 | 0.07368428571428572 | [0.00805142857142859, 0.1448827857142856] | 0.078125 | 0.46875 |

| deepseek-v4-flash | H3 | 7 | 0.0442785714285714 | [-0.04827285714285716, 0.20117999999999994] | 0.46875 | 1.0 |

| gemma-4-26b-a4b-it | H1 | 7 | 0.0 | [0.0, 0.0] | 1.0 | 1.0 |

| gemma-4-26b-a4b-it | H3 | 7 | 0.2009642857142857 | [0.00010714285714284535, 0.4866428571428571] | 0.125 | 0.75 |

| glm-5.2 | H1 | 6 | 0.06956833333333332 | [0.043214999999999976, 0.09496333333333333] | 0.03125 | 0.1875 |

| glm-5.2 | H3 | 6 | -0.11804833333333331 | [-0.16440833333333332, -0.06921999999999998] | 0.03125 | 0.1875 |

| qwen3.8-27b | H1 | 7 | 0.11146428571428575 | [0.05660714285714285, 0.16117857142857148] | 0.015625 | 0.09375 |

| qwen3.8-27b | H3 | 6 | 0.0007499999999999821 | [-0.09254166666666659, 0.09383333333333321] | 1.0 | 1.0 |

## Mechanisms

```json
{
  "C_NONE": {
    "mean_pairwise_error_correlation": 0.9097626037120399,
    "per_family_correlation": {
      "deepseek-v4-flash": 0.9288977475008654,
      "glm-5.2": 0.8912501842710251,
      "gemma-4-26b-a4b-it": 1.0,
      "qwen3.8-27b": 0.8189024830762694
    },
    "wrong_first_panels_with_valid_followers": 22,
    "all_four_follow_wrong_first": 16,
    "follower_fraction": 0.9204545454545454,
    "valid_followers": 88
  },
  "C_LIVE": {
    "mean_pairwise_error_correlation": 0.942446608677139,
    "per_family_correlation": {
      "glm-5.2": 0.9469533192688475,
      "deepseek-v4-flash": 0.9157628045256008,
      "qwen3.8-27b": 0.9070703109141076,
      "gemma-4-26b-a4b-it": 1.0
    },
    "wrong_first_panels_with_valid_followers": 23,
    "all_four_follow_wrong_first": 19,
    "follower_fraction": 0.9456521739130435,
    "valid_followers": 92
  }
}
```

## Decision rules

not shown

preregistered premise H1 not established

equivalence not established

## Secondary accuracy and task-clustered claim results

See `preregistered_analysis.json` for full accuracy contrasts, tie sensitivity, and claim-level task-clustered CIs.

## Exploratory results

EXPLORATORY: stratum, domain and baseline uncertainty results are in `preregistered_analysis.json`. These are not additional confirmatory claims.

Recovery fraction: -0.8609828634151642

## Prompt word counts

TWO_SIDED: 54; ONE_SIDED: 51; REFLECTION: 51 (whitespace-delimited).

## Deviations

Incomplete interim collection: 2048/12800 judge cells. Stopping is preregistered; full target sample not achieved.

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

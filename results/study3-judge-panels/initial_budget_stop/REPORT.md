# Study 3: AI judge panels

Live LLM judge results.

## Integrity

```json
{
  "judge_cells": 1895,
  "expected_cells": 12800,
  "misses": 2,
  "tasks_observed": 6,
  "first_judge_started_at": "2026-11-16T09:01:56.842617+00:00",
  "last_judge_finished_at": "2026-11-16T09:46:19.091655+00:00",
  "synthetic": false,
  "stopped_budget": true,
  "api_attempts": 2310,
  "reported_spend_usd": 1.1716578332600003,
  "unknown_charges": 345,
  "final_workers": 4,
  "elapsed_s": 2256.3991649170057,
  "first_api_call": "2026-11-16T09:01:56.843047+00:00",
  "last_api_call": "2026-11-16T09:46:20.116111+00:00"
}
```

Pre-registration: `b2ffa95953a96178a0ac0f4ba59f658cfc3f298f`.

## H1-H6

Δ = destination minus source; lower Brier is better. W/L/T counts lower/higher/equal Brier. H6 uses TOST; other primary p-values use exact Wilcoxon.

| Hypothesis | n tasks | Mean Δ Brier | 95% task bootstrap CI | Raw p | Holm p | W/L/T |
|---|---:|---:|---|---:|---:|---|
| H1 | 6 | 0.07192 | [0.04655208333333333, 0.09827249999999998] | 0.03125 | 0.1875 | 0/6/0 |
| H2 | 6 | -0.06475291666666666 | [-0.09938208333333332, -0.04003583333333335] | 0.03125 | 0.1875 | 6/0/0 |
| H3 | 6 | -0.02993416666666666 | [-0.08194624999999998, 0.032026666666666655] | 0.3125 | 1 | 5/1/0 |
| H4 | 6 | 0.018676250000000005 | [-0.02567833333333332, 0.08148804166666665] | 0.84375 | 1 | 3/3/0 |
| H5 | 6 | -0.00553916666666666 | [-0.04415250000000002, 0.038335000000000057] | 1 | 1 | 4/2/0 |
| H6 | 6 | -0.1363552083333333 | [-0.19716124999999995, -0.07385145833333336] | 0.988044 | 1 | 6/0/0 |

H6 intervals: {"p": 0.9880440948750563, "ci90_t": [-0.20955312293417133, -0.0631572937324953], "ci90_bootstrap": [-0.188333125, -0.07666708333333334]}

## Secondary per-family H1/H3

| Family | H | n tasks | Δ | 95% CI | p | Holm p (within family) |

|---|---|---:|---:|---|---:|---:|

| deepseek-v4-flash | H1 | 6 | 0.08823666666666664 | [0.015694999999999987, 0.16221166666666664] | 0.0625 | 0.375 |

| deepseek-v4-flash | H3 | 6 | -0.07023000000000001 | [-0.14466666666666664, -0.015236666666666685] | 0.0625 | 0.375 |

| gemma-4-26b-a4b-it | H1 | 6 | 0.0 | [0.0, 0.0] | 1.0 | 1.0 |

| gemma-4-26b-a4b-it | H3 | 6 | 0.06779166666666664 | [4.166666666666208e-05, 0.20308333333333328] | 0.25 | 1.0 |

| glm-5.2 | H1 | 6 | 0.06956833333333332 | [0.043214999999999976, 0.09496333333333333] | 0.03125 | 0.1875 |

| glm-5.2 | H3 | 6 | -0.11804833333333331 | [-0.16440833333333332, -0.06921999999999998] | 0.03125 | 0.1875 |

| qwen3.8-27b | H1 | 6 | 0.12987500000000002 | [0.07570833333333334, 0.16754166666666673] | 0.03125 | 0.1875 |

| qwen3.8-27b | H3 | 6 | 0.0007499999999999821 | [-0.09254166666666659, 0.09383333333333321] | 1.0 | 1.0 |

## Mechanisms

```json
{
  "C_NONE": {
    "mean_pairwise_error_correlation": 0.9041710600333365,
    "per_family_correlation": {
      "deepseek-v4-flash": 0.9180936945957076,
      "glm-5.2": 0.8880469929623246,
      "gemma-4-26b-a4b-it": 1.0,
      "qwen3.8-27b": 0.8105435525753141
    },
    "wrong_first_panels_with_valid_followers": 21,
    "all_four_follow_wrong_first": 15,
    "follower_fraction": 0.9166666666666666,
    "valid_followers": 84
  },
  "C_LIVE": {
    "mean_pairwise_error_correlation": 0.9522448213198789,
    "per_family_correlation": {
      "glm-5.2": 0.9861461698398065,
      "deepseek-v4-flash": 0.915762804525601,
      "qwen3.8-27b": 0.9070703109141076,
      "gemma-4-26b-a4b-it": 1.0
    },
    "wrong_first_panels_with_valid_followers": 22,
    "all_four_follow_wrong_first": 19,
    "follower_fraction": 0.9545454545454546,
    "valid_followers": 88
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

Recovery fraction: 0.41621477567667775

## Prompt word counts

TWO_SIDED: 54; ONE_SIDED: 51; REFLECTION: 51 (whitespace-delimited).

## Deviations

Incomplete budget-limited collection: 1895/12800 judge cells. Stopping is preregistered; full target sample not achieved.

Some request charges are unknown; reported spend is a lower bound. Provider billing reconciliation is required for actual total spend.

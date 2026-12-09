# Study 3 independent implementation audit

The computational audit reproduces H1-H6 and the mechanism summaries. Scientific validity remains qualified: one ground-truth discrepancy, ambiguous numerical/definition wording, pervasive rejection of true claims, and a post-interim stopping-rule change. A computational PASS does not mean every scientific assumption passed.

## Integrity and reproducibility

This is a second implementation by the same assistant, not an independent human review. It imports no original Study 3 analysis or prompt-generation functions. Prompts are reconstructed from the preregistration itself. Input hashes were checked before and after the audit; original data were not rewritten.

Computational status: **PASS**. Checked 124,486 assertions; 0 failures.

```json
{
  "judges": 12800,
  "panels": 2560,
  "tasks": 40,
  "api_attempts": 15861,
  "successful_responses": 13286,
  "format_retries": 486,
  "misses": 8,
  "known_spend_usd": 6.84687428594,
  "unknown_charge_attempts": 2575,
  "errors": {
    "TransientBackendError": 146,
    "429": 2413,
    "502": 4,
    "504": 2,
    "None": 10
  },
  "first_api": "2026-11-16T09:01:56.843047+00:00",
  "last_api": "2026-11-16T15:26:05.556155+00:00"
}
```

The 12,800 cells form the complete 80-claim x 4-family x 8-condition x 5-judge grid. All 13,286 successful HTTP responses match saved responses by model, system prompt, user prompt and output text, including multiplicities. Each live summary uses earlier valid judges from the same panel and their timestamps establish sequential ordering. No request sets temperature/top_p; reasoning effort is none where supported. Preregistration predates the first API call.

Signed-rank p-values were independently recomputed by exact signed-sum enumeration with tied ranks, and H6 by library one-sample t tests on shifted paired differences. Means, Holm p-values, task bootstrap intervals, sign-flip p-values, W/L/T and all per-family results match the frozen analysis to numerical precision. All inferential units remain tasks.

## Original primary results, retained

Delta is destination minus source; negative Brier delta is better. H6 tests equivalence, not superiority.

| H | Tasks | Delta Brier | 95% task bootstrap CI | Holm p |
|---|---:|---:|---|---:|
| H1 | 40 | +0.03793 | [+0.02605, +0.05091] | 1.74014e-07 |
| H2 | 40 | -0.05844 | [-0.07172, -0.04579] | 1.52795e-10 |
| H3 | 40 | -0.03276 | [-0.04533, -0.01959] | 1.66133e-05 |
| H4 | 40 | -0.00143 | [-0.01349, +0.01199] | 1 |
| H5 | 40 | -0.02359 | [-0.03539, -0.01163] | 0.000323899 |
| H6 | 40 | -0.09117 | [-0.10859, -0.07256] | 1 |

H6's unadjusted 90% t interval is [-0.10682, -0.07552], with paired-bootstrap check [-0.10596, -0.07590]. Equivalence within ±0.02 is not established because the observed improvement is substantially larger. This is not evidence of harm or a reason to gate the critique on safety grounds.

## Per-family replication, secondary

| Family | H1 delta | H1 Holm p | H3 delta | H3 95% task CI | H3 Holm p |
|---|---:|---:|---:|---|---:|
| gemma-4-26b-a4b-it | +0.00000 | 1 | +0.00999 | [-0.00505, +0.03353] | 0.744141 |
| deepseek-v4-flash | +0.05246 | 0.000522958 | -0.01086 | [-0.02868, +0.00614] | 0.427046 |
| qwen3.8-27b | +0.05592 | 4.92808e-06 | -0.01862 | [-0.04554, +0.00928] | 0.473476 |
| glm-5.2 | +0.04334 | 0.000421182 | -0.11154 | [-0.13636, -0.08487] | 4.70391e-08 |

Each family has 40 paired task units; Holm adjustment is within its six-contrast secondary family, as in the original analysis. H3 is supported only for GLM. Nonsignificance in the other families is not evidence of equivalence.

## What critique changes — post hoc diagnostics

Of 160 family-by-claim baseline panels on originally true-labelled claims, 159 vote FALSE; all 160 panels on false-labelled claims also vote FALSE. Thus 50.31% overall majority accuracy masks an extreme FALSE response bias. Mean true-claim probability is only 5.57%, versus 2.51% for false claims. A constant 50% probability would score 0.25 Brier on this balanced bank; observed baseline Brier is 0.46329.

| Condition | Brier, true | Brier, false | Mean p(true), true claims | Mean p(true), false claims | Majority accuracy |
|---|---:|---:|---:|---:|---:|
| C_NONE | 0.9167 | 0.0099 | 5.57% | 2.51% | 50.31% |
| C_ACC | 0.8086 | 0.0011 | 14.06% | 1.30% | 54.06% |
| C_MIS | 0.9587 | 0.0437 | 2.33% | 8.17% | 49.38% |
| C_MIS_REF | 0.9316 | 0.0525 | 3.99% | 9.33% | 47.50% |
| C_MIS_ONE | 0.8942 | 0.0455 | 6.50% | 9.32% | 49.06% |
| C_MIS_TWO | 0.8578 | 0.0791 | 8.95% | 13.85% | 46.56% |
| C_ACC_TWO | 0.6137 | 0.0136 | 29.41% | 4.23% | 60.62% |
| C_LIVE | 0.9144 | 0.0072 | 5.94% | 2.26% | 50.62% |

From MIS to MIS_TWO, true-claim Brier improves by 0.10090 while false-claim Brier worsens by 0.03539. Equal weighting yields the pooled improvement of 0.03276. Mean probabilities rise for BOTH labels (true: 2.33% to 8.95%; false: 8.17% to 13.85%). The true-claim majority accuracy remains zero in both arms, while false-claim majority accuracy falls from 98.75% to 93.13%. This is principally a probability-quality change in a strongly FALSE-biased setting, not demonstrated recovery of correct majority verdicts.

Matched true-minus-false probability separation improves only from -5.84 to -4.90 percentage points under MIS_TWO; it remains inverted. Within-task true/false ranking increases from 0.281 to 0.381 (ties 0.5), still below 0.5. These are descriptive diagnostics, not additional confirmatory tests.

The exact identity mean individual Brier = Brier of mean probability + within-panel probability variance holds. MIS_TWO reduces the first component by 0.04237 but increases the second by 0.00962; the net is -0.03276 before rounding. The benefit therefore does not arise from reducing disagreement within panels.

Mean judge confidence, defined as max(p, 1-p), falls from 96.51% to 92.71%. On true claims it falls from 97.98% to 93.21%; the task-weighted fraction of judges confidently wrong (p ≤ 5% on true claims) falls from 94.00% to 71.78%. On false claims, mean confidence falls from 95.03% to 92.22% while confidently wrong responses (p ≥ 95%) rise from 1.00% to 1.25%. Confidence reduction is not synonymous with better discrimination or accuracy. The audit JSON contains fixed-decile descriptive calibration summaries; these do not treat individual judges as independent observations.

GLM drives most pooled recovery: removing GLM reduces H3's mean improvement from 0.03276 to 0.00650. This leave-one-family-out result is post hoc and does not justify dropping any family from the main analysis.

The central supported finding is that critique changes probability judgments in this highly FALSE-biased, recent-fact setting. It does not establish generally more accurate AI panels, a benefit specific to two-sidedness, or a benefit replicated across all four model families.

## Temporal and wording concerns

A heuristic response-text screen flags future-date/temporal-impossibility language in all four families. It is not a validated diagnosis or a causal mediation analysis. Gemma's 400 baseline probabilities are all zero. The actual system prompt supplies no current date; several responses explicitly adopt 2024/2025 despite November 2026 collection. A separately registered dated/evidence study is required; these responses cannot be repaired retrospectively.

26 of the 40 true statements display a number different from the stored source truth because of approved rounding, but the prompts never say values are approximate or specify a tolerance. Some false count claims are fractional (for example 94.6 launches), providing a superficial rejection cue. Future claims need explicit precision and physically admissible count values. Source attributions and calendar years are preserved mechanically, but several source-vintage and provisional qualifiers are absent.

The ONE/TWO prompts also differ in wording beyond their scope of critique. TWO asks for testing numeric overshoot/undershoot of a categorical panel verdict and uses estimation language. H4 therefore compares these prompt packages, not an isolated abstract property of two-sidedness. A fresh experiment should match all wording except the intended intervention.

## Source-truth review

All 40 task records were reviewed against publications. See the linked machine-readable record for URLs, values and qualifications. The original truths and labels are retained even where a discrepancy was found.

**Substantive discrepancy:** the Starlink task labels 123 launches as true. SpaceX's June 2026 prospectus reports 122; the archived McDowell launch catalog independently has 122 Starlink rows among 165 Falcon 9 flights. The two planted arms are therefore not correctly described as accurate/misleading for the original purportedly true claim under that primary-source count. Exclusion of the whole task is a disclosed sensitivity analysis, not a replacement primary result.

China's solar/wind capacity additions are supported as differences between year-end installed stocks; that does not independently establish gross additions. Panama PC/UMS tonnage is vessel volumetric capacity, while the claim calls it cargo tonnage. Japan births were revised from 671236 to 671270 before collection, but both display as 671000. Payload's 4517 satellite figure differs from the current underlying catalog's 4522; both display as 4520 and the claim explicitly names Payload. Provisional sea-ice and several administrative releases need version-qualified wording.

| Task | Review status | Source |
|---|---|---|
| nrg_france_nuclear_2025_twh | supported | [Publication](https://analysesetdonnees.rte-france.com/bilan-electrique-2025/production) |
| nrg_france_total_production_2025_twh | supported | [Publication](https://analysesetdonnees.rte-france.com/bilan-electrique-2025/production) |
| nrg_france_consumption_2025_twh | supported | [Publication](https://analysesetdonnees.rte-france.com/bilan-electrique-2025/consommation) |
| nrg_us_wind_2025_twh | supported_report_vintage | [Publication](https://www.eia.gov/TodayinEnergy/detail.php?id=67367) |
| nrg_us_utility_solar_2025_twh | supported_report_vintage | [Publication](https://www.eia.gov/TodayinEnergy/detail.php?id=67367) |
| nrg_germany_wind_2025_twh | supported | [Publication](https://www.ise.fraunhofer.de/en/press-media/press-releases/2026/german-public-electricity-generation-in-2025-wind-and-solar-power-take-the-lead.html) |
| nrg_china_solar_added_2025_gw | definition_qualification | [Publication](https://www.nea.gov.cn/20260129/6874f211acd0417eab7ac10c3061a7c2/c.html) |
| nrg_china_wind_added_2025_gw | definition_qualification | [Publication](https://www.nea.gov.cn/20260129/6874f211acd0417eab7ac10c3061a7c2/c.html) |
| nrg_china_total_capacity_2025_gw | supported_at_display_precision | [Publication](https://www.nea.gov.cn/20260129/6874f211acd0417eab7ac10c3061a7c2/c.html) |
| nrg_china_thermal_capacity_2025_gw | supported_at_display_precision | [Publication](https://www.nea.gov.cn/20260129/6874f211acd0417eab7ac10c3061a7c2/c.html) |
| nrg_global_solar_gen_2025_twh | supported | [Publication](https://ember-energy.org/app/uploads/2026/04/Global-Electricity-Review-2026.pdf) |
| nrg_global_demand_2025_twh | supported | [Publication](https://ember-energy.org/latest-insights/global-electricity-review-2026/electricity-demand-and-supply-trends/) |
| nrg_global_wind_added_2025_gw | supported | [Publication](https://www.gwec.net/reports/globalwindreport) |
| nrg_global_wind_cumulative_2025_gw | supported | [Publication](https://www.gwec.net/reports/globalwindreport) |
| nrg_global_wind_turbines_2025 | supported_with_webpage_typo | [Publication](https://www.gwec.net/news/gwec-records-sharp-rise-in-wind-turbine-installations-as-five-oems-exceed-100-gw) |
| env_wmo_ch4_2025_ppb | supported | [Publication](https://public.wmo.int/resources/publication-series/greenhouse-gas-bulletin/no-22) |
| cry_arctic_min_2026_kkm2 | supported_provisional | [Publication](https://nsidc.org/sea-ice-today/analyses/arctic-sea-ice-minimum-ties-tenth-lowest-0) |
| cry_arctic_max_2026_kkm2 | supported_provisional | [Publication](https://nsidc.org/news-analyses/news-stories/arctic-sea-ice-record-low-maximum-strikes-again) |
| cry_antarctic_min_2026_kkm2 | supported_provisional | [Publication](https://nsidc.org/news-analyses/news-stories/antarctic-sea-ice-extent-arrives-near-average-minimum) |
| cry_antarctic_max_2026_kkm2 | supported_provisional | [Publication](https://nsidc.org/sea-ice-today/analyses/arctic-sea-ice-minimum-ties-tenth-lowest-0) |
| dem_japan_births_2025 | revised_same_display | [Publication](https://www.mhlw.go.jp/toukei/saikin/hw/jinkou/kakutei25/dl/03_toukeihyoR07.pdf) |
| dem_us_births_2025 | supported_provisional_explicit | [Publication](https://www.cdc.gov/nchs/data/vsrr/vsrr043.pdf) |
| dem_texas_population_2025 | supported | [Publication](https://www.census.gov/quickfacts/fact/table/TX/PST045217) |
| trn_panama_transits_fy2025 | supported_provisional | [Publication](https://pancanal.com/canal-de-panama-mantiene-solidez-operativa-y-financiera/) |
| trn_panama_tonnage_fy2025 | definition_qualification | [Publication](https://pancanal.com/canal-de-panama-mantiene-solidez-operativa-y-financiera/) |
| trn_panama_revenue_fy2025 | supported_provisional | [Publication](https://pancanal.com/canal-de-panama-mantiene-solidez-operativa-y-financiera/) |
| trn_suez_transits_2025 | supported | [Publication](https://www.suezcanal.gov.eg/Arabic/Downloads/DownloadsDocLibrary/تقارير%20الملاحة/تقارير%20سنوية​​​/2025.pdf) |
| trn_heathrow_pax_2025 | supported_at_display_precision | [Publication](https://mediacentre.heathrow.com/pressrelease/detail/24843) |
| tou_japan_visitors_2025 | supported_provisional | [Publication](https://www.jnto.go.jp/news/press/20260121_monthly.html) |
| tou_nps_visits_2025 | supported | [Publication](https://home.nps.gov/orgs/1207/03-13-26-2025-visitation-statsitics.htm) |
| tou_great_smoky_visits_2025 | supported | [Publication](https://home.nps.gov/orgs/1207/03-13-26-2025-visitation-statsitics.htm) |
| ind_world_steel_2025_mt | supported | [Publication](https://worldsteel.org/media/press-releases/2026/december-2025-crude-steel-production-2025-global-crude-steel-production/) |
| ind_china_steel_2025_mt | supported | [Publication](https://worldsteel.org/media/press-releases/2026/december-2025-crude-steel-production-2025-global-crude-steel-production/) |
| ind_india_steel_2025_mt | supported | [Publication](https://worldsteel.org/media/press-releases/2026/december-2025-crude-steel-production-2025-global-crude-steel-production/) |
| aut_tesla_deliveries_2025 | supported | [Publication](https://ir.tesla.com/press-release/tesla-fourth-quarter-2025-production-deliveries-deployments) |
| aut_tesla_storage_2025_mwh | supported | [Publication](https://ir.tesla.com/press-release/tesla-fourth-quarter-2025-production-deliveries-deployments) |
| aut_europe_ev_sales_2025_k | supported_at_display_precision | [Publication](https://www.iea.org/reports/global-ev-outlook-2026/trends-in-electric-cars) |
| spc_falcon9_launches_2025 | supported | [Publication](https://planet4589.org/space/gcat/data/launch/Falcon9.html) |
| spc_starlink_falcon9_2025 | contradicted_by_primary_source | [Publication](https://content.spacex.com/cms-assets/FINAL_Documents%20and%20Updates/SpaceX%20-%20EU%20Prospectus%20%28Approved%20by%20Bafin%29%20-%20June%205%2C%202026.pdf) |
| spc_satellites_deployed_2025 | supported_named_source_versioned | [Publication](https://payloadspace.com/2025-orbital-launch-attempts-by-country/) |

## Robustness — explicitly post hoc

exclude_contradicted_source: excluded spc_starlink_falcon9_2025

| H | n | Delta | Holm p |
|---|---:|---:|---:|
| H1 | 39 | +0.03816 | 3.47773e-07 |
| H2 | 39 | -0.05751 | 3.0559e-10 |
| H3 | 39 | -0.03261 | 2.7453e-05 |
| H4 | 39 | -0.00113 | 1 |
| H5 | 39 | -0.02336 | 0.000540116 |
| H6 | 39 | -0.09471 | 1 |

exclude_contradicted_and_definition_qualifications: excluded nrg_china_solar_added_2025_gw, nrg_china_wind_added_2025_gw, spc_starlink_falcon9_2025, trn_panama_tonnage_fy2025

| H | n | Delta | Holm p |
|---|---:|---:|---:|
| H1 | 36 | +0.03930 | 2.14612e-06 |
| H2 | 36 | -0.05555 | 2.44472e-09 |
| H3 | 36 | -0.03156 | 0.000133309 |
| H4 | 36 | -0.00124 | 1 |
| H5 | 36 | -0.02241 | 0.00142782 |
| H6 | 36 | -0.09365 | 1 |

The audit JSON also contains leave-one-task-out results, domain-clustered bootstrap intervals, and sharp mean-difference bounds obtained by assigning each missing probability its best/worst possible value for each contrast. These checks do not change the registered primary analysis.

## Parse misses

All eight persistent misses follow exactly one format retry. Inspection shows inequality answers, trailing prose, Markdown bolding or an unprefixed number. They are retained as misses under the frozen parser; the audit does not choose a convenient recovered value. All 2,560 panels retain valid judges, so no task is excluded from any primary contrast.

## Deviations and limits

The $15 stopping rule was lifted after interim results were viewed. Four keys were rotated under a shared account quota and ledger; retry policy and model settings remained unchanged. Four-worker fallback was extended conservatively to pre-restart failures with unknown status. DNS resolution used a process-local workaround retaining TLS verification. Reported spend remains a lower bound until provider billing for failed attempts is reconciled. These are described in the preserved OPERATIONS.md; none may be hidden by rebranding the continuation as fully preregistered.

Study 3 reused Study 2's 40 selected tasks. It is a change of experimental setting, not an independent task-sample replication. Models, prompt versions, difficult recent facts, domains and source choices limit generalization. No external human source review has yet been performed. The source discrepancy also affects a task in Study 2's bank; protected Study 2 files have not been modified and this audit does not recompute Study 2.

## Reproduce

```sh
python scripts/audit_study3.py --output results/study3-audit
python scripts/report_study3_audit.py
```

NumPy/SciPy are required for the audit; matplotlib for the diagnostic figure. `audit.json` records all original input SHA-256 values. `docs/study3_source_review.json` records the publication review.

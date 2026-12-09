# Independence Engineering — Phase 1 Step 5 Final Baseline Report

Complete Phase 1 baseline incorporating all 7 models on `val` (`n=1,260`: `G = deepseek-v4-flash`, `G2 = glm-5.2`, `O0 = Qwen/Qwen3-8B`, plus 4 reference models) and all 6 models on `train` (`n=4,860`). `test_in_family` and `test_heldout` remain 100% untouched.

## 1. Per-Family Dependence on `val` (All 7 Models)

| Family | Decisive `n` | Mean `φ` | `n_eff / 7` | All-7-Wrong | Indep Expected | Excess Ratio | `P(correct \| unanimous)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Overall` | 1142 | +0.360 | 2.21 | 11 (0.96%) | 0.000% | 38996.0× | 97.98% |
| `wdi` | 277 | +0.173 | 3.43 | 4 (1.44%) | 0.062% | 23.4× | 87.88% |
| `logic` | 285 | +0.642 | 1.44 | 7 (2.46%) | 0.000% | 30361094.3× | 96.34% |
| `arithmetic` | 289 | +0.104 | 4.32 | 0 (0.00%) | 0.000% | n/a | 100.00% |
| `units` | 291 | +0.044 | 5.54 | 0 (0.00%) | 0.000% | n/a | 100.00% |

## 2. Out-of-Sample Difficulty GLMM on `(G, G2, O0)` using Reference-Pool `d_ref(x)`

- **All `val` (`n=1212`):** `converged = True`, `sigma_item_re = 0.8390`
- **`wdi` only (`n=329`):** `converged = True`, `sigma_item_re = 0.5310`

| Slice | Pair | Raw `φ` | Observed Co-Error | Expected (Difficulty Only) | Excess over Difficulty |
|---|---|---:|---:|---:|---:|
| All `val` | `deepseek-v4-flash__glm-5.2` | +0.408 | 4.70% | 4.35% | +0.35 pp |
| All `val` | `deepseek-v4-flash__Qwen/Qwen3-8B` | +0.115 | 5.61% | 3.07% | +2.54 pp |
| All `val` | `glm-5.2__Qwen/Qwen3-8B` | -0.058 | 3.47% | 3.43% | +0.03 pp |
| `wdi` only | `deepseek-v4-flash__glm-5.2` | +0.179 | 14.29% | 14.32% | -0.03 pp |
| `wdi` only | `deepseek-v4-flash__Qwen/Qwen3-8B` | +0.127 | 17.93% | 11.64% | +6.29 pp |
| `wdi` only | `glm-5.2__Qwen/Qwen3-8B` | -0.262 | 9.42% | 11.93% | -2.51 pp |

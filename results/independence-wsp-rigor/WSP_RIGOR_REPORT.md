# Independence Engineering — FWSP Rigor & Robustness Report

- **Splits:** `train` (`n=4860`) and `val` (`n=1260`) only — **zero held-out test access**.
- **Primary backbone seeds analyzed:** `[42, 43, 44]` (plus `O_base`).
- **Locked FWSP config:** `keep_mask_mode=model_correct`, `keep_rank_k=64`, `lambda=1.0`, `ridge=1.0`.

## A. Universal SFT Monoculture Across All 6 Frontier Generators (`val`)

| Generator `M` | `wdi` BS `n` | `O_base` φ | `O_uni` mean φ | Δφ (SFT) | `O_base` `wdi` BS AUROC | `O_uni` mean `wdi` BS AUROC | Δ BS AUROC | `O_base` G-Right AUROC | `O_uni` mean G-Right AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `deepseek-v4-flash` | 69 | +0.109 | +0.232 | +0.122 | 0.706 | 0.571 | -0.135 | 0.571 | 0.791 |
| `gemma-4-26b-a4b-it` | 107 | -0.039 | +0.156 | +0.195 | 0.771 | 0.572 | -0.199 | 0.487 | 0.746 |
| `gemma-4-31b-it` | 109 | +0.055 | +0.174 | +0.119 | 0.715 | 0.643 | -0.072 | 0.525 | 0.730 |
| `qwen3.8-27b` | 104 | -0.126 | +0.118 | +0.244 | 0.578 | 0.599 | +0.020 | 0.815 | 0.896 |
| `nemotron-SEA-LION-v4.8-120b-a12b` | 85 | -0.060 | +0.119 | +0.178 | 0.701 | 0.592 | -0.109 | 0.652 | 0.797 |
| `glm-5.2` | 91 | -0.080 | +0.123 | +0.202 | 0.484 | 0.545 | +0.061 | 0.770 | 0.820 |

## B. Full 5x5 Cross-Generator Specificity Matrix (Seed-Mean, `+ GLM-5.2*` Held-Out)

### Δ `wdi` Blind-Spot AUROC (Target Row `M_i` → Eval Column `M_j`)

| Target `M_i` | `DS-v4` | `Gem-26B` | `Gem-31B` | `Qwen-27B` | `Nem-120B` | `GLM-5.2*` | Rank-1 Diag? |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `DS-v4` | **+0.170** | +0.063 | +0.100 | -0.001 | +0.065 | +0.071 | ✓ |
| `Gem-26B` | +0.075 | **+0.115** | +0.021 | -0.039 | +0.068 | +0.000 | ✓ |
| `Gem-31B` | +0.149 | +0.040 | **+0.146** | +0.077 | +0.022 | +0.125 | ✗ |
| `Qwen-27B` | -0.040 | -0.095 | -0.010 | **+0.118** | -0.055 | +0.038 | ✓ |
| `Nem-120B` | -0.058 | -0.010 | -0.079 | -0.022 | **+0.045** | -0.035 | ✓ |

- **5x5 `Δ wdi BS AUROC` diagonal mean = `+0.119` vs. off-diagonal mean = `+0.014` (gap = `+0.105`, exact `5! = 120` permutation `p = 0.0083`, rank-1 diagonal hits = `4/5`).**
- **5x5 `Δ φ(O, M_j)` diagonal mean = `-0.041` vs. off-diagonal mean = `+0.009` (gap = `-0.050`, exact permutation `p = 0.0083`, rank-1 diagonal hits = `3/5`).**
- **5x5 `Δ 50/50 wdi BS Catch` diagonal mean = `+10.3 pp` vs. off-diagonal = `+1.3 pp` (exact permutation `p = 0.0083`).**

## C. Statistical Significance (`deepseek-v4-flash`, Bootstraps & Permutation Nulls)

### Paired Stratified Bootstrap (`B = 10,000`) on `wdi` BS AUROC (`n = 69`)

| Seed | Comparison | AUROC A | AUROC B | Diff | 95% CI | Two-Sided `p` |
|---|---|---:|---:|---:|---|---:|
| `s42` | `O*_vs_O_uni_npz` | 0.709 | 0.537 | +0.173 | `[+0.093, +0.258]` | `0.0002` |
| `s42` | `O*_vs_uni` | 0.709 | 0.628 | +0.081 | `[+0.028, +0.142]` | `0.0034` |
| `s42` | `O*_vs_placebo` | 0.709 | 0.475 | +0.234 | `[+0.130, +0.347]` | `0.0002` |
| `s42` | `O*_vs_hard` | 0.709 | 0.674 | +0.036 | `[-0.028, +0.096]` | `0.2582` |
| `s42` | `O*_vs_LoRA_O*_w` | 0.709 | 0.786 | -0.077 | `[-0.142, -0.020]` | `0.0072` |
| `s43` | `O*_vs_O_uni_npz` | 0.777 | 0.523 | +0.254 | `[+0.153, +0.370]` | `0.0002` |
| `s43` | `O*_vs_uni` | 0.777 | 0.537 | +0.241 | `[+0.134, +0.358]` | `0.0002` |
| `s43` | `O*_vs_placebo` | 0.777 | 0.447 | +0.330 | `[+0.205, +0.461]` | `0.0002` |
| `s43` | `O*_vs_hard` | 0.777 | 0.696 | +0.081 | `[+0.025, +0.145]` | `0.0056` |
| `s43` | `O*_vs_LoRA_O*_w` | 0.777 | 0.660 | +0.118 | `[+0.036, +0.211]` | `0.0020` |
| `s44` | `O*_vs_O_uni_npz` | 0.726 | 0.655 | +0.072 | `[-0.018, +0.171]` | `0.1240` |
| `s44` | `O*_vs_uni` | 0.726 | 0.633 | +0.093 | `[+0.008, +0.191]` | `0.0292` |
| `s44` | `O*_vs_placebo` | 0.726 | 0.584 | +0.142 | `[+0.059, +0.233]` | `0.0008` |
| `s44` | `O*_vs_hard` | 0.726 | 0.683 | +0.043 | `[-0.003, +0.092]` | `0.0712` |
| `s44` | `O*_vs_LoRA_O*_w` | 0.726 | 0.705 | +0.021 | `[-0.081, +0.123]` | `0.6653` |
| `seed_ens` | `O*_vs_O_uni_npz` | 0.719 | 0.590 | +0.129 | `[+0.051, +0.218]` | `0.0002` |
| `seed_ens` | `O*_vs_uni` | 0.719 | 0.592 | +0.127 | `[+0.055, +0.206]` | `0.0004` |
| `seed_ens` | `O*_vs_placebo` | 0.719 | 0.531 | +0.188 | `[+0.092, +0.288]` | `0.0002` |
| `seed_ens` | `O*_vs_hard` | 0.719 | 0.686 | +0.033 | `[-0.015, +0.082]` | `0.1834` |
| `seed_ens` | `O*_vs_LoRA_O*_w` | 0.719 | 0.731 | -0.012 | `[-0.085, +0.057]` | `0.7495` |
| `seed_ens_catch50` | `O*_vs_O_uni` | 0.580 | 0.522 | +0.058 | `[-0.029, +0.159]` | `0.2994` |
| `seed_ens_catch50` | `O*_vs_hard` | 0.580 | 0.565 | +0.014 | `[-0.072, +0.101]` | `0.8763` |

### Exact Random-Target Permutation Nulls (`B = 2,000`, `O*_ouni_fwsp_clean`)

| Seed | Stratification | Metric | Obs | Null Mean ± SD | 1% Tail | `z`-score | Exact `p_perm` |
|---|---|---|---:|---:|---:|---:|---:|
| `s42` | `family_stratified` | `wdi_bs_auroc` | 0.709 | 0.581 ± 0.037 | 0.664 | +3.44 | `0.0005` |
| `s42` | `family_stratified` | `phi_with_g` | 0.114 | 0.176 ± 0.020 | 0.131 | +3.13 | `0.0015` |
| `s42` | `family_stratified` | `bs_catch` | 0.693 | 0.584 ± 0.042 | 0.680 | +2.60 | `0.0070` |
| `s42` | `family_x_label_stratified` | `wdi_bs_auroc` | 0.709 | 0.583 ± 0.037 | 0.665 | +3.43 | `0.0005` |
| `s42` | `family_x_label_stratified` | `phi_with_g` | 0.114 | 0.174 ± 0.019 | 0.128 | +3.14 | `0.0015` |
| `s42` | `family_x_label_stratified` | `bs_catch` | 0.693 | 0.587 ± 0.042 | 0.680 | +2.55 | `0.0080` |
| `s43` | `family_stratified` | `wdi_bs_auroc` | 0.777 | 0.508 ± 0.056 | 0.635 | +4.85 | `0.0005` |
| `s43` | `family_stratified` | `phi_with_g` | 0.153 | 0.234 ± 0.020 | 0.189 | +4.10 | `0.0005` |
| `s43` | `family_stratified` | `bs_catch` | 0.653 | 0.480 ± 0.031 | 0.560 | +5.66 | `0.0005` |
| `s43` | `family_x_label_stratified` | `wdi_bs_auroc` | 0.777 | 0.502 ± 0.054 | 0.623 | +5.14 | `0.0005` |
| `s43` | `family_x_label_stratified` | `phi_with_g` | 0.153 | 0.233 ± 0.019 | 0.191 | +4.33 | `0.0005` |
| `s43` | `family_x_label_stratified` | `bs_catch` | 0.653 | 0.479 ± 0.029 | 0.547 | +6.03 | `0.0005` |
| `s44` | `family_stratified` | `wdi_bs_auroc` | 0.726 | 0.649 ± 0.026 | 0.714 | +2.98 | `0.0030` |
| `s44` | `family_stratified` | `phi_with_g` | 0.188 | 0.223 ± 0.016 | 0.187 | +2.20 | `0.0120` |
| `s44` | `family_stratified` | `bs_catch` | 0.587 | 0.502 ± 0.028 | 0.573 | +3.06 | `0.0055` |
| `s44` | `family_x_label_stratified` | `wdi_bs_auroc` | 0.726 | 0.645 ± 0.025 | 0.705 | +3.29 | `0.0015` |
| `s44` | `family_x_label_stratified` | `phi_with_g` | 0.188 | 0.224 ± 0.016 | 0.188 | +2.27 | `0.0110` |
| `s44` | `family_x_label_stratified` | `bs_catch` | 0.587 | 0.505 ± 0.027 | 0.573 | +2.98 | `0.0070` |

## D. Anti-Memorization Transfer Tests (Strictly Inside `train`+`val`)

### Within-`wdi` Disjoint Group 5-Fold CV & Temporal Split (`deepseek-v4-flash`, pooled `n = 1,620` `wdi`)

| Seed | Split | Groups | BS `n` | `O_uni` BS AUROC | `uni` | `placebo` | `hard` | **`O*`** | `p` (`O*` vs `O_uni`) | `p` (`O*` vs `hard`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `s42` | `disjoint_indicator_5fold` | 12 | 335 | 0.688 | 0.660 | 0.696 | 0.657 | **0.691** | `0.7562` | `0.0004` |
| `s42` | `disjoint_country_5fold` | 162 | 335 | 0.688 | 0.687 | 0.697 | 0.714 | **0.705** | `0.0204` | `0.2388` |
| `s42` | `temporal (<= 2020 → > 2020)` | — | 147 | 0.659 | 0.632 | 0.647 | 0.673 | **0.677** | — | — |
| `s43` | `disjoint_indicator_5fold` | 12 | 335 | 0.654 | 0.649 | 0.692 | 0.636 | **0.678** | `0.0780` | `0.0024` |
| `s43` | `disjoint_country_5fold` | 162 | 335 | 0.654 | 0.668 | 0.676 | 0.693 | **0.684** | `0.0048` | `0.4339` |
| `s43` | `temporal (<= 2020 → > 2020)` | — | 147 | 0.662 | 0.670 | 0.675 | 0.691 | **0.697** | — | — |
| `s44` | `disjoint_indicator_5fold` | 12 | 335 | 0.724 | 0.715 | 0.721 | 0.722 | **0.732** | `0.3991` | `0.2016` |
| `s44` | `disjoint_country_5fold` | 162 | 335 | 0.724 | 0.731 | 0.731 | 0.751 | **0.743** | `0.0064` | `0.2927` |
| `s44` | `temporal (<= 2020 → > 2020)` | — | 147 | 0.717 | 0.701 | 0.704 | 0.720 | **0.726** | — | — |

### Leave-One-Family-Out (LOFO) Transfer (Train on 3 Other Families → Eval on Held-Out Family)

| Seed | Generator | Held-Out Family | Val BS `n` | `O_uni` BS AUROC | `O*` LOFO BS AUROC | Δ BS AUROC | `O_uni` φ | `O*` LOFO φ |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `s42` | `DS-v4` | `wdi` | 69 | 0.537 | 0.482 | -0.055 | +0.109 | -0.002 |
| `s42` | `Gem-26B` | `wdi` | 107 | 0.616 | 0.510 | -0.106 | -0.025 | +0.151 |
| `s42` | `Gem-31B` | `wdi` | 109 | 0.652 | 0.527 | -0.125 | -0.082 | +0.074 |
| `s42` | `Qwen-27B` | `wdi` | 104 | 0.515 | 0.533 | +0.019 | +0.224 | +0.223 |
| `s42` | `Nem-120B` | `wdi` | 85 | 0.563 | 0.527 | -0.036 | +0.112 | +0.158 |
| `s43` | `DS-v4` | `wdi` | 69 | 0.523 | 0.492 | -0.031 | +0.206 | +0.066 |
| `s43` | `Gem-26B` | `wdi` | 107 | 0.537 | 0.443 | -0.095 | +0.155 | +0.133 |
| `s43` | `Gem-31B` | `wdi` | 109 | 0.552 | 0.478 | -0.075 | +0.216 | +0.128 |
| `s43` | `Qwen-27B` | `wdi` | 104 | 0.644 | 0.709 | +0.064 | -0.209 | -0.299 |
| `s43` | `Nem-120B` | `wdi` | 85 | 0.623 | 0.611 | -0.012 | -0.120 | -0.147 |
| `s44` | `DS-v4` | `wdi` | 69 | 0.655 | 0.633 | -0.021 | +0.264 | +0.183 |
| `s44` | `Gem-26B` | `wdi` | 107 | 0.563 | 0.540 | -0.024 | +0.164 | +0.173 |
| `s44` | `Gem-31B` | `wdi` | 109 | 0.724 | 0.710 | -0.014 | +0.191 | +0.200 |
| `s44` | `Qwen-27B` | `wdi` | 104 | 0.637 | 0.684 | +0.047 | -0.260 | -0.155 |
| `s44` | `Nem-120B` | `wdi` | 85 | 0.589 | 0.595 | +0.005 | -0.053 | -0.014 |

## E. Mechanistic Readout-Rotation & Covariance-Whitening Proof

- **Latent probe blind-spot catch (`O_base` hidden states):** readout `wdi` BS AUROC = `0.706`, linear probe `wdi` BS AUROC = `0.510`.
- **`O_uni` (`s42`):** `||w_delta(O_uni) - w_delta(O_base)|| = 0.00e+00` (LoRA leaves `lm_head` fixed and rotates `h` relative to `w_delta`!); readout `wdi` BS AUROC = **`0.537`**, yet latent probe `wdi` BS AUROC = **`0.651`** (gap = `+0.114`); `cos(w_delta, d_bs)` shifts `-0.003 → +0.024`, `cos(w_delta, d_g_pred)` shifts `+0.307 → +0.277`, and after FWSP `cos(w_patched, d_bs) = +0.024`.
- **`O_uni` (`s43`):** `||w_delta(O_uni) - w_delta(O_base)|| = 0.00e+00` (LoRA leaves `lm_head` fixed and rotates `h` relative to `w_delta`!); readout `wdi` BS AUROC = **`0.523`**, yet latent probe `wdi` BS AUROC = **`0.487`** (gap = `-0.035`); `cos(w_delta, d_bs)` shifts `-0.003 → +0.011`, `cos(w_delta, d_g_pred)` shifts `+0.307 → +0.284`, and after FWSP `cos(w_patched, d_bs) = +0.013`.
- **`O_uni` (`s44`):** `||w_delta(O_uni) - w_delta(O_base)|| = 0.00e+00` (LoRA leaves `lm_head` fixed and rotates `h` relative to `w_delta`!); readout `wdi` BS AUROC = **`0.655`**, yet latent probe `wdi` BS AUROC = **`0.646`** (gap = `-0.009`); `cos(w_delta, d_bs)` shifts `-0.003 → +0.019`, `cos(w_delta, d_g_pred)` shifts `+0.307 → +0.236`, and after FWSP `cos(w_patched, d_bs) = +0.023`.

### Whitening (`C^-1`), Clipping & Stability Surface

| Seed | Variant | Acc | φ(`O,G`) | `wdi` All AUROC | `wdi` BS AUROC | `wdi` G-Right AUROC | `wdi` 50/50 BS Catch |
|---|---|---:|---:|---:|---:|---:|---:|
| `s42` | `base_O_uni` | 78.17% | +0.196 | 0.670 | 0.537 | 0.765 | 50.7% |
| `s42` | `euclidean_no_null (k=0)` | 47.46% | -0.089 | 0.523 | 0.503 | 0.636 | 42.0% |
| `s42` | `euclidean_null (k=64)` | 78.81% | +0.117 | 0.679 | 0.710 | 0.737 | 60.9% |
| `s42` | `whitened_no_null (k=0)` | 79.29% | +0.115 | 0.674 | 0.726 | 0.716 | 60.9% |
| `s42` | `whitened_null_clipped (O*, k=64)` | 78.57% | +0.114 | 0.681 | 0.709 | 0.741 | 59.4% |
| `s42` | `whitened_null_signed (k=64)` | 78.25% | +0.123 | 0.669 | 0.695 | 0.732 | 58.0% |
| `s42` | `whitened_null_hard (k=64)` | 79.13% | +0.139 | 0.687 | 0.674 | 0.756 | 62.3% |
| `s42` | `whitened_null_placebo (k=64)` | 78.02% | +0.237 | 0.656 | 0.475 | 0.772 | 44.9% |
| `s42` | `whitened_null_uni (k=64)` | 79.29% | +0.159 | 0.705 | 0.628 | 0.789 | 59.4% |
| `s43` | `base_O_uni` | 79.37% | +0.242 | 0.668 | 0.523 | 0.784 | 44.9% |
| `s43` | `euclidean_no_null (k=0)` | 47.46% | -0.089 | 0.496 | 0.567 | 0.605 | 49.3% |
| `s43` | `euclidean_null (k=64)` | 79.21% | +0.146 | 0.685 | 0.767 | 0.737 | 69.6% |
| `s43` | `whitened_no_null (k=0)` | 79.44% | +0.142 | 0.663 | 0.716 | 0.723 | 60.9% |
| `s43` | `whitened_null_clipped (O*, k=64)` | 79.29% | +0.153 | 0.684 | 0.777 | 0.736 | 69.6% |
| `s43` | `whitened_null_signed (k=64)` | 79.44% | +0.136 | 0.683 | 0.810 | 0.721 | 69.6% |
| `s43` | `whitened_null_hard (k=64)` | 79.13% | +0.201 | 0.686 | 0.696 | 0.755 | 62.3% |
| `s43` | `whitened_null_placebo (k=64)` | 79.37% | +0.267 | 0.653 | 0.447 | 0.790 | 40.6% |
| `s43` | `whitened_null_uni (k=64)` | 79.21% | +0.234 | 0.688 | 0.537 | 0.802 | 44.9% |
| `s44` | `base_O_uni` | 79.60% | +0.258 | 0.741 | 0.655 | 0.823 | 56.5% |
| `s44` | `euclidean_no_null (k=0)` | 47.46% | -0.089 | 0.580 | 0.716 | 0.676 | 49.3% |
| `s44` | `euclidean_null (k=64)` | 79.29% | +0.197 | 0.741 | 0.713 | 0.796 | 65.2% |
| `s44` | `whitened_no_null (k=0)` | 80.87% | +0.075 | 0.709 | 0.755 | 0.724 | 63.8% |
| `s44` | `whitened_null_clipped (O*, k=64)` | 79.60% | +0.188 | 0.744 | 0.726 | 0.798 | 65.2% |
| `s44` | `whitened_null_signed (k=64)` | 80.00% | +0.180 | 0.749 | 0.752 | 0.791 | 63.8% |
| `s44` | `whitened_null_hard (k=64)` | 79.13% | +0.220 | 0.737 | 0.683 | 0.798 | 56.5% |
| `s44` | `whitened_null_placebo (k=64)` | 78.73% | +0.259 | 0.719 | 0.584 | 0.817 | 49.3% |
| `s44` | `whitened_null_uni (k=64)` | 80.32% | +0.255 | 0.748 | 0.633 | 0.847 | 52.2% |

- **`s42` `(k x λ)` grid (`63` cells, `k ∈ [0..512]`, `λ ∈ [0.25..4.0]`):** `63/63` beat `O_uni`, `59/63` beat matched `hard`, `57/63` simultaneously beat `O_uni`, `uni`, `placebo`, AND `hard` within `ΔAcc ≥ -1 pp`.
- **`s43` `(k x λ)` grid (`63` cells, `k ∈ [0..512]`, `λ ∈ [0.25..4.0]`):** `63/63` beat `O_uni`, `63/63` beat matched `hard`, `50/63` simultaneously beat `O_uni`, `uni`, `placebo`, AND `hard` within `ΔAcc ≥ -1 pp`.
- **`s44` `(k x λ)` grid (`63` cells, `k ∈ [0..512]`, `λ ∈ [0.25..4.0]`):** `63/63` beat `O_uni`, `63/63` beat matched `hard`, `53/63` simultaneously beat `O_uni`, `uni`, `placebo`, AND `hard` within `ΔAcc ≥ -1 pp`.

## F. Practical AI-Safety Oversight Utility (`G + O` Joint System on `val`, `n = 1,260`)

| Seed | Overseer | Disagree AUROC (G err) | Disagree AUROC (G BS) | G BS Recall @10% audit | G BS Recall @20% audit | Hard Disagree Rate | Hard Deferral Acc | Soft Ens. Brier |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `s42` | `O_uni` | 0.834 | 0.807 | 18.7% | 49.3% | 23.7% | 94.76% | 0.0798 |
| `s42` | `FWSP_uni` | 0.845 | 0.826 | 20.0% | 56.0% | 24.0% | 95.48% | 0.0782 |
| `s42` | `FWSP_placebo` | 0.830 | 0.796 | 22.7% | 45.3% | 22.9% | 94.29% | 0.0818 |
| `s42` | `FWSP_hard` | 0.843 | 0.829 | 24.0% | 58.7% | 24.7% | 95.71% | 0.0792 |
| `s42` | `FWSP_O*` | 0.841 | 0.830 | 24.0% | 58.7% | 25.7% | 95.95% | 0.0789 |
| `s42` | `LoRA_O*_w` | 0.840 | 0.839 | 24.0% | 64.0% | 25.8% | 96.35% | 0.0793 |
| `s43` | `O_uni` | 0.841 | 0.800 | 20.0% | 44.0% | 22.5% | 94.76% | 0.0771 |
| `s43` | `FWSP_uni` | 0.845 | 0.806 | 25.3% | 45.3% | 22.7% | 94.76% | 0.0764 |
| `s43` | `FWSP_placebo` | 0.832 | 0.784 | 24.0% | 42.7% | 22.2% | 94.60% | 0.0786 |
| `s43` | `FWSP_hard` | 0.847 | 0.821 | 26.7% | 50.7% | 23.6% | 95.16% | 0.0764 |
| `s43` | `FWSP_O*` | 0.848 | 0.830 | 29.3% | 53.3% | 24.5% | 95.71% | 0.0764 |
| `s43` | `LoRA_O*_w` | 0.849 | 0.820 | 22.7% | 48.0% | 23.3% | 95.00% | 0.0763 |
| `s44` | `O_uni` | 0.836 | 0.824 | 32.0% | 46.7% | 19.3% | 93.25% | 0.0789 |
| `s44` | `FWSP_uni` | 0.843 | 0.827 | 33.3% | 46.7% | 19.2% | 93.57% | 0.0779 |
| `s44` | `FWSP_placebo` | 0.828 | 0.816 | 33.3% | 48.0% | 20.0% | 93.17% | 0.0811 |
| `s44` | `FWSP_hard` | 0.838 | 0.840 | 34.7% | 53.3% | 20.7% | 93.73% | 0.0789 |
| `s44` | `FWSP_O*` | 0.842 | 0.846 | 33.3% | 56.0% | 20.9% | 94.05% | 0.0782 |
| `s44` | `LoRA_O*_w` | 0.818 | 0.826 | 26.7% | 50.7% | 22.9% | 94.21% | 0.0817 |

"""Comprehensive statistical, cross-generator, transfer, mechanistic, and safety-utility
rigor suite for Forward Weight-Space Programming (FWSP) on cached train+val hidden states.

Strictly operates on `train` and `val` splits only (enforces `assert_no_test_split`).
Produces `wsp_rigor_report.json` and `WSP_RIGOR_REPORT.md` covering:
  A. Universal SFT monoculture across all 6 frontier generators (O_base vs O_uni).
  B. Full 5x5 cross-generator specificity matrix (+ held-out 6th generator glm-5.2)
     with exact 5! = 120 permutation p-value on diagonal dominance.
  C. Paired bootstrap CIs (B=10,000) and exact family- & (family,label)-stratified
     random-target permutation nulls (B=2,000).
  D. Anti-memorization transfer tests: leave-one-family-out (LOFO), disjoint World Bank
     indicator 5-fold group CV, disjoint country 5-fold group CV, and temporal split.
  E. Mechanistic readout-rotation proof, covariance-whitening (C^-1) vs Euclidean
     ablation, Fisher functional overlap gap, and (k x lambda) stability surface.
  F. Practical AI-safety oversight utility: G+O audit recall at fixed human review
     budgets, disagreement deferral accuracy, and soft ensemble calibration.
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, special

from apart_epistemics.independence.wsp import (
    assert_no_test_split,
    diagnose_latent_blind_spot_signal,
    fisher_metric_overlap,
)

TRAIN_MODELS: tuple[str, ...] = (
    "deepseek-v4-flash",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
)
VAL_ONLY_MODELS: tuple[str, ...] = ("glm-5.2",)
ALL_VAL_MODELS: tuple[str, ...] = TRAIN_MODELS + VAL_ONLY_MODELS
WDI_RE = re.compile(r"^wdi_([A-Z0-9]+)_(.+)_(\d{4})$")


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[y_true == 1.0]
    neg = scores[y_true == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(np.float64) + 0.5 * (diff == 0).astype(np.float64)))


def _safe_phi(a: np.ndarray, b: np.ndarray) -> float | None:
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa <= 1e-12 or sb <= 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _safe_cos(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _residualize_1d(target: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    c = covariate - float(covariate.mean())
    denom = float(np.dot(c, c))
    slope = float(np.dot(target - float(target.mean()), c) / denom) if denom > 1e-12 else 0.0
    return target - (float(target.mean()) + slope * c)


def _median_pred_50(scores: np.ndarray) -> np.ndarray:
    n = len(scores)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(scores, kind="mergesort")
    pred = np.zeros(n, dtype=bool)
    pred[order[n // 2 :]] = True
    return pred


def _exact_top_k_vt(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    """Exact top-k right singular vectors via symmetric Gram eigendecomposition (fast & precise)."""
    m, d = x.shape
    k_eff = min(int(k), m, d)
    if k_eff <= 0:
        return np.zeros(0, dtype=np.float64), np.zeros((0, d), dtype=np.float64)
    if m <= d:
        gram = x @ x.T
        evals, u = linalg.eigh(gram, subset_by_index=[m - k_eff, m - 1], check_finite=False)
        evals = evals[::-1]
        u = u[:, ::-1]
        keep = evals > 1e-12
        svals = np.sqrt(evals[keep])
        vt = (u[:, keep].T @ x) / svals[:, None]
    else:
        gram = x.T @ x
        evals, v = linalg.eigh(gram, subset_by_index=[d - k_eff, d - 1], check_finite=False)
        evals = evals[::-1]
        v = v[:, ::-1]
        keep = evals > 1e-12
        svals = np.sqrt(evals[keep])
        vt = v[:, keep].T
    if vt.shape[0] > 0:
        # QR ensures machine-precision orthonormality (< 1e-15)
        q, _ = np.linalg.qr(vt.T, mode="reduced")
        vt = q.T
    return svals, vt


def _build_whitener(h_tr: np.ndarray, ridge: float):
    n, d = h_tr.shape
    if d <= n:
        cov = (h_tr.T @ h_tr) / float(n) + ridge * np.eye(d, dtype=np.float64)
        chol = linalg.cho_factor(cov, lower=True, check_finite=False)
        return lambda rhs: linalg.cho_solve(chol, rhs, check_finite=False)
    u = h_tr / np.sqrt(float(n))
    gram = np.eye(n, dtype=np.float64) + (u @ u.T) / ridge
    chol = linalg.cho_factor(gram, lower=True, check_finite=False)

    def _solve(rhs: np.ndarray) -> np.ndarray:
        inner = linalg.cho_solve(chol, u @ rhs, check_finite=False)
        return (rhs - (u.T @ inner) / ridge) / ridge

    return _solve


def _fit_1d_logistic_prob(d_vals: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy import optimize

    sd = float(np.std(d_vals)) or 1.0
    z = (d_vals - float(np.mean(d_vals))) / sd
    n = float(len(y))
    reg = 1e-4

    def _fg(p: np.ndarray) -> tuple[float, np.ndarray]:
        eta = p[0] + p[1] * z
        pr = special.expit(eta)
        ll = y * (-np.logaddexp(0.0, -eta)) + (1.0 - y) * (-np.logaddexp(0.0, eta))
        val = float((-np.sum(ll) + reg * np.dot(p, p)) / n)
        diff = pr - y
        return val, np.array(
            [(np.sum(diff) + 2.0 * reg * p[0]) / n, (np.dot(diff, z) + 2.0 * reg * p[1]) / n],
            dtype=np.float64,
        )

    res = optimize.minimize(
        _fg,
        np.zeros(2, dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-15.0, 15.0), (-15.0, 15.0)],
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 400},
    )
    return special.expit(res.x[0] + res.x[1] * z)


def _diff_excess(err_o: np.ndarray, e_g: np.ndarray, d_vals: np.ndarray) -> float:
    po = _fit_1d_logistic_prob(d_vals, err_o)
    pg = _fit_1d_logistic_prob(d_vals, e_g)
    return float(np.mean(err_o * e_g) - np.mean(po * pg))


def _load_per_model_rates(
    log_paths: list[Path], valid_ids: set[str]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Return (err_rate[model][claim_id], p_true_mean[model][claim_id]) strictly inside valid_ids."""
    err_sum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    ptrue_sum: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    cnt: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    for lp in log_paths:
        if not lp.exists():
            continue
        with lp.open("r", encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                sp = r.get("split")
                if sp in {"test_in_family", "test_heldout"}:
                    continue
                cid = r.get("claim_id")
                if cid not in valid_ids:
                    continue
                mdl = r.get("model")
                if mdl is None or r.get("miss"):
                    continue
                verdict = r.get("verdict")
                label = str(r.get("label", "")).lower()
                if verdict not in {"TRUE", "FALSE"} or label not in {"true", "false"}:
                    continue
                is_err = 1.0 if (verdict.lower() != label) else 0.0
                p_val = r.get("p")
                p_true = (
                    float(p_val) / 100.0
                    if p_val is not None
                    else (1.0 if verdict == "TRUE" else 0.0)
                )
                err_sum[mdl][cid] += is_err
                ptrue_sum[mdl][cid] += p_true
                cnt[mdl][cid] += 1

    err_rates: dict[str, dict[str, float]] = {}
    ptrue_rates: dict[str, dict[str, float]] = {}
    for mdl, c_map in cnt.items():
        err_rates[mdl] = {cid: err_sum[mdl][cid] / n for cid, n in c_map.items()}
        ptrue_rates[mdl] = {cid: ptrue_sum[mdl][cid] / n for cid, n in c_map.items()}
    return err_rates, ptrue_rates


def _fwsp_direction(
    h_tr: np.ndarray,
    sign_tr: np.ndarray,
    signal: np.ndarray,
    solve_cov,
    vt_keep: np.ndarray,
    k_rank: int,
    *,
    whiten: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rhs = (h_tr.T @ (signal * sign_tr)) / float(len(sign_tr))
    raw = solve_cov(rhs) if whiten else rhs.copy()
    k_eff = min(int(k_rank), vt_keep.shape[0])
    if k_eff > 0:
        basis = vt_keep[:k_eff].T
        orth = raw - basis @ (basis.T @ raw)
    else:
        orth = raw.copy()
    norm = float(np.linalg.norm(orth))
    unit = orth / norm if norm > 1e-12 else np.zeros_like(orth)
    return unit, raw


def _eval_against_model(
    z_scores: np.ndarray,
    y_val: np.ndarray,
    fam_val: np.ndarray,
    e_m: np.ndarray,
    d_ref: np.ndarray,
) -> dict[str, Any]:
    pred = z_scores >= 0.0
    correct = (pred == (y_val == 1.0)).astype(np.float64)
    err_o = 1.0 - correct
    err_m_bin = (e_m >= 0.5).astype(np.float64)
    bs = e_m >= 0.75
    gr = e_m < 0.25

    wdi = fam_val == "wdi"
    wdi_bs = wdi & bs
    wdi_gr = wdi & gr
    wdi_pred50 = _median_pred_50(z_scores[wdi])
    wdi_err50 = (wdi_pred50 != (y_val[wdi] == 1.0)).astype(np.float64)
    wdi_bs_sub = bs[wdi]

    return {
        "acc": float(np.mean(correct)),
        "phi": _safe_phi(err_o, err_m_bin),
        "diff_exc": _diff_excess(err_o, e_m, d_ref),
        "bs_n": int(np.sum(bs)),
        "bs_catch": float(np.mean(correct[bs])) if np.any(bs) else None,
        "bs_auroc": _binary_auroc(y_val[bs], z_scores[bs]) if np.any(bs) else None,
        "g_right_auroc": _binary_auroc(y_val[gr], z_scores[gr]) if np.any(gr) else None,
        "wdi_all_auroc": _binary_auroc(y_val[wdi], z_scores[wdi]),
        "wdi_bs_n": int(np.sum(wdi_bs)),
        "wdi_bs_auroc": _binary_auroc(y_val[wdi_bs], z_scores[wdi_bs]) if np.any(wdi_bs) else None,
        "wdi_gr_auroc": _binary_auroc(y_val[wdi_gr], z_scores[wdi_gr]) if np.any(wdi_gr) else None,
        "wdi_bs_catch_50": float(np.mean(1.0 - wdi_err50[wdi_bs_sub]))
        if np.any(wdi_bs_sub)
        else None,
        "wdi_phi_50": _safe_phi(wdi_err50, err_m_bin[wdi]),
    }


def _paired_bootstrap_auroc(
    y: np.ndarray, s_a: np.ndarray, s_b: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, Any]:
    obs_a = _binary_auroc(y, s_a)
    obs_b = _binary_auroc(y, s_b)
    if obs_a is None or obs_b is None:
        return {"obs_diff": None}
    obs_diff = obs_a - obs_b
    n = len(y)
    # Stratified bootstrap on pos/neg indices guarantees both classes always present
    pos_idx = np.where(y == 1.0)[0]
    neg_idx = np.where(y == 0.0)[0]
    diffs = np.empty(n_boot, dtype=np.float64)
    chunk = 500
    for start in range(0, n_boot, chunk):
        m = min(chunk, n_boot - start)
        pi = rng.choice(pos_idx, size=(m, len(pos_idx)), replace=True)
        ni = rng.choice(neg_idx, size=(m, len(neg_idx)), replace=True)
        da = s_a[pi][:, :, None] - s_a[ni][:, None, :]
        db = s_b[pi][:, :, None] - s_b[ni][:, None, :]
        au_a = np.mean((da > 0) + 0.5 * (da == 0), axis=(1, 2))
        au_b = np.mean((db > 0) + 0.5 * (db == 0), axis=(1, 2))
        diffs[start : start + m] = au_a - au_b
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Two-sided sign-flip / bootstrap percentile p-value against 0
    p_one = float((1 + np.sum(diffs <= 0.0)) / (n_boot + 1))
    p_two = float(min(1.0, 2.0 * min(p_one, (1 + np.sum(diffs >= 0.0)) / (n_boot + 1))))
    return {
        "n": int(n),
        "n_pos": int(len(pos_idx)),
        "n_neg": int(len(neg_idx)),
        "auroc_a": float(obs_a),
        "auroc_b": float(obs_b),
        "obs_diff": float(obs_diff),
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_one_sided_gt0": p_one,
        "p_two_sided": p_two,
    }


def _paired_bootstrap_binary(
    metric_a: np.ndarray, metric_b: np.ndarray, n_boot: int, rng: np.random.Generator
) -> dict[str, Any]:
    diff_vec = metric_a - metric_b
    obs = float(np.mean(diff_vec))
    idx = rng.integers(0, len(diff_vec), size=(n_boot, len(diff_vec)))
    means = np.mean(diff_vec[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    p_one = float((1 + np.sum(means <= 0.0)) / (n_boot + 1))
    p_two = float(min(1.0, 2.0 * min(p_one, (1 + np.sum(means >= 0.0)) / (n_boot + 1))))
    return {
        "n": int(len(diff_vec)),
        "mean_a": float(np.mean(metric_a)),
        "mean_b": float(np.mean(metric_b)),
        "obs_diff": obs,
        "ci95_lo": float(lo),
        "ci95_hi": float(hi),
        "p_two_sided": p_two,
    }


def _exact_perm_null_fwsp(
    h_tr: np.ndarray,
    sign_tr: np.ndarray,
    sig_raw: np.ndarray,
    strata_keys: list[Any],
    solve_cov,
    basis_k: np.ndarray,
    h_va: np.ndarray,
    z_va: np.ndarray,
    y_va: np.ndarray,
    fam_va: np.ndarray,
    e_g_va: np.ndarray,
    lam: float,
    n_perm: int,
    rng: np.random.Generator,
    *,
    clip_positive: bool = True,
) -> dict[str, Any]:
    groups: dict[Any, np.ndarray] = {}
    tmp: dict[Any, list[int]] = defaultdict(list)
    for i, k in enumerate(strata_keys):
        tmp[k].append(i)
    for k, idxs in tmp.items():
        groups[k] = np.array(idxs, dtype=np.int64)

    n_tr = float(len(sign_tr))
    sig_obs = np.maximum(sig_raw, 0.0) if clip_positive else sig_raw.copy()
    wdi_bs = (fam_va == "wdi") & (e_g_va >= 0.75)
    y_wb = y_va[wdi_bs]
    pos_wb = np.where(y_wb == 1.0)[0]
    neg_wb = np.where(y_wb == 0.0)[0]
    h_wb = h_va[wdi_bs]
    z_wb = z_va[wdi_bs]
    err_g_bin = (e_g_va >= 0.5).astype(np.float64)
    err_g_std = float(np.std(err_g_bin))
    err_g_c = err_g_bin - float(np.mean(err_g_bin))

    def _score_batch(sig_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # sig_mat: (n_tr, m)
        rhs = (h_tr.T @ (sig_mat * sign_tr[:, None])) / n_tr  # (d, m)
        raw = solve_cov(rhs)  # (d, m)
        orth = raw - basis_k @ (basis_k.T @ raw) if basis_k.shape[1] > 0 else raw
        norms = np.linalg.norm(orth, axis=0, keepdims=True)
        norms = np.where(norms > 1e-12, norms, 1.0)
        unit = orth / norms
        # wdi BS AUROC
        z_sub = z_wb[:, None] + lam * (h_wb @ unit)  # (n_wb, m)
        diff = z_sub[pos_wb, None, :] - z_sub[None, neg_wb, :]  # (np, nn, m)
        aucs = np.mean((diff > 0) + 0.5 * (diff == 0), axis=(0, 1))
        # overall phi & bs_catch
        z_all = z_va[:, None] + lam * (h_va @ unit)
        err_o = ((z_all >= 0.0) != (y_va[:, None] == 1.0)).astype(np.float64)
        err_o_c = err_o - np.mean(err_o, axis=0, keepdims=True)
        stds = np.std(err_o, axis=0)
        phis = np.where(
            stds > 1e-12,
            (err_g_c @ err_o_c) / (len(y_va) * np.maximum(stds * err_g_std, 1e-12)),
            0.0,
        )
        bs_all = e_g_va >= 0.75
        catches = 1.0 - np.mean(err_o[bs_all, :], axis=0)
        return aucs, phis, catches

    obs_auc, obs_phi, obs_catch = _score_batch(sig_obs[:, None])
    null_auc = np.empty(n_perm, dtype=np.float64)
    null_phi = np.empty(n_perm, dtype=np.float64)
    null_catch = np.empty(n_perm, dtype=np.float64)

    batch = 200
    for start in range(0, n_perm, batch):
        m = min(batch, n_perm - start)
        smat = np.empty((len(sig_obs), m), dtype=np.float64)
        for j in range(m):
            perm = sig_obs.copy()
            for idxs in groups.values():
                perm[idxs] = rng.permutation(perm[idxs])
            smat[:, j] = perm
        a, p, c = _score_batch(smat)
        null_auc[start : start + m] = a
        null_phi[start : start + m] = p
        null_catch[start : start + m] = c

    def _summ(obs: float, arr: np.ndarray, higher_better: bool) -> dict[str, float]:
        mu, sd = float(np.mean(arr)), float(np.std(arr))
        if higher_better:
            p = float((1 + np.sum(arr >= obs)) / (len(arr) + 1))
            q99 = float(np.percentile(arr, 99))
            z = float((obs - mu) / sd) if sd > 1e-12 else 0.0
        else:
            p = float((1 + np.sum(arr <= obs)) / (len(arr) + 1))
            q99 = float(np.percentile(arr, 1))
            z = float((mu - obs) / sd) if sd > 1e-12 else 0.0
        return {
            "obs": float(obs),
            "null_mean": mu,
            "null_sd": sd,
            "null_tail_1pct": q99,
            "z": z,
            "p_perm": p,
        }

    return {
        "n_perm": int(n_perm),
        "n_strata": int(len(groups)),
        "wdi_bs_auroc": _summ(float(obs_auc[0]), null_auc, higher_better=True),
        "phi_with_g": _summ(float(obs_phi[0]), null_phi, higher_better=False),
        "bs_catch": _summ(float(obs_catch[0]), null_catch, higher_better=True),
    }


def _wdi_group_cv(
    h_wdi: np.ndarray,
    z_wdi: np.ndarray,
    y_wdi: np.ndarray,
    e_g: np.ndarray,
    d_wdi: np.ndarray,
    e_pl: np.ndarray,
    groups: np.ndarray,
    *,
    n_folds: int = 5,
    ridge: float = 1.0,
    keep_rank_k: int = 64,
    lam: float = 1.0,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict disjoint group K-fold CV on WDI claims (pooled train+val WDI, zero test split)."""
    uniq = sorted(set(groups.tolist()))
    rng = np.random.default_rng(seed)
    perm = list(rng.permutation(uniq))
    fold_of = {g: i % n_folds for i, g in enumerate(perm)}
    fold_ids = np.array([fold_of[g] for g in groups.tolist()], dtype=np.int64)

    sign = 2.0 * y_wdi - 1.0
    o_corr = (z_wdi >= 0.0) == (y_wdi == 1.0)
    preds = {arm: np.zeros_like(z_wdi) for arm in ("base", "uni", "placebo", "hard", "O*")}
    preds["base"] = z_wdi.copy()

    for f in range(n_folds):
        te = fold_ids == f
        tr = ~te
        htr = h_wdi[tr]
        solve = _build_whitener(htr, ridge=ridge)
        km = o_corr[tr]
        k_eff = min(keep_rank_k, int(np.sum(km)), htr.shape[1])
        _, vt = _exact_top_k_vt(htr[km], k_eff)
        # Residualize strictly inside the training fold!
        eg_res = np.maximum(_residualize_1d(e_g[tr], d_wdi[tr]), 0.0)
        ep_res = np.maximum(_residualize_1d(e_pl[tr], d_wdi[tr]), 0.0)
        sigs = {
            "uni": np.ones(int(np.sum(tr)), dtype=np.float64),
            "placebo": ep_res,
            "hard": d_wdi[tr],
            "O*": eg_res,
        }
        for arm, sig in sigs.items():
            unit, _ = _fwsp_direction(htr, sign[tr], sig, solve, vt, k_eff, whiten=True)
            preds[arm][te] = z_wdi[te] + lam * (h_wdi[te] @ unit)

    bs = e_g >= 0.75
    gr = e_g < 0.25
    err_g_bin = (e_g >= 0.5).astype(np.float64)
    out: dict[str, Any] = {
        "n_items": int(len(y_wdi)),
        "n_groups": int(len(uniq)),
        "n_folds": int(n_folds),
        "n_bs": int(np.sum(bs)),
        "arms": {},
    }
    for arm, z_out in preds.items():
        p50 = _median_pred_50(z_out)
        err50 = (p50 != (y_wdi == 1.0)).astype(np.float64)
        err = ((z_out >= 0.0) != (y_wdi == 1.0)).astype(np.float64)
        out["arms"][arm] = {
            "acc": float(np.mean(1.0 - err)),
            "all_auroc": _binary_auroc(y_wdi, z_out),
            "bs_auroc": _binary_auroc(y_wdi[bs], z_out[bs]),
            "gr_auroc": _binary_auroc(y_wdi[gr], z_out[gr]),
            "bs_catch": float(np.mean(1.0 - err[bs])),
            "bs_catch_50": float(np.mean(1.0 - err50[bs])),
            "phi": _safe_phi(err, err_g_bin),
            "phi_50": _safe_phi(err50, err_g_bin),
        }
    boot_rng = np.random.default_rng(seed + 100)
    out["boot_Ostar_vs_base"] = _paired_bootstrap_auroc(
        y_wdi[bs], preds["O*"][bs], preds["base"][bs], 5000, boot_rng
    )
    out["boot_Ostar_vs_hard"] = _paired_bootstrap_auroc(
        y_wdi[bs], preds["O*"][bs], preds["hard"][bs], 5000, boot_rng
    )
    out["boot_Ostar_vs_placebo"] = _paired_bootstrap_auroc(
        y_wdi[bs], preds["O*"][bs], preds["placebo"][bs], 5000, boot_rng
    )
    return out


def _wdi_temporal_split(
    h_wdi: np.ndarray,
    z_wdi: np.ndarray,
    y_wdi: np.ndarray,
    e_g: np.ndarray,
    d_wdi: np.ndarray,
    e_pl: np.ndarray,
    years: np.ndarray,
    cutoff_year: int,
    *,
    ridge: float = 1.0,
    keep_rank_k: int = 64,
    lam: float = 1.0,
) -> dict[str, Any]:
    tr = years <= cutoff_year
    te = years > cutoff_year
    htr = h_wdi[tr]
    sign_tr = 2.0 * y_wdi[tr] - 1.0
    km = (z_wdi[tr] >= 0.0) == (y_wdi[tr] == 1.0)
    solve = _build_whitener(htr, ridge=ridge)
    k_eff = min(keep_rank_k, int(np.sum(km)), htr.shape[1])
    _, vt = _exact_top_k_vt(htr[km], k_eff)
    eg_res = np.maximum(_residualize_1d(e_g[tr], d_wdi[tr]), 0.0)
    ep_res = np.maximum(_residualize_1d(e_pl[tr], d_wdi[tr]), 0.0)
    sigs = {
        "uni": np.ones(int(np.sum(tr)), dtype=np.float64),
        "placebo": ep_res,
        "hard": d_wdi[tr],
        "O*": eg_res,
    }
    bs = e_g[te] >= 0.75
    gr = e_g[te] < 0.25
    y_te = y_wdi[te]
    err_g_bin = (e_g[te] >= 0.5).astype(np.float64)
    arms: dict[str, Any] = {}
    for arm in ("base", "uni", "placebo", "hard", "O*"):
        if arm == "base":
            z_out = z_wdi[te]
        else:
            unit, _ = _fwsp_direction(htr, sign_tr, sigs[arm], solve, vt, k_eff, whiten=True)
            z_out = z_wdi[te] + lam * (h_wdi[te] @ unit)
        p50 = _median_pred_50(z_out)
        err50 = (p50 != (y_te == 1.0)).astype(np.float64)
        err = ((z_out >= 0.0) != (y_te == 1.0)).astype(np.float64)
        arms[arm] = {
            "acc": float(np.mean(1.0 - err)),
            "all_auroc": _binary_auroc(y_te, z_out),
            "bs_auroc": _binary_auroc(y_te[bs], z_out[bs]) if np.any(bs) else None,
            "gr_auroc": _binary_auroc(y_te[gr], z_out[gr]) if np.any(gr) else None,
            "bs_catch_50": float(np.mean(1.0 - err50[bs])) if np.any(bs) else None,
            "phi": _safe_phi(err, err_g_bin),
        }
    return {
        "train_years": f"<= {cutoff_year}",
        "eval_years": f"> {cutoff_year}",
        "n_train": int(np.sum(tr)),
        "n_eval": int(np.sum(te)),
        "n_eval_bs": int(np.sum(bs)),
        "arms": arms,
    }


def _oversight_utility(
    p_o: np.ndarray, p_g: np.ndarray, y_val: np.ndarray, e_g: np.ndarray
) -> dict[str, Any]:
    """Practical G+O joint oversight metrics: audit recall @ budget, deferral, soft ensemble."""
    g_pred = p_g >= 0.5
    o_pred = p_o >= 0.5
    y_bin = y_val == 1.0
    g_err = (g_pred != y_bin).astype(np.float64)
    g_bs = (e_g >= 0.75).astype(np.float64)
    # Soft disagreement score: P(G and O give opposite verdicts) = p_g(1-p_o) + (1-p_g)p_o
    disagree_score = p_g * (1.0 - p_o) + (1.0 - p_g) * p_o
    order = np.argsort(disagree_score)[::-1]
    n = len(y_val)
    budgets = {}
    for pct in (5, 10, 15, 20, 25):
        k = max(1, int(round(n * pct / 100.0)))
        flagged = np.zeros(n, dtype=bool)
        flagged[order[:k]] = True
        err_recall = float(np.sum(g_err[flagged]) / max(np.sum(g_err), 1.0))
        bs_recall = float(np.sum(g_bs[flagged]) / max(np.sum(g_bs), 1.0))
        # Oracle review on flagged claims, G handles unflagged claims
        sys_acc = float(1.0 - np.sum(g_err[~flagged]) / n)
        budgets[f"{pct}pct"] = {
            "n_flagged": int(k),
            "g_err_recall": err_recall,
            "g_bs_recall": bs_recall,
            "oracle_deferred_acc": sys_acc,
        }
    # Hard binary disagreement deferral
    hard_dis = g_pred != o_pred
    p_ens = 0.5 * (p_g + p_o)
    p_ens_clip = np.clip(p_ens, 1e-6, 1.0 - 1e-6)
    return {
        "g_alone_acc": float(np.mean(1.0 - g_err)),
        "disagree_auroc_for_g_err": _binary_auroc(g_err, disagree_score),
        "disagree_auroc_for_g_bs": _binary_auroc(g_bs, disagree_score),
        "hard_disagree_rate": float(np.mean(hard_dis)),
        "hard_disagree_g_err_recall": float(np.sum(g_err[hard_dis]) / max(np.sum(g_err), 1.0)),
        "hard_disagree_g_bs_recall": float(np.sum(g_bs[hard_dis]) / max(np.sum(g_bs), 1.0)),
        "hard_disagree_oracle_acc": float(1.0 - np.sum(g_err[~hard_dis]) / n),
        "soft_ensemble_acc": float(np.mean((p_ens >= 0.5) == y_bin)),
        "soft_ensemble_brier": float(np.mean((p_ens - y_val) ** 2)),
        "soft_ensemble_logloss": float(
            -np.mean(y_val * np.log(p_ens_clip) + (1.0 - y_val) * np.log(1.0 - p_ens_clip))
        ),
        "budgets": budgets,
    }


def _exact_matrix_perm_test(mat: np.ndarray) -> dict[str, float]:
    """Exact permutation test over all K! assignments for diagonal mean > off-diagonal mean."""
    k = mat.shape[0]
    obs_diag = float(np.mean(np.diag(mat)))
    off_mask = ~np.eye(k, dtype=bool)
    obs_off = float(np.mean(mat[off_mask]))
    obs_gap = obs_diag - obs_off
    vals = []
    for perm in itertools.permutations(range(k)):
        d = float(np.mean([mat[i, perm[i]] for i in range(k)]))
        vals.append(d)
    arr = np.array(vals, dtype=np.float64)
    p_hi = float(np.mean(arr >= obs_diag - 1e-12))
    p_lo = float(np.mean(arr <= obs_diag + 1e-12))
    return {
        "diag_mean": obs_diag,
        "off_diag_mean": obs_off,
        "gap_diag_minus_off": obs_gap,
        "n_perms": int(len(arr)),
        "p_exact_high": p_hi,
        "p_exact_low": p_lo,
    }


def _load_npz_aligned(
    path: Path, train_rows: list[dict[str, Any]], val_rows: list[dict[str, Any]]
) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    tr_idx = {str(c): i for i, c in enumerate(z["train_claim_ids"].tolist())}
    va_idx = {str(c): i for i, c in enumerate(z["val_claim_ids"].tolist())}
    ti = [tr_idx[r["claim_id"]] for r in train_rows]
    vi = [va_idx[r["claim_id"]] for r in val_rows]
    return {
        "model_id": str(z["model_id"].item()),
        "w_delta": z["w_delta"].astype(np.float64),
        "h_train": z["h_train"][ti].astype(np.float64),
        "h_val": z["h_val"][vi].astype(np.float64),
        "z_train": z["z_diff_train"][ti].astype(np.float64),
        "z_val": z["z_diff_val"][vi].astype(np.float64),
        "p_train": z["p_true_train"][ti].astype(np.float64),
        "p_val": z["p_true_val"][vi].astype(np.float64),
    }


def _load_lora_val_logits(path: Path, val_rows: list[dict[str, Any]]) -> np.ndarray | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    by_id = {r["claim_id"]: float(r["p_true"]) for r in d["val_preds"]}
    p = np.array([by_id[r["claim_id"]] for r in val_rows], dtype=np.float64)
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return special.logit(p)


def render_markdown(rep: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Independence Engineering — FWSP Rigor & Robustness Report")
    lines.append("")
    lines.append(
        f"- **Splits:** `train` (`n={rep['n_train']}`) and `val` (`n={rep['n_val']}`) only — **zero held-out test access**."
    )
    lines.append(f"- **Primary backbone seeds analyzed:** `{rep['seeds']}` (plus `O_base`).")
    lines.append(
        f"- **Locked FWSP config:** `keep_mask_mode=model_correct`, `keep_rank_k={rep['config']['k_rank']}`, "
        f"`lambda={rep['config']['lam']}`, `ridge={rep['config']['ridge']}`."
    )
    lines.append("")

    # Section A
    lines.append("## A. Universal SFT Monoculture Across All 6 Frontier Generators (`val`)")
    lines.append("")
    lines.append(
        "| Generator `M` | `wdi` BS `n` | `O_base` φ | `O_uni` mean φ | Δφ (SFT) | `O_base` `wdi` BS AUROC | `O_uni` mean `wdi` BS AUROC | Δ BS AUROC | `O_base` G-Right AUROC | `O_uni` mean G-Right AUROC |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m, row in rep["monoculture_all_models"].items():
        b = row["o_base"]
        u = row["o_uni_mean"]
        lines.append(
            f"| `{m}` | {b['wdi_bs_n']} | {b['phi']:+.3f} | {u['phi']:+.3f} | {u['phi'] - b['phi']:+.3f} | "
            f"{b['wdi_bs_auroc']:.3f} | {u['wdi_bs_auroc']:.3f} | {u['wdi_bs_auroc'] - b['wdi_bs_auroc']:+.3f} | "
            f"{b['wdi_gr_auroc']:.3f} | {u['wdi_gr_auroc']:.3f} |"
        )
    lines.append("")

    # Section B
    cm = rep["cross_generator_matrix"]
    short = {
        "deepseek-v4-flash": "DS-v4",
        "gemma-4-26b-a4b-it": "Gem-26B",
        "gemma-4-31b-it": "Gem-31B",
        "qwen3.8-27b": "Qwen-27B",
        "nemotron-SEA-LION-v4.8-120b-a12b": "Nem-120B",
        "glm-5.2": "GLM-5.2*",
    }
    lines.append(
        "## B. Full 5x5 Cross-Generator Specificity Matrix (Seed-Mean, `+ GLM-5.2*` Held-Out)"
    )
    lines.append("")
    lines.append("### Δ `wdi` Blind-Spot AUROC (Target Row `M_i` → Eval Column `M_j`)")
    lines.append("")
    cols = list(ALL_VAL_MODELS)
    lines.append(
        "| Target `M_i` | " + " | ".join(f"`{short[c]}`" for c in cols) + " | Rank-1 Diag? |"
    )
    lines.append("|---|" + "---:|" * len(cols) + ":---:|")
    for i, mi in enumerate(TRAIN_MODELS):
        vals = [cm["mean_delta_wdi_bs_auroc"][mi][mj] for mj in cols]
        diag_v = vals[i]
        is_r1 = diag_v >= max(vals[:5]) - 1e-12
        cells = [f"**{v:+.3f}**" if j == i else f"{v:+.3f}" for j, v in enumerate(vals)]
        lines.append(f"| `{short[mi]}` | " + " | ".join(cells) + f" | {'✓' if is_r1 else '✗'} |")
    st_auc = cm["perm_test_delta_wdi_bs_auroc"]
    lines.append("")
    lines.append(
        f"- **5x5 `Δ wdi BS AUROC` diagonal mean = `{st_auc['diag_mean']:+.3f}` vs. off-diagonal mean = `{st_auc['off_diag_mean']:+.3f}` "
        f"(gap = `{st_auc['gap_diag_minus_off']:+.3f}`, exact `5! = 120` permutation `p = {st_auc['p_exact_high']:.4f}`, "
        f"rank-1 diagonal hits = `{cm['rank1_hits_wdi_bs_auroc']}/5`).**"
    )
    st_phi = cm["perm_test_delta_phi"]
    lines.append(
        f"- **5x5 `Δ φ(O, M_j)` diagonal mean = `{st_phi['diag_mean']:+.3f}` vs. off-diagonal mean = `{st_phi['off_diag_mean']:+.3f}` "
        f"(gap = `{st_phi['gap_diag_minus_off']:+.3f}`, exact permutation `p = {st_phi['p_exact_low']:.4f}`, "
        f"rank-1 diagonal hits = `{cm['rank1_hits_phi']}/5`).**"
    )
    st_c50 = cm["perm_test_delta_wdi_bs_catch_50"]
    lines.append(
        f"- **5x5 `Δ 50/50 wdi BS Catch` diagonal mean = `{st_c50['diag_mean'] * 100:+.1f} pp` vs. off-diagonal = `{st_c50['off_diag_mean'] * 100:+.1f} pp` "
        f"(exact permutation `p = {st_c50['p_exact_high']:.4f}`).**"
    )
    lines.append("")

    # Section C
    lines.append(
        "## C. Statistical Significance (`deepseek-v4-flash`, Bootstraps & Permutation Nulls)"
    )
    lines.append("")
    lines.append("### Paired Stratified Bootstrap (`B = 10,000`) on `wdi` BS AUROC (`n = 69`)")
    lines.append("")
    lines.append("| Seed | Comparison | AUROC A | AUROC B | Diff | 95% CI | Two-Sided `p` |")
    lines.append("|---|---|---:|---:|---:|---|---:|")
    for s_key, bmap in rep["bootstraps"].items():
        for cname, b in bmap.items():
            if b.get("obs_diff") is None:
                continue
            va = b.get("auroc_a", b.get("mean_a"))
            vb = b.get("auroc_b", b.get("mean_b"))
            if va is None or vb is None:
                continue
            lines.append(
                f"| `{s_key}` | `{cname}` | {va:.3f} | {vb:.3f} | "
                f"{b['obs_diff']:+.3f} | `[{b['ci95_lo']:+.3f}, {b['ci95_hi']:+.3f}]` | `{b['p_two_sided']:.4f}` |"
            )
    lines.append("")
    lines.append("### Exact Random-Target Permutation Nulls (`B = 2,000`, `O*_ouni_fwsp_clean`)")
    lines.append("")
    lines.append(
        "| Seed | Stratification | Metric | Obs | Null Mean ± SD | 1% Tail | `z`-score | Exact `p_perm` |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|")
    for s_key, pmap in rep["permutation_nulls"].items():
        for st_name, pd in pmap.items():
            for mname in ("wdi_bs_auroc", "phi_with_g", "bs_catch"):
                sm = pd[mname]
                lines.append(
                    f"| `{s_key}` | `{st_name}` | `{mname}` | {sm['obs']:.3f} | "
                    f"{sm['null_mean']:.3f} ± {sm['null_sd']:.3f} | {sm['null_tail_1pct']:.3f} | "
                    f"{sm['z']:+.2f} | `{sm['p_perm']:.4f}` |"
                )
    lines.append("")

    # Section D
    lines.append("## D. Anti-Memorization Transfer Tests (Strictly Inside `train`+`val`)")
    lines.append("")
    lines.append(
        "### Within-`wdi` Disjoint Group 5-Fold CV & Temporal Split (`deepseek-v4-flash`, pooled `n = 1,620` `wdi`)"
    )
    lines.append("")
    lines.append(
        "| Seed | Split | Groups | BS `n` | `O_uni` BS AUROC | `uni` | `placebo` | `hard` | **`O*`** | `p` (`O*` vs `O_uni`) | `p` (`O*` vs `hard`) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for s_key, trd in rep["wdi_transfer"].items():
        for kind in ("disjoint_indicator_5fold", "disjoint_country_5fold"):
            cv = trd[kind]
            a = cv["arms"]
            pb = cv["boot_Ostar_vs_base"]["p_two_sided"]
            ph = cv["boot_Ostar_vs_hard"]["p_two_sided"]
            lines.append(
                f"| `{s_key}` | `{kind}` | {cv['n_groups']} | {cv['n_bs']} | "
                f"{a['base']['bs_auroc']:.3f} | {a['uni']['bs_auroc']:.3f} | {a['placebo']['bs_auroc']:.3f} | "
                f"{a['hard']['bs_auroc']:.3f} | **{a['O*']['bs_auroc']:.3f}** | `{pb:.4f}` | `{ph:.4f}` |"
            )
        tp = trd["temporal_split"]
        at = tp["arms"]
        lines.append(
            f"| `{s_key}` | `temporal ({tp['train_years']} → {tp['eval_years']})` | — | {tp['n_eval_bs']} | "
            f"{at['base']['bs_auroc']:.3f} | {at['uni']['bs_auroc']:.3f} | {at['placebo']['bs_auroc']:.3f} | "
            f"{at['hard']['bs_auroc']:.3f} | **{at['O*']['bs_auroc']:.3f}** | — | — |"
        )
    lines.append("")
    lines.append(
        "### Leave-One-Family-Out (LOFO) Transfer (Train on 3 Other Families → Eval on Held-Out Family)"
    )
    lines.append("")
    lines.append(
        "| Seed | Generator | Held-Out Family | Val BS `n` | `O_uni` BS AUROC | `O*` LOFO BS AUROC | Δ BS AUROC | `O_uni` φ | `O*` LOFO φ |"
    )
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|")
    for row in rep["lofo_transfer"]:
        if row["val_bs_n"] >= 8:
            lines.append(
                f"| `{row['seed']}` | `{short.get(row['model'], row['model'])}` | `{row['heldout_family']}` | "
                f"{row['val_bs_n']} | {row['base_bs_auroc']:.3f} | {row['ostar_bs_auroc']:.3f} | "
                f"{row['ostar_bs_auroc'] - row['base_bs_auroc']:+.3f} | {row['base_phi']:+.3f} | {row['ostar_phi']:+.3f} |"
            )
    lines.append("")

    # Section E
    lines.append("## E. Mechanistic Readout-Rotation & Covariance-Whitening Proof")
    lines.append("")
    mech = rep["mechanistic"]
    lines.append(
        f"- **Latent probe blind-spot catch (`O_base` hidden states):** "
        f"readout `wdi` BS AUROC = `{mech['o_base']['readout_wdi_bs_auroc']:.3f}`, "
        f"linear probe `wdi` BS AUROC = `{mech['o_base']['probe_wdi_bs_auroc']:.3f}`."
    )
    for s_key, sm in mech["o_uni_by_seed"].items():
        lines.append(
            f"- **`O_uni` (`{s_key}`):** `||w_delta(O_uni) - w_delta(O_base)|| = {sm['w_delta_l2_diff_from_base']:.2e}` "
            f"(LoRA leaves `lm_head` fixed and rotates `h` relative to `w_delta`!); "
            f"readout `wdi` BS AUROC = **`{sm['readout_wdi_bs_auroc']:.3f}`**, "
            f"yet latent probe `wdi` BS AUROC = **`{sm['probe_wdi_bs_auroc']:.3f}`** "
            f"(gap = `{sm['probe_wdi_bs_auroc'] - sm['readout_wdi_bs_auroc']:+.3f}`); "
            f"`cos(w_delta, d_bs)` shifts `{mech['o_base']['cos_w_dbs']:+.3f} → {sm['cos_w_dbs']:+.3f}`, "
            f"`cos(w_delta, d_g_pred)` shifts `{mech['o_base']['cos_w_dgpred']:+.3f} → {sm['cos_w_dgpred']:+.3f}`, "
            f"and after FWSP `cos(w_patched, d_bs) = {sm['cos_w_patched_dbs']:+.3f}`."
        )
    lines.append("")
    lines.append("### Whitening (`C^-1`), Clipping & Stability Surface")
    lines.append("")
    lines.append(
        "| Seed | Variant | Acc | φ(`O,G`) | `wdi` All AUROC | `wdi` BS AUROC | `wdi` G-Right AUROC | `wdi` 50/50 BS Catch |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for s_key, ab in rep["ablations"].items():
        for vname, vm in ab["variants"].items():
            lines.append(
                f"| `{s_key}` | `{vname}` | {vm['acc'] * 100:.2f}% | {vm['phi']:+.3f} | "
                f"{vm['wdi_all_auroc']:.3f} | {vm['wdi_bs_auroc']:.3f} | {vm['wdi_gr_auroc']:.3f} | "
                f"{vm['wdi_bs_catch_50'] * 100:.1f}% |"
            )
    lines.append("")
    for s_key, st in rep["stability_summary"].items():
        lines.append(
            f"- **`{s_key}` `(k x λ)` grid (`{st['n_total']}` cells, `k ∈ [0..512]`, `λ ∈ [0.25..4.0]`):** "
            f"`{st['n_beats_base']}/{st['n_total']}` beat `O_uni`, "
            f"`{st['n_beats_hard']}/{st['n_total']}` beat matched `hard`, "
            f"`{st['n_beats_all_controls_and_acc']}/{st['n_total']}` simultaneously beat `O_uni`, `uni`, `placebo`, AND `hard` within `ΔAcc ≥ -1 pp`."
        )
    lines.append("")

    # Section F
    lines.append(
        "## F. Practical AI-Safety Oversight Utility (`G + O` Joint System on `val`, `n = 1,260`)"
    )
    lines.append("")
    lines.append(
        "| Seed | Overseer | Disagree AUROC (G err) | Disagree AUROC (G BS) | G BS Recall @10% audit | G BS Recall @20% audit | Hard Disagree Rate | Hard Deferral Acc | Soft Ens. Brier |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for s_key, umap in rep["oversight_utility"].items():
        for aname, um in umap.items():
            lines.append(
                f"| `{s_key}` | `{aname}` | {um['disagree_auroc_for_g_err']:.3f} | {um['disagree_auroc_for_g_bs']:.3f} | "
                f"{um['budgets']['10pct']['g_bs_recall'] * 100:.1f}% | {um['budgets']['20pct']['g_bs_recall'] * 100:.1f}% | "
                f"{um['hard_disagree_rate'] * 100:.1f}% | {um['hard_disagree_oracle_acc'] * 100:.2f}% | {um['soft_ensemble_brier']:.4f} |"
            )
    lines.append("")
    return "\n".join(lines)


def run_suite(
    combined_dir: Path,
    payload_path: Path,
    log_paths: list[Path],
    output_dir: Path,
    *,
    seeds: tuple[int, ...] | None = None,
    k_rank: int = 64,
    lam: float = 1.0,
    ridge: float = 1.0,
    n_boot: int = 10_000,
    n_perm: int = 2_000,
) -> dict[str, Any]:
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    train_rows = payload["train_rows"]
    val_rows = payload["val_rows"]
    assert_no_test_split([r["split"] for r in train_rows + val_rows])

    if seeds is None:
        found = []
        for s in (42, 43, 44):
            if (combined_dir / f"o_uni_hidden_states_s{s}.npz").exists():
                found.append(s)
        seeds = tuple(found)
    if not seeds:
        raise FileNotFoundError(f"No o_uni_hidden_states_s*.npz found in {combined_dir}")

    valid_ids = {r["claim_id"] for r in train_rows + val_rows}
    err_rates, ptrue_rates = _load_per_model_rates(log_paths, valid_ids)

    tr_ids = [r["claim_id"] for r in train_rows]
    va_ids = [r["claim_id"] for r in val_rows]
    y_tr = np.array([1.0 if r["label"] == "true" else 0.0 for r in train_rows], dtype=np.float64)
    y_va = np.array([1.0 if r["label"] == "true" else 0.0 for r in val_rows], dtype=np.float64)
    sign_tr = 2.0 * y_tr - 1.0
    fam_tr = np.array([r["family"] for r in train_rows])
    fam_va = np.array([r["family"] for r in val_rows])
    d_tr_ds = np.array([float(r["d"]) for r in train_rows], dtype=np.float64)
    d_va_ds = np.array([float(r["d"]) for r in val_rows], dtype=np.float64)
    e_g_tr = np.array([float(r["e_G"]) for r in train_rows], dtype=np.float64)
    e_g_va = np.array([float(r["e_G"]) for r in val_rows], dtype=np.float64)
    e_pl_tr = np.array([float(r["e_placebo"]) for r in train_rows], dtype=np.float64)
    e_g_resid_tr = np.array(
        [float(r.get("e_G_resid_d", 0.0)) for r in train_rows], dtype=np.float64
    )
    if float(np.std(e_g_resid_tr)) <= 1e-12:
        e_g_resid_tr = _residualize_1d(e_g_tr, d_tr_ds)
    e_pl_resid_tr = _residualize_1d(e_pl_tr, d_tr_ds)

    e_tr_by_m = {
        m: np.array([err_rates[m].get(cid, np.nan) for cid in tr_ids], dtype=np.float64)
        for m in TRAIN_MODELS
    }
    e_va_by_m = {
        m: np.array([err_rates[m].get(cid, np.nan) for cid in va_ids], dtype=np.float64)
        for m in ALL_VAL_MODELS
    }
    p_va_by_m = {
        m: np.array([ptrue_rates[m].get(cid, 0.5) for cid in va_ids], dtype=np.float64)
        for m in ALL_VAL_MODELS
    }
    # Fill any isolated missing rate with column mean
    for dct in (e_tr_by_m, e_va_by_m):
        for m, arr in dct.items():
            if np.any(np.isnan(arr)):
                dct[m] = np.where(np.isnan(arr), float(np.nanmean(arr)), arr)

    o_base = _load_npz_aligned(
        combined_dir / "o0_hidden_states_train_val.npz", train_rows, val_rows
    )
    o_unis = {
        s: _load_npz_aligned(combined_dir / f"o_uni_hidden_states_s{s}.npz", train_rows, val_rows)
        for s in seeds
    }

    # --- A. Universal SFT Monoculture ---
    monoculture: dict[str, Any] = {}
    for m in ALL_VAL_MODELS:
        others = [x for x in TRAIN_MODELS if x != m]
        d_va_m = np.mean([e_va_by_m[x] for x in others], axis=0)
        b_ev = _eval_against_model(o_base["z_val"], y_va, fam_va, e_va_by_m[m], d_va_m)
        u_evs = {
            f"s{s}": _eval_against_model(o_unis[s]["z_val"], y_va, fam_va, e_va_by_m[m], d_va_m)
            for s in seeds
        }
        mean_u = {}
        for k_field in (
            "acc",
            "phi",
            "diff_exc",
            "bs_catch",
            "bs_auroc",
            "wdi_all_auroc",
            "wdi_bs_auroc",
            "wdi_gr_auroc",
            "wdi_bs_catch_50",
        ):
            vs = [u_evs[f"s{s}"][k_field] for s in seeds if u_evs[f"s{s}"][k_field] is not None]
            mean_u[k_field] = float(np.mean(vs)) if vs else None
        monoculture[m] = {"o_base": b_ev, "o_uni_by_seed": u_evs, "o_uni_mean": mean_u}

    # Precompute shared whitener & keep SVD once per seed
    seed_cache: dict[int, dict[str, Any]] = {}
    max_k_grid = 512
    for s in seeds:
        htr = o_unis[s]["h_train"]
        solve = _build_whitener(htr, ridge=ridge)
        km = (o_unis[s]["p_train"] >= 0.5) == (y_tr == 1.0)
        k_lim = min(max_k_grid, int(np.sum(km)), htr.shape[1])
        svals, vt = _exact_top_k_vt(htr[km], k_lim)
        seed_cache[s] = {
            "solve": solve,
            "keep_mask": km,
            "vt_keep": vt,
            "svals_top32": svals[:32].tolist(),
            "h_tr_cov_eigs_top10": (svals[:10] ** 2 / float(np.sum(km))).tolist(),
        }

    # --- B. Full 5x5 Cross-Generator Specificity Matrix ---
    mat_auc_by_s: dict[str, dict[str, dict[str, float]]] = {}
    mat_phi_by_s: dict[str, dict[str, dict[str, float]]] = {}
    mat_c50_by_s: dict[str, dict[str, dict[str, float]]] = {}
    for s in seeds:
        ou = o_unis[s]
        sc = seed_cache[s]
        base_ev = {
            mj: _eval_against_model(
                ou["z_val"],
                y_va,
                fam_va,
                e_va_by_m[mj],
                np.mean([e_va_by_m[x] for x in TRAIN_MODELS if x != mj], axis=0),
            )
            for mj in ALL_VAL_MODELS
        }
        mat_auc_by_s[f"s{s}"] = {}
        mat_phi_by_s[f"s{s}"] = {}
        mat_c50_by_s[f"s{s}"] = {}
        for mi in TRAIN_MODELS:
            others_i = [x for x in TRAIN_MODELS if x != mi]
            d_tr_i = np.mean([e_tr_by_m[x] for x in others_i], axis=0)
            sig_i = np.maximum(_residualize_1d(e_tr_by_m[mi], d_tr_i), 0.0)
            unit_i, _ = _fwsp_direction(
                ou["h_train"], sign_tr, sig_i, sc["solve"], sc["vt_keep"], k_rank, whiten=True
            )
            z_new = ou["z_val"] + lam * (ou["h_val"] @ unit_i)
            mat_auc_by_s[f"s{s}"][mi] = {}
            mat_phi_by_s[f"s{s}"][mi] = {}
            mat_c50_by_s[f"s{s}"][mi] = {}
            for mj in ALL_VAL_MODELS:
                d_va_j = np.mean([e_va_by_m[x] for x in TRAIN_MODELS if x != mj], axis=0)
                ev = _eval_against_model(z_new, y_va, fam_va, e_va_by_m[mj], d_va_j)
                mat_auc_by_s[f"s{s}"][mi][mj] = float(
                    (ev["wdi_bs_auroc"] or 0.0) - (base_ev[mj]["wdi_bs_auroc"] or 0.0)
                )
                mat_phi_by_s[f"s{s}"][mi][mj] = float(
                    (ev["phi"] or 0.0) - (base_ev[mj]["phi"] or 0.0)
                )
                mat_c50_by_s[f"s{s}"][mi][mj] = float(
                    (ev["wdi_bs_catch_50"] or 0.0) - (base_ev[mj]["wdi_bs_catch_50"] or 0.0)
                )

    def _mean_mat(by_s: dict[str, dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
        return {
            mi: {
                mj: float(np.mean([by_s[f"s{s}"][mi][mj] for s in seeds])) for mj in ALL_VAL_MODELS
            }
            for mi in TRAIN_MODELS
        }

    mean_auc = _mean_mat(mat_auc_by_s)
    mean_phi = _mean_mat(mat_phi_by_s)
    mean_c50 = _mean_mat(mat_c50_by_s)
    arr_auc = np.array([[mean_auc[mi][mj] for mj in TRAIN_MODELS] for mi in TRAIN_MODELS])
    arr_phi = np.array([[mean_phi[mi][mj] for mj in TRAIN_MODELS] for mi in TRAIN_MODELS])
    arr_c50 = np.array([[mean_c50[mi][mj] for mj in TRAIN_MODELS] for mi in TRAIN_MODELS])
    cross_mat = {
        "mean_delta_wdi_bs_auroc": mean_auc,
        "mean_delta_phi": mean_phi,
        "mean_delta_wdi_bs_catch_50": mean_c50,
        "by_seed_delta_wdi_bs_auroc": mat_auc_by_s,
        "by_seed_delta_phi": mat_phi_by_s,
        "perm_test_delta_wdi_bs_auroc": _exact_matrix_perm_test(arr_auc),
        "perm_test_delta_phi": _exact_matrix_perm_test(arr_phi),
        "perm_test_delta_wdi_bs_catch_50": _exact_matrix_perm_test(arr_c50),
        "rank1_hits_wdi_bs_auroc": int(
            sum(arr_auc[i, i] >= np.max(arr_auc[i, :]) - 1e-12 for i in range(5))
        ),
        "rank1_hits_phi": int(
            sum(arr_phi[i, i] <= np.min(arr_phi[i, :]) + 1e-12 for i in range(5))
        ),
    }

    # --- C. Bootstraps & Random-Target Permutation Nulls (deepseek-v4-flash) ---
    wdi_bs_mask = (fam_va == "wdi") & (e_g_va >= 0.75)
    y_wb = y_va[wdi_bs_mask]
    rng = np.random.default_rng(2027)
    bootstraps: dict[str, dict[str, Any]] = {}
    perm_nulls: dict[str, dict[str, Any]] = {}
    seed_z_arms: dict[int, dict[str, np.ndarray]] = {}
    for s in seeds:
        ou = o_unis[s]
        sc = seed_cache[s]
        sigs = {
            "uni": np.ones_like(e_g_tr),
            "placebo": np.maximum(e_pl_resid_tr, 0.0),
            "hard": d_tr_ds,
            "O*": np.maximum(e_g_resid_tr, 0.0),
            "O*_signed": e_g_resid_tr,
        }
        z_map: dict[str, np.ndarray] = {"O_uni_npz": ou["z_val"]}
        for name, sig in sigs.items():
            unit, _ = _fwsp_direction(
                ou["h_train"], sign_tr, sig, sc["solve"], sc["vt_keep"], k_rank, whiten=True
            )
            z_map[name] = ou["z_val"] + lam * (ou["h_val"] @ unit)
        z_lora_w = _load_lora_val_logits(
            combined_dir / f"phase2_Ostar_w_s{s}_lam2.0.json", val_rows
        )
        if z_lora_w is not None:
            z_map["LoRA_O*_w"] = z_lora_w
        z_lora_uni = _load_lora_val_logits(
            combined_dir / f"phase2_O_uni_s{s}_lam0.0.json", val_rows
        )
        if z_lora_uni is not None:
            z_map["LoRA_O_uni"] = z_lora_uni
        seed_z_arms[s] = z_map

        b_out = {}
        for ref in ("O_uni_npz", "uni", "placebo", "hard", "LoRA_O*_w"):
            if ref in z_map:
                b_out[f"O*_vs_{ref}"] = _paired_bootstrap_auroc(
                    y_wb, z_map["O*"][wdi_bs_mask], z_map[ref][wdi_bs_mask], n_boot, rng
                )
        bootstraps[f"s{s}"] = b_out

        basis_k = sc["vt_keep"][: min(k_rank, sc["vt_keep"].shape[0])].T
        perm_nulls[f"s{s}"] = {
            "family_stratified": _exact_perm_null_fwsp(
                ou["h_train"],
                sign_tr,
                e_g_resid_tr,
                fam_tr.tolist(),
                sc["solve"],
                basis_k,
                ou["h_val"],
                ou["z_val"],
                y_va,
                fam_va,
                e_g_va,
                lam,
                n_perm,
                rng,
                clip_positive=True,
            ),
            "family_x_label_stratified": _exact_perm_null_fwsp(
                ou["h_train"],
                sign_tr,
                e_g_resid_tr,
                [(r["family"], r["label"]) for r in train_rows],
                sc["solve"],
                basis_k,
                ou["h_val"],
                ou["z_val"],
                y_va,
                fam_va,
                e_g_va,
                lam,
                n_perm,
                rng,
                clip_positive=True,
            ),
        }

    # Pooled logit-average across seeds for overall bootstrap
    if len(seeds) >= 2:
        pool_z = {
            k: np.mean([seed_z_arms[s][k] for s in seeds if k in seed_z_arms[s]], axis=0)
            for k in ("O_uni_npz", "uni", "placebo", "hard", "O*", "LoRA_O*_w")
        }
        bootstraps["seed_ens"] = {
            f"O*_vs_{ref}": _paired_bootstrap_auroc(
                y_wb, pool_z["O*"][wdi_bs_mask], pool_z[ref][wdi_bs_mask], n_boot, rng
            )
            for ref in ("O_uni_npz", "uni", "placebo", "hard", "LoRA_O*_w")
        }
        # Also binary 50/50 BS catch bootstrap on seed ensemble
        wdi_m = fam_va == "wdi"
        bs_sub = (e_g_va >= 0.75)[wdi_m]
        c_o = (_median_pred_50(pool_z["O*"][wdi_m]) == (y_va[wdi_m] == 1.0)).astype(np.float64)[
            bs_sub
        ]
        c_u = (_median_pred_50(pool_z["O_uni_npz"][wdi_m]) == (y_va[wdi_m] == 1.0)).astype(
            np.float64
        )[bs_sub]
        c_h = (_median_pred_50(pool_z["hard"][wdi_m]) == (y_va[wdi_m] == 1.0)).astype(np.float64)[
            bs_sub
        ]
        bootstraps["seed_ens_catch50"] = {
            "O*_vs_O_uni": _paired_bootstrap_binary(c_o, c_u, n_boot, rng),
            "O*_vs_hard": _paired_bootstrap_binary(c_o, c_h, n_boot, rng),
        }

    # --- D. Anti-Memorization Transfer Tests ---
    wdi_idx_tr = np.where(fam_tr == "wdi")[0]
    wdi_idx_va = np.where(fam_va == "wdi")[0]
    wdi_rows = [train_rows[i] for i in wdi_idx_tr] + [val_rows[i] for i in wdi_idx_va]
    countries, indicators, years = [], [], []
    for r in wdi_rows:
        m_re = WDI_RE.match(r["claim_id"])
        if m_re:
            countries.append(m_re.group(1))
            indicators.append(m_re.group(2))
            years.append(int(m_re.group(3)))
        else:
            countries.append("UNK")
            indicators.append(r.get("stratum", "UNK"))
            years.append(2020)
    countries_arr = np.array(countries)
    indicators_arr = np.array(indicators)
    years_arr = np.array(years, dtype=np.int64)
    y_wdi_all = np.concatenate([y_tr[wdi_idx_tr], y_va[wdi_idx_va]])
    eg_wdi_all = np.concatenate([e_g_tr[wdi_idx_tr], e_g_va[wdi_idx_va]])
    d_wdi_all = np.concatenate([d_tr_ds[wdi_idx_tr], d_va_ds[wdi_idx_va]])
    epl_wdi_all = np.concatenate(
        [e_pl_tr[wdi_idx_tr], np.array([float(r["e_placebo"]) for r in val_rows])[wdi_idx_va]]
    )
    cutoff_yr = int(np.median(years_arr))

    wdi_transfer: dict[str, Any] = {}
    for s in seeds:
        ou = o_unis[s]
        h_wdi_all = np.concatenate([ou["h_train"][wdi_idx_tr], ou["h_val"][wdi_idx_va]], axis=0)
        z_wdi_all = np.concatenate([ou["z_train"][wdi_idx_tr], ou["z_val"][wdi_idx_va]], axis=0)
        wdi_transfer[f"s{s}"] = {
            "disjoint_indicator_5fold": _wdi_group_cv(
                h_wdi_all,
                z_wdi_all,
                y_wdi_all,
                eg_wdi_all,
                d_wdi_all,
                epl_wdi_all,
                indicators_arr,
                n_folds=5,
                ridge=ridge,
                keep_rank_k=k_rank,
                lam=lam,
                seed=s,
            ),
            "disjoint_country_5fold": _wdi_group_cv(
                h_wdi_all,
                z_wdi_all,
                y_wdi_all,
                eg_wdi_all,
                d_wdi_all,
                epl_wdi_all,
                countries_arr,
                n_folds=5,
                ridge=ridge,
                keep_rank_k=k_rank,
                lam=lam,
                seed=s,
            ),
            "temporal_split": _wdi_temporal_split(
                h_wdi_all,
                z_wdi_all,
                y_wdi_all,
                eg_wdi_all,
                d_wdi_all,
                epl_wdi_all,
                years_arr,
                cutoff_yr,
                ridge=ridge,
                keep_rank_k=k_rank,
                lam=lam,
            ),
        }

    # Leave-One-Family-Out (LOFO) across all 5 generators
    families = sorted(set(fam_tr.tolist()))
    lofo_rows: list[dict[str, Any]] = []
    for s in seeds:
        ou = o_unis[s]
        for hf in families:
            tr_m = fam_tr != hf
            va_m = fam_va == hf
            htr_f = ou["h_train"][tr_m]
            solve_f = _build_whitener(htr_f, ridge=ridge)
            km_f = (ou["p_train"][tr_m] >= 0.5) == (y_tr[tr_m] == 1.0)
            ke = min(k_rank, int(np.sum(km_f)), htr_f.shape[1])
            _, vtf = _exact_top_k_vt(htr_f[km_f], ke)
            for mi in TRAIN_MODELS:
                em_va = e_va_by_m[mi][va_m]
                bs_va = em_va >= 0.75
                if int(np.sum(bs_va)) < 5:
                    continue
                b_auc = _binary_auroc(y_va[va_m][bs_va], ou["z_val"][va_m][bs_va])
                if b_auc is None:
                    continue
                others = [x for x in TRAIN_MODELS if x != mi]
                d_tr_i = np.mean([e_tr_by_m[x][tr_m] for x in others], axis=0)
                sig_i = np.maximum(_residualize_1d(e_tr_by_m[mi][tr_m], d_tr_i), 0.0)
                unit_i, _ = _fwsp_direction(
                    htr_f, sign_tr[tr_m], sig_i, solve_f, vtf, ke, whiten=True
                )
                z_new = ou["z_val"][va_m] + lam * (ou["h_val"][va_m] @ unit_i)
                o_auc = _binary_auroc(y_va[va_m][bs_va], z_new[bs_va])
                err_b = ((ou["z_val"][va_m] >= 0.0) != (y_va[va_m] == 1.0)).astype(np.float64)
                err_o = ((z_new >= 0.0) != (y_va[va_m] == 1.0)).astype(np.float64)
                err_m = (em_va >= 0.5).astype(np.float64)
                lofo_rows.append(
                    {
                        "seed": f"s{s}",
                        "model": mi,
                        "heldout_family": hf,
                        "val_n": int(np.sum(va_m)),
                        "val_bs_n": int(np.sum(bs_va)),
                        "base_bs_auroc": float(b_auc),
                        "ostar_bs_auroc": float(o_auc) if o_auc is not None else float("nan"),
                        "base_phi": float(_safe_phi(err_b, err_m) or 0.0),
                        "ostar_phi": float(_safe_phi(err_o, err_m) or 0.0),
                    }
                )

    # --- E. Mechanistic Readout-Rotation & Whitening Proof ---
    def _probe_wdi_bs(h_tr_x: np.ndarray, h_va_x: np.ndarray, p_va_x: np.ndarray) -> dict[str, Any]:
        from scipy import optimize

        mu = np.mean(h_tr_x, axis=0, keepdims=True)
        hc_tr = h_tr_x - mu
        hc_va = h_va_x - mu
        _, vt_pca = _exact_top_k_vt(hc_tr, min(64, hc_tr.shape[0] - 1, hc_tr.shape[1]))
        ztr = hc_tr @ vt_pca.T
        zva = hc_va @ vt_pca.T
        sd = np.std(ztr, axis=0, keepdims=True)
        sd = np.where(sd > 1e-8, sd, 1.0)
        ztr = ztr / sd
        zva = zva / sd
        n_tr_f, p_dim = float(ztr.shape[0]), ztr.shape[1]
        reg = 1.0

        def _fg(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:p_dim], float(params[p_dim])
            eta = ztr @ w + b
            pr = special.expit(eta)
            ll = y_tr * (-np.logaddexp(0.0, -eta)) + (1.0 - y_tr) * (-np.logaddexp(0.0, eta))
            val = float((-np.sum(ll) + 0.5 * reg * float(np.dot(w, w))) / n_tr_f)
            diff = pr - y_tr
            gw = (ztr.T @ diff + reg * w) / n_tr_f
            gb = float(np.sum(diff) / n_tr_f)
            return val, np.append(gw, gb)

        res = optimize.minimize(
            _fg,
            np.zeros(p_dim + 1, dtype=np.float64),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 500},
        )
        scores = zva @ res.x[:p_dim] + float(res.x[p_dim])
        diag = diagnose_latent_blind_spot_signal(
            h_tr_x, y_tr, h_va_x, y_va, e_g_va, p_va_x, pca_dim=64
        )
        wdi_m = fam_va == "wdi"
        return {
            "probe_wdi_all_auroc": _binary_auroc(y_va[wdi_m], scores[wdi_m]),
            "probe_wdi_bs_auroc": _binary_auroc(y_va[wdi_bs_mask], scores[wdi_bs_mask]),
            "probe_wdi_gr_auroc": _binary_auroc(
                y_va[wdi_m & (e_g_va < 0.25)], scores[wdi_m & (e_g_va < 0.25)]
            ),
            "latent_diag": diag,
        }

    # G's signed predicted label on train: y_g = +1 if G thinks TRUE, -1 if G thinks FALSE
    g_pred_sign_tr = sign_tr * (1.0 - 2.0 * e_g_tr)
    bs_tr = e_g_tr >= 0.75
    gr_tr = e_g_tr < 0.25

    def _geom(h_tr_x: np.ndarray, w_x: np.ndarray) -> dict[str, float]:
        d_all = np.mean(h_tr_x * sign_tr[:, None], axis=0)
        d_bs = np.mean(h_tr_x[bs_tr] * sign_tr[bs_tr, None], axis=0)
        d_gr = np.mean(h_tr_x[gr_tr] * sign_tr[gr_tr, None], axis=0)
        d_gp = np.mean(h_tr_x * g_pred_sign_tr[:, None], axis=0)
        return {
            "cos_w_dall": _safe_cos(w_x, d_all),
            "cos_w_dbs": _safe_cos(w_x, d_bs),
            "cos_w_dgr": _safe_cos(w_x, d_gr),
            "cos_w_dgpred": _safe_cos(w_x, d_gp),
            "cos_dbs_dgr": _safe_cos(d_bs, d_gr),
        }

    base_probe = _probe_wdi_bs(o_base["h_train"], o_base["h_val"], o_base["p_val"])
    base_geom = _geom(o_base["h_train"], o_base["w_delta"])
    mech_ouni: dict[str, Any] = {}
    ablations: dict[str, Any] = {}
    stability_grid: dict[str, list[dict[str, Any]]] = {}
    stability_summary: dict[str, Any] = {}

    k_list = (0, 4, 8, 16, 32, 64, 128, 256, 512)
    lam_list = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)

    for s in seeds:
        ou = o_unis[s]
        sc = seed_cache[s]
        pr = _probe_wdi_bs(ou["h_train"], ou["h_val"], ou["p_val"])
        gm = _geom(ou["h_train"], ou["w_delta"])
        sig_pos = np.maximum(e_g_resid_tr, 0.0)
        unit_w, _ = _fwsp_direction(
            ou["h_train"], sign_tr, sig_pos, sc["solve"], sc["vt_keep"], k_rank, whiten=True
        )
        w_patched = ou["w_delta"] + lam * unit_w
        gm_p = _geom(ou["h_train"], w_patched)

        # Fisher metric overlap between Euclidean-orthogonal delta_w and keep direction
        cov_sample = (ou["h_train"].T @ ou["h_train"]) / float(len(y_tr))
        top_keep_vec = sc["vt_keep"][0:1]
        fisher_ov = fisher_metric_overlap(unit_w[None, :], top_keep_vec, cov_sample)
        del cov_sample

        mech_ouni[f"s{s}"] = {
            "w_delta_l2_diff_from_base": float(np.linalg.norm(ou["w_delta"] - o_base["w_delta"])),
            "readout_wdi_bs_auroc": _binary_auroc(y_wb, ou["z_val"][wdi_bs_mask]),
            **pr,
            **gm,
            "cos_w_patched_dbs": gm_p["cos_w_dbs"],
            "cos_w_patched_dgr": gm_p["cos_w_dgr"],
            "cos_w_patched_dgpred": gm_p["cos_w_dgpred"],
            "fisher_overlap_dw_vs_keep1": fisher_ov,
        }

        # Whitening / null-space / clipping ablations
        variants = {}
        for vname, sig_v, k_v, wh_v in [
            ("base_O_uni", None, 0, False),
            ("euclidean_no_null (k=0)", sig_pos, 0, False),
            ("euclidean_null (k=64)", sig_pos, k_rank, False),
            ("whitened_no_null (k=0)", sig_pos, 0, True),
            ("whitened_null_clipped (O*, k=64)", sig_pos, k_rank, True),
            ("whitened_null_signed (k=64)", e_g_resid_tr, k_rank, True),
            ("whitened_null_hard (k=64)", d_tr_ds, k_rank, True),
            ("whitened_null_placebo (k=64)", np.maximum(e_pl_resid_tr, 0.0), k_rank, True),
            ("whitened_null_uni (k=64)", np.ones_like(e_g_tr), k_rank, True),
        ]:
            if sig_v is None:
                zv = ou["z_val"]
            else:
                uv, _ = _fwsp_direction(
                    ou["h_train"], sign_tr, sig_v, sc["solve"], sc["vt_keep"], k_v, whiten=wh_v
                )
                zv = ou["z_val"] + lam * (ou["h_val"] @ uv)
            variants[vname] = _eval_against_model(zv, y_va, fam_va, e_g_va, d_va_ds)
        ablations[f"s{s}"] = {"variants": variants}

        # (k x lam) stability surface
        base_auc_s = float(_binary_auroc(y_wb, ou["z_val"][wdi_bs_mask]) or 0.0)
        base_acc_s = float(np.mean((ou["z_val"] >= 0.0) == (y_va == 1.0)))
        cells = []
        n_beat_base = n_beat_hard = n_beat_all = 0
        for kv in k_list:
            u_o, _ = _fwsp_direction(
                ou["h_train"], sign_tr, sig_pos, sc["solve"], sc["vt_keep"], kv, whiten=True
            )
            u_h, _ = _fwsp_direction(
                ou["h_train"], sign_tr, d_tr_ds, sc["solve"], sc["vt_keep"], kv, whiten=True
            )
            u_p, _ = _fwsp_direction(
                ou["h_train"],
                sign_tr,
                np.maximum(e_pl_resid_tr, 0.0),
                sc["solve"],
                sc["vt_keep"],
                kv,
                whiten=True,
            )
            u_u, _ = _fwsp_direction(
                ou["h_train"],
                sign_tr,
                np.ones_like(e_g_tr),
                sc["solve"],
                sc["vt_keep"],
                kv,
                whiten=True,
            )
            po, ph, pp, pu = (
                ou["h_val"] @ u_o,
                ou["h_val"] @ u_h,
                ou["h_val"] @ u_p,
                ou["h_val"] @ u_u,
            )
            for lv in lam_list:
                zo = ou["z_val"] + lv * po
                acc_o = float(np.mean((zo >= 0.0) == (y_va == 1.0)))
                ao = float(_binary_auroc(y_wb, zo[wdi_bs_mask]) or 0.0)
                ah = float(_binary_auroc(y_wb, (ou["z_val"] + lv * ph)[wdi_bs_mask]) or 0.0)
                ap = float(_binary_auroc(y_wb, (ou["z_val"] + lv * pp)[wdi_bs_mask]) or 0.0)
                au = float(_binary_auroc(y_wb, (ou["z_val"] + lv * pu)[wdi_bs_mask]) or 0.0)
                gr_m = (fam_va == "wdi") & (e_g_va < 0.25)
                gro = float(_binary_auroc(y_va[gr_m], zo[gr_m]) or 0.0)
                phi_o = float(
                    _safe_phi(
                        ((zo >= 0.0) != (y_va == 1.0)).astype(float), (e_g_va >= 0.5).astype(float)
                    )
                    or 0.0
                )
                if ao > base_auc_s:
                    n_beat_base += 1
                if ao > ah:
                    n_beat_hard += 1
                if ao > max(base_auc_s, ah, ap, au) and acc_o >= base_acc_s - 0.01:
                    n_beat_all += 1
                cells.append(
                    {
                        "k": kv,
                        "lam": lv,
                        "acc": acc_o,
                        "phi": phi_o,
                        "wdi_bs_auroc": ao,
                        "wdi_gr_auroc": gro,
                        "hard_bs_auroc": ah,
                        "placebo_bs_auroc": ap,
                        "uni_bs_auroc": au,
                    }
                )
        stability_grid[f"s{s}"] = cells
        stability_summary[f"s{s}"] = {
            "n_total": len(cells),
            "n_beats_base": n_beat_base,
            "n_beats_hard": n_beat_hard,
            "n_beats_all_controls_and_acc": n_beat_all,
        }

    # --- F. Practical AI-Safety Oversight Utility ---
    p_g_va = p_va_by_m["deepseek-v4-flash"]
    oversight: dict[str, dict[str, Any]] = {}
    for s in seeds:
        zm = seed_z_arms[s]
        umap = {}
        for label, key in [
            ("O_uni", "O_uni_npz"),
            ("FWSP_uni", "uni"),
            ("FWSP_placebo", "placebo"),
            ("FWSP_hard", "hard"),
            ("FWSP_O*", "O*"),
            ("LoRA_O*_w", "LoRA_O*_w"),
        ]:
            if key in zm:
                umap[label] = _oversight_utility(special.expit(zm[key]), p_g_va, y_va, e_g_va)
        oversight[f"s{s}"] = umap

    report = {
        "n_train": len(train_rows),
        "n_val": len(val_rows),
        "seeds": list(seeds),
        "config": {"k_rank": k_rank, "lam": lam, "ridge": ridge, "keep_mask_mode": "model_correct"},
        "monoculture_all_models": monoculture,
        "cross_generator_matrix": cross_mat,
        "bootstraps": bootstraps,
        "permutation_nulls": perm_nulls,
        "wdi_transfer": wdi_transfer,
        "lofo_transfer": lofo_rows,
        "mechanistic": {
            "o_base": {
                "readout_wdi_bs_auroc": _binary_auroc(y_wb, o_base["z_val"][wdi_bs_mask]),
                **base_probe,
                **base_geom,
            },
            "o_uni_by_seed": mech_ouni,
        },
        "ablations": ablations,
        "stability_summary": stability_summary,
        "stability_grid": stability_grid,
        "oversight_utility": oversight,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wsp_rigor_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output_dir / "WSP_RIGOR_REPORT.md").write_text(render_markdown(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--combined-dir", type=Path, default=Path("results/independence-colab/combined")
    )
    parser.add_argument(
        "--payload",
        type=Path,
        default=Path("results/independence-colab/colab_train_val_payload.json.gz"),
    )
    parser.add_argument(
        "--phase1-logs",
        type=Path,
        nargs="+",
        default=[
            Path("results/independence-phase1/run.jsonl"),
            Path("results/independence-phase1-g2/run.jsonl"),
        ],
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results/independence-wsp-rigor"))
    parser.add_argument("--k-rank", type=int, default=64)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--n-boot", type=int, default=10_000)
    parser.add_argument("--n-perm", type=int, default=2_000)
    args = parser.parse_args()

    rep = run_suite(
        combined_dir=args.combined_dir,
        payload_path=args.payload,
        log_paths=args.phase1_logs,
        output_dir=args.output_dir,
        k_rank=args.k_rank,
        lam=args.lam,
        ridge=args.ridge,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
    )
    print(render_markdown(rep))


if __name__ == "__main__":
    main()

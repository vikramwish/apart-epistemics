"""Item-level statistics and baseline error-dependence metrics for Independence Engineering."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import Any

import numpy as np
from scipy import optimize, special

_GH_X, _GH_W = np.polynomial.hermite.hermgauss(21)
_GH_Z = math.sqrt(2.0) * _GH_X
_GH_P = _GH_W / math.sqrt(math.pi)


def _logit(p: float, eps: float = 1e-4) -> float:
    p_clip = min(1.0 - eps, max(eps, float(p)))
    return float(math.log(p_clip / (1.0 - p_clip)))


def _sample_error(row: dict[str, Any], target: bool) -> float | None:
    """Score binary error using explicit Verdict first, falling back to p > 50."""
    verdict = row.get("verdict")
    if verdict in ("TRUE", "FALSE"):
        return 0.0 if (verdict == "TRUE") == target else 1.0
    p_val = row.get("p")
    if p_val is None:
        return None
    p_prob = float(p_val) / 100.0
    if p_prob == 0.5:
        return 0.5
    return 0.0 if (p_prob > 0.5) == target else 1.0


def _err_summary(
    grouped: dict[tuple[str, str], list[dict[str, Any]]],
    cid: str,
    target: bool,
    model: str,
) -> dict[str, float | int | None]:
    recs = grouped.get((cid, model), [])
    errs, briers, ps = [], [], []
    for r in recs:
        err = _sample_error(r, target)
        if err is None:
            continue
        errs.append(err)
        if r.get("p") is not None:
            p_prob = float(r["p"]) / 100.0
            ps.append(p_prob)
            briers.append((p_prob - int(target)) ** 2)
    if not errs:
        return {"n": 0, "err_rate": None, "brier": None, "p_mean": None}
    return {
        "n": len(errs),
        "err_rate": float(np.mean(errs)),
        "brier": float(np.mean(briers)) if briers else None,
        "p_mean": float(np.mean(ps)) if ps else None,
    }


def compute_item_statistics(
    rows: list[dict[str, Any]],
    generator: str,
    reference_models: tuple[str, ...],
) -> dict[str, dict[str, Any]]:
    """Compute e_G(x), blind-spot flag (e_G >= 0.75), and reference difficulty d(x)."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    meta: dict[str, dict[str, Any]] = {}
    for row in rows:
        cid = row["claim_id"]
        grouped[(cid, row["model"])].append(row)
        if cid not in meta:
            meta[cid] = {
                "claim_id": cid,
                "family": row["family"],
                "stratum": row["stratum"],
                "split": row["split"],
                "label": row["label"],
            }

    stats_by_item: dict[str, dict[str, Any]] = {}
    for cid, info in sorted(meta.items()):
        target = info["label"] == "true"
        g_sum = _err_summary(grouped, cid, target, generator)
        ref_rates = []
        ref_briers = []
        ref_detail = {}
        for rm in reference_models:
            rs = _err_summary(grouped, cid, target, rm)
            ref_detail[rm] = rs
            if rs["err_rate"] is not None:
                ref_rates.append(float(rs["err_rate"]))
            if rs["brier"] is not None:
                ref_briers.append(float(rs["brier"]))

        e_g = g_sum["err_rate"]
        d_raw = float(np.mean(ref_rates)) if ref_rates else None
        stats_by_item[cid] = {
            **info,
            "e_G": e_g,
            "brier_G": g_sum["brier"],
            "n_G": g_sum["n"],
            "blind_spot_G": (e_g >= 0.75) if e_g is not None else None,
            "d": d_raw,
            "d_logit": _logit(d_raw) if d_raw is not None else None,
            "d_brier": float(np.mean(ref_briers)) if ref_briers else None,
            "ref_models": ref_detail,
        }
    return stats_by_item


def fit_logistic_mixed_difficulty(
    item_ids: list[str],
    models: tuple[str, ...],
    model_item_k_n: dict[tuple[str, str], tuple[int, int]],
    item_difficulty_logit: dict[str, float],
) -> dict[str, Any]:
    """Fit logit P(err_{m,x}|u_x) = alpha_m + beta_m * z_d(x) + u_x, u_x ~ N(0, sigma^2)."""
    m_count = len(models)
    if m_count < 2 or not item_ids:
        raise ValueError("Need >= 2 models and >= 1 item for mixed-effects difficulty fit")

    d_vec = np.array([item_difficulty_logit[cid] for cid in item_ids], dtype=float)
    d_mean = float(d_vec.mean())
    d_std = float(d_vec.std()) or 1.0
    z_d = (d_vec - d_mean) / d_std

    # Arrays of shape (N_items, M_models) for errors k and trials n
    k_mat = np.zeros((len(item_ids), m_count), dtype=float)
    n_mat = np.zeros((len(item_ids), m_count), dtype=float)
    for i, cid in enumerate(item_ids):
        for j, m in enumerate(models):
            k_val, n_val = model_item_k_n.get((cid, m), (0, 0))
            k_mat[i, j] = float(k_val)
            n_mat[i, j] = float(n_val)

    log_gh_p = np.log(_GH_P)
    n_items = float(len(item_ids))
    reg_weight = 1e-4

    def _neg_log_lik_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        alphas = params[:m_count]
        betas = params[m_count : 2 * m_count]
        log_sigma = float(params[-1])
        sigma = math.exp(log_sigma)
        # eta shape: (N, M, Q) where Q = len(_GH_Z)
        eta = (
            alphas[None, :, None]
            + z_d[:, None, None] * betas[None, :, None]
            + sigma * _GH_Z[None, None, :]
        )
        # Binomial log-pmf up to constant sum over models for each quadrature node q
        log_p = -np.logaddexp(0.0, -eta)
        log_1mp = -np.logaddexp(0.0, eta)
        ll_nq = np.sum(k_mat[:, :, None] * log_p + (n_mat - k_mat)[:, :, None] * log_1mp, axis=1)
        log_joint = ll_nq + log_gh_p[None, :]
        log_marg = special.logsumexp(log_joint, axis=1)

        # Posterior quadrature weights W_{n,q} and residuals r_{n,m,q} = k - n * p
        post_w = np.exp(log_joint - log_marg[:, None])
        prob_nmq = special.expit(eta)
        resid_nmq = k_mat[:, :, None] - n_mat[:, :, None] * prob_nmq

        # Exact gradients of mean-scaled negative log-likelihood + weak ridge
        weighted_resid_nm = np.einsum("nq,nmq->nm", post_w, resid_nmq)
        grad_alpha = (-np.sum(weighted_resid_nm, axis=0) + 2.0 * reg_weight * alphas) / n_items
        grad_beta = (
            -np.einsum("n,nm->m", z_d, weighted_resid_nm) + 2.0 * reg_weight * betas
        ) / n_items
        grad_log_sigma = -sigma * float(np.einsum("nq,nmq,q->", post_w, resid_nmq, _GH_Z)) / n_items

        reg = reg_weight * float(np.sum(betas**2) + np.sum(alphas**2))
        val = float((-np.sum(log_marg) + reg) / n_items)
        grad = np.concatenate([grad_alpha, grad_beta, np.array([grad_log_sigma], dtype=float)])
        return val, grad

    init = np.zeros(2 * m_count + 1, dtype=float)
    init[-1] = math.log(0.5)
    bounds = [(-15.0, 15.0)] * (2 * m_count) + [(-6.0, 2.5)]
    res = optimize.minimize(
        _neg_log_lik_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 1000},
    )
    alphas = res.x[:m_count]
    betas = res.x[m_count : 2 * m_count]
    sigma = float(math.exp(res.x[-1]))

    eta = (
        alphas[None, :, None]
        + z_d[:, None, None] * betas[None, :, None]
        + sigma * _GH_Z[None, None, :]
    )
    prob_nmq = special.expit(eta)
    # Marginal expected error rate per (item, model) integrating over u_x
    marg_p_nm = np.einsum("nmq,q->nm", prob_nmq, _GH_P)

    expected_co_err: dict[str, float] = {}
    for a_idx, b_idx in itertools.combinations(range(m_count), 2):
        pair_key = f"{models[a_idx]}__{models[b_idx]}"
        # Expected joint error E_{x, u_x}[p_{a,x}(u_x) * p_{b,x}(u_x)]
        joint_x = np.einsum("nq,q->n", prob_nmq[:, a_idx, :] * prob_nmq[:, b_idx, :], _GH_P)
        expected_co_err[pair_key] = float(np.mean(joint_x))

    return {
        "converged": bool(res.success),
        "max_grad_norm": float(np.max(np.abs(res.jac))) if res.jac is not None else None,
        "n_iter": int(res.nit),
        "sigma_item_re": sigma,
        "alphas": {m: float(alphas[i]) for i, m in enumerate(models)},
        "betas_difficulty": {m: float(betas[i]) for i, m in enumerate(models)},
        "marginal_predicted_error": {
            cid: {m: float(marg_p_nm[i, j]) for j, m in enumerate(models)}
            for i, cid in enumerate(item_ids)
        },
        "difficulty_re_expected_co_error": expected_co_err,
    }


def compute_baseline_dependence(
    rows: list[dict[str, Any]],
    models: tuple[str, ...],
    item_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute phi, n_eff, P(correct|agree), and difficulty-adjusted excess co-error."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        if r["model"] in models and (
            r.get("verdict") in ("TRUE", "FALSE") or r.get("p") is not None
        ):
            grouped[(r["claim_id"], r["model"])].append(r)

    complete_items: list[str] = []
    bin_err: dict[str, dict[str, float]] = defaultdict(dict)
    k_n_counts: dict[tuple[str, str], tuple[int, int]] = {}

    for cid, info in sorted(item_stats.items()):
        if info["d_logit"] is None:
            continue
        target = info["label"] == "true"
        ok = True
        row_errs: dict[str, float] = {}
        row_kn: dict[str, tuple[int, int]] = {}
        for m in models:
            recs = grouped.get((cid, m), [])
            sample_errs = [e for r in recs if (e := _sample_error(r, target)) is not None]
            if not sample_errs:
                ok = False
                break
            mean_err = float(np.mean(sample_errs))
            if abs(mean_err - 0.5) < 1e-12:
                ok = False
                break
            row_errs[m] = 1.0 if mean_err > 0.5 else 0.0
            k_wrong = int(sum(e > 0.5 for e in sample_errs))
            row_kn[m] = (k_wrong, len(sample_errs))
        if ok:
            complete_items.append(cid)
            for m in models:
                bin_err[cid][m] = row_errs[m]
                k_n_counts[(cid, m)] = row_kn[m]

    if not complete_items:
        raise ValueError("No complete items shared across all evaluated models")

    d_logits = {cid: float(item_stats[cid]["d_logit"]) for cid in complete_items}
    glmm = fit_logistic_mixed_difficulty(complete_items, models, k_n_counts, d_logits)

    vecs = {m: np.array([bin_err[cid][m] for cid in complete_items], dtype=float) for m in models}
    # Sample error rate per item (continuous 0..1 across K samples)
    cont_vecs = {
        m: np.array(
            [k_n_counts[(cid, m)][0] / k_n_counts[(cid, m)][1] for cid in complete_items],
            dtype=float,
        )
        for m in models
    }

    pairwise_phi: dict[str, float | None] = {}
    pairwise_p_correct_agree: dict[str, dict[str, Any]] = {}
    pairwise_excess_co_error: dict[str, dict[str, float]] = {}

    for m1, m2 in itertools.combinations(models, 2):
        key = f"{m1}__{m2}"
        v1, v2 = vecs[m1], vecs[m2]
        if float(np.std(v1)) > 0 and float(np.std(v2)) > 0:
            pairwise_phi[key] = float(np.corrcoef(v1, v2)[0, 1])
        else:
            pairwise_phi[key] = None

        agree_mask = v1 == v2
        agree_n = int(np.sum(agree_mask))
        both_right = int(np.sum((v1 == 0.0) & (v2 == 0.0)))
        both_wrong = int(np.sum((v1 == 1.0) & (v2 == 1.0)))
        pairwise_p_correct_agree[key] = {
            "agree_n": agree_n,
            "both_correct": both_right,
            "both_wrong": both_wrong,
            "p_correct_given_agree": float(both_right / agree_n) if agree_n else None,
        }

        obs_co = float(np.mean(cont_vecs[m1] * cont_vecs[m2]))
        exp_co = glmm["difficulty_re_expected_co_error"][key]
        pairwise_excess_co_error[key] = {
            "observed_co_error": obs_co,
            "difficulty_re_expected_co_error": exp_co,
            "excess_co_error": float(obs_co - exp_co),
        }

    valid_phis = [v for v in pairwise_phi.values() if v is not None]
    mean_phi = float(np.mean(valid_phis)) if valid_phis else None
    n_eff = (
        float(len(models) / (1.0 + (len(models) - 1) * mean_phi))
        if mean_phi is not None and (1.0 + (len(models) - 1) * mean_phi) > 0
        else None
    )

    unanimous_right = int(
        sum(all(bin_err[cid][m] == 0.0 for m in models) for cid in complete_items)
    )
    unanimous_wrong = int(
        sum(all(bin_err[cid][m] == 1.0 for m in models) for cid in complete_items)
    )
    unanimous_n = unanimous_right + unanimous_wrong

    return {
        "n_items": len(complete_items),
        "models": list(models),
        "per_model_error_rate": {m: float(vecs[m].mean()) for m in models},
        "pairwise_phi": pairwise_phi,
        "mean_phi": mean_phi,
        "n_eff": n_eff,
        "unanimous_all_correct": unanimous_right,
        "unanimous_all_wrong": unanimous_wrong,
        "p_correct_given_unanimous": (
            float(unanimous_right / unanimous_n) if unanimous_n else None
        ),
        "pairwise_agreement": pairwise_p_correct_agree,
        "logistic_mixed_difficulty_fit": {
            "converged": glmm["converged"],
            "max_grad_norm": glmm["max_grad_norm"],
            "n_iter": glmm["n_iter"],
            "sigma_item_re": glmm["sigma_item_re"],
            "alphas": glmm["alphas"],
            "betas_difficulty": glmm["betas_difficulty"],
        },
        "pairwise_excess_co_error": pairwise_excess_co_error,
    }

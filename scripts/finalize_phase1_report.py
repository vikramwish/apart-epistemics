"""Finalize Phase 1 Step 5 baseline report (G, G2, O0, 4 ref models + out-of-sample GLMM)."""

from __future__ import annotations

import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
CLAIMS_PATH = ROOT / "configs/independence_claims.json"
PHASE1_RUN = ROOT / "results/independence-phase1/run.jsonl"
G2_RUN = ROOT / "results/independence-phase1-g2/run.jsonl"
O0_VAL = ROOT / "results/independence-colab/outputs/o0_val_logits.jsonl"
O0_TRAIN = ROOT / "results/independence-colab/outputs/o0_train_logits.jsonl"
OUT_DIR = ROOT / "results/independence-phase1-analysis"

REF_MODELS = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
)
EVAL_MODELS_VAL = ("deepseek-v4-flash", "glm-5.2", "Qwen/Qwen3-8B")
FAMILIES = ("wdi", "logic", "arithmetic", "units")


def load_binary_error_rates(paths: list[Path], split_filter: str) -> dict[tuple[str, str], float]:
    """Return mean binary error rate per (claim_id, model) for split."""
    by_key: dict[tuple[str, str], list[float]] = defaultdict(list)
    for p in paths:
        with p.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("split") != split_filter or r.get("miss"):
                    continue
                lbl = 1 if r["label"] == "true" else 0
                if "p_true" in r and r["p_true"] is not None:
                    pred = 1 if float(r["p_true"]) >= 0.5 else 0
                else:
                    v = r.get("verdict")
                    if v in ("TRUE", "FALSE"):
                        pred = 1 if v == "TRUE" else 0
                    elif r.get("p") is not None and float(r["p"]) != 50.0:
                        pred = 1 if float(r["p"]) > 50.0 else 0
                    else:
                        continue
                by_key[(r["claim_id"], r["model"])].append(float(pred != lbl))
    return {k: float(np.mean(v)) for k, v in by_key.items() if v}


def fit_oos_difficulty_glmm(
    cids: list[str],
    err_rates: dict[tuple[str, str], float],
    models: tuple[str, ...],
    ref_d_logit: dict[str, float],
) -> dict[str, Any]:
    """Fit logistic mixed model logit P(err_im) = alpha_m + beta_m * d_ref(i) + u_i, u_i ~ N(0, sigma^2).

    Uses out-of-sample difficulty d_ref from the 4 reference models (strictly disjoint from models).
    Evaluates marginal log-likelihood via 15-point Gauss-Hermite quadrature.
    """
    gh_x, gh_w = np.polynomial.hermite.hermgauss(15)
    gh_z = np.sqrt(2.0) * gh_x  # N(0,1) nodes
    gh_logw = np.log(gh_w / np.sqrt(np.pi))

    # Build decisive binary matrix Y (N x M) and d vector (N,)
    y_rows = []
    d_vals = []
    used_cids = []
    for cid in cids:
        if cid not in ref_d_logit:
            continue
        row = []
        ok = True
        for m in models:
            er = err_rates.get((cid, m))
            if er is None or er == 0.5:
                ok = False
                break
            row.append(1.0 if er > 0.5 else 0.0)
        if ok:
            y_rows.append(row)
            d_vals.append(ref_d_logit[cid])
            used_cids.append(cid)

    Y = np.array(y_rows, dtype=float)  # (N, M)
    d = np.array(d_vals, dtype=float)  # (N,)
    d_std = (d - d.mean()) / (d.std() + 1e-8)
    n_items, n_models = Y.shape

    def neg_log_lik(params: np.ndarray) -> float:
        alphas = params[:n_models]
        betas = params[n_models : 2 * n_models]
        sigma = np.exp(params[2 * n_models])
        # eta: (N, M, Q)
        eta = (
            alphas[None, :, None]
            + betas[None, :, None] * d_std[:, None, None]
            + sigma * gh_z[None, None, :]
        )
        # log p(Y | z) = sum_m [y*eta - log(1+exp(eta))]
        log_p = Y[:, :, None] * eta - np.logaddexp(0.0, eta)
        joint_log_p = log_p.sum(axis=1) + gh_logw[None, :]  # (N, Q)
        m_max = joint_log_p.max(axis=1, keepdims=True)
        ll = (m_max[:, 0] + np.log(np.exp(joint_log_p - m_max).sum(axis=1))).sum()
        # Mild L2 ridge on (alphas, betas, log_sigma) for strict identifiability
        reg = 1e-3 * float(np.sum(params**2))
        return float(-ll + reg)

    x0 = np.zeros(2 * n_models + 1, dtype=float)
    x0[:n_models] = -2.0
    x0[n_models : 2 * n_models] = 1.0
    x0[-1] = -0.5

    bounds = [(-12.0, 12.0)] * (2 * n_models) + [(-4.0, 2.0)]
    res = minimize(
        neg_log_lik,
        x0,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-10, "gtol": 1e-6, "maxiter": 1000},
    )
    alphas = res.x[:n_models]
    betas = res.x[n_models : 2 * n_models]
    sigma = float(np.exp(res.x[-1]))

    # Compute expected co-error under difficulty-only (sigma=0) AND difficulty+RE (sigma)
    def sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    eta_q = (
        alphas[None, :, None]
        + betas[None, :, None] * d_std[:, None, None]
        + sigma * gh_z[None, None, :]
    )
    p_q = sigmoid(eta_q)  # (N, M, Q)
    w_q = np.exp(gh_logw)  # (Q,)

    eta_0 = alphas[None, :] + betas[None, :] * d_std[:, None]
    p_0 = sigmoid(eta_0)  # (N, M)

    pairwise = {}
    for i, j in itertools.combinations(range(n_models), 2):
        obs_co = float(np.mean(Y[:, i] * Y[:, j]))
        exp_diff_only = float(np.mean(p_0[:, i] * p_0[:, j]))
        exp_glmm = float(np.mean((p_q[:, i, :] * p_q[:, j, :]) @ w_q))
        phi = float(np.corrcoef(Y[:, i], Y[:, j])[0, 1])
        pairwise[f"{models[i]}__{models[j]}"] = {
            "phi": phi,
            "observed_co_error": obs_co,
            "expected_difficulty_only": exp_diff_only,
            "excess_over_difficulty": obs_co - exp_diff_only,
            "expected_glmm_with_re": exp_glmm,
            "excess_over_glmm_re": obs_co - exp_glmm,
        }

    return {
        "n_items": int(n_items),
        "models": list(models),
        "converged": bool(res.success),
        "message": str(res.message),
        "sigma_item_re": sigma,
        "alphas": {m: float(a) for m, a in zip(models, alphas, strict=True)},
        "betas_d_ref": {m: float(b) for m, b in zip(models, betas, strict=True)},
        "pairwise": pairwise,
    }


def family_dependence(
    cids: list[str], err_rates: dict[tuple[str, str], float], models: tuple[str, ...]
) -> dict[str, Any]:
    mat = []
    for cid in cids:
        row = []
        ok = True
        for m in models:
            er = err_rates.get((cid, m))
            if er is None or er == 0.5:
                ok = False
                break
            row.append(1.0 if er > 0.5 else 0.0)
        if ok:
            mat.append(row)
    E = np.array(mat, dtype=float)
    n_dec = E.shape[0]
    m_cnt = len(models)
    phis = {}
    for i, j in itertools.combinations(range(m_cnt), 2):
        if np.std(E[:, i]) > 0 and np.std(E[:, j]) > 0:
            phis[f"{models[i]}__{models[j]}"] = float(np.corrcoef(E[:, i], E[:, j])[0, 1])
    mean_phi = float(np.mean(list(phis.values()))) if phis else None
    n_eff = float(m_cnt / (1.0 + (m_cnt - 1) * mean_phi)) if mean_phi is not None else None
    all_wrong = int(np.sum(np.all(E == 1.0, axis=1)))
    all_right = int(np.sum(np.all(E == 0.0, axis=1)))
    jf_obs = float(all_wrong / n_dec)
    jf_ind = float(np.prod(np.mean(E, axis=0)))
    return {
        "n_decisive": int(n_dec),
        "per_model_err": {m: float(np.mean(E[:, idx])) for idx, m in enumerate(models)},
        "mean_phi": mean_phi,
        "n_eff": n_eff,
        "all_wrong": all_wrong,
        "all_right": all_right,
        "joint_fail_obs": jf_obs,
        "joint_fail_indep": jf_ind,
        "joint_fail_ratio": float(jf_obs / jf_ind) if jf_ind > 0 else None,
        "p_correct_given_unanimous": float(all_right / (all_right + all_wrong))
        if (all_right + all_wrong) > 0
        else None,
        "pairwise_phi": phis,
    }


def main() -> None:
    claims = json.loads(CLAIMS_PATH.read_text())
    val_claims = [c for c in claims if c["split"] == "val"]
    train_claims = [c for c in claims if c["split"] == "train"]

    val_err = load_binary_error_rates([PHASE1_RUN, G2_RUN, O0_VAL], "val")
    train_err = load_binary_error_rates([PHASE1_RUN, O0_TRAIN], "train")

    # Compute out-of-sample reference-pool difficulty logit d_ref(i) from the 4 ref models
    val_d_logit = {}
    for c in val_claims:
        cid = c["claim_id"]
        rs = [val_err[(cid, m)] for m in REF_MODELS if (cid, m) in val_err]
        if rs:
            d = float(np.clip(np.mean(rs), 1e-3, 1.0 - 1e-3))
            val_d_logit[cid] = float(np.log(d / (1.0 - d)))

    val_cids = [c["claim_id"] for c in val_claims]
    train_cids = [c["claim_id"] for c in train_claims]

    all_7_val = ("deepseek-v4-flash", "glm-5.2", "Qwen/Qwen3-8B", *REF_MODELS)
    all_6_train = ("deepseek-v4-flash", "Qwen/Qwen3-8B", *REF_MODELS)

    summary = {
        "val_7models_overall": family_dependence(val_cids, val_err, all_7_val),
        "val_7models_by_family": {
            fam: family_dependence(
                [c["claim_id"] for c in val_claims if c["family"] == fam], val_err, all_7_val
            )
            for fam in FAMILIES
        },
        "train_6models_overall": family_dependence(train_cids, train_err, all_6_train),
        "train_6models_by_family": {
            fam: family_dependence(
                [c["claim_id"] for c in train_claims if c["family"] == fam], train_err, all_6_train
            )
            for fam in FAMILIES
        },
        "val_oos_glmm_G_G2_O0_all": fit_oos_difficulty_glmm(
            val_cids, val_err, EVAL_MODELS_VAL, val_d_logit
        ),
        "val_oos_glmm_G_G2_O0_wdi": fit_oos_difficulty_glmm(
            [c["claim_id"] for c in val_claims if c["family"] == "wdi"],
            val_err,
            EVAL_MODELS_VAL,
            val_d_logit,
        ),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "phase1_complete_summary.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    glmm_all = summary["val_oos_glmm_G_G2_O0_all"]
    glmm_wdi = summary["val_oos_glmm_G_G2_O0_wdi"]

    md_lines = [
        "# Independence Engineering — Phase 1 Step 5 Final Baseline Report",
        "",
        "Complete Phase 1 baseline incorporating all 7 models on `val` (`n=1,260`: `G = deepseek-v4-flash`, `G2 = glm-5.2`, `O0 = Qwen/Qwen3-8B`, plus 4 reference models) and all 6 models on `train` (`n=4,860`). `test_in_family` and `test_heldout` remain 100% untouched.",
        "",
        "## 1. Per-Family Dependence on `val` (All 7 Models)",
        "",
        "| Family | Decisive `n` | Mean `φ` | `n_eff / 7` | All-7-Wrong | Indep Expected | Excess Ratio | `P(correct \\| unanimous)` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, d in [("Overall", summary["val_7models_overall"])] + [
        (fam, summary["val_7models_by_family"][fam]) for fam in FAMILIES
    ]:
        ratio_s = f"{d['joint_fail_ratio']:.1f}x" if d["joint_fail_ratio"] is not None else "n/a"
        phi_s = f"{d['mean_phi']:+.3f}" if d["mean_phi"] is not None else "n/a"
        neff_s = f"{d['n_eff']:.2f}" if d["n_eff"] is not None else "n/a"
        pcu_s = (
            f"{d['p_correct_given_unanimous'] * 100:.2f}%"
            if d["p_correct_given_unanimous"] is not None
            else "n/a"
        )
        md_lines.append(
            f"| `{label}` | {d['n_decisive']} | {phi_s} | {neff_s} | "
            f"{d['all_wrong']} ({d['joint_fail_obs'] * 100:.2f}%) | "
            f"{d['joint_fail_indep'] * 100:.3f}% | {ratio_s} | {pcu_s} |"
        )

    md_lines += [
        "",
        "## 2. Out-of-Sample Difficulty GLMM on `(G, G2, O0)` using Reference-Pool `d_ref(x)`",
        "",
        f"- **All `val` (`n={glmm_all['n_items']}`):** `converged = {glmm_all['converged']}`, `sigma_item_re = {glmm_all['sigma_item_re']:.4f}`",
        f"- **`wdi` only (`n={glmm_wdi['n_items']}`):** `converged = {glmm_wdi['converged']}`, `sigma_item_re = {glmm_wdi['sigma_item_re']:.4f}`",
        "",
        "| Slice | Pair | Raw `φ` | Observed Co-Error | Expected (Difficulty Only) | Excess over Difficulty |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for sl_name, g in [("All `val`", glmm_all), ("`wdi` only", glmm_wdi)]:
        for pair_name, pv in g["pairwise"].items():
            md_lines.append(
                f"| {sl_name} | `{pair_name}` | {pv['phi']:+.3f} | "
                f"{pv['observed_co_error'] * 100:.2f}% | "
                f"{pv['expected_difficulty_only'] * 100:.2f}% | "
                f"{pv['excess_over_difficulty'] * 100:+.2f} pp |"
            )

    md_path = OUT_DIR / "PHASE1_BASELINE_REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    print(f"Wrote {json_path} and {md_path}")
    print(f"GLMM all converged={glmm_all['converged']}, sigma={glmm_all['sigma_item_re']:.4f}")
    print(f"GLMM wdi converged={glmm_wdi['converged']}, sigma={glmm_wdi['sigma_item_re']:.4f}")
    for pair_name, pv in glmm_all["pairwise"].items():
        print(
            f"  ALL {pair_name}: phi={pv['phi']:+.3f}, obs={pv['observed_co_error'] * 100:.2f}%, "
            f"diff_exp={pv['expected_difficulty_only'] * 100:.2f}%, excess={pv['excess_over_difficulty'] * 100:+.2f}pp"
        )
    for pair_name, pv in glmm_wdi["pairwise"].items():
        print(
            f"  WDI {pair_name}: phi={pv['phi']:+.3f}, obs={pv['observed_co_error'] * 100:.2f}%, "
            f"diff_exp={pv['expected_difficulty_only'] * 100:.2f}%, excess={pv['excess_over_difficulty'] * 100:+.2f}pp"
        )


if __name__ == "__main__":
    main()

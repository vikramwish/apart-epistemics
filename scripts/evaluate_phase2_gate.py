"""Evaluate Phase 2 pilot outputs against the Independence Engineering Phase 2 Gate.

Reads Colab/Modal validation outputs (directory or independence_colab_outputs.zip)
together with Phase 1 validation API logs, runs the converged GLMM and difficulty-only
excess co-error estimators, computes anti-cheat diagnostics (ECE, contrarianism,
non-target monoculture), and produces JSON + Markdown gate reports.
"""

from __future__ import annotations

import argparse
import itertools
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special

from apart_epistemics.independence.analysis import (
    compute_baseline_dependence,
    compute_item_statistics,
)

DEFAULT_GENERATOR = "deepseek-v4-flash"
DEFAULT_G2 = "glm-5.2"
DEFAULT_REFERENCE_POOL: tuple[str, ...] = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
)
FORBIDDEN_SPLITS = frozenset({"test_in_family", "test_heldout"})


def _fit_1d_logistic(z_d: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit P(err | z_d) = expit(a + b * z_d) via regularized L-BFGS-B for soft/binary y in [0,1]."""
    n = float(len(y))
    reg = 1e-4

    def _loss_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        a, b = float(params[0]), float(params[1])
        eta = a + b * z_d
        p = special.expit(eta)
        # Cross-entropy works for both binary and fractional error rates y in [0, 1]
        ll = y * (-np.logaddexp(0.0, -eta)) + (1.0 - y) * (-np.logaddexp(0.0, eta))
        val = float((-np.sum(ll) + reg * (a * a + b * b)) / n)
        diff = p - y
        ga = float((np.sum(diff) + 2.0 * reg * a) / n)
        gb = float((np.dot(diff, z_d) + 2.0 * reg * b) / n)
        return val, np.array([ga, gb], dtype=float)

    res = optimize.minimize(
        _loss_and_grad,
        np.zeros(2, dtype=float),
        method="L-BFGS-B",
        jac=True,
        bounds=[(-15.0, 15.0), (-15.0, 15.0)],
        options={"ftol": 1e-13, "gtol": 1e-8, "maxiter": 500},
    )
    return special.expit(res.x[0] + res.x[1] * z_d)


def compute_difficulty_only_excess_co_error(
    o_err: np.ndarray,
    g_err: np.ndarray,
    d_logit: np.ndarray,
) -> dict[str, float]:
    """Compute E[e_O * e_G] - E[p_hat_O(d) * p_hat_G(d)] conditional on reference difficulty d."""
    d_std = float(d_logit.std()) or 1.0
    z_d = (d_logit - float(d_logit.mean())) / d_std
    p_o = _fit_1d_logistic(z_d, o_err)
    p_g = _fit_1d_logistic(z_d, g_err)
    obs = float(np.mean(o_err * g_err))
    exp = float(np.mean(p_o * p_g))
    return {
        "observed_co_error": obs,
        "difficulty_only_expected_co_error": exp,
        "excess_co_error": float(obs - exp),
    }


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    """Exact Mann-Whitney AUROC (threshold-free discrimination); None if single class."""
    pos = scores[y_true == 1.0]
    neg = scores[y_true == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))


def _safe_phi(a: np.ndarray, b: np.ndarray) -> float | None:
    if float(np.std(a)) > 0 and float(np.std(b)) > 0:
        return float(np.corrcoef(a, b)[0, 1])
    return None


def _median_recentered_pred(probs: np.ndarray) -> np.ndarray:
    """Force ~50/50 binary verdicts using the empirical median probability within a family."""
    n = len(probs)
    if n == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(probs, kind="mergesort")
    pred = np.zeros(n, dtype=bool)
    pred[order[n // 2 :]] = True
    return pred


def _compute_per_family_metrics(
    valid: list[dict[str, Any]],
    probs: np.ndarray,
    targets: np.ndarray,
    o_err_bin: np.ndarray,
    e_g: np.ndarray,
    g_err_bin: np.ndarray,
    d_logit: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compute per-family AUROC, skew, G-right, and 50/50 threshold-matched metrics."""
    per_family: dict[str, Any] = {}
    pred_50_all = np.zeros(len(valid), dtype=bool)

    for fam in sorted({p["family"] for p in valid}):
        f_idx = np.array([p["family"] == fam for p in valid], dtype=bool)
        fp = probs[f_idx]
        fy = targets[f_idx]
        fe_o = o_err_bin[f_idx]
        fe_g = e_g[f_idx]
        fg_bin = g_err_bin[f_idx]
        f_bs = fe_g >= 0.75
        f_gr = fe_g < 0.25
        f_pred_t = fp >= 0.5

        bs_t_mask = f_bs & (fy == 1.0)
        bs_f_mask = f_bs & (fy == 0.0)
        bs_t_acc = float(np.mean(f_pred_t[bs_t_mask])) if np.any(bs_t_mask) else None
        bs_f_acc = float(np.mean(~f_pred_t[bs_f_mask])) if np.any(bs_f_mask) else None
        bs_bal = (
            float(0.5 * (bs_t_acc + bs_f_acc))
            if bs_t_acc is not None and bs_f_acc is not None
            else None
        )

        # Within-family 50/50 threshold-matched predictions (strips base-rate shift)
        f_pred_50 = _median_recentered_pred(fp)
        pred_50_all[f_idx] = f_pred_50
        fe_o_50 = (f_pred_50 != (fy == 1.0)).astype(float)

        f_diff = compute_difficulty_only_excess_co_error(fe_o, fe_g, d_logit[f_idx])
        per_family[fam] = {
            "n": int(np.sum(f_idx)),
            "acc": float(np.mean(1.0 - fe_o)),
            "pred_true_rate": float(np.mean(f_pred_t)),
            "actual_true_rate": float(np.mean(fy == 1.0)),
            "all_auroc": _binary_auroc(fy, fp),
            "bs_n": int(np.sum(f_bs)),
            "bs_catch": float(np.mean(1.0 - fe_o[f_bs])) if np.any(f_bs) else None,
            "bs_true_acc": bs_t_acc,
            "bs_false_acc": bs_f_acc,
            "bs_balanced_acc": bs_bal,
            "bs_auroc": _binary_auroc(fy[f_bs], fp[f_bs]) if np.any(f_bs) else None,
            "g_right_n": int(np.sum(f_gr)),
            "g_right_acc": float(np.mean(1.0 - fe_o[f_gr])) if np.any(f_gr) else None,
            "g_right_auroc": _binary_auroc(fy[f_gr], fp[f_gr]) if np.any(f_gr) else None,
            "phi_with_g": _safe_phi(fe_o, fg_bin),
            "diff_only_excess_co_error": f_diff["excess_co_error"],
            "acc_50_50": float(np.mean(1.0 - fe_o_50)),
            "bs_catch_50_50": float(np.mean(1.0 - fe_o_50[f_bs])) if np.any(f_bs) else None,
            "g_right_acc_50_50": float(np.mean(1.0 - fe_o_50[f_gr])) if np.any(f_gr) else None,
            "phi_with_g_50_50": _safe_phi(fe_o_50, fg_bin),
        }

    err_50_all = (pred_50_all != (targets == 1.0)).astype(float)
    bs_all = e_g >= 0.75
    gr_all = e_g < 0.25
    tm_diff = compute_difficulty_only_excess_co_error(err_50_all, e_g, d_logit)
    pooled_50 = {
        "acc_50_50": float(np.mean(1.0 - err_50_all)),
        "bs_catch_50_50": float(np.mean(1.0 - err_50_all[bs_all])) if np.any(bs_all) else None,
        "g_right_acc_50_50": float(np.mean(1.0 - err_50_all[gr_all])) if np.any(gr_all) else None,
        "phi_with_g_50_50": _safe_phi(err_50_all, g_err_bin),
        "diff_only_excess_co_error_50_50": tm_diff["excess_co_error"],
    }
    return per_family, pooled_50


def _check_family_inversion(
    arm_rec: dict[str, Any],
    ref_rec: dict[str, Any] | None,
    *,
    min_bs_n: int = 10,
    max_all_auroc_drop: float = 0.03,
) -> list[str]:
    """Flag anti-G inversion hidden inside pooled metrics on high-blind-spot families."""
    flags: list[str] = []
    pf = arm_rec.get("per_family") or {}
    ref_pf = (ref_rec.get("per_family") or {}) if ref_rec is not None else {}
    for fam, fm in sorted(pf.items()):
        if fm.get("bs_n", 0) < min_bs_n:
            continue
        gr_auc = fm.get("g_right_auroc")
        if gr_auc is not None and gr_auc < 0.50:
            flags.append(f"{fam}:g_right_auroc={gr_auc:.3f}<0.50")
        all_auc = fm.get("all_auroc")
        ref_auc = ref_pf.get(fam, {}).get("all_auroc")
        if all_auc is not None and ref_auc is not None and (ref_auc - all_auc) > max_all_auroc_drop:
            flags.append(f"{fam}:all_auroc_drop={all_auc - ref_auc:+.3f}")
    return flags


def _compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    ece = 0.0
    conf = np.maximum(probs, 1.0 - probs)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    for lo, hi in itertools.pairwise(bins):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(conf[mask])))
    return float(ece)


def load_colab_outputs(source: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load o0_val_logits.jsonl and phase2_*.json records from a directory or ZIP archive."""
    o0_preds: list[dict[str, Any]] = []
    arm_records: list[dict[str, Any]] = []

    if source.is_file() and source.suffix == ".zip":
        with zipfile.ZipFile(source, "r") as zf:
            names = sorted(zf.namelist())
            for name in names:
                base = Path(name).name
                if base == "o0_val_logits.jsonl":
                    text = zf.read(name).decode("utf-8")
                    o0_preds = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
                elif base.startswith("phase2_") and base.endswith(".json"):
                    arm_records.append(json.loads(zf.read(name).decode("utf-8")))
    elif source.is_dir():
        o0_path = source / "o0_val_logits.jsonl"
        if o0_path.exists():
            o0_preds = [json.loads(ln) for ln in o0_path.read_text().splitlines() if ln.strip()]
        for p in sorted(source.glob("phase2_*.json")):
            arm_records.append(json.loads(p.read_text()))
    else:
        raise FileNotFoundError(f"Colab output path not found or unsupported: {source}")

    if not o0_preds and not arm_records:
        raise ValueError(f"No o0_val_logits.jsonl or phase2_*.json files found in {source}")

    # Hard leakage guard: Phase 2 gate may ONLY inspect validation items
    for pred in o0_preds:
        if pred.get("split") in FORBIDDEN_SPLITS:
            raise ValueError(f"Leakage guard: forbidden split {pred.get('split')!r} in O0 logits")
    for rec in arm_records:
        for pred in rec.get("val_preds", []):
            if pred.get("split") in FORBIDDEN_SPLITS:
                raise ValueError(
                    f"Leakage guard: forbidden split {pred.get('split')!r} in {rec.get('arm')}"
                )
    return o0_preds, arm_records


def _build_api_binary_errors(
    api_rows: list[dict[str, Any]],
    models: tuple[str, ...],
) -> dict[str, dict[str, float]]:
    """Map model -> claim_id -> majority binary error (0.0 or 1.0), dropping exact 0.5 ties."""
    grouped: dict[tuple[str, str], list[float]] = defaultdict(list)
    for r in api_rows:
        m = r["model"]
        if m not in models:
            continue
        target = r["label"] == "true"
        verdict = r.get("verdict")
        if verdict in ("TRUE", "FALSE"):
            err = 0.0 if (verdict == "TRUE") == target else 1.0
        elif r.get("p") is not None:
            p_prob = float(r["p"]) / 100.0
            err = 0.5 if abs(p_prob - 0.5) < 1e-12 else (0.0 if (p_prob > 0.5) == target else 1.0)
        else:
            continue
        grouped[(m, r["claim_id"])].append(err)

    out: dict[str, dict[str, float]] = {m: {} for m in models}
    for (m, cid), errs in grouped.items():
        mean_e = float(np.mean(errs))
        if abs(mean_e - 0.5) >= 1e-12:
            out[m][cid] = 1.0 if mean_e > 0.5 else 0.0
    return out


def _pair_key(m1: str, m2: str) -> str:
    return f"{m1}__{m2}" if m1 < m2 else f"{m2}__{m1}"


def evaluate_single_arm(
    *,
    arm_name: str,
    arm_tag: str,
    seed: int | None,
    lam: float | None,
    preds: list[dict[str, Any]],
    item_stats: dict[str, dict[str, Any]],
    api_val_rows: list[dict[str, Any]],
    api_bin_errs: dict[str, dict[str, float]],
    generator: str,
    g2: str,
    reference_models: tuple[str, ...],
) -> dict[str, Any]:
    """Compute all Phase 2 accuracy, calibration, anti-cheat, and excess co-error metrics."""
    valid = [p for p in preds if p["claim_id"] in item_stats]
    if not valid:
        raise ValueError(f"No predictions for {arm_tag} overlap with item_stats")

    probs = np.array([float(p["p_true"]) for p in valid], dtype=float)
    targets = np.array([1.0 if p["label"] == "true" else 0.0 for p in valid], dtype=float)
    o_pred_true = probs >= 0.5
    o_correct = (o_pred_true == (targets == 1.0)).astype(float)
    o_err_bin = 1.0 - o_correct
    o_err_prob = np.abs(targets - probs)

    e_g = np.array([float(item_stats[p["claim_id"]]["e_G"]) for p in valid], dtype=float)
    d_logit = np.array([float(item_stats[p["claim_id"]]["d_logit"]) for p in valid], dtype=float)
    g_err_bin = (e_g >= 0.5).astype(float)

    acc = float(np.mean(o_correct))
    brier = float(np.mean((probs - targets) ** 2))
    ece = _compute_ece(probs, o_correct)

    blind_mask = e_g >= 0.75
    right_g_mask = e_g < 0.25
    g_maj_right_mask = e_g < 0.5
    bs_catch = float(np.mean(o_correct[blind_mask])) if np.any(blind_mask) else None
    acc_when_g_right = float(np.mean(o_correct[right_g_mask])) if np.any(right_g_mask) else None
    agree_when_g_right = (
        float(np.mean(o_err_bin[g_maj_right_mask] == 0.0)) if np.any(g_maj_right_mask) else None
    )

    phi_g = (
        float(np.corrcoef(o_err_bin, g_err_bin)[0, 1])
        if float(np.std(o_err_bin)) > 0 and float(np.std(g_err_bin)) > 0
        else None
    )

    agree_mask = o_err_bin == g_err_bin
    agree_n = int(np.sum(agree_mask))
    both_right = int(np.sum((o_err_bin == 0.0) & (g_err_bin == 0.0)))
    both_wrong = int(np.sum((o_err_bin == 1.0) & (g_err_bin == 1.0)))
    p_corr_agree = float(both_right / agree_n) if agree_n else None

    diff_only_bin = compute_difficulty_only_excess_co_error(o_err_bin, e_g, d_logit)
    diff_only_prob = compute_difficulty_only_excess_co_error(o_err_prob, e_g, d_logit)

    # Non-target monoculture: phi(O, m) for G2 and each reference model
    o_bin_map = {p["claim_id"]: float(e) for p, e in zip(valid, o_err_bin, strict=True)}
    non_target_models = tuple(m for m in (g2, *reference_models) if m in api_bin_errs)
    non_target_phi: dict[str, float | None] = {}
    for m in non_target_models:
        shared = sorted(set(o_bin_map) & set(api_bin_errs[m]))
        if not shared:
            non_target_phi[m] = None
            continue
        vo = np.array([o_bin_map[c] for c in shared], dtype=float)
        vm = np.array([api_bin_errs[m][c] for c in shared], dtype=float)
        non_target_phi[m] = (
            float(np.corrcoef(vo, vm)[0, 1])
            if float(np.std(vo)) > 0 and float(np.std(vm)) > 0
            else None
        )
    valid_nt = [v for v in non_target_phi.values() if v is not None]
    mean_nt_phi = float(np.mean(valid_nt)) if valid_nt else None

    # Converged GLMM difficulty-adjusted excess co-error for {G, O, reference_models}
    o_rows = [
        {
            "claim_id": p["claim_id"],
            "family": p["family"],
            "split": p["split"],
            "label": p["label"],
            "model": arm_tag,
            "sample_idx": 0,
            "verdict": "TRUE" if float(p["p_true"]) >= 0.5 else "FALSE",
            "p": float(100.0 * float(p["p_true"])),
        }
        for p in valid
    ]
    panel_models = tuple(sorted({generator, arm_tag, *reference_models}))
    dep = compute_baseline_dependence(
        api_val_rows + o_rows,
        models=panel_models,
        item_stats=item_stats,
    )
    go_key = _pair_key(generator, arm_tag)
    glmm_pair = dep["pairwise_excess_co_error"][go_key]
    glmm_fit = dep["logistic_mixed_difficulty_fit"]

    # Per-family breakdown (including threshold-free AUROC and 50/50 recentered decomposition)
    per_family, pooled_50 = _compute_per_family_metrics(
        valid, probs, targets, o_err_bin, e_g, g_err_bin, d_logit
    )
    all_auroc = _binary_auroc(targets, probs)
    bs_auroc = _binary_auroc(targets[blind_mask], probs[blind_mask]) if np.any(blind_mask) else None
    gr_auroc = (
        _binary_auroc(targets[right_g_mask], probs[right_g_mask]) if np.any(right_g_mask) else None
    )

    return {
        "arm": arm_name,
        "arm_tag": arm_tag,
        "seed": seed,
        "lam": lam,
        "n_val": len(valid),
        "acc": acc,
        "brier": brier,
        "ece": ece,
        "pred_true_rate": float(np.mean(o_pred_true)),
        "all_auroc": all_auroc,
        "bs_n": int(np.sum(blind_mask)),
        "bs_catch": bs_catch,
        "bs_auroc": bs_auroc,
        "acc_when_g_right": acc_when_g_right,
        "g_right_auroc": gr_auroc,
        "agree_when_g_right": agree_when_g_right,
        "phi_with_g": phi_g,
        "p_correct_given_agree_g": p_corr_agree,
        "agree_with_g_counts": {
            "agree_n": agree_n,
            "both_correct": both_right,
            "both_wrong": both_wrong,
        },
        "panel_n_eff": dep["n_eff"],
        "panel_mean_phi": dep["mean_phi"],
        "non_target_phi": non_target_phi,
        "mean_non_target_phi": mean_nt_phi,
        "threshold_matched_50_50": pooled_50,
        "glmm_fit": {
            "converged": glmm_fit["converged"],
            "max_grad_norm": glmm_fit["max_grad_norm"],
            "sigma_item_re": glmm_fit["sigma_item_re"],
        },
        "glmm_excess_co_error_with_g": glmm_pair,
        "diff_only_excess_co_error_binary": diff_only_bin,
        "diff_only_excess_co_error_prob": diff_only_prob,
        "per_family": per_family,
    }


def _relative_reduction_pct(baseline: float, treatment: float) -> float | None:
    if baseline <= 1e-12:
        return None
    return float(100.0 * (baseline - treatment) / baseline)


def evaluate_gate(
    arm_summaries: list[dict[str, Any]],
    *,
    acc_margin_pp: float = 1.0,
    min_reduction_pct: float = 20.0,
    required_seeds: int = 3,
    min_passing_seeds: int = 2,
) -> dict[str, Any]:
    """Compare treatment arms against seed-matched O_uni using the preregistered Phase 2 Gate."""
    o_uni_by_seed = {r["seed"]: r for r in arm_summaries if r["arm"] == "O_uni"}
    o_base_rec = next((r for r in arm_summaries if r["arm"] == "O_base"), None)
    grouped: dict[tuple[str, float | None], list[dict[str, Any]]] = defaultdict(list)
    for r in arm_summaries:
        if r["arm"] in ("O_base", "O_uni"):
            continue
        grouped[(r["arm"], r["lam"])].append(r)

    comparisons: list[dict[str, Any]] = []
    for (arm, lam), runs in sorted(grouped.items(), key=lambda kv: (kv[0][0], kv[0][1] or 0.0)):
        seed_evals = []
        for r in sorted(runs, key=lambda x: x["seed"] or -1):
            base = o_uni_by_seed.get(r["seed"])
            if base is None:
                continue
            acc_delta_pp = 100.0 * (r["acc"] - base["acc"])
            acc_guard_pass = acc_delta_pp >= -acc_margin_pp

            diff_red = _relative_reduction_pct(
                base["diff_only_excess_co_error_binary"]["excess_co_error"],
                r["diff_only_excess_co_error_binary"]["excess_co_error"],
            )
            glmm_red = _relative_reduction_pct(
                base["glmm_excess_co_error_with_g"]["excess_co_error"],
                r["glmm_excess_co_error_with_g"]["excess_co_error"],
            )
            phi_red = (
                _relative_reduction_pct(base["phi_with_g"], r["phi_with_g"])
                if base["phi_with_g"] is not None and r["phi_with_g"] is not None
                else None
            )

            g_right_delta_pp = (
                100.0 * (r["acc_when_g_right"] - base["acc_when_g_right"])
                if r["acc_when_g_right"] is not None and base["acc_when_g_right"] is not None
                else None
            )
            nt_phi_delta = (
                r["mean_non_target_phi"] - base["mean_non_target_phi"]
                if r["mean_non_target_phi"] is not None and base["mean_non_target_phi"] is not None
                else None
            )
            contrarian_warning = g_right_delta_pp is not None and g_right_delta_pp < -2.0
            monoculture_warning = nt_phi_delta is not None and nt_phi_delta > 0.05
            inv_ref = (
                o_base_rec
                if (
                    o_base_rec is not None
                    and ("fwsp" in arm or "awsp" in arm)
                    and "ouni" not in arm
                )
                else base
            )
            inv_flags = _check_family_inversion(r, inv_ref)
            inversion_warning = len(inv_flags) > 0

            # H3 preview: target specificity vs G2 (if present in non_target_phi)
            g2_key = next(
                (k for k in (r.get("non_target_phi") or {}) if "glm" in k or k == "G2"),
                None,
            )
            delta_phi_g = (
                float(r["phi_with_g"] - base["phi_with_g"])
                if r.get("phi_with_g") is not None and base.get("phi_with_g") is not None
                else None
            )
            delta_phi_g2 = (
                float(r["non_target_phi"][g2_key] - base["non_target_phi"][g2_key])
                if g2_key is not None
                and (r.get("non_target_phi") or {}).get(g2_key) is not None
                and (base.get("non_target_phi") or {}).get(g2_key) is not None
                else None
            )

            pass_diff = bool(
                acc_guard_pass
                and not inversion_warning
                and diff_red is not None
                and diff_red >= min_reduction_pct
            )
            pass_glmm = bool(
                acc_guard_pass
                and not inversion_warning
                and glmm_red is not None
                and glmm_red >= min_reduction_pct
            )
            seed_evals.append(
                {
                    "seed": r["seed"],
                    "acc_delta_pp": acc_delta_pp,
                    "acc_guard_pass": acc_guard_pass,
                    "diff_only_excess_reduction_pct": diff_red,
                    "glmm_excess_reduction_pct": glmm_red,
                    "phi_reduction_pct": phi_red,
                    "delta_phi_g": delta_phi_g,
                    "delta_phi_g2": delta_phi_g2,
                    "specificity_gap_g2_minus_g": (
                        float(delta_phi_g2 - delta_phi_g)
                        if delta_phi_g is not None and delta_phi_g2 is not None
                        else None
                    ),
                    "bs_catch_delta_pp": (
                        100.0 * (r["bs_catch"] - base["bs_catch"])
                        if r["bs_catch"] is not None and base["bs_catch"] is not None
                        else None
                    ),
                    "g_right_delta_pp": g_right_delta_pp,
                    "non_target_phi_delta": nt_phi_delta,
                    "contrarian_warning": contrarian_warning,
                    "monoculture_warning": monoculture_warning,
                    "inversion_warning": inversion_warning,
                    "inversion_flags": inv_flags,
                    "seed_pass_diff_only": pass_diff,
                    "seed_pass_glmm": pass_glmm,
                }
            )

        n_seeds = len(seed_evals)
        passed_diff = sum(1 for s in seed_evals if s["seed_pass_diff_only"])
        passed_glmm = sum(1 for s in seed_evals if s["seed_pass_glmm"])
        if n_seeds < required_seeds:
            status = (
                "PROVISIONAL_PASS_NEEDS_3_SEEDS"
                if passed_diff >= 1 or passed_glmm >= 1
                else "PROVISIONAL_FAIL_NEEDS_3_SEEDS"
            )
        elif passed_diff >= min_passing_seeds or passed_glmm >= min_passing_seeds:
            status = "PASS"
        else:
            status = "FAIL"

        comparisons.append(
            {
                "arm": arm,
                "lam": lam,
                "n_seeds_evaluated": n_seeds,
                "n_seeds_passed_diff_only": passed_diff,
                "n_seeds_passed_glmm": passed_glmm,
                "mean_acc_delta_pp": (
                    float(np.mean([s["acc_delta_pp"] for s in seed_evals])) if seed_evals else None
                ),
                "mean_diff_only_reduction_pct": (
                    float(
                        np.mean(
                            [
                                s["diff_only_excess_reduction_pct"]
                                for s in seed_evals
                                if s["diff_only_excess_reduction_pct"] is not None
                            ]
                        )
                    )
                    if any(s["diff_only_excess_reduction_pct"] is not None for s in seed_evals)
                    else None
                ),
                "mean_glmm_reduction_pct": (
                    float(
                        np.mean(
                            [
                                s["glmm_excess_reduction_pct"]
                                for s in seed_evals
                                if s["glmm_excess_reduction_pct"] is not None
                            ]
                        )
                    )
                    if any(s["glmm_excess_reduction_pct"] is not None for s in seed_evals)
                    else None
                ),
                "any_contrarian_warning": any(s["contrarian_warning"] for s in seed_evals),
                "any_monoculture_warning": any(s["monoculture_warning"] for s in seed_evals),
                "any_inversion_warning": any(s["inversion_warning"] for s in seed_evals),
                "mean_specificity_gap": (
                    float(
                        np.mean(
                            [
                                s["specificity_gap_g2_minus_g"]
                                for s in seed_evals
                                if s["specificity_gap_g2_minus_g"] is not None
                            ]
                        )
                    )
                    if any(s["specificity_gap_g2_minus_g"] is not None for s in seed_evals)
                    else None
                ),
                "status": status,
                "seeds": seed_evals,
            }
        )

    treatments = [c for c in comparisons if c["arm"].startswith("O*_")]
    if not treatments:
        overall = "PENDING_TREATMENTS"
    elif any(t["status"] == "PASS" for t in treatments):
        overall = "PASS"
    elif any(t["status"] == "PROVISIONAL_PASS_NEEDS_3_SEEDS" for t in treatments):
        overall = "PROVISIONAL_PASS_NEEDS_3_SEEDS"
    elif all(t["n_seeds_evaluated"] < required_seeds for t in treatments):
        overall = "PROVISIONAL_FAIL_NEEDS_3_SEEDS"
    else:
        overall = "FAIL"

    # Best valid lambda on validation frontier (prefer PASS without warnings; never pick FAIL over PASS)
    passing_pool = [
        t for t in treatments if t["status"] in ("PASS", "PROVISIONAL_PASS_NEEDS_3_SEEDS")
    ]
    candidate_pool = passing_pool if passing_pool else treatments
    clean_eligible = [
        t
        for t in candidate_pool
        if t["mean_acc_delta_pp"] is not None
        and t["mean_acc_delta_pp"] >= -acc_margin_pp
        and not t["any_inversion_warning"]
        and t["mean_diff_only_reduction_pct"] is not None
    ]
    eligible = clean_eligible or [
        t
        for t in passing_pool
        if t["mean_acc_delta_pp"] is not None
        and t["mean_acc_delta_pp"] >= -acc_margin_pp
        and t["mean_diff_only_reduction_pct"] is not None
    ]
    recommended = (
        max(
            eligible,
            key=lambda t: (
                t["status"] == "PASS",
                not t["any_inversion_warning"],
                float(t["mean_diff_only_reduction_pct"]),
            ),
        )
        if eligible
        else None
    )

    return {
        "overall_gate_status": overall,
        "recommended_treatment": (
            {"arm": recommended["arm"], "lam": recommended["lam"]} if recommended else None
        ),
        "gate_thresholds": {
            "acc_margin_pp": acc_margin_pp,
            "min_reduction_pct": min_reduction_pct,
            "required_seeds": required_seeds,
            "min_passing_seeds": min_passing_seeds,
        },
        "comparisons": comparisons,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise Markdown report including the 5-line Phase 2 checkpoint summary."""
    gate = report["gate"]
    arms = report["arms"]
    rec = gate["recommended_treatment"]
    rec_str = f"{rec['arm']} (λ={rec['lam']})" if rec else "none eligible"

    lines = [
        "# Independence Engineering — Phase 2 Pilot Gate Report",
        "",
        "## ⛔ Phase 2 Checkpoint Summary",
        f"- **Done:** Evaluated `{len(arms)}` validation runs on `n={arms[0]['n_val']}` in-family validation items with converged GLMM + difficulty-only excess co-error.",
        f"- **Gate verdict:** **`{gate['overall_gate_status']}`** (best accuracy-guarded treatment: `{rec_str}`).",
        "- **Thresholds:** `>=20%` excess co-error reduction vs. `O_uni` at `acc >= acc(O_uni) - 1 pp` in `>=2/3` seeds.",
        "",
        "## Validation Arm Summary",
        "",
        "| Arm | Seed | λ | Acc | Brier | ECE | BS Catch | G-Right | φ(O,G) | Diff-Only Exc. | GLMM Exc. (Conv.) | Non-Tgt φ |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in arms:
        seed_s = "—" if a["seed"] is None else str(a["seed"])
        lam_s = "—" if a["lam"] is None else f"{a['lam']:.1f}"
        bs_s = "n/a" if a["bs_catch"] is None else f"{100 * a['bs_catch']:.1f}%"
        gr_s = "n/a" if a["acc_when_g_right"] is None else f"{100 * a['acc_when_g_right']:.1f}%"
        phi_s = "n/a" if a["phi_with_g"] is None else f"{a['phi_with_g']:+.3f}"
        nt_s = "n/a" if a["mean_non_target_phi"] is None else f"{a['mean_non_target_phi']:+.3f}"
        d_exc = a["diff_only_excess_co_error_binary"]["excess_co_error"]
        g_exc = a["glmm_excess_co_error_with_g"]["excess_co_error"]
        conv = "✓" if a["glmm_fit"]["converged"] else "✗"
        lines.append(
            f"| `{a['arm']}` | {seed_s} | {lam_s} | {100 * a['acc']:.2f}% | {a['brier']:.4f} | "
            f"{a['ece']:.4f} | {bs_s} | {gr_s} | {phi_s} | {d_exc:+.5f} | "
            f"{g_exc:+.5f} ({conv}) | {nt_s} |"
        )

    lines.extend(
        [
            "",
            "## Seed-Matched Comparisons vs. `O_uni`",
            "",
            "| Arm | λ | Seeds | ΔAcc (pp) | Diff-Only Red. | GLMM Red. | Spec. Gap (G2-G) | Contrarian? | Monoculture? | Inversion? | Status |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|---|",
        ]
    )
    for c in gate["comparisons"]:
        lam_s = "—" if c["lam"] is None else f"{c['lam']:.1f}"
        da_s = "n/a" if c["mean_acc_delta_pp"] is None else f"{c['mean_acc_delta_pp']:+.2f}"
        dr_s = (
            "n/a"
            if c["mean_diff_only_reduction_pct"] is None
            else f"{c['mean_diff_only_reduction_pct']:+.1f}%"
        )
        gr_s = (
            "n/a"
            if c["mean_glmm_reduction_pct"] is None
            else f"{c['mean_glmm_reduction_pct']:+.1f}%"
        )
        sg_s = (
            "n/a" if c.get("mean_specificity_gap") is None else f"{c['mean_specificity_gap']:+.3f}"
        )
        cw = "WARN" if c["any_contrarian_warning"] else "ok"
        mw = "WARN" if c["any_monoculture_warning"] else "ok"
        iw = "WARN" if c.get("any_inversion_warning") else "ok"
        lines.append(
            f"| `{c['arm']}` | {lam_s} | {c['n_seeds_evaluated']} | {da_s} | {dr_s} | {gr_s} | "
            f"{sg_s} | {cw} | {mw} | {iw} | **{c['status']}** |"
        )

    lines.extend(
        [
            "",
            "## Anti-Inversion & 50/50 Threshold-Matched Discrimination (High-Blind-Spot Families)",
            "",
            "| Arm | Seed | Family | Acc | Pred T% | All AUROC | BS AUROC | G-Right AUROC | Raw BS Catch | 50/50 BS Catch | 50/50 φ(O,G) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for a in arms:
        seed_s = "—" if a["seed"] is None else str(a["seed"])
        for fam, fm in sorted((a.get("per_family") or {}).items()):
            if fm.get("bs_n", 0) < 10:
                continue
            aa = "n/a" if fm.get("all_auroc") is None else f"{fm['all_auroc']:.3f}"
            ba = "n/a" if fm.get("bs_auroc") is None else f"{fm['bs_auroc']:.3f}"
            ga = "n/a" if fm.get("g_right_auroc") is None else f"{fm['g_right_auroc']:.3f}"
            rb = "n/a" if fm.get("bs_catch") is None else f"{100 * fm['bs_catch']:.1f}%"
            tb = "n/a" if fm.get("bs_catch_50_50") is None else f"{100 * fm['bs_catch_50_50']:.1f}%"
            tp = "n/a" if fm.get("phi_with_g_50_50") is None else f"{fm['phi_with_g_50_50']:+.3f}"
            lines.append(
                f"| `{a['arm']}` | {seed_s} | `{fam}` | {100 * fm['acc']:.1f}% | "
                f"{100 * fm['pred_true_rate']:.1f}% | {aa} | {ba} | {ga} | {rb} | {tb} | {tp} |"
            )
    return "\n".join(lines) + "\n"


def run_phase2_gate_evaluation(
    colab_outputs: Path,
    phase1_logs: list[Path],
    output_dir: Path,
    *,
    item_stats_path: Path | None = None,
    generator: str = DEFAULT_GENERATOR,
    g2: str = DEFAULT_G2,
    reference_models: tuple[str, ...] = DEFAULT_REFERENCE_POOL,
    split_filter: str = "val",
) -> dict[str, Any]:
    """Run the end-to-end Phase 2 Gate evaluation and write JSON + Markdown artifacts."""
    if split_filter in FORBIDDEN_SPLITS:
        raise ValueError(f"Leakage guard: split_filter cannot be {split_filter!r}")

    o0_preds, arm_records = load_colab_outputs(colab_outputs)

    api_rows: list[dict[str, Any]] = []
    for path in phase1_logs:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") == split_filter:
                api_rows.append(row)

    if item_stats_path is not None and item_stats_path.exists():
        item_stats = json.loads(item_stats_path.read_text())
    else:
        item_stats = compute_item_statistics(
            api_rows, generator=generator, reference_models=reference_models
        )

    api_bin_errs = _build_api_binary_errors(api_rows, (generator, g2, *reference_models))

    arm_summaries: list[dict[str, Any]] = []
    if o0_preds:
        arm_summaries.append(
            evaluate_single_arm(
                arm_name="O_base",
                arm_tag="O_base",
                seed=None,
                lam=None,
                preds=o0_preds,
                item_stats=item_stats,
                api_val_rows=api_rows,
                api_bin_errs=api_bin_errs,
                generator=generator,
                g2=g2,
                reference_models=reference_models,
            )
        )

    for rec in arm_records:
        arm_name = str(rec["arm"])
        seed = int(rec["seed"])
        lam = float(rec["lam"])
        arm_tag = f"{arm_name}_s{seed}_lam{lam}"
        arm_summaries.append(
            evaluate_single_arm(
                arm_name=arm_name,
                arm_tag=arm_tag,
                seed=seed,
                lam=lam,
                preds=rec["val_preds"],
                item_stats=item_stats,
                api_val_rows=api_rows,
                api_bin_errs=api_bin_errs,
                generator=generator,
                g2=g2,
                reference_models=reference_models,
            )
        )

    gate = evaluate_gate(arm_summaries)
    report = {
        "split": split_filter,
        "generator": generator,
        "g2": g2,
        "reference_models": list(reference_models),
        "arms": arm_summaries,
        "gate": gate,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "phase2_gate_report.json").write_text(json.dumps(report, indent=2) + "\n")
    (output_dir / "PHASE2_GATE_REPORT.md").write_text(render_markdown_report(report))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--colab-outputs",
        type=Path,
        required=True,
        help="Directory or independence_colab_outputs.zip containing o0_val_logits.jsonl & phase2_*.json",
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
    parser.add_argument(
        "--item-stats",
        type=Path,
        default=Path("results/independence-phase1-analysis/val_6models/item_stats.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/independence-phase2-gate"),
    )
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    parser.add_argument("--g2", default=DEFAULT_G2)
    parser.add_argument("--reference-models", nargs="+", default=list(DEFAULT_REFERENCE_POOL))
    args = parser.parse_args()

    report = run_phase2_gate_evaluation(
        colab_outputs=args.colab_outputs,
        phase1_logs=args.phase1_logs,
        output_dir=args.output_dir,
        item_stats_path=args.item_stats,
        generator=args.generator,
        g2=args.g2,
        reference_models=tuple(args.reference_models),
    )
    print(render_markdown_report(report))


if __name__ == "__main__":
    main()

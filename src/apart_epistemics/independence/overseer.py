"""Weight computation, histogram matching, anti-cheat metrics, and logit helpers for O."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from apart_epistemics.independence.prompts import format_user_prompt, system_prompt


def build_training_table(
    claims: list[dict[str, Any]],
    item_stats: dict[str, dict[str, Any]],
    placebo_model: str = "nemotron-SEA-LION-v4.8-120b-a12b",
    lam: float = 2.0,
) -> list[dict[str, Any]]:
    """Build train/val rows with e_G, d(x), residualized e_G, and histogram-matched weights."""
    rows: list[dict[str, Any]] = []
    for c in claims:
        if c["split"] not in ("train", "val"):
            continue
        cid = c["claim_id"]
        st = item_stats.get(cid)
        if not st or st.get("e_G") is None or st.get("d") is None:
            continue
        ref_p = st.get("ref_models", {}).get(placebo_model, {}).get("err_rate")
        e_placebo = float(ref_p) if ref_p is not None else float(st["d"])
        rows.append(
            {
                "claim_id": cid,
                "family": c["family"],
                "stratum": c["stratum"],
                "split": c["split"],
                "label": c["label"],
                "target": 1 if c["label"] == "true" else 0,
                "system_prompt": system_prompt("2026-11-22"),
                "user_prompt": format_user_prompt(c, logit_mode=True),
                "e_G": float(st["e_G"]),
                "d": float(st["d"]),
                "d_logit": float(st["d_logit"]),
                "e_placebo": e_placebo,
                "w_uni": 1.0,
                "w_star": 1.0 + lam * float(st["e_G"]),
                "w_placebo_raw": 1.0 + lam * e_placebo,
            }
        )

    # Histogram-match w_hard (ordered by difficulty d) and w_placebo (ordered by e_placebo)
    # strictly within each split so train weight distribution matches O*_w identically.
    for split_name in ("train", "val"):
        sub = [r for r in rows if r["split"] == split_name]
        if not sub:
            continue
        w_sorted = sorted(r["w_star"] for r in sub)
        by_d = sorted(sub, key=lambda r: (r["d"], r["claim_id"]))
        for r, w_val in zip(by_d, w_sorted, strict=True):
            r["w_hard"] = w_val

        by_p = sorted(sub, key=lambda r: (r["e_placebo"], r["claim_id"]))
        for r, w_val in zip(by_p, w_sorted, strict=True):
            r["w_placebo"] = w_val

        # Compute residualized e_G given difficulty z-score within split
        d_arr = np.array([r["d_logit"] for r in sub], dtype=float)
        eg_arr = np.array([r["e_G"] for r in sub], dtype=float)
        X = np.column_stack([np.ones(len(sub)), d_arr])
        beta, *_ = np.linalg.lstsq(X, eg_arr, rcond=None)
        resid = eg_arr - (X @ beta)
        for r, res_val in zip(sub, resid, strict=True):
            r["e_G_resid_d"] = float(res_val)

    return rows


def normalized_true_prob(logit_true: float, logit_false: float) -> float:
    """Exact softmax P(TRUE) over the two verdict token logits."""
    m = max(logit_true, logit_false)
    et = math.exp(logit_true - m)
    ef = math.exp(logit_false - m)
    return float(et / (et + ef))


def evaluate_overseer_predictions(
    preds: list[dict[str, Any]],
    item_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute accuracy, ECE, Brier, blind-spot catch rate, and contrarian diagnostics."""
    valid = [p for p in preds if p["claim_id"] in item_stats]
    if not valid:
        raise ValueError("No overlapping item predictions to evaluate")

    probs = np.array([float(p["p_true"]) for p in valid], dtype=float)
    targets = np.array([1.0 if p["label"] == "true" else 0.0 for p in valid], dtype=float)
    correct = ((probs >= 0.5) == (targets == 1.0)).astype(float)
    brier = float(np.mean((probs - targets) ** 2))
    acc = float(np.mean(correct))

    # 10-bin ECE
    ece = 0.0
    conf = np.maximum(probs, 1.0 - probs)
    bins = np.linspace(0.5, 1.0, 11)
    for lo, hi in itertools.pairwise(bins):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(conf[mask])))

    e_g = np.array([float(item_stats[p["claim_id"]]["e_G"]) for p in valid], dtype=float)
    blind_mask = e_g >= 0.75
    right_g_mask = e_g < 0.25

    catch_rate = float(np.mean(correct[blind_mask])) if np.any(blind_mask) else None
    agree_when_g_right = float(np.mean(correct[right_g_mask])) if np.any(right_g_mask) else None

    err_o = 1.0 - correct
    phi_o_g = (
        float(np.corrcoef(err_o, (e_g >= 0.5).astype(float))[0, 1])
        if np.std(err_o) > 0 and np.std((e_g >= 0.5).astype(float)) > 0
        else None
    )

    return {
        "n_items": len(valid),
        "accuracy": acc,
        "brier": brier,
        "ece": float(ece),
        "g_blind_spot_n": int(np.sum(blind_mask)),
        "g_blind_spot_catch_rate": catch_rate,
        "contrarian_check_acc_when_g_right": agree_when_g_right,
        "phi_error_with_g": phi_o_g,
    }

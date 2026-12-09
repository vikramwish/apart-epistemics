"""Confirmatory Phase 3 analyzer for Independence Engineering (H1-H5 + mechanism checks).

Evaluates seed-averaged item-level paired contrasts on test_in_family and test_heldout
strictly according to results/independence-a/preregistered_analysis.json:
  - H1 (Primary): held-out G-blind-spot catch rate vs O_uni & O_hard, acc non-inferiority,
    mean/median/Hodges-Lehmann support check (SESOI +5 pp), Holm across treatments.
  - H2: P(correct | O, G agree) and panel n_eff({G, O, refs}).
  - H3: target specificity vs G2 and O_placebo.
  - H4: in-family vs held-out generalization ratio.
  - H5: G+O and G+O+2-ref soft-probability panel accuracy & Brier.
  - Anti-inversion per-family AUROC + 50/50 threshold-matched decomposition.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


def holm_bonferroni(p_values: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values preserving original index order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda kv: kv[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p_val) in enumerate(indexed):
        cand = min(1.0, float(p_val) * (m - rank))
        running_max = max(running_max, cand)
        adjusted[orig_idx] = running_max
    return adjusted


def hodges_lehmann(diffs: np.ndarray, *, max_exact_n: int = 1200, seed: int = 20261209) -> float:
    """Hodges-Lehmann one-sample estimator: median of Walsh averages (d_i + d_j)/2, i <= j."""
    x = np.asarray(diffs, dtype=np.float64)
    n = len(x)
    if n == 0:
        return float("nan")
    if n <= max_exact_n:
        iu, ju = np.triu_indices(n)
        return float(np.median(0.5 * (x[iu] + x[ju])))
    rng = np.random.default_rng(seed)
    idx_a = rng.integers(0, n, size=500_000)
    idx_b = rng.integers(0, n, size=500_000)
    return float(np.median(0.5 * (x[idx_a] + x[idx_b])))


def paired_item_test(
    treatment_vals: np.ndarray,
    control_vals: np.ndarray,
    *,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    seed: int = 20261209,
    alternative: str = "greater",
) -> dict[str, Any]:
    """Paired item-level test with sign-flip permutation p-value, bootstrap CI, and HL."""
    t = np.asarray(treatment_vals, dtype=np.float64)
    c = np.asarray(control_vals, dtype=np.float64)
    if t.shape != c.shape or t.ndim != 1 or len(t) == 0:
        raise ValueError("treatment_vals and control_vals must be non-empty matching 1D arrays")
    d = t - c
    n = len(d)
    obs_mean = float(np.mean(d))
    obs_median = float(np.median(d))
    obs_hl = hodges_lehmann(d, seed=seed)

    nz = d[np.abs(d) > 1e-12]
    nz_median = float(np.median(nz)) if len(nz) > 0 else 0.0
    nz_hl = hodges_lehmann(nz, seed=seed) if len(nz) > 0 else 0.0

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n, size=(n_boot, n))
    boot_means = d[boot_idx].mean(axis=1)
    ci_lo, ci_hi = np.percentile(boot_means, [2.5, 97.5])

    if n <= 14:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)), dtype=np.float64)
        perm_means = (signs @ d) / float(n)
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, n))
        perm_means = (signs @ d) / float(n)

    if alternative == "greater":
        p_val = float((np.sum(perm_means >= obs_mean - 1e-15) + 1) / (len(perm_means) + 1))
    elif alternative == "less":
        p_val = float((np.sum(perm_means <= obs_mean + 1e-15) + 1) / (len(perm_means) + 1))
    else:
        p_val = float(
            (np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-15) + 1) / (len(perm_means) + 1)
        )

    return {
        "n_items": n,
        "n_nonzero_diffs": int(len(nz)),
        "wins": int(np.sum(d > 1e-12)),
        "losses": int(np.sum(d < -1e-12)),
        "ties": int(np.sum(np.abs(d) <= 1e-12)),
        "mean_delta": obs_mean,
        "median_delta": obs_median,
        "hodges_lehmann": obs_hl,
        "nonzero_median_delta": nz_median,
        "nonzero_hodges_lehmann": nz_hl,
        "ci95_bootstrap": [float(ci_lo), float(ci_hi)],
        "p_perm": p_val,
    }


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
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
    n = len(probs)
    order = np.argsort(probs, kind="mergesort")
    pred = np.zeros(n, dtype=bool)
    pred[order[n // 2 :]] = True
    return pred


def _aggregate_arm_by_item(
    seed_runs: list[list[dict[str, Any]]],
    claim_ids: list[str],
    targets: np.ndarray,
    families: np.ndarray,
) -> dict[str, np.ndarray]:
    """Average binary correctness and predicted p_true across seeds per item."""
    n = len(claim_ids)
    n_seeds = len(seed_runs)
    corr_mat = np.zeros((n_seeds, n), dtype=np.float64)
    prob_mat = np.zeros((n_seeds, n), dtype=np.float64)
    corr_50_mat = np.zeros((n_seeds, n), dtype=np.float64)

    for s_idx, preds in enumerate(seed_runs):
        pmap = {r["claim_id"]: float(r["p_true"]) for r in preds}
        p_vec = np.array([pmap[c] for c in claim_ids], dtype=np.float64)
        prob_mat[s_idx] = p_vec
        corr_mat[s_idx] = ((p_vec >= 0.5) == (targets == 1.0)).astype(np.float64)
        pred_50 = np.zeros(n, dtype=bool)
        for fam in sorted(set(families.tolist())):
            fm = families == fam
            pred_50[fm] = _median_recentered_pred(p_vec[fm])
        corr_50_mat[s_idx] = (pred_50 == (targets == 1.0)).astype(np.float64)

    return {
        "n_seeds": np.array(n_seeds),
        "item_correct": corr_mat.mean(axis=0),
        "item_correct_50_50": corr_50_mat.mean(axis=0),
        "item_p_true": prob_mat.mean(axis=0),
        "item_brier": ((prob_mat - targets[None, :]) ** 2).mean(axis=0),
    }


def _split_auroc_summary(
    p_true: np.ndarray,
    targets: np.ndarray,
    families: np.ndarray,
    e_g: np.ndarray,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for fam in sorted(set(families.tolist())):
        fm = families == fam
        bs = fm & (e_g >= 0.75)
        gr = fm & (e_g < 0.25)
        out[fam] = {
            "n": int(np.sum(fm)),
            "bs_n": int(np.sum(bs)),
            "pred_true_rate": float(np.mean(p_true[fm] >= 0.5)),
            "all_auroc": _binary_auroc(targets[fm], p_true[fm]),
            "bs_auroc": _binary_auroc(targets[bs], p_true[bs]) if np.any(bs) else None,
            "g_right_auroc": _binary_auroc(targets[gr], p_true[gr]) if np.any(gr) else None,
        }
    return out


def classify_interpretation(
    *,
    oof_vs_uni: bool,
    oof_vs_hard: bool,
    oof_vs_placebo: bool,
    if_vs_uni: bool,
    if_vs_hard: bool,
    oof_50_50_delta: float,
    oof_bs_auroc_delta: float,
) -> str:
    """Map confirmatory outcomes strictly onto the preregistered interpretation table."""
    if oof_vs_uni and oof_vs_hard and oof_vs_placebo:
        if oof_50_50_delta <= 0.01 and oof_bs_auroc_delta <= 0.01:
            return "THRESHOLD_ONLY_COMPLEMENTARITY"
        return "GENERAL_INDEPENDENCE"
    if oof_vs_uni and not oof_vs_hard:
        return "HARD_ITEM_EFFECT"
    if oof_vs_uni and oof_vs_hard and not oof_vs_placebo:
        return "NON_SPECIFIC_DECORRELATION"
    if if_vs_uni and if_vs_hard:
        return "IN_FAMILY_ONLY"
    if if_vs_uni and not if_vs_hard:
        return "HARD_ITEM_EFFECT"
    return "NULL_LINEAGE_ONLY"


def analyze_phase3(
    arm_seed_preds: dict[str, list[list[dict[str, Any]]]],
    item_stats: dict[str, dict[str, Any]],
    *,
    treatments: tuple[str, ...] = ("O*_w", "O*_ncl"),
    g2_errors: dict[str, float] | None = None,
    ref_probs: dict[str, dict[str, float]] | None = None,
    sesoi: float = 0.05,
    acc_margin: float = 0.01,
    n_boot: int = 10_000,
    n_perm: int = 10_000,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Run the full H1-H5 confirmatory evaluation on test_heldout and test_in_family."""
    for req in ("O_uni", "O_hard"):
        if req not in arm_seed_preds:
            raise ValueError(f"Missing required control arm {req!r}")

    def _eval_split(split_name: str) -> dict[str, Any]:
        cids = sorted(
            c
            for c, info in item_stats.items()
            if info.get("split") == split_name and info.get("e_G") is not None
        )
        if not cids:
            return {"n_items": 0}
        targets = np.array(
            [1.0 if item_stats[c]["label"] == "true" else 0.0 for c in cids], dtype=np.float64
        )
        families = np.array([str(item_stats[c]["family"]) for c in cids])
        e_g = np.array([float(item_stats[c]["e_G"]) for c in cids], dtype=np.float64)
        g_err_bin = (e_g >= 0.5).astype(np.float64)
        # Convert G error rate into soft P(TRUE) for H5 panel Brier/accuracy
        g_p_true = np.where(targets == 1.0, 1.0 - e_g, e_g)
        bs_mask = e_g >= 0.75

        agg = {
            arm: _aggregate_arm_by_item(runs, cids, targets, families)
            for arm, runs in arm_seed_preds.items()
        }
        arm_metrics: dict[str, Any] = {}
        for arm, d in agg.items():
            o_err_bin = (d["item_p_true"] >= 0.5) != (targets == 1.0)
            agree_m = o_err_bin.astype(float) == g_err_bin
            both_ok = int(np.sum((~o_err_bin) & (g_err_bin == 0.0)))
            agree_n = int(np.sum(agree_m))
            phi_g = _safe_phi(o_err_bin.astype(float), g_err_bin)
            phi_g2 = None
            if g2_errors is not None:
                g2_bin = np.array([1.0 if g2_errors[c] >= 0.5 else 0.0 for c in cids])
                phi_g2 = _safe_phi(o_err_bin.astype(float), g2_bin)

            # H5 panel: soft probability average of G + O (and optional +2 refs)
            go_p = 0.5 * (g_p_true + d["item_p_true"])
            go_acc = float(np.mean((go_p >= 0.5) == (targets == 1.0)))
            go_brier = float(np.mean((go_p - targets) ** 2))
            panel4 = None
            if ref_probs:
                ref_names = sorted(ref_probs)[:2]
                if len(ref_names) == 2:
                    r1 = np.array([ref_probs[ref_names[0]][c] for c in cids], dtype=np.float64)
                    r2 = np.array([ref_probs[ref_names[1]][c] for c in cids], dtype=np.float64)
                    p4 = 0.25 * (g_p_true + d["item_p_true"] + r1 + r2)
                    panel4 = {
                        "refs": ref_names,
                        "acc": float(np.mean((p4 >= 0.5) == (targets == 1.0))),
                        "brier": float(np.mean((p4 - targets) ** 2)),
                    }

            arm_metrics[arm] = {
                "n_seeds": int(d["n_seeds"]),
                "acc": float(np.mean(d["item_correct"])),
                "brier": float(np.mean(d["item_brier"])),
                "bs_n": int(np.sum(bs_mask)),
                "bs_catch": float(np.mean(d["item_correct"][bs_mask])) if np.any(bs_mask) else None,
                "bs_catch_50_50": (
                    float(np.mean(d["item_correct_50_50"][bs_mask])) if np.any(bs_mask) else None
                ),
                "bs_auroc": (
                    _binary_auroc(targets[bs_mask], d["item_p_true"][bs_mask])
                    if np.any(bs_mask)
                    else None
                ),
                "phi_with_g": phi_g,
                "phi_with_g2": phi_g2,
                "p_correct_given_agree_g": float(both_ok / agree_n) if agree_n else None,
                "both_wrong_with_g": int(np.sum(o_err_bin & (g_err_bin == 1.0))),
                "panel_g_plus_o": {"acc": go_acc, "brier": go_brier},
                "panel_g_o_2ref": panel4,
                "per_family_auroc": _split_auroc_summary(d["item_p_true"], targets, families, e_g),
            }

        h1_tests: dict[str, Any] = {}
        active_t = [t for t in treatments if t in agg]
        p_uni_list, p_hard_list = [], []
        for t in active_t:
            tu = paired_item_test(
                agg[t]["item_correct"][bs_mask],
                agg["O_uni"]["item_correct"][bs_mask],
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed,
            )
            th = paired_item_test(
                agg[t]["item_correct"][bs_mask],
                agg["O_hard"]["item_correct"][bs_mask],
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed + 1,
            )
            t_acc = paired_item_test(
                agg[t]["item_correct"],
                agg["O_uni"]["item_correct"],
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed + 2,
                alternative="two-sided",
            )
            t_pl = (
                paired_item_test(
                    agg[t]["item_correct"][bs_mask],
                    agg["O_placebo"]["item_correct"][bs_mask],
                    n_boot=n_boot,
                    n_perm=n_perm,
                    seed=seed + 3,
                )
                if "O_placebo" in agg
                else None
            )
            t_50 = paired_item_test(
                agg[t]["item_correct_50_50"][bs_mask],
                agg["O_uni"]["item_correct_50_50"][bs_mask],
                n_boot=n_boot,
                n_perm=n_perm,
                seed=seed + 4,
            )
            p_uni_list.append(tu["p_perm"])
            p_hard_list.append(th["p_perm"])

            # Per-family anti-inversion check vs O_uni
            inv_flags = []
            for fam, fm in arm_metrics[t]["per_family_auroc"].items():
                if fm["bs_n"] < 10:
                    continue
                if fm["g_right_auroc"] is not None and fm["g_right_auroc"] < 0.50:
                    inv_flags.append(f"{fam}:g_right_auroc={fm['g_right_auroc']:.3f}")
                u_auc = arm_metrics["O_uni"]["per_family_auroc"][fam]["all_auroc"]
                if (
                    fm["all_auroc"] is not None
                    and u_auc is not None
                    and (u_auc - fm["all_auroc"]) > 0.03
                ):
                    inv_flags.append(f"{fam}:all_auroc_drop={fm['all_auroc'] - u_auc:+.3f}")

            h1_tests[t] = {
                "vs_O_uni": tu,
                "vs_O_hard": th,
                "vs_O_placebo": t_pl,
                "vs_O_uni_50_50": t_50,
                "acc_vs_O_uni": t_acc,
                "acc_non_inferior": bool(t_acc["mean_delta"] >= -acc_margin),
                "inversion_flags": inv_flags,
                "bs_auroc_delta_vs_O_uni": (
                    float(arm_metrics[t]["bs_auroc"] - arm_metrics["O_uni"]["bs_auroc"])
                    if arm_metrics[t]["bs_auroc"] is not None
                    and arm_metrics["O_uni"]["bs_auroc"] is not None
                    else None
                ),
            }

        for t, pu_h, ph_h in zip(
            active_t, holm_bonferroni(p_uni_list), holm_bonferroni(p_hard_list), strict=True
        ):
            entry = h1_tests[t]
            entry["vs_O_uni"]["p_holm"] = pu_h
            entry["vs_O_hard"]["p_holm"] = ph_h
            u_ok = (
                pu_h < 0.05
                and entry["vs_O_uni"]["mean_delta"] >= sesoi
                and entry["vs_O_uni"]["nonzero_median_delta"] > 0
                and entry["vs_O_uni"]["nonzero_hodges_lehmann"] > 0
            )
            h_ok = (
                ph_h < 0.05
                and entry["vs_O_hard"]["mean_delta"] >= sesoi
                and entry["vs_O_hard"]["nonzero_median_delta"] > 0
                and entry["vs_O_hard"]["nonzero_hodges_lehmann"] > 0
            )
            pl_ok = (
                entry["vs_O_placebo"] is not None
                and entry["vs_O_placebo"]["p_perm"] < 0.05
                and entry["vs_O_placebo"]["mean_delta"] > 0
            )
            strict_all_ok = (
                entry["vs_O_uni"]["median_delta"] >= sesoi
                and entry["vs_O_uni"]["hodges_lehmann"] >= sesoi
            )
            entry["supported_vs_uni"] = bool(
                u_ok and entry["acc_non_inferior"] and not entry["inversion_flags"]
            )
            entry["supported_vs_hard"] = bool(
                h_ok and entry["acc_non_inferior"] and not entry["inversion_flags"]
            )
            entry["supported_vs_placebo"] = bool(pl_ok)
            entry["strict_all_item_median_hl_ge_sesoi"] = bool(strict_all_ok)
            entry["h1_supported"] = bool(entry["supported_vs_uni"] and entry["supported_vs_hard"])

        return {
            "n_items": len(cids),
            "bs_n": int(np.sum(bs_mask)),
            "arms": arm_metrics,
            "tests": h1_tests,
        }

    oof = _eval_split("test_heldout")
    inf = _eval_split("test_in_family")

    # H4 transfer ratios & interpretation-map verdicts per treatment
    verdicts: dict[str, Any] = {}
    for t in treatments:
        ot = oof.get("tests", {}).get(t)
        it = inf.get("tests", {}).get(t)
        if ot is None:
            continue
        if_delta = it["vs_O_uni"]["mean_delta"] if it else None
        oof_delta = ot["vs_O_uni"]["mean_delta"]
        ratio = (
            float(oof_delta / if_delta) if if_delta is not None and abs(if_delta) > 1e-9 else None
        )
        verdicts[t] = {
            "h1_heldout_supported": ot["h1_supported"],
            "h4_transfer_ratio_oof_over_if": ratio,
            "interpretation": classify_interpretation(
                oof_vs_uni=ot["supported_vs_uni"],
                oof_vs_hard=ot["supported_vs_hard"],
                oof_vs_placebo=ot["supported_vs_placebo"],
                if_vs_uni=bool(it and it["supported_vs_uni"]),
                if_vs_hard=bool(it and it["supported_vs_hard"]),
                oof_50_50_delta=float(ot["vs_O_uni_50_50"]["mean_delta"]),
                oof_bs_auroc_delta=float(ot["bs_auroc_delta_vs_O_uni"] or 0.0),
            ),
        }

    return {
        "test_heldout": oof,
        "test_in_family": inf,
        "verdicts": verdicts,
    }


def _load_arm_predictions(pred_dir: Path) -> dict[str, list[list[dict[str, Any]]]]:
    grouped: dict[str, list[tuple[int, list[dict[str, Any]]]]] = defaultdict(list)
    for p in sorted(pred_dir.glob("phase3_*.json")):
        rec = json.loads(p.read_text())
        grouped[str(rec["arm"])].append((int(rec.get("seed", 0)), list(rec["preds"])))
    return {
        arm: [rows for _, rows in sorted(items, key=lambda kv: kv[0])]
        for arm, items in grouped.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-dir", type=Path, required=True)
    parser.add_argument("--item-stats", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    prereg = json.loads(args.prereg.read_text())
    if prereg.get("status") != "LOCKED_FOR_CONFIRMATORY_TEST":
        raise SystemExit(
            f"Refusing to run confirmatory analysis: preregistration status is {prereg.get('status')!r}."
        )
    arm_preds = _load_arm_predictions(args.pred_dir)
    item_stats = json.loads(args.item_stats.read_text())
    treatments = tuple(prereg["arms"]["confirmatory_treatments"])
    inf_cfg = prereg["inference_settings"]
    res = analyze_phase3(
        arm_preds,
        item_stats,
        treatments=treatments,
        sesoi=float(prereg["hypotheses"]["primary_family"]["sesoi_pp"]) / 100.0,
        acc_margin=float(
            prereg["hypotheses"]["primary_family"]["accuracy_non_inferiority_margin_pp"]
        )
        / 100.0,
        n_boot=int(inf_cfg["bootstrap_resamples"]),
        n_perm=int(inf_cfg["permutation_resamples"]),
        seed=int(inf_cfg["rng_seed"]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["verdicts"], indent=2))


if __name__ == "__main__":
    main()

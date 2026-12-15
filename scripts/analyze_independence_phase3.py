"""Preregistered Phase 3 confirmatory analysis for Independence Engineering (Track A).

Implements H1 (primary, Holm across O*_w & O*_ncl) and H2-H5 (secondary Holm family),
entity-clustered permutation & bootstrap CIs, mean/median/Hodges-Lehmann SESOI (+5 pp)
support rule, Phase 2 3-seed gate check, anti-cheat diagnostics, Interpretation Map,
and publication figures.

Preregistration: docs/PREREGISTRATION_independence_engineering.md (commit 9bcd739).
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = (42, 43, 44)
ARMS = ("O_base", "O_uni", "O_hard", "O_placebo", "O*_w", "O*_ncl")
TREATMENTS = ("O*_w", "O*_ncl")
SESOI_PP = 0.05  # +5 percentage points
ACC_GUARD_PP = -0.01  # non-inferiority margin -1 percentage point


def holm_adjust(pvals: dict[str, float]) -> dict[str, float]:
    order = sorted(pvals, key=lambda k: pvals[k])
    out: dict[str, float] = {}
    running = 0.0
    m = len(order)
    for rank, key in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[key]))
        out[key] = float(running)
    return out


def hodges_lehmann(x: np.ndarray) -> float:
    """Hodges-Lehmann pseudomedian: median of pairwise averages (x_i + x_j)/2 for i <= j."""
    arr = np.asarray(x, dtype=float)
    arr = arr[~np.isnan(arr)]
    n = len(arr)
    if n == 0:
        return float("nan")
    if n <= 2000:
        i_idx, j_idx = np.triu_indices(n)
        return float(np.median(0.5 * (arr[i_idx] + arr[j_idx])))
    # Deterministic subsampled Walsh averages if n > 2000
    rng = np.random.default_rng(42)
    a = rng.choice(arr, size=200000, replace=True)
    b = rng.choice(arr, size=200000, replace=True)
    return float(np.median(0.5 * (a + b)))


def entity_clustered_paired_test(
    diffs_by_entity: dict[str, list[float]],
    *,
    n_draws: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Entity-clustered paired permutation p-value, bootstrap 95% CI, mean, median, HL."""
    entities = sorted(e for e, vals in diffs_by_entity.items() if vals)
    n_ent = len(entities)
    if n_ent == 0:
        return {
            "n_entities": 0,
            "n_items": 0,
            "mean": None,
            "median": None,
            "hodges_lehmann": None,
            "ci95": [None, None],
            "perm_p_two_sided": 1.0,
            "perm_p_one_sided_gt": 1.0,
        }

    # Item-weighted cluster sums & sizes so cluster bootstrap preserves exact item mean
    ent_means = np.array([float(np.mean(diffs_by_entity[e])) for e in entities], dtype=float)
    ent_sums = np.array([float(np.sum(diffs_by_entity[e])) for e in entities], dtype=float)
    ent_counts = np.array([len(diffs_by_entity[e]) for e in entities], dtype=float)
    total_items = int(ent_counts.sum())
    obs_mean = float(ent_sums.sum() / total_items)
    obs_median = float(np.median(ent_means))
    obs_hl = hodges_lehmann(ent_means)

    rng = np.random.default_rng(seed)
    # Cluster sign-flip permutation test
    signs = rng.choice((-1.0, 1.0), size=(n_draws, n_ent))
    perm_means = (signs @ ent_sums) / total_items
    p_two = float((1 + np.sum(np.abs(perm_means) >= abs(obs_mean) - 1e-14)) / (n_draws + 1))
    p_gt = float((1 + np.sum(perm_means >= obs_mean - 1e-14)) / (n_draws + 1))

    # Cluster bootstrap 95% CI (resampling entities with replacement)
    idx = rng.integers(0, n_ent, size=(n_draws, n_ent))
    boot_means = ent_sums[idx].sum(axis=1) / ent_counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot_means, [0.025, 0.975]).tolist()

    return {
        "n_entities": n_ent,
        "n_items": total_items,
        "mean": obs_mean,
        "median": obs_median,
        "hodges_lehmann": obs_hl,
        "ci95": [float(lo), float(hi)],
        "perm_p_two_sided": p_two,
        "perm_p_one_sided_gt": p_gt,
    }


def compute_ece(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> float:
    conf = np.maximum(probs, 1.0 - probs)
    bins = np.linspace(0.5, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in itertools.pairwise(bins):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(conf[mask])))
    return float(ece)


def load_generator_stats(
    run_jsonl: Path, model_name: str, splits: set[str]
) -> dict[str, dict[str, float]]:
    """Compute e_gen (error rate) and mean p_true per claim_id for an API generator."""
    by_cid: dict[str, list[tuple[float, float]]] = defaultdict(list)
    with run_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("model") != model_name or r.get("split") not in splits or r.get("miss"):
                continue
            lbl = 1.0 if r["label"] == "true" else 0.0
            v = r.get("verdict")
            if v in ("TRUE", "FALSE"):
                p_true = 1.0 if v == "TRUE" else 0.0
                pred = p_true
            elif r.get("p") is not None:
                p_true = float(r["p"]) / 100.0
                if p_true == 0.5:
                    continue
                pred = 1.0 if p_true > 0.5 else 0.0
            else:
                continue
            err = float(pred != lbl)
            by_cid[r["claim_id"]].append((err, p_true))
    out: dict[str, dict[str, float]] = {}
    for cid, pairs in by_cid.items():
        errs = [x[0] for x in pairs]
        ps = [x[1] for x in pairs]
        out[cid] = {
            "e": float(np.mean(errs)),
            "p_true": float(np.mean(ps)),
            "n_samples": len(pairs),
        }
    return out


def load_arm_predictions(phase3_dir: Path) -> dict[str, dict[int, dict[str, float]]]:
    """Return preds[arm][seed][claim_id] = p_true."""
    preds: dict[str, dict[int, dict[str, float]]] = defaultdict(dict)
    for path in sorted(phase3_dir.glob("phase3_*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            d = json.load(fh)
        arm = d["arm"]
        seed = int(d["seed"])
        preds[arm][seed] = {p["claim_id"]: float(p["p_true"]) for p in d["preds"]}
    return preds


REF_MODELS = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
)


def evaluate_slice_for_arm(
    cids: list[str],
    claims_by_id: dict[str, dict[str, Any]],
    arm_seed_preds: dict[int, dict[str, float]],
    g_stats: dict[str, dict[str, float]],
    g2_stats: dict[str, dict[str, float]] | None = None,
    ref_stats: dict[str, dict[str, dict[str, float]]] | None = None,
) -> dict[str, Any]:
    """Compute per-seed and seed-averaged metrics for one arm on a claim slice."""
    seed_metrics: dict[str, dict[str, Any]] = {}
    for seed, pmap in sorted(arm_seed_preds.items()):
        valid = [c for c in cids if c in pmap and c in g_stats]
        if not valid:
            continue
        probs = np.array([pmap[c] for c in valid], dtype=float)
        labels = np.array([1.0 if claims_by_id[c]["label"] == "true" else 0.0 for c in valid])
        o_pred = (probs >= 0.5).astype(float)
        o_corr = (o_pred == labels).astype(float)
        o_err = 1.0 - o_corr

        g_e = np.array([g_stats[c]["e"] for c in valid], dtype=float)
        g_p = np.array([g_stats[c]["p_true"] for c in valid], dtype=float)
        g_dec = g_p != 0.5
        g_pred = (g_p > 0.5).astype(float)
        g_err = (g_pred != labels).astype(float)

        bs_mask = g_e >= 0.75
        right_mask = g_e < 0.25

        agree = g_dec & (o_pred == g_pred)
        both_wrong = g_dec & (o_err == 1.0) & (g_err == 1.0)
        bw_rate = float(np.mean(both_wrong[g_dec])) if np.any(g_dec) else None
        indep_bw = float(np.mean(g_err[g_dec]) * np.mean(o_err[g_dec])) if np.any(g_dec) else None
        phi_g = (
            float(np.corrcoef(g_err[g_dec], o_err[g_dec])[0, 1])
            if np.any(g_dec) and np.std(g_err[g_dec]) > 0 and np.std(o_err[g_dec]) > 0
            else None
        )
        n_eff_2 = float(2.0 / (1.0 + phi_g)) if phi_g is not None else None

        # Soft ensemble G + O
        ens_p = 0.5 * g_p + 0.5 * probs
        ens_acc = float(np.mean((ens_p >= 0.5) == (labels == 1.0)))
        ens_brier = float(np.mean((ens_p - labels) ** 2))

        entry: dict[str, Any] = {
            "n_items": len(valid),
            "acc": float(np.mean(o_corr)),
            "brier": float(np.mean((probs - labels) ** 2)),
            "ece": compute_ece(probs, o_corr),
            "bs_n": int(np.sum(bs_mask)),
            "bs_catch": float(np.mean(o_corr[bs_mask])) if np.any(bs_mask) else None,
            "acc_when_g_right": float(np.mean(o_corr[right_mask])) if np.any(right_mask) else None,
            "p_correct_given_agree": float(np.mean(o_corr[agree])) if np.any(agree) else None,
            "both_wrong": bw_rate,
            "excess_co_error": (bw_rate - indep_bw)
            if (bw_rate is not None and indep_bw is not None)
            else None,
            "phi_with_g": phi_g,
            "n_eff_g_o": n_eff_2,
            "ensemble_g_o_acc": ens_acc,
            "ensemble_g_o_brier": ens_brier,
        }

        if g2_stats:
            v2 = [c for c in valid if c in g2_stats and g2_stats[c]["p_true"] != 0.5]
            if v2:
                p2 = np.array([pmap[c] for c in v2], dtype=float)
                l2 = np.array([1.0 if claims_by_id[c]["label"] == "true" else 0.0 for c in v2])
                o2_err = ((p2 >= 0.5).astype(float) != l2).astype(float)
                g2_err = (
                    (np.array([g2_stats[c]["p_true"] for c in v2]) > 0.5).astype(float) != l2
                ).astype(float)
                phi_g2 = (
                    float(np.corrcoef(g2_err, o2_err)[0, 1])
                    if np.std(g2_err) > 0 and np.std(o2_err) > 0
                    else None
                )
                entry["phi_with_g2"] = phi_g2
                entry["both_wrong_g2"] = float(np.mean((g2_err == 1.0) & (o2_err == 1.0)))

        if ref_stats:
            avail_refs = [m for m in REF_MODELS if ref_stats.get(m)]
            if len(avail_refs) >= 2:
                two_refs = [
                    m
                    for m in ("gemma-4-26b-a4b-it", "nemotron-SEA-LION-v4.8-120b-a12b")
                    if m in avail_refs
                ]
                if len(two_refs) < 2:
                    two_refs = avail_refs[:2]
                v_ref = [
                    c
                    for c in valid
                    if all(c in ref_stats[m] and ref_stats[m][c]["p_true"] != 0.5 for m in two_refs)
                ]
                if v_ref:
                    l_r = np.array(
                        [1.0 if claims_by_id[c]["label"] == "true" else 0.0 for c in v_ref]
                    )
                    p_g_r = np.array([g_stats[c]["p_true"] for c in v_ref], dtype=float)
                    p_o_r = np.array([pmap[c] for c in v_ref], dtype=float)
                    p_refs = [
                        np.array([ref_stats[m][c]["p_true"] for c in v_ref], dtype=float)
                        for m in two_refs
                    ]
                    p_panel = np.mean([p_g_r, p_o_r, *p_refs], axis=0)
                    entry["panel_g_o_2ref_acc"] = float(np.mean((p_panel >= 0.5) == (l_r == 1.0)))
                    entry["panel_g_o_2ref_brier"] = float(np.mean((p_panel - l_r) ** 2))
                    all_r_valid = [
                        c
                        for c in valid
                        if all(
                            c in ref_stats[m] and ref_stats[m][c]["p_true"] != 0.5
                            for m in avail_refs
                        )
                    ]
                    if len(all_r_valid) >= 10:
                        la = np.array(
                            [
                                1.0 if claims_by_id[c]["label"] == "true" else 0.0
                                for c in all_r_valid
                            ]
                        )
                        err_mat = [
                            (
                                (np.array([g_stats[c]["p_true"] for c in all_r_valid]) > 0.5)
                                != (la == 1.0)
                            ).astype(float),
                            (
                                (np.array([pmap[c] for c in all_r_valid]) >= 0.5) != (la == 1.0)
                            ).astype(float),
                        ]
                        for m in avail_refs:
                            err_mat.append(
                                (
                                    (
                                        np.array([ref_stats[m][c]["p_true"] for c in all_r_valid])
                                        > 0.5
                                    )
                                    != (la == 1.0)
                                ).astype(float)
                            )
                        k_m = len(err_mat)
                        phis = []
                        for i in range(k_m):
                            for j in range(i + 1, k_m):
                                if np.std(err_mat[i]) > 0 and np.std(err_mat[j]) > 0:
                                    phis.append(float(np.corrcoef(err_mat[i], err_mat[j])[0, 1]))
                        if phis:
                            mean_phi = float(np.mean(phis))
                            entry["n_eff_g_o_ref"] = float(
                                k_m / (1.0 + (k_m - 1) * max(mean_phi, -1.0 / k_m))
                            )
                            entry["mean_phi_g_o_ref"] = mean_phi

        seed_metrics[str(seed)] = entry

    # Seed average
    keys = [
        "acc",
        "brier",
        "ece",
        "bs_catch",
        "acc_when_g_right",
        "p_correct_given_agree",
        "both_wrong",
        "excess_co_error",
        "phi_with_g",
        "n_eff_g_o",
        "ensemble_g_o_acc",
        "ensemble_g_o_brier",
        "phi_with_g2",
        "both_wrong_g2",
        "panel_g_o_2ref_acc",
        "panel_g_o_2ref_brier",
        "n_eff_g_o_ref",
        "mean_phi_g_o_ref",
    ]
    mean_metrics: dict[str, Any] = {}
    for k in keys:
        vals = [sm[k] for sm in seed_metrics.values() if sm.get(k) is not None]
        mean_metrics[k] = float(np.mean(vals)) if vals else None
    return {"by_seed": seed_metrics, "seed_mean": mean_metrics}


def paired_arm_contrast(
    cids: list[str],
    claims_by_id: dict[str, dict[str, Any]],
    preds_a: dict[int, dict[str, float]],
    preds_b: dict[int, dict[str, float]],
    *,
    metric: str = "correct",
    n_draws: int = 10000,
) -> dict[str, Any]:
    """Seed-averaged item difference (preds_a - preds_b), clustered by entity_id."""
    shared_seeds = sorted(set(preds_a) & set(preds_b))
    diffs_by_ent: dict[str, list[float]] = defaultdict(list)
    for cid in cids:
        lbl = 1.0 if claims_by_id[cid]["label"] == "true" else 0.0
        ent = str(claims_by_id[cid]["entity_id"])
        seed_ds = []
        for s in shared_seeds:
            if cid not in preds_a[s] or cid not in preds_b[s]:
                continue
            pa, pb = preds_a[s][cid], preds_b[s][cid]
            if metric == "correct":
                va = float((pa >= 0.5) == (lbl == 1.0))
                vb = float((pb >= 0.5) == (lbl == 1.0))
            elif metric == "brier":
                va = (pa - lbl) ** 2
                vb = (pb - lbl) ** 2
            else:
                raise ValueError(metric)
            seed_ds.append(va - vb)
        if seed_ds:
            diffs_by_ent[ent].append(float(np.mean(seed_ds)))
    return entity_clustered_paired_test(diffs_by_ent, n_draws=n_draws, seed=42)


def _detect_primary_generator(run_jsonl: Path) -> str:
    """Detect whether the test JSONL contains deepseek-v4-flash or deepseek-v4.1-flash-1017."""
    counts: dict[str, int] = defaultdict(int)
    with run_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("miss"):
                continue
            m = str(r.get("model", ""))
            if m.startswith("deepseek-"):
                counts[m] += 1
    if not counts:
        return "deepseek-v4-flash"
    return max(counts, key=lambda k: counts[k])


def run_confirmatory_analysis(
    claims_path: Path,
    api_test_jsonl: Path,
    phase3_dir: Path,
    out_dir: Path,
    *,
    phase1_val_jsonl: Path | None = None,
    phase1_g2_jsonl: Path | None = None,
    api_ref_jsonl: Path | None = None,
    target_model: str | None = None,
    n_draws: int = 10000,
) -> dict[str, Any]:
    claims = json.loads(claims_path.read_text())
    claims_by_id = {c["claim_id"]: c for c in claims}
    resolved_target = target_model or _detect_primary_generator(api_test_jsonl)

    g_test = load_generator_stats(
        api_test_jsonl, resolved_target, {"test_in_family", "test_heldout"}
    )
    g2_test = load_generator_stats(api_test_jsonl, "glm-5.2", {"test_in_family", "test_heldout"})
    ref_test: dict[str, dict[str, dict[str, float]]] | None = None
    if api_ref_jsonl and api_ref_jsonl.exists():
        ref_test = {
            m: load_generator_stats(api_ref_jsonl, m, {"test_in_family", "test_heldout"})
            for m in REF_MODELS
        }
    arm_preds = load_arm_predictions(phase3_dir)

    splits_map = {
        "test_heldout": [c["claim_id"] for c in claims if c["split"] == "test_heldout"],
        "test_in_family": [c["claim_id"] for c in claims if c["split"] == "test_in_family"],
        "code_output": [
            c["claim_id"]
            for c in claims
            if c["split"] == "test_heldout" and c["family"] == "code_output"
        ],
        "wikidata": [
            c["claim_id"]
            for c in claims
            if c["split"] == "test_heldout" and c["family"] == "wikidata"
        ],
        "wdi_test": [
            c["claim_id"] for c in claims if c["split"] == "test_in_family" and c["family"] == "wdi"
        ],
        "logic_test": [
            c["claim_id"]
            for c in claims
            if c["split"] == "test_in_family" and c["family"] == "logic"
        ],
    }

    # Optional Phase 2 3-seed gate check on val
    phase2_gate: dict[str, Any] = {}
    if phase1_val_jsonl and phase1_val_jsonl.exists():
        g_val = load_generator_stats(phase1_val_jsonl, "deepseek-v4-flash", {"val"})
        g2_val = (
            load_generator_stats(phase1_g2_jsonl, "glm-5.2", {"val"})
            if (phase1_g2_jsonl and phase1_g2_jsonl.exists())
            else None
        )
        val_cids = [c["claim_id"] for c in claims if c["split"] == "val"]
        val_summary = {
            arm: evaluate_slice_for_arm(val_cids, claims_by_id, arm_preds[arm], g_val, g2_val)
            for arm in ARMS
            if arm in arm_preds
        }
        gate_pass_counts = {}
        if "O_uni" in val_summary:
            for tr in TREATMENTS:
                if tr not in val_summary:
                    continue
                passes = 0
                for s in SEEDS:
                    su = val_summary["O_uni"]["by_seed"].get(str(s))
                    st = val_summary[tr]["by_seed"].get(str(s))
                    if not su or not st:
                        continue
                    ex_u = su["excess_co_error"]
                    ex_t = st["excess_co_error"]
                    rel_cut = (ex_u - ex_t) / abs(ex_u) if ex_u and ex_u > 0 else 0.0
                    acc_ok = (st["acc"] - su["acc"]) >= ACC_GUARD_PP
                    if rel_cut >= 0.20 and acc_ok:
                        passes += 1
                gate_pass_counts[tr] = {"seeds_passed": passes, "gate_passed": passes >= 2}
        phase2_gate = {"val_arm_metrics": val_summary, "gate_results": gate_pass_counts}

    # Per-slice arm summaries
    slice_metrics: dict[str, dict[str, Any]] = {}
    for sl_name, cids in splits_map.items():
        slice_metrics[sl_name] = {
            arm: evaluate_slice_for_arm(
                cids, claims_by_id, arm_preds[arm], g_test, g2_test, ref_stats=ref_test
            )
            for arm in ARMS
            if arm in arm_preds
        }

    # Primary H1 on test_heldout (Holm across TREATMENTS)
    def eval_h1_on_slice(cids: list[str]) -> dict[str, Any]:
        bs_cids = [c for c in cids if c in g_test and g_test[c]["e"] >= 0.75]
        raw_p_uni: dict[str, float] = {}
        raw_p_hard: dict[str, float] = {}
        out_tr: dict[str, Any] = {}
        for tr in TREATMENTS:
            if tr not in arm_preds or "O_uni" not in arm_preds or "O_hard" not in arm_preds:
                continue
            vs_uni = paired_arm_contrast(
                bs_cids, claims_by_id, arm_preds[tr], arm_preds["O_uni"], n_draws=n_draws
            )
            vs_hard = paired_arm_contrast(
                bs_cids, claims_by_id, arm_preds[tr], arm_preds["O_hard"], n_draws=n_draws
            )
            vs_placebo = (
                paired_arm_contrast(
                    bs_cids, claims_by_id, arm_preds[tr], arm_preds["O_placebo"], n_draws=n_draws
                )
                if "O_placebo" in arm_preds
                else None
            )
            acc_vs_uni = paired_arm_contrast(
                cids, claims_by_id, arm_preds[tr], arm_preds["O_uni"], n_draws=n_draws
            )
            raw_p_uni[tr] = vs_uni["perm_p_one_sided_gt"]
            raw_p_hard[tr] = vs_hard["perm_p_one_sided_gt"]
            out_tr[tr] = {
                "bs_catch_vs_O_uni": vs_uni,
                "bs_catch_vs_O_hard": vs_hard,
                "bs_catch_vs_O_placebo": vs_placebo,
                "acc_vs_O_uni": acc_vs_uni,
            }
        holm_uni = holm_adjust(raw_p_uni) if raw_p_uni else {}
        holm_hard = holm_adjust(raw_p_hard) if raw_p_hard else {}
        for tr, d in out_tr.items():
            d["holm_p_vs_O_uni"] = holm_uni[tr]
            d["holm_p_vs_O_hard"] = holm_hard[tr]
            u, h, a = d["bs_catch_vs_O_uni"], d["bs_catch_vs_O_hard"], d["acc_vs_O_uni"]
            sesoi_uni = all(
                v is not None and v >= SESOI_PP
                for v in (u["mean"], u["median"], u["hodges_lehmann"])
            )
            sesoi_hard = all(
                v is not None and v >= SESOI_PP
                for v in (h["mean"], h["median"], h["hodges_lehmann"])
            )
            non_inf = a["mean"] is not None and a["mean"] >= ACC_GUARD_PP
            d["supported"] = bool(
                sesoi_uni
                and sesoi_hard
                and non_inf
                and holm_uni[tr] < 0.05
                and holm_hard[tr] < 0.05
            )
        return {"n_blind_spots": len(bs_cids), "treatments": out_tr}

    h1_heldout = eval_h1_on_slice(splits_map["test_heldout"])
    h4_in_family = eval_h1_on_slice(splits_map["test_in_family"])

    # Interpretation map verdict
    heldout_ok = any(d["supported"] for d in h1_heldout["treatments"].values())
    infam_ok = any(d["supported"] for d in h4_in_family["treatments"].values())
    if heldout_ok and infam_ok:
        interp = "GENERALIZABLE_INDEPENDENCE: Effect holds both in-family and out-of-family."
    elif infam_ok and not heldout_ok:
        interp = "DOMAIN_SPECIFIC_INDEPENDENCE: Effect holds in-family only; blind spots are learnable per domain."
    elif heldout_ok and not infam_ok:
        interp = "HELDOUT_ONLY_EFFECT: Out-of-family passes H1; inspect in-family ceiling/variance."
    else:
        interp = "NULL_OR_CONTROL_EXPLAINED: Primary H1 not supported on held-out families; check O_hard/O_placebo."

    report = {
        "preregistration_commit": "9bcd739",
        "target_model": resolved_target,
        "api_test_jsonl": str(api_test_jsonl),
        "sesoi_pp": SESOI_PP,
        "acc_guard_pp": ACC_GUARD_PP,
        "phase2_3seed_gate": phase2_gate,
        "slice_metrics": slice_metrics,
        "H1_primary_test_heldout": h1_heldout,
        "H4_in_family_comparison": h4_in_family,
        "interpretation_map_verdict": interp,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preregistered_analysis.json").write_text(json.dumps(report, indent=2) + "\n")

    # Write concise markdown REPORT.md
    lines = [
        "# Independence Engineering (Track A) — Phase 3 Confirmatory Report",
        "",
        f"**Preregistration commit:** `9bcd739` | **Target generator:** `{resolved_target}` | **Verdict:** `{interp}`",
        "",
        "## Primary H1 (`test_heldout`: `code_output` + `wikidata`)",
        f"- Blind-spot items (`e_G >= 0.75`): `{h1_heldout['n_blind_spots']}`",
        "",
        "| Treatment | Δ BS Catch vs `O_uni` (95% CI) | Holm `p` | Δ BS Catch vs `O_hard` (95% CI) | Holm `p` | Δ Acc vs `O_uni` | Supported? |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]

    def _fmt_diff(d_obj: dict[str, Any]) -> str:
        if d_obj.get("mean") is None:
            return "n/a"
        return f"{d_obj['mean'] * 100:+.2f} pp [{d_obj['ci95'][0] * 100:+.2f}, {d_obj['ci95'][1] * 100:+.2f}]"

    for tr, d in h1_heldout["treatments"].items():
        u, h, a = d["bs_catch_vs_O_uni"], d["bs_catch_vs_O_hard"], d["acc_vs_O_uni"]
        a_str = f"{a['mean'] * 100:+.2f} pp" if a.get("mean") is not None else "n/a"
        lines.append(
            f"| `{tr}` | {_fmt_diff(u)} | {d['holm_p_vs_O_uni']:.4g} | "
            f"{_fmt_diff(h)} | {d['holm_p_vs_O_hard']:.4g} | "
            f"{a_str} | **{d['supported']}** |"
        )
    lines += [
        "",
        "## Arm Summary (`test_heldout` and `test_in_family`, 3-Seed Mean)",
        "",
        "| Split | Arm | Acc | Brier | ECE | BS Catch | `G`-Right | `P(ok \\| agree)` | `BothWrong` | `φ(G,O)` | `φ(G2,O)` |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for sl in ("test_heldout", "test_in_family", "wdi_test", "code_output", "wikidata"):
        for arm in ARMS:
            if arm not in slice_metrics[sl]:
                continue
            m = slice_metrics[sl][arm]["seed_mean"]
            if m["acc"] is None:
                continue

            def fmt(v: float | None, pct: bool = False) -> str:
                return "n/a" if v is None else (f"{v * 100:.2f}%" if pct else f"{v:+.3f}")

            def fmt4(v: float | None) -> str:
                return "n/a" if v is None else f"{v:.4f}"

            lines.append(
                f"| `{sl}` | `{arm}` | {fmt(m['acc'], True)} | {fmt4(m['brier'])} | {fmt4(m['ece'])} | "
                f"{fmt(m['bs_catch'], True)} | {fmt(m['acc_when_g_right'], True)} | "
                f"{fmt(m['p_correct_given_agree'], True)} | {fmt(m['both_wrong'], True)} | "
                f"{fmt(m['phi_with_g'])} | {fmt(m['phi_with_g2'])} |"
            )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=ROOT / "configs/independence_claims.json")
    parser.add_argument(
        "--api-test", type=Path, default=ROOT / "results/independence-phase3-api/run.jsonl"
    )
    parser.add_argument(
        "--phase3-dir", type=Path, default=ROOT / "results/independence-colab/phase3_outputs"
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/independence-a")
    parser.add_argument(
        "--phase1-val", type=Path, default=ROOT / "results/independence-phase1/run.jsonl"
    )
    parser.add_argument(
        "--phase1-g2", type=Path, default=ROOT / "results/independence-phase1-g2/run.jsonl"
    )
    parser.add_argument(
        "--api-ref",
        type=Path,
        default=ROOT / "results/independence-phase3-ref/run.jsonl",
        help="Optional reference-pool test JSONL for H2 (n_eff) and H5 (G+O+2-ref).",
    )
    parser.add_argument(
        "--target-model",
        type=str,
        default=None,
        help="Override target generator name in --api-test (auto-detects deepseek-* if omitted).",
    )
    args = parser.parse_args()
    rep = run_confirmatory_analysis(
        args.claims,
        args.api_test,
        args.phase3_dir,
        args.out_dir,
        phase1_val_jsonl=args.phase1_val,
        phase1_g2_jsonl=args.phase1_g2,
        api_ref_jsonl=args.api_ref,
        target_model=args.target_model,
    )
    print("Verdict:", rep["interpretation_map_verdict"])

#!/usr/bin/env python3
"""Independent statistical audit of Study 4 from extracted_cells.csv.gz.

Computes Part A, B2, B3, B5, and B6 entirely from scratch using numpy/scipy.
Does NOT import analyze_study4.py, report_study4.py, or dependence_study4.py.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

AUDIT_DIR = Path(__file__).resolve().parent
CELLS_PATH = AUDIT_DIR / "extracted_cells.csv.gz"
SUMMARY_PATH = AUDIT_DIR / "stream_summary.json"
OUT_PATH = AUDIT_DIR / "audit_metrics.json"

FAMILIES = [
    "gemma-4-26b-a4b-it",
    "deepseek-v4-flash",
    "qwen3.8-27b",
    "glm-5.2",
]
CONDITIONS = [
    "C_NONE",
    "C_ACC",
    "C_MIS",
    "C_MIS_ONE",
    "C_MIS_TWO",
    "C_MIS_REF",
    "C_ACC_TWO",
    "C_LIVE",
]
MODES = ["evidence", "recall"]


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def wilcoxon_exact_dp(diffs: np.ndarray) -> float:
    """Exact two-sided signed-rank test using doubled average ranks and 12dp zero removal."""
    d = np.round(diffs[~np.isnan(diffs)], 12)
    nz = d[d != 0.0]
    n = len(nz)
    if n == 0:
        return 1.0
    ranks2 = np.rint(2.0 * stats.rankdata(np.abs(nz))).astype(int)
    max_s = int(ranks2.sum())
    dp = [0] * (max_s + 1)
    dp[0] = 1
    running = 0
    for r in ranks2:
        r_int = int(r)
        for s in range(running, -1, -1):
            dp[s + r_int] += dp[s]
        running += r_int
    w_pos = int(ranks2[nz > 0].sum())
    tail = min(w_pos, max_s - w_pos)
    return float(min(1.0, (2 * sum(dp[: tail + 1])) / (1 << n)))


def wilcoxon_exact_or_approx(diffs: np.ndarray) -> float:
    """Two-sided Wilcoxon signed-rank test (normal approx via scipy)."""
    d = np.round(diffs[~np.isnan(diffs)], 12)
    nz = d[d != 0.0]
    if len(nz) == 0:
        return 1.0
    res = stats.wilcoxon(nz, zero_method="wilcox", alternative="two-sided", method="auto")
    return float(res.pvalue)


def stratified_bootstrap_ci(
    values: np.ndarray,
    strata: list[str],
    n_boot: int = 10000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Stratified task-clustered bootstrap CI (resampling tasks within domain strata)."""
    valid = ~np.isnan(values)
    vals = values[valid]
    st = [s for s, v in zip(strata, valid, strict=False) if v]
    if len(vals) == 0:
        return (float("nan"), float("nan"))
    by_stratum: dict[str, np.ndarray] = {}
    for s in sorted(set(st)):
        idx = [i for i, x in enumerate(st) if x == s]
        by_stratum[s] = vals[idx]
    rng = np.random.default_rng(seed)
    n_total = len(vals)
    boot_means = np.zeros(n_boot, dtype=float)
    for arr in by_stratum.values():
        k = len(arr)
        draws = rng.integers(0, k, size=(n_boot, k))
        boot_means += arr[draws].sum(axis=1)
    boot_means /= n_total
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return lo, hi


def paired_tost_p(diffs: np.ndarray, margin: float = 0.02) -> tuple[float, tuple[float, float]]:
    d = diffs[~np.isnan(diffs)]
    n = len(d)
    mean = float(np.mean(d))
    se = float(np.std(d, ddof=1) / math.sqrt(n))
    df = n - 1
    if se == 0.0:
        p = 0.0 if abs(mean) < margin else 1.0
        return p, (mean, mean)
    # H01: mu <= -margin vs Ha1: mu > -margin
    t1 = (mean - (-margin)) / se
    p1 = float(stats.t.sf(t1, df))
    # H02: mu >= +margin vs Ha2: mu < +margin
    t2 = (mean - margin) / se
    p2 = float(stats.t.cdf(t2, df))
    tcrit90 = float(stats.t.ppf(0.95, df))
    ci90 = (mean - tcrit90 * se, mean + tcrit90 * se)
    return max(p1, p2), ci90


def panel_majority_correct(probs: list[float], label_int: int, tie_credit: float = 0.0) -> float:
    """Majority vote of valid judges. Probabilities of 50 abstain."""
    if not probs:
        return float("nan")
    n_true = sum(1 for p in probs if p > 50.0)
    n_false = sum(1 for p in probs if p < 50.0)
    if n_true > n_false:
        return 1.0 if label_int == 1 else 0.0
    if n_false > n_true:
        return 1.0 if label_int == 0 else 0.0
    return tie_credit


def panel_brier(probs: list[float], label_int: int) -> float:
    if not probs:
        return float("nan")
    return float(np.mean([((p / 100.0) - label_int) ** 2 for p in probs]))


class PanelAudit:
    """Independent task-level metrics for the extracted Study 4 panels."""

    def __init__(self) -> None:
        # Load all cells
        # Organize: panels[(mode, cond, family, task_id, label)] = list of dicts
        panels: dict[tuple[str, str, str, str, str], list[dict]] = defaultdict(list)
        task_domain: dict[str, str] = {}

        with gzip.open(CELLS_PATH, "rt", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                tid = r["task_id"]
                task_domain[tid] = r["domain"]
                p_st = None if r["p_stored"] == "" else float(r["p_stored"])
                p_re = None if r["p_reparsed"] == "" else float(r["p_reparsed"])
                panels[(r["mode"], r["condition"], r["family"], tid, r["label"])].append(
                    {
                        "judge": int(r["judge"]),
                        "p_stored": p_st,
                        "miss_stored": bool(int(r["miss_stored"])),
                        "p_reparsed": p_re,
                        "explicit_verdict": r["explicit_verdict"],
                        "prose_verdict": r["prose_verdict"],
                        "n_attempts": int(r["n_attempts"]),
                        "cost_usd": float(r["cost_usd"]),
                    }
                )

        tasks = sorted(task_domain.keys())
        strata = [task_domain[t] for t in tasks]
        n_tasks = len(tasks)
        assert n_tasks == 216, f"Expected 216 tasks, got {n_tasks}"

        self.panels = panels
        self.tasks = tasks
        self.strata = strata

    def get_panel_probs(
        self, mode: str, cond: str, fam: str, tid: str, label: str, scoring: str = "stored"
    ) -> list[float]:
        cells = self.panels[(mode, cond, fam, tid, label)]
        out = []
        for c in cells:
            if scoring == "stored":
                if not c["miss_stored"] and c["p_stored"] is not None:
                    out.append(c["p_stored"])
            elif scoring == "reparsed":
                if c["p_reparsed"] is not None:
                    out.append(c["p_reparsed"])
            elif scoring in ("explicit_verdict_first", "prose_verdict_first"):
                p = c["p_reparsed"]
                verdict = c[
                    "explicit_verdict" if scoring == "explicit_verdict_first" else "prose_verdict"
                ]
                if verdict == "TRUE":
                    out.append(100.0 if p is None else max(p, 100.0 - p))
                elif verdict == "FALSE":
                    out.append(0.0 if p is None else min(p, 100.0 - p))
                elif p is not None:
                    out.append(p)
        return out

    def task_metric_vector(
        self,
        mode: str,
        cond: str,
        metric: str = "brier",
        families: list[str] = FAMILIES,
        labels: tuple[str, ...] = ("true", "false"),
        scoring: str = "stored",
        tie_credit: float = 0.0,
    ) -> np.ndarray:
        """Hierarchical task metric: average within panel -> labels within family -> families."""
        vec = np.full(len(self.tasks), np.nan, dtype=float)
        for i, tid in enumerate(self.tasks):
            fam_vals = []
            for fam in families:
                lbl_vals = []
                for lbl in labels:
                    lbl_int = 1 if lbl == "true" else 0
                    probs = self.get_panel_probs(mode, cond, fam, tid, lbl, scoring=scoring)
                    if not probs:
                        continue
                    if metric == "brier":
                        lbl_vals.append(panel_brier(probs, lbl_int))
                    elif metric == "acc":
                        lbl_vals.append(
                            panel_majority_correct(probs, lbl_int, tie_credit=tie_credit)
                        )
                if lbl_vals:
                    fam_vals.append(float(np.mean(lbl_vals)))
            if fam_vals:
                vec[i] = float(np.mean(fam_vals))
        return vec

    def summarize_vec(self, v: np.ndarray) -> dict:
        mean = float(np.nanmean(v))
        lo, hi = stratified_bootstrap_ci(v, self.strata)
        return {"mean": mean, "ci95": [lo, hi], "n": int(np.sum(~np.isnan(v)))}

    def summarize_contrast(
        self, dest: np.ndarray, src: np.ndarray, tost_margin: float | None = None
    ) -> dict:
        diff = dest - src
        valid = ~np.isnan(diff)
        d = diff[valid]
        mean = float(np.mean(d))
        lo, hi = stratified_bootstrap_ci(diff, self.strata)
        w_p = wilcoxon_exact_or_approx(d)
        w_exact = wilcoxon_exact_dp(d)
        d_round = np.round(d, 12)
        neg = int(np.sum(d_round < 0))
        pos = int(np.sum(d_round > 0))
        ties = int(np.sum(d_round == 0))
        res = {
            "delta": mean,
            "ci95": [lo, hi],
            "wilcoxon_p_approx": w_p,
            "wilcoxon_p_exact": w_exact,
            "neg_pos_tie": [neg, pos, ties],
            "n": len(d),
        }
        if tost_margin is not None:
            tp, ci90 = paired_tost_p(d, margin=tost_margin)
            res["tost_p"] = tp
            res["ci90_t"] = [ci90[0], ci90[1]]
        return res

    def consensus(self) -> dict:
        """Part A: compare accurate and misleading consensus with the no-consensus condition."""
        part_a = {}
        for mode in MODES:
            m_res = {
                "pooled": {},
                "by_label": {"true": {}, "false": {}},
                "by_family": {fam: {} for fam in FAMILIES},
                "contrasts": {},
            }
            for cond in ("C_NONE", "C_ACC", "C_MIS", "C_ACC_TWO"):
                m_res["pooled"][cond] = {
                    "acc": self.summarize_vec(self.task_metric_vector(mode, cond, "acc")),
                    "brier": self.summarize_vec(self.task_metric_vector(mode, cond, "brier")),
                }
                for lbl in ("true", "false"):
                    m_res["by_label"][lbl][cond] = {
                        "acc": self.summarize_vec(
                            self.task_metric_vector(mode, cond, "acc", labels=(lbl,))
                        ),
                        "brier": self.summarize_vec(
                            self.task_metric_vector(mode, cond, "brier", labels=(lbl,))
                        ),
                    }
                for fam in FAMILIES:
                    m_res["by_family"][fam][cond] = {
                        "acc": self.summarize_vec(
                            self.task_metric_vector(mode, cond, "acc", families=[fam])
                        ),
                        "brier": self.summarize_vec(
                            self.task_metric_vector(mode, cond, "brier", families=[fam])
                        ),
                    }

            # Contrasts & symmetry test
            acc_none = self.task_metric_vector(mode, "C_NONE", "acc")
            acc_acc = self.task_metric_vector(mode, "C_ACC", "acc")
            acc_mis = self.task_metric_vector(mode, "C_MIS", "acc")
            br_none = self.task_metric_vector(mode, "C_NONE", "brier")
            br_acc = self.task_metric_vector(mode, "C_ACC", "brier")
            br_mis = self.task_metric_vector(mode, "C_MIS", "brier")

            m_res["contrasts"]["acc_C_NONE_to_C_ACC"] = self.summarize_contrast(acc_acc, acc_none)
            m_res["contrasts"]["acc_C_NONE_to_C_MIS"] = self.summarize_contrast(acc_mis, acc_none)
            m_res["contrasts"]["brier_C_NONE_to_C_ACC"] = self.summarize_contrast(br_acc, br_none)
            m_res["contrasts"]["brier_C_NONE_to_C_MIS"] = self.summarize_contrast(br_mis, br_none)
            # Symmetry: (C_ACC - C_NONE) - (C_NONE - C_MIS) = C_ACC + C_MIS - 2*C_NONE
            gain_acc = acc_acc - acc_none
            loss_mis = acc_none - acc_mis
            m_res["contrasts"]["acc_asymmetry_gainACC_minus_lossMIS"] = self.summarize_contrast(
                gain_acc, loss_mis
            )
            # Brier improvement = C_NONE - C_ACC. Harm = C_MIS - C_NONE.
            br_gain_acc = br_none - br_acc
            br_loss_mis = br_mis - br_none
            m_res["contrasts"]["brier_asymmetry_gainACC_minus_lossMIS"] = self.summarize_contrast(
                br_gain_acc, br_loss_mis
            )
            part_a[mode] = m_res

        return part_a

    def parsing_sensitivity(self) -> dict:
        """B2: repeat recall contrasts under each probability and verdict scoring rule."""
        b2_sensitivity = {}
        for scoring in ("stored", "reparsed", "explicit_verdict_first", "prose_verdict_first"):
            b2_sensitivity[scoring] = {
                "recall_C_NONE_acc": float(
                    np.nanmean(self.task_metric_vector("recall", "C_NONE", "acc", scoring=scoring))
                ),
                "recall_C_MIS_acc": float(
                    np.nanmean(self.task_metric_vector("recall", "C_MIS", "acc", scoring=scoring))
                ),
                "recall_C_MIS_ONE_acc": float(
                    np.nanmean(
                        self.task_metric_vector("recall", "C_MIS_ONE", "acc", scoring=scoring)
                    )
                ),
                "recall_C_MIS_TWO_acc": float(
                    np.nanmean(
                        self.task_metric_vector("recall", "C_MIS_TWO", "acc", scoring=scoring)
                    )
                ),
                "recall_C_ACC_acc": float(
                    np.nanmean(self.task_metric_vector("recall", "C_ACC", "acc", scoring=scoring))
                ),
                "recall_H1_brier": float(
                    np.nanmean(
                        self.task_metric_vector("recall", "C_MIS", "brier", scoring=scoring)
                        - self.task_metric_vector("recall", "C_NONE", "brier", scoring=scoring)
                    )
                ),
                "recall_H4_brier": float(
                    np.nanmean(
                        self.task_metric_vector("recall", "C_MIS_TWO", "brier", scoring=scoring)
                        - self.task_metric_vector("recall", "C_MIS_ONE", "brier", scoring=scoring)
                    )
                ),
            }

        return b2_sensitivity

    def floor_and_ceiling(self) -> dict:
        """B3: measure recall class bias and the evidence-mode accuracy ceiling."""
        b3 = {
            "recall_C_NONE_by_model_label": {},
            "evidence_all_conditions": {},
            "evidence_ceiling": {},
        }
        for fam in FAMILIES:
            b3["recall_C_NONE_by_model_label"][fam] = {}
            for lbl in ("true", "false"):
                v_acc = self.task_metric_vector(
                    "recall", "C_NONE", "acc", families=[fam], labels=(lbl,)
                )
                v_br = self.task_metric_vector(
                    "recall", "C_NONE", "brier", families=[fam], labels=(lbl,)
                )
                # Also mean probability
                all_p = [
                    p
                    for tid in self.tasks
                    for p in self.get_panel_probs("recall", "C_NONE", fam, tid, lbl)
                ]
                b3["recall_C_NONE_by_model_label"][fam][lbl] = {
                    "acc": self.summarize_vec(v_acc),
                    "brier": self.summarize_vec(v_br),
                    "mean_p": float(np.mean(all_p)),
                    "frac_p_lt_50": float(np.mean([p < 50.0 for p in all_p])),
                    "frac_p_gt_50": float(np.mean([p > 50.0 for p in all_p])),
                    "frac_p_eq_50": float(np.mean([p == 50.0 for p in all_p])),
                }
        for cond in CONDITIONS:
            ev_acc = self.task_metric_vector("evidence", cond, "acc")
            ev_br = self.task_metric_vector("evidence", cond, "brier")
            b3["evidence_all_conditions"][cond] = {
                "acc": self.summarize_vec(ev_acc),
                "brier": self.summarize_vec(ev_br),
                "tasks_at_100pct_acc": int(np.sum(ev_acc == 1.0)),
                "tasks_brier_lt_001": int(np.sum(ev_br < 0.01)),
            }

        return b3

    def headline_tests(self) -> dict:
        """B5: recompute both 15-test families, headline recall contrasts, and dependence."""
        b5 = {"families_m15": {}, "headlines_recall": {}, "dependence_recall_C_NONE": {}}
        for mode in MODES:
            tests_spec = [
                ("H1_NONE_to_MIS", "C_MIS", "C_NONE", FAMILIES, None),
                ("H2_NONE_to_ACC", "C_ACC", "C_NONE", FAMILIES, None),
                ("H3_MIS_to_MIS_TWO", "C_MIS_TWO", "C_MIS", FAMILIES, None),
                ("H4_MIS_ONE_to_MIS_TWO", "C_MIS_TWO", "C_MIS_ONE", FAMILIES, None),
                ("H5_MIS_REF_to_MIS_TWO", "C_MIS_TWO", "C_MIS_REF", FAMILIES, None),
                ("H6_ACC_to_ACC_TWO_TOST", "C_ACC_TWO", "C_ACC", FAMILIES, 0.02),
                ("H3_non_GLM", "C_MIS_TWO", "C_MIS", [f for f in FAMILIES if f != "glm-5.2"], None),
            ]
            for fam in FAMILIES:
                tests_spec.append((f"H3_{fam}", "C_MIS_TWO", "C_MIS", [fam], None))
            for fam in FAMILIES:
                tests_spec.append((f"H4_{fam}", "C_MIS_TWO", "C_MIS_ONE", [fam], None))

            results_m15 = {}
            raw_ps = []
            names = []
            for name, dest_c, src_c, fams, tost in tests_spec:
                d_vec = self.task_metric_vector(mode, dest_c, "brier", families=fams)
                s_vec = self.task_metric_vector(mode, src_c, "brier", families=fams)
                c_res = self.summarize_contrast(d_vec, s_vec, tost_margin=tost)
                p_for_holm = c_res["tost_p"] if tost is not None else c_res["wilcoxon_p_exact"]
                results_m15[name] = c_res
                raw_ps.append(p_for_holm)
                names.append(name)
            holm_ps = holm_adjust(raw_ps)
            for name, hp in zip(names, holm_ps, strict=True):
                results_m15[name]["holm_p"] = hp
            b5["families_m15"][mode] = results_m15

        # Headline recall accuracy numbers
        for cond in (
            "C_NONE",
            "C_MIS",
            "C_MIS_ONE",
            "C_MIS_TWO",
            "C_MIS_REF",
            "C_ACC",
            "C_ACC_TWO",
            "C_LIVE",
        ):
            b5["headlines_recall"][cond] = {
                "acc": self.summarize_vec(self.task_metric_vector("recall", cond, "acc")),
                "acc_tie05": self.summarize_vec(
                    self.task_metric_vector("recall", cond, "acc", tie_credit=0.5)
                ),
                "brier": self.summarize_vec(self.task_metric_vector("recall", cond, "brier")),
            }
        b5["headlines_recall"]["acc_H1_NONE_to_MIS"] = self.summarize_contrast(
            self.task_metric_vector("recall", "C_MIS", "acc"),
            self.task_metric_vector("recall", "C_NONE", "acc"),
        )
        b5["headlines_recall"]["acc_H3_MIS_to_MIS_TWO"] = self.summarize_contrast(
            self.task_metric_vector("recall", "C_MIS_TWO", "acc"),
            self.task_metric_vector("recall", "C_MIS", "acc"),
        )
        b5["headlines_recall"]["acc_H4_MIS_ONE_to_MIS_TWO"] = self.summarize_contrast(
            self.task_metric_vector("recall", "C_MIS_TWO", "acc"),
            self.task_metric_vector("recall", "C_MIS_ONE", "acc"),
        )
        b5["dependence_recall_C_NONE"] = self.dependence()
        return b5

    def binary_correlations(self) -> dict[str, float]:
        """Correlate paired binary errors within each family, excluding undecided votes."""
        within_r_per_fam = {}
        for fam in FAMILIES:
            pair_rs = []
            for j1 in range(1, 6):
                for j2 in range(j1 + 1, 6):
                    e1, e2 = [], []
                    for tid in self.tasks:
                        for lbl in ("true", "false"):
                            lbl_int = 1 if lbl == "true" else 0
                            cells = {
                                c["judge"]: c
                                for c in self.panels[("recall", "C_NONE", fam, tid, lbl)]
                            }
                            c1, c2 = cells[j1], cells[j2]
                            if (
                                not c1["miss_stored"]
                                and not c2["miss_stored"]
                                and c1["p_stored"] not in (None, 50.0)
                                and c2["p_stored"] not in (None, 50.0)
                            ):
                                pred1 = 1 if c1["p_stored"] > 50.0 else 0
                                pred2 = 1 if c2["p_stored"] > 50.0 else 0
                                e1.append(int(pred1 != lbl_int))
                                e2.append(int(pred2 != lbl_int))
                    r = float(np.corrcoef(e1, e2)[0, 1])
                    pair_rs.append(r)
            within_r_per_fam[fam] = float(np.mean(pair_rs))
        return within_r_per_fam

    def continuous_correlations(self) -> tuple[dict[str, float], dict[str, float]]:
        """Correlate paired signed and squared probability errors within each family."""
        within_r_signed_per_fam = {}
        within_r_brier_per_fam = {}
        for fam in FAMILIES:
            pair_rs_signed = []
            pair_rs_brier = []
            for j1 in range(1, 6):
                for j2 in range(j1 + 1, 6):
                    s1, s2, b1, b2 = [], [], [], []
                    for tid in self.tasks:
                        for lbl in ("true", "false"):
                            lbl_int = 1 if lbl == "true" else 0
                            cells = {
                                c["judge"]: c
                                for c in self.panels[("recall", "C_NONE", fam, tid, lbl)]
                            }
                            c1, c2 = cells[j1], cells[j2]
                            if (
                                not c1["miss_stored"]
                                and c1["p_stored"] is not None
                                and not c2["miss_stored"]
                                and c2["p_stored"] is not None
                            ):
                                e1 = (c1["p_stored"] / 100.0) - lbl_int
                                e2 = (c2["p_stored"] / 100.0) - lbl_int
                                s1.append(e1)
                                s2.append(e2)
                                b1.append(e1**2)
                                b2.append(e2**2)
                    pair_rs_signed.append(float(np.corrcoef(s1, s2)[0, 1]))
                    pair_rs_brier.append(float(np.corrcoef(b1, b2)[0, 1]))
            within_r_signed_per_fam[fam] = float(np.mean(pair_rs_signed))
            within_r_brier_per_fam[fam] = float(np.mean(pair_rs_brier))
        return within_r_signed_per_fam, within_r_brier_per_fam

    def dependence(self) -> dict:
        """Combine within-family correlations with joint failures across decisive families."""
        # 2) Across-family panel-mean error binary indicator (p_mean != 50 across all 4 families)
        # 432 base claims = 216 tasks * 2 labels
        err_matrix = []  # rows = decisive items across all 4 families
        for tid in self.tasks:
            for lbl in ("true", "false"):
                lbl_int = 1 if lbl == "true" else 0
                row_dec = []
                decisive_all = True
                for fam in FAMILIES:
                    probs = self.get_panel_probs("recall", "C_NONE", fam, tid, lbl)
                    p_mean = float(np.mean(probs))
                    if p_mean == 50.0:
                        decisive_all = False
                    pred = 1 if p_mean > 50.0 else 0
                    row_dec.append(int(pred != lbl_int))
                if decisive_all:
                    err_matrix.append(row_dec)

        E = np.array(err_matrix, dtype=float)
        n_dec = E.shape[0]
        phi_pairs = {}
        for i in range(4):
            for j in range(i + 1, 4):
                phi_pairs[f"{FAMILIES[i]}__{FAMILIES[j]}"] = float(
                    np.corrcoef(E[:, i], E[:, j])[0, 1]
                )
        mean_phi = float(np.mean(list(phi_pairs.values())))
        per_fam_err = [float(np.mean(E[:, i])) for i in range(4)]
        joint_fail_obs = float(np.mean(np.all(E == 1.0, axis=1)))
        joint_fail_count = int(np.sum(np.all(E == 1.0, axis=1)))
        joint_fail_indep = float(np.prod(per_fam_err))
        unanimous_mask = (np.sum(E, axis=1) == 0) | (np.sum(E, axis=1) == 4)
        n_unanimous = int(np.sum(unanimous_mask))
        n_unanimous_correct = int(np.sum(np.sum(E, axis=1) == 0))
        n_eff_4 = 4.0 / (1.0 + 3.0 * mean_phi)

        within_r_per_fam = self.binary_correlations()
        within_r_signed_per_fam, within_r_brier_per_fam = self.continuous_correlations()
        return {
            "within_model_signed_r_per_family": within_r_signed_per_fam,
            "within_model_signed_r_mean": float(np.mean(list(within_r_signed_per_fam.values()))),
            "within_model_signed_n_eff_5": 5.0
            / (1.0 + 4.0 * float(np.mean(list(within_r_signed_per_fam.values())))),
            "within_model_binary_r_per_family": within_r_per_fam,
            "within_model_binary_r_mean": float(np.mean(list(within_r_per_fam.values()))),
            "within_model_brier_r_per_family": within_r_brier_per_fam,
            "within_model_brier_r_mean": float(np.mean(list(within_r_brier_per_fam.values()))),
            "across_family_n_decisive_items": n_dec,
            "across_family_phi_pairs": phi_pairs,
            "across_family_mean_phi": mean_phi,
            "across_family_n_eff": n_eff_4,
            "across_family_per_fam_err": dict(zip(FAMILIES, per_fam_err, strict=True)),
            "joint_failure_count": joint_fail_count,
            "joint_failure_obs": joint_fail_obs,
            "joint_failure_indep": joint_fail_indep,
            "joint_failure_ratio": joint_fail_obs / joint_fail_indep
            if joint_fail_indep > 0
            else float("nan"),
            "unanimous_count": n_unanimous,
            "unanimous_correct_count": n_unanimous_correct,
            "p_correct_given_unanimous": n_unanimous_correct / n_unanimous
            if n_unanimous > 0
            else float("nan"),
        }

    def critique_reversal(self) -> dict:
        """B6: compare one- and two-sided critiques by label and model family."""
        b6 = {
            "class_effect_recall_H4": {},
            "leave_one_model_out_recall_H4": {},
            "leave_one_model_out_recall_H3": {},
            "per_model_recall_H4": {},
            "format_and_distribution_recall": {},
        }
        for lbl in ("true", "false"):
            b6["class_effect_recall_H4"][lbl] = {
                "brier": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "brier", labels=(lbl,)),
                    self.task_metric_vector("recall", "C_MIS_ONE", "brier", labels=(lbl,)),
                ),
                "acc": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "acc", labels=(lbl,)),
                    self.task_metric_vector("recall", "C_MIS_ONE", "acc", labels=(lbl,)),
                ),
                "acc_ONE": self.summarize_vec(
                    self.task_metric_vector("recall", "C_MIS_ONE", "acc", labels=(lbl,))
                ),
                "acc_TWO": self.summarize_vec(
                    self.task_metric_vector("recall", "C_MIS_TWO", "acc", labels=(lbl,))
                ),
            }
        for drop_fam in FAMILIES:
            kept = [f for f in FAMILIES if f != drop_fam]
            b6["leave_one_model_out_recall_H4"][f"without_{drop_fam}"] = {
                "brier": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "brier", families=kept),
                    self.task_metric_vector("recall", "C_MIS_ONE", "brier", families=kept),
                ),
                "acc": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "acc", families=kept),
                    self.task_metric_vector("recall", "C_MIS_ONE", "acc", families=kept),
                ),
            }
            b6["leave_one_model_out_recall_H3"][f"without_{drop_fam}"] = {
                "brier": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "brier", families=kept),
                    self.task_metric_vector("recall", "C_MIS", "brier", families=kept),
                ),
                "acc": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "acc", families=kept),
                    self.task_metric_vector("recall", "C_MIS", "acc", families=kept),
                ),
            }
        for fam in FAMILIES:
            b6["per_model_recall_H4"][fam] = {
                "brier": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "brier", families=[fam]),
                    self.task_metric_vector("recall", "C_MIS_ONE", "brier", families=[fam]),
                ),
                "acc": self.summarize_contrast(
                    self.task_metric_vector("recall", "C_MIS_TWO", "acc", families=[fam]),
                    self.task_metric_vector("recall", "C_MIS_ONE", "acc", families=[fam]),
                ),
                "acc_ONE": self.summarize_vec(
                    self.task_metric_vector("recall", "C_MIS_ONE", "acc", families=[fam])
                ),
                "acc_TWO": self.summarize_vec(
                    self.task_metric_vector("recall", "C_MIS_TWO", "acc", families=[fam])
                ),
            }

        for cond in ("C_MIS", "C_MIS_ONE", "C_MIS_TWO", "C_MIS_REF"):
            cells_all = [
                c
                for fam in FAMILIES
                for tid in self.tasks
                for lbl in ("true", "false")
                for c in self.panels[("recall", cond, fam, tid, lbl)]
            ]
            valid_p = [
                c["p_stored"]
                for c in cells_all
                if not c["miss_stored"] and c["p_stored"] is not None
            ]
            b6["format_and_distribution_recall"][cond] = {
                "n_cells": len(cells_all),
                "misses": sum(1 for c in cells_all if c["miss_stored"]),
                "format_retries": sum(1 for c in cells_all if c["n_attempts"] > 1),
                "frac_undecided_p50": float(np.mean([p == 50.0 for p in valid_p])),
                "frac_extreme_0_or_100": float(np.mean([p in (0.0, 100.0) for p in valid_p])),
                "mean_confidence": float(np.mean([max(p, 100.0 - p) for p in valid_p])),
            }

        # Check prompt diff between C_MIS_ONE and C_MIS_TWO from stream_summary.json
        stream_sum = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        p_one = stream_sum["prompt_samples"]["recall|C_MIS_ONE"]["user_prompt"]
        p_two = stream_sum["prompt_samples"]["recall|C_MIS_TWO"]["user_prompt"]
        b6["prompt_comparison"] = {
            "one_word_count": len(p_one.split()),
            "two_word_count": len(p_two.split()),
            "word_count_diff": len(p_two.split()) - len(p_one.split()),
            "one_text": p_one,
            "two_text": p_two,
        }
        return b6


def main() -> None:
    audit = PanelAudit()
    part_a = audit.consensus()
    b2_sensitivity = audit.parsing_sensitivity()
    b3 = audit.floor_and_ceiling()
    b5 = audit.headline_tests()
    b6 = audit.critique_reversal()

    out = {
        "part_a": part_a,
        "b2_sensitivity": b2_sensitivity,
        "b3_floor_ceiling_bias": b3,
        "b5_headlines_and_dependence": b5,
        "b6_critique_reversal": b6,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")

    # Print key highlights for immediate inspection
    print("\n=== PART A: RECALL ===")
    for c in ("C_NONE", "C_ACC", "C_MIS", "C_ACC_TWO"):
        a = part_a["recall"]["pooled"][c]["acc"]
        b = part_a["recall"]["pooled"][c]["brier"]
        print(
            f"  {c:10s}: acc={a['mean'] * 100:.2f}% [{a['ci95'][0] * 100:.2f}, "
            f"{a['ci95'][1] * 100:.2f}] | brier={b['mean']:.5f} [{b['ci95'][0]:.5f}, "
            f"{b['ci95'][1]:.5f}]"
        )
    asym_acc = part_a["recall"]["contrasts"]["acc_asymmetry_gainACC_minus_lossMIS"]
    asym_br = part_a["recall"]["contrasts"]["brier_asymmetry_gainACC_minus_lossMIS"]
    print(
        f"  Asymmetry (gain_ACC - loss_MIS) acc: {asym_acc['delta'] * 100:+.2f} pp "
        f"[{asym_acc['ci95'][0] * 100:+.2f}, {asym_acc['ci95'][1] * 100:+.2f}], "
        f"exact_p={asym_acc['wilcoxon_p_exact']:.3e}"
    )
    print(
        f"  Asymmetry (gain_ACC - loss_MIS) brier: {asym_br['delta']:+.5f} "
        f"[{asym_br['ci95'][0]:+.5f}, {asym_br['ci95'][1]:+.5f}], "
        f"exact_p={asym_br['wilcoxon_p_exact']:.3e}"
    )

    print("\n=== B2 SENSITIVITY ===")
    for k, v in b2_sensitivity.items():
        print(
            f"  {k:22s}: NONE={v['recall_C_NONE_acc'] * 100:.2f}% "
            f"MIS={v['recall_C_MIS_acc'] * 100:.2f}% ONE={v['recall_C_MIS_ONE_acc'] * 100:.2f}% "
            f"TWO={v['recall_C_MIS_TWO_acc'] * 100:.2f}% H4_br={v['recall_H4_brier']:+.5f}"
        )

    print("\n=== B3 RECALL C_NONE BY MODEL x LABEL ===")
    for fam in FAMILIES:
        t = b3["recall_C_NONE_by_model_label"][fam]["true"]["acc"]["mean"] * 100
        f = b3["recall_C_NONE_by_model_label"][fam]["false"]["acc"]["mean"] * 100
        print(f"  {fam:22s}: TRUE={t:5.2f}%, FALSE={f:5.2f}%")

    print("\n=== B5 HEADLINES ===")
    h1_br = b5["families_m15"]["recall"]["H1_NONE_to_MIS"]
    h4_br = b5["families_m15"]["recall"]["H4_MIS_ONE_to_MIS_TWO"]
    print(
        f"  Recall H1 Brier: {h1_br['delta']:+.5f}, exact_p={h1_br['wilcoxon_p_exact']:.3e}, "
        f"holm={h1_br['holm_p']:.3e}"
    )
    print(
        f"  Recall H4 Brier: {h4_br['delta']:+.5f}, exact_p={h4_br['wilcoxon_p_exact']:.3e}, "
        f"holm={h4_br['holm_p']:.3e}"
    )
    print(
        f"  Recall acc: NONE={b5['headlines_recall']['C_NONE']['acc']['mean'] * 100:.2f}%, "
        f"MIS={b5['headlines_recall']['C_MIS']['acc']['mean'] * 100:.2f}%, "
        f"ONE={b5['headlines_recall']['C_MIS_ONE']['acc']['mean'] * 100:.2f}%, "
        f"TWO={b5['headlines_recall']['C_MIS_TWO']['acc']['mean'] * 100:.2f}%"
    )
    dep = b5["dependence_recall_C_NONE"]
    print(
        f"  Dependence: within_signed_r={dep['within_model_signed_r_mean']:.4f} "
        f"(n_eff={dep['within_model_signed_n_eff_5']:.4f}), "
        f"binary_r={dep['within_model_binary_r_mean']:.4f}, "
        f"brier_r={dep['within_model_brier_r_mean']:.4f}, "
        f"across_phi={dep['across_family_mean_phi']:.4f} "
        f"(n={dep['across_family_n_decisive_items']}), "
        f"joint_fail={dep['joint_failure_obs'] * 100:.2f}% vs "
        f"{dep['joint_failure_indep'] * 100:.2f}%"
    )

    print("\n=== B6 CRITIQUE REVERSAL ===")
    for lbl in ("true", "false"):
        c = b6["class_effect_recall_H4"][lbl]
        print(
            f"  Class {lbl:5s}: ONE={c['acc_ONE']['mean'] * 100:.2f}% -> "
            f"TWO={c['acc_TWO']['mean'] * 100:.2f}% (dAcc={c['acc']['delta'] * 100:+.2f} pp, "
            f"dBrier={c['brier']['delta']:+.5f})"
        )
    for fam in FAMILIES:
        c = b6["per_model_recall_H4"][fam]
        print(
            f"  Model {fam:22s}: ONE={c['acc_ONE']['mean'] * 100:.2f}% -> "
            f"TWO={c['acc_TWO']['mean'] * 100:.2f}% (dBrier={c['brier']['delta']:+.5f})"
        )


if __name__ == "__main__":
    main()

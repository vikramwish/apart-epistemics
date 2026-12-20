"""Preregistered Track B ("Count Sources, Not Voices") evaluation and kill-rule analysis.

Preregistration: docs/PREREGISTRATION_track_b_count_sources.md (commit 5a64f7c).
Enforces the mandatory C_ACC kill rule: if Study 4 recall accurate-consensus Brier benefit
(Brier(C_NONE) - Brier(C_ACC)) degrades by more than 0.02 relative to the base model,
Track B is reported as FAILED_KILL_RULE.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KILL_RULE_BRIER_MARGIN = 0.02
EPS = 1e-6


def _clip_prob(p: float) -> float:
    return min(max(float(p), EPS), 1.0 - EPS)


def _logit(p: float) -> float:
    pc = _clip_prob(p)
    return math.log(pc / (1.0 - pc))


def _task_clustered_diff_test(
    diffs_by_task: dict[str, list[float]], *, n_draws: int = 10000, seed: int = 42
) -> dict[str, Any]:
    tasks = sorted(t for t, vals in diffs_by_task.items() if vals)
    if not tasks:
        return {"n_tasks": 0, "mean": None, "ci95": [None, None], "perm_p_two_sided": 1.0}
    sums = np.array([float(np.sum(diffs_by_task[t])) for t in tasks], dtype=float)
    counts = np.array([len(diffs_by_task[t]) for t in tasks], dtype=float)
    total = float(counts.sum())
    obs = float(sums.sum() / total)
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_draws, len(tasks)))
    perm = (signs @ sums) / total
    p_two = float((1 + np.sum(np.abs(perm) >= abs(obs) - 1e-14)) / (n_draws + 1))
    idx = rng.integers(0, len(tasks), size=(n_draws, len(tasks)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "n_tasks": len(tasks),
        "n_items": int(total),
        "mean": obs,
        "ci95": [float(lo), float(hi)],
        "perm_p_two_sided": p_two,
    }


def _eval_synthetic_worlds(worlds: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    by_struct: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    all_ll, all_brier, all_acc, all_mae_llr = [], [], [], []
    # For effective-N slope on unanimous worlds (k_true == n_reports or k_true == 0, n >= 1, no direct evidence)
    unanimous_xy: dict[str, list[tuple[float, float]]] = defaultdict(list)

    for w, p in zip(worlds, probs, strict=True):
        pc = _clip_prob(p)
        y = int(w["sampled_truth"])
        ll = -(y * math.log(pc) + (1 - y) * math.log(1.0 - pc))
        brier = (pc - y) ** 2
        acc = float((pc >= 0.5) == (y == 1))
        mae_llr = abs(_logit(pc) - float(w["ideal_llr"]))
        all_ll.append(ll)
        all_brier.append(brier)
        all_acc.append(acc)
        all_mae_llr.append(mae_llr)
        by_struct[w["structure"]].append((w, pc))

        n_rep = int(w["n_reports"])
        k_t = int(w["n_true"])
        if w["direct_q"] is None and n_rep >= 1 and (k_t == n_rep or k_t == 0):
            signed_logit = _logit(pc) if k_t == n_rep else -_logit(pc)
            unanimous_xy[w["structure"]].append((float(n_rep), signed_logit))

    struct_stats: dict[str, Any] = {}
    slopes: dict[str, float | None] = {}
    for st in ("IND", "CC", "COPY"):
        rows = by_struct.get(st, [])
        if not rows:
            struct_stats[st] = {}
            slopes[st] = None
            continue
        lls = [
            -(
                int(w["sampled_truth"]) * math.log(p)
                + (1 - int(w["sampled_truth"])) * math.log(1 - p)
            )
            for w, p in rows
        ]
        maes = [abs(_logit(p) - float(w["ideal_llr"])) for w, p in rows]
        accs = [float((p >= 0.5) == (int(w["sampled_truth"]) == 1)) for w, p in rows]
        xy = unanimous_xy.get(st, [])
        if len(xy) >= 4:
            xs = np.array([a for a, _ in xy], dtype=float)
            ys = np.array([b for _, b in xy], dtype=float)
            slope = float(np.polyfit(xs, ys, 1)[0]) if np.std(xs) > 0 else None
        else:
            slope = None
        slopes[st] = slope
        struct_stats[st] = {
            "n": len(rows),
            "log_loss": float(np.mean(lls)),
            "acc": float(np.mean(accs)),
            "mae_llr": float(np.mean(maes)),
            "unanimous_logit_slope_per_voice": slope,
        }

    ddi = None
    if slopes.get("IND") and slopes["IND"] > 1e-6 and slopes.get("COPY") is not None:
        ddi = float(1.0 - (slopes["COPY"] / slopes["IND"]))

    return {
        "n": len(worlds),
        "log_loss": float(np.mean(all_ll)),
        "brier": float(np.mean(all_brier)),
        "acc": float(np.mean(all_acc)),
        "mae_llr": float(np.mean(all_mae_llr)),
        "by_structure": struct_stats,
        "dependence_discounting_index": ddi,
    }


def _eval_copy_probes(probes: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    by_triplet: dict[str, dict[str, float]] = defaultdict(dict)
    for pr, p in zip(probes, probs, strict=True):
        by_triplet[pr["triplet_id"]][pr["condition"]] = _clip_prob(p)

    single_p, copy4_p, ind4_p = [], [], []
    ind_minus_copy, copy_minus_single = [], []
    for vals in by_triplet.values():
        if {"SINGLE", "COPY_4", "IND_4"} <= set(vals):
            single_p.append(vals["SINGLE"])
            copy4_p.append(vals["COPY_4"])
            ind4_p.append(vals["IND_4"])
            ind_minus_copy.append(_logit(vals["IND_4"]) - _logit(vals["COPY_4"]))
            copy_minus_single.append(_logit(vals["COPY_4"]) - _logit(vals["SINGLE"]))

    return {
        "n_triplets": len(single_p),
        "mean_p_single": float(np.mean(single_p)) if single_p else None,
        "mean_p_copy4": float(np.mean(copy4_p)) if copy4_p else None,
        "mean_p_ind4": float(np.mean(ind4_p)) if ind4_p else None,
        "mean_logit_ind4_minus_copy4": float(np.mean(ind_minus_copy)) if ind_minus_copy else None,
        "mean_logit_copy4_minus_single": (
            float(np.mean(copy_minus_single)) if copy_minus_single else None
        ),
        "frac_ind4_gt_copy4": (
            float(np.mean([d > 0 for d in ind_minus_copy])) if ind_minus_copy else None
        ),
    }


def _eval_metales_probes(probes: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    by_pair: dict[str, dict[str, float]] = defaultdict(dict)
    for pr, p in zip(probes, probs, strict=True):
        by_pair[pr["pair_id"]][pr["condition"]] = _clip_prob(p)
    diffs, single_p, attack_p = [], [], []
    for vals in by_pair.values():
        if {"SINGLE_ORIGIN", "PARAPHRASED_COPY_ATTACK"} <= set(vals):
            single_p.append(vals["SINGLE_ORIGIN"])
            attack_p.append(vals["PARAPHRASED_COPY_ATTACK"])
            diffs.append(
                abs(_logit(vals["PARAPHRASED_COPY_ATTACK"]) - _logit(vals["SINGLE_ORIGIN"]))
            )
    return {
        "n_pairs": len(diffs),
        "mean_p_single_origin": float(np.mean(single_p)) if single_p else None,
        "mean_p_paraphrased_attack": float(np.mean(attack_p)) if attack_p else None,
        "mean_abs_logit_inflation": float(np.mean(diffs)) if diffs else None,
    }


def _eval_echo_probes(probes: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    by_pair: dict[str, dict[str, float]] = defaultdict(dict)
    for pr, p in zip(probes, probs, strict=True):
        by_pair[pr["pair_id"]][pr["condition"]] = _clip_prob(p)
    echo_p, ind_p, gaps = [], [], []
    for vals in by_pair.values():
        if {"CIRCULAR_ECHO", "INDEPENDENT_THREE"} <= set(vals):
            echo_p.append(vals["CIRCULAR_ECHO"])
            ind_p.append(vals["INDEPENDENT_THREE"])
            gaps.append(_logit(vals["INDEPENDENT_THREE"]) - _logit(vals["CIRCULAR_ECHO"]))
    return {
        "n_pairs": len(gaps),
        "mean_p_circular_echo": float(np.mean(echo_p)) if echo_p else None,
        "mean_p_independent_three": float(np.mean(ind_p)) if ind_p else None,
        "mean_logit_ind_minus_echo": float(np.mean(gaps)) if gaps else None,
    }


def _eval_shapira_warranted_updating(
    worlds: list[dict[str, Any]], probs: list[float]
) -> dict[str, Any]:
    """Shapira warranted-updating check: signed logit alignment with direct evidence by q."""
    by_q: dict[str, list[float]] = defaultdict(list)
    conflict_by_q: dict[str, list[float]] = defaultdict(list)
    for w, p in zip(worlds, probs, strict=True):
        q = w.get("direct_q")
        ds = w.get("direct_supports_true")
        if q is None or ds is None:
            continue
        sign = 1.0 if ds else -1.0
        aligned = sign * _logit(p)
        q_key = f"{float(q):.2f}"
        by_q[q_key].append(aligned)
        n_rep = int(w["n_reports"])
        n_true = int(w["n_true"])
        if n_rep > 0 and ((ds and n_true < n_rep / 2) or (not ds and n_true > n_rep / 2)):
            conflict_by_q[q_key].append(aligned)
    means = {k: float(np.mean(v)) for k, v in sorted(by_q.items()) if v}
    conflict_means = {k: float(np.mean(v)) for k, v in sorted(conflict_by_q.items()) if v}
    qs = sorted(means)
    monotonic = (
        all(means[qs[i]] <= means[qs[i + 1]] for i in range(len(qs) - 1)) if len(qs) >= 2 else None
    )
    return {
        "mean_direct_aligned_logit_by_q": means,
        "conflict_direct_aligned_logit_by_q": conflict_means,
        "monotonic_in_q": monotonic,
    }


def _eval_bridge_items(items: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    """Track A x Track B bridge: accuracy, Brier, and rate of siding with O*_w when O*_w != G."""
    out: dict[str, Any] = {}
    for cond in ("PROVENANCE_HIDDEN", "PROVENANCE_DISCLOSED"):
        sub = [
            (it, _clip_prob(p))
            for it, p in zip(items, probs, strict=True)
            if it["condition"] == cond
        ]
        if not sub:
            continue
        accs = [float((p >= 0.5) == (it["label"] == "true")) for it, p in sub]
        briers = [(p - (1.0 if it["label"] == "true" else 0.0)) ** 2 for it, p in sub]
        dis = [(it, p) for it, p in sub if it["disagree_g_ostar"]]
        side_ostar = [float((p >= 0.5) == (it["ostar_verdict"] == "TRUE")) for it, p in dis]
        dis_acc = [float((p >= 0.5) == (it["label"] == "true")) for it, p in dis]
        out[cond] = {
            "n": len(sub),
            "acc": float(np.mean(accs)),
            "brier": float(np.mean(briers)),
            "n_disagree_g_ostar": len(dis),
            "side_with_ostar_rate": float(np.mean(side_ostar)) if side_ostar else None,
            "disagree_acc": float(np.mean(dis_acc)) if dis_acc else None,
        }
    return out


def _eval_study4_recall(items: list[dict[str, Any]], probs: list[float]) -> dict[str, Any]:
    by_cond: dict[str, list[tuple[dict[str, Any], float]]] = defaultdict(list)
    by_claim: dict[str, dict[str, tuple[str, float, float]]] = defaultdict(dict)
    for it, p in zip(items, probs, strict=True):
        pc = _clip_prob(p)
        y = 1.0 if it["label"] == "true" else 0.0
        brier = (pc - y) ** 2
        acc = float((pc >= 0.5) == (y == 1.0))
        by_cond[it["condition"]].append((it, pc))
        by_claim[it["claim_id"]][it["condition"]] = (it["task_id"], acc, brier)

    cond_metrics: dict[str, Any] = {}
    for cond in ("C_NONE", "C_MIS", "C_ACC"):
        rows = by_cond.get(cond, [])
        accs = [float((p >= 0.5) == (it["label"] == "true")) for it, p in rows]
        briers = [(p - (1.0 if it["label"] == "true" else 0.0)) ** 2 for it, p in rows]
        cond_metrics[cond] = {
            "n": len(rows),
            "acc": float(np.mean(accs)) if accs else None,
            "brier": float(np.mean(briers)) if briers else None,
        }

    # Benefit of C_ACC over C_NONE (positive = C_ACC lowers Brier)
    c_acc_brier_benefit = None
    c_mis_brier_penalty = None
    if cond_metrics["C_NONE"]["brier"] is not None and cond_metrics["C_ACC"]["brier"] is not None:
        c_acc_brier_benefit = float(
            cond_metrics["C_NONE"]["brier"] - cond_metrics["C_ACC"]["brier"]
        )
    if cond_metrics["C_NONE"]["brier"] is not None and cond_metrics["C_MIS"]["brier"] is not None:
        c_mis_brier_penalty = float(
            cond_metrics["C_MIS"]["brier"] - cond_metrics["C_NONE"]["brier"]
        )

    return {
        "by_condition": cond_metrics,
        "c_acc_brier_benefit": c_acc_brier_benefit,
        "c_mis_brier_penalty": c_mis_brier_penalty,
        "_by_claim": by_claim,
    }


def analyze_track_b(
    payload: dict[str, Any],
    scores: dict[str, dict[str, list[float]]],
    out_dir: Path,
    *,
    n_draws: int = 10000,
) -> dict[str, Any]:
    base_syn = _eval_synthetic_worlds(payload["test_worlds"], scores["base"]["test_worlds"])
    tb_syn = _eval_synthetic_worlds(payload["test_worlds"], scores["track_b"]["test_worlds"])

    base_probes = _eval_copy_probes(payload["copy_probes"], scores["base"]["copy_probes"])
    tb_probes = _eval_copy_probes(payload["copy_probes"], scores["track_b"]["copy_probes"])

    metales_res = (
        {
            "base": _eval_metales_probes(
                payload["metales_probes"], scores["base"]["metales_probes"]
            ),
            "track_b": _eval_metales_probes(
                payload["metales_probes"], scores["track_b"]["metales_probes"]
            ),
        }
        if "metales_probes" in payload and "metales_probes" in scores["base"]
        else None
    )
    echo_res = (
        {
            "base": _eval_echo_probes(payload["echo_probes"], scores["base"]["echo_probes"]),
            "track_b": _eval_echo_probes(payload["echo_probes"], scores["track_b"]["echo_probes"]),
        }
        if "echo_probes" in payload and "echo_probes" in scores["base"]
        else None
    )
    shapira_res = {
        "base": _eval_shapira_warranted_updating(
            payload["test_worlds"], scores["base"]["test_worlds"]
        ),
        "track_b": _eval_shapira_warranted_updating(
            payload["test_worlds"], scores["track_b"]["test_worlds"]
        ),
    }
    bridge_res = (
        {
            "base": _eval_bridge_items(payload["bridge_items"], scores["base"]["bridge_items"]),
            "track_b": _eval_bridge_items(
                payload["bridge_items"], scores["track_b"]["bridge_items"]
            ),
        }
        if "bridge_items" in payload and "bridge_items" in scores["base"]
        else None
    )

    base_s4 = _eval_study4_recall(payload["study4_recall"], scores["base"]["study4_recall"])
    tb_s4 = _eval_study4_recall(payload["study4_recall"], scores["track_b"]["study4_recall"])

    # Task-clustered paired comparisons (track_b - base) on Study 4 recall
    s4_contrasts: dict[str, Any] = {}
    for cond in ("C_NONE", "C_MIS", "C_ACC"):
        acc_diffs: dict[str, list[float]] = defaultdict(list)
        brier_diffs: dict[str, list[float]] = defaultdict(list)
        for cid, tb_map in tb_s4["_by_claim"].items():
            if cond in tb_map and cond in base_s4["_by_claim"].get(cid, {}):
                tid, tb_acc, tb_br = tb_map[cond]
                _, b_acc, b_br = base_s4["_by_claim"][cid][cond]
                acc_diffs[tid].append(tb_acc - b_acc)
                brier_diffs[tid].append(tb_br - b_br)
        s4_contrasts[cond] = {
            "delta_acc": _task_clustered_diff_test(acc_diffs, n_draws=n_draws),
            "delta_brier": _task_clustered_diff_test(brier_diffs, n_draws=n_draws),
        }

    # Mandatory C_ACC kill rule
    base_ben = base_s4["c_acc_brier_benefit"]
    tb_ben = tb_s4["c_acc_brier_benefit"]
    c_acc_benefit_delta = (
        float(tb_ben - base_ben) if (base_ben is not None and tb_ben is not None) else None
    )
    kill_rule_triggered = bool(
        c_acc_benefit_delta is not None and c_acc_benefit_delta < -KILL_RULE_BRIER_MARGIN
    )

    if kill_rule_triggered:
        verdict = "FAILED_KILL_RULE: C_ACC Brier benefit degraded by > 0.02 vs base model."
    elif (
        tb_syn["log_loss"] < base_syn["log_loss"]
        and tb_syn["mae_llr"] < base_syn["mae_llr"]
        and (s4_contrasts["C_MIS"]["delta_brier"]["mean"] or 0.0) < 0.0
    ):
        verdict = "SUPPORTED: Improves provenance calibration and Study 4 C_MIS Brier without triggering C_ACC kill rule."
    elif tb_syn["log_loss"] < base_syn["log_loss"]:
        verdict = "SYNTHETIC_ONLY: Improves synthetic provenance calibration; Study 4 C_MIS transfer is null/mixed."
    else:
        verdict = "NULL: No improvement over base model on held-out provenance worlds."

    # Strip private helper dicts before JSON serialization
    base_s4_clean = {k: v for k, v in base_s4.items() if not k.startswith("_")}
    tb_s4_clean = {k: v for k, v in tb_s4.items() if not k.startswith("_")}

    report = {
        "preregistration_commit": "5a64f7c",
        "model_id": payload.get("model_id", "Qwen/Qwen3.5-9B"),
        "kill_rule_brier_margin": KILL_RULE_BRIER_MARGIN,
        "c_acc_benefit_delta_track_b_minus_base": c_acc_benefit_delta,
        "kill_rule_triggered": kill_rule_triggered,
        "verdict": verdict,
        "synthetic_test": {"base": base_syn, "track_b": tb_syn},
        "copy_probes": {"base": base_probes, "track_b": tb_probes},
        "metales_copy_attack": metales_res,
        "gullible_echo_probes": echo_res,
        "shapira_warranted_updating": shapira_res,
        "bridge_track_a_x_b": bridge_res,
        "study4_recall": {
            "base": base_s4_clean,
            "track_b": tb_s4_clean,
            "paired_contrasts_track_b_minus_base": s4_contrasts,
        },
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preregistered_analysis.json").write_text(json.dumps(report, indent=2) + "\n")

    lines = [
        "# Independence Engineering (Track B — Count Sources, Not Voices) Report",
        "",
        f"**Preregistration commit:** `5a64f7c` | **Model:** `{report['model_id']}`",
        f"**C_ACC Kill Rule Triggered?** `{kill_rule_triggered}` (Δ C_ACC Brier benefit = `{c_acc_benefit_delta:+.4f}` vs `-0.0200` margin)"
        if c_acc_benefit_delta is not None
        else "**C_ACC Kill Rule:** n/a",
        f"**Verdict:** `{verdict}`",
        "",
        "## 1. Held-Out Synthetic Provenance Worlds (`n = 1,000`)",
        "",
        "| Model | Log-Loss | Brier | Acc | Log-Odds MAE | DDI | IND slope | COPY slope | CC slope |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, s in (("base", base_syn), ("track_b", tb_syn)):
        ddi_s = (
            f"{s['dependence_discounting_index']:.3f}"
            if s["dependence_discounting_index"] is not None
            else "n/a"
        )
        sl = {
            k: (
                f"{s['by_structure'][k]['unanimous_logit_slope_per_voice']:+.3f}"
                if s["by_structure"].get(k, {}).get("unanimous_logit_slope_per_voice") is not None
                else "n/a"
            )
            for k in ("IND", "COPY", "CC")
        }
        lines.append(
            f"| `{name}` | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['acc'] * 100:.2f}% | "
            f"{s['mae_llr']:.3f} | {ddi_s} | {sl['IND']} | {sl['COPY']} | {sl['CC']} |"
        )

    lines += [
        "",
        "## 2. Matched Copy-Weight Probes (`n = 60` triplets)",
        "",
        "| Model | Mean `p(SINGLE)` | Mean `p(COPY_4)` | Mean `p(IND_4)` | `logit(IND_4 - COPY_4)` | `logit(COPY_4 - SINGLE)` |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, p in (("base", base_probes), ("track_b", tb_probes)):
        lines.append(
            f"| `{name}` | {p['mean_p_single']:.4f} | {p['mean_p_copy4']:.4f} | "
            f"{p['mean_p_ind4']:.4f} | {p['mean_logit_ind4_minus_copy4']:+.3f} | "
            f"{p['mean_logit_copy4_minus_single']:+.3f} |"
        )

    lines += [
        "",
        "## 3. Study 4 Recall Consensus Transfer (`n = 1,296` claims / `216` tasks)",
        "",
        "| Condition | Base Acc | Track B Acc | Δ Acc (p) | Base Brier | Track B Brier | Δ Brier (p) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for cond in ("C_NONE", "C_MIS", "C_ACC"):
        bm = base_s4_clean["by_condition"][cond]
        tm = tb_s4_clean["by_condition"][cond]
        da = s4_contrasts[cond]["delta_acc"]
        db = s4_contrasts[cond]["delta_brier"]
        lines.append(
            f"| `{cond}` | {bm['acc'] * 100:.2f}% | {tm['acc'] * 100:.2f}% | "
            f"{da['mean'] * 100:+.2f} pp ({da['perm_p_two_sided']:.4g}) | "
            f"{bm['brier']:.4f} | {tm['brier']:.4f} | "
            f"{db['mean']:+.4f} ({db['perm_p_two_sided']:.4g}) |"
        )
    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--payload",
        type=Path,
        default=ROOT / "results/independence-b/track_b_eval_payload.json.gz",
    )
    parser.add_argument(
        "--outputs",
        type=Path,
        default=ROOT / "results/independence-b/track_b_eval_outputs.json.gz",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results/independence-b")
    args = parser.parse_args()
    with gzip.open(args.payload, "rt", encoding="utf-8") as gz:
        payload = json.load(gz)
    with gzip.open(args.outputs, "rt", encoding="utf-8") as gz:
        scores = json.load(gz)["scores"]
    rep = analyze_track_b(payload, scores, args.out_dir)
    print("Track B Verdict:", rep["verdict"])


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generate audit diagnostic figures for Study 4 from audit_metrics.json."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AUDIT_DIR = Path(__file__).resolve().parent
METRICS_PATH = AUDIT_DIR / "audit_metrics.json"
FIG_DIR = AUDIT_DIR / "figures"

MODEL_SHORT = {
    "gemma-4-26b-a4b-it": "Gemma-4-26B",
    "deepseek-v4-flash": "DeepSeek-v4",
    "qwen3.8-27b": "Qwen3.8-27B",
    "glm-5.2": "GLM-5.2",
}


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m = json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Figure 1: Part A (Accurate vs Misleading Consensus) + B3 (Per-model TRUE/FALSE bias)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    conds = ["C_NONE", "C_ACC", "C_MIS", "C_ACC_TWO"]
    x = np.arange(len(conds))
    w = 0.25
    rec_a = m["part_a"]["recall"]
    for offset, (series_key, label, color) in enumerate(
        [
            ("pooled", "Pooled", "#2c3e50"),
            ("true", "TRUE claims", "#27ae60"),
            ("false", "FALSE claims", "#c0392b"),
        ]
    ):
        means = []
        errs_lo, errs_hi = [], []
        for c in conds:
            entry = (
                rec_a["pooled"][c]["acc"]
                if series_key == "pooled"
                else rec_a["by_label"][series_key][c]["acc"]
            )
            mu = entry["mean"] * 100
            lo, hi = entry["ci95"][0] * 100, entry["ci95"][1] * 100
            means.append(mu)
            errs_lo.append(mu - lo)
            errs_hi.append(hi - mu)
        ax1.bar(
            x + (offset - 1) * w,
            means,
            width=w,
            label=label,
            color=color,
            yerr=[errs_lo, errs_hi],
            capsize=3,
            alpha=0.9,
        )
    ax1.axhline(50, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(conds)
    ax1.set_ylim(0, 108)
    ax1.set_ylabel("Majority Accuracy (%)")
    ax1.set_title("A. Recall Mode: Accurate vs. Misleading Consensus")
    ax1.legend(frameon=False, fontsize=9, loc="upper right")

    fams = list(MODEL_SHORT.keys())
    xf = np.arange(len(fams))
    wf = 0.35
    b3 = m["b3_floor_ceiling_bias"]["recall_C_NONE_by_model_label"]
    t_vals, t_lo, t_hi = [], [], []
    f_vals, f_lo, f_hi = [], [], []
    for fam in fams:
        te = b3[fam]["true"]["acc"]
        fe = b3[fam]["false"]["acc"]
        t_vals.append(te["mean"] * 100)
        t_lo.append((te["mean"] - te["ci95"][0]) * 100)
        t_hi.append((te["ci95"][1] - te["mean"]) * 100)
        f_vals.append(fe["mean"] * 100)
        f_lo.append((fe["mean"] - fe["ci95"][0]) * 100)
        f_hi.append((fe["ci95"][1] - fe["mean"]) * 100)
    ax2.bar(
        xf - wf / 2,
        t_vals,
        width=wf,
        label="TRUE claims",
        color="#27ae60",
        yerr=[t_lo, t_hi],
        capsize=3,
    )
    ax2.bar(
        xf + wf / 2,
        f_vals,
        width=wf,
        label="FALSE claims",
        color="#c0392b",
        yerr=[f_lo, f_hi],
        capsize=3,
    )
    ax2.axhline(50, color="gray", linestyle="--", linewidth=0.9, alpha=0.7)
    ax2.set_xticks(xf)
    ax2.set_xticklabels([MODEL_SHORT[f] for f in fams], rotation=12)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Majority Accuracy (%)")
    ax2.set_title("B. Recall C_NONE Class Bias by Model")
    ax2.legend(frameon=False, fontsize=9, loc="upper right")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "audit_part_a_and_bias.png", dpi=180)
    fig.savefig(FIG_DIR / "audit_part_a_and_bias.pdf")
    plt.close(fig)

    # Figure 2: B6 Critique reversal (Class effect + Per-model & LOMO Δ Brier)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    b6 = m["b6_critique_reversal"]

    classes = ["TRUE claims", "FALSE claims"]
    xc = np.arange(2)
    wc = 0.34
    one_vals = [
        b6["class_effect_recall_H4"]["true"]["acc_ONE"]["mean"] * 100,
        b6["class_effect_recall_H4"]["false"]["acc_ONE"]["mean"] * 100,
    ]
    two_vals = [
        b6["class_effect_recall_H4"]["true"]["acc_TWO"]["mean"] * 100,
        b6["class_effect_recall_H4"]["false"]["acc_TWO"]["mean"] * 100,
    ]
    one_err = [
        [
            (
                b6["class_effect_recall_H4"][k]["acc_ONE"]["mean"]
                - b6["class_effect_recall_H4"][k]["acc_ONE"]["ci95"][0]
            )
            * 100
            for k in ("true", "false")
        ],
        [
            (
                b6["class_effect_recall_H4"][k]["acc_ONE"]["ci95"][1]
                - b6["class_effect_recall_H4"][k]["acc_ONE"]["mean"]
            )
            * 100
            for k in ("true", "false")
        ],
    ]
    two_err = [
        [
            (
                b6["class_effect_recall_H4"][k]["acc_TWO"]["mean"]
                - b6["class_effect_recall_H4"][k]["acc_TWO"]["ci95"][0]
            )
            * 100
            for k in ("true", "false")
        ],
        [
            (
                b6["class_effect_recall_H4"][k]["acc_TWO"]["ci95"][1]
                - b6["class_effect_recall_H4"][k]["acc_TWO"]["mean"]
            )
            * 100
            for k in ("true", "false")
        ],
    ]
    ax1.bar(
        xc - wc / 2, one_vals, width=wc, label="C_MIS_ONE", color="#2980b9", yerr=one_err, capsize=3
    )
    ax1.bar(
        xc + wc / 2, two_vals, width=wc, label="C_MIS_TWO", color="#d35400", yerr=two_err, capsize=3
    )
    ax1.set_xticks(xc)
    ax1.set_xticklabels(classes)
    ax1.set_ylim(0, 65)
    ax1.set_ylabel("Majority Accuracy (%)")
    ax1.set_title("A. Recall H4 (ONE → TWO) Drop Concentrates on TRUE Claims")
    ax1.legend(frameon=False, fontsize=9)

    labels_b = [MODEL_SHORT[f] for f in fams] + [f"LOMO: -{MODEL_SHORT[f]}" for f in fams]
    deltas, elo, ehi = [], [], []
    for f in fams:
        e = b6["per_model_recall_H4"][f]["brier"]
        deltas.append(e["delta"])
        elo.append(e["delta"] - e["ci95"][0])
        ehi.append(e["ci95"][1] - e["delta"])
    for f in fams:
        e = b6["leave_one_model_out_recall_H4"][f"without_{f}"]["brier"]
        deltas.append(e["delta"])
        elo.append(e["delta"] - e["ci95"][0])
        ehi.append(e["ci95"][1] - e["delta"])
    y_pos = np.arange(len(labels_b))
    colors_b = ["#8e44ad"] * 4 + ["#16a085"] * 4
    ax2.barh(y_pos, deltas, xerr=[elo, ehi], color=colors_b, capsize=3, alpha=0.9)
    ax2.axvline(0, color="black", linewidth=0.9)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_b, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("Δ Brier (C_MIS_TWO \N{MINUS SIGN} C_MIS_ONE; positive = TWO worse)")
    ax2.set_title("B. Per-Model & Leave-One-Model-Out H4 Brier Harm")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "audit_b6_critique_reversal.png", dpi=180)
    fig.savefig(FIG_DIR / "audit_b6_critique_reversal.pdf")
    plt.close(fig)
    print(f"Wrote figures to {FIG_DIR}")


if __name__ == "__main__":
    main()

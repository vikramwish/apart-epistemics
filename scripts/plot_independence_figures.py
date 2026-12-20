"""Generate publication figures for Independence Engineering (Track A).

Always generates Fig 1 (val lambda-frontier Pareto curve).
Generates Fig 2 (Phase 3 confirmatory H1-H4) and Fig 3 (calibration & dependence) when
results/independence-a/preregistered_analysis.json is present.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_FIG_DIR = ROOT / "results/independence-a/figures"


def _load_val_g_probs() -> dict[str, float]:
    by_cid: dict[str, list[float]] = defaultdict(list)
    with (ROOT / "results/independence-phase1/run.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("split") != "val" or r.get("model") != "deepseek-v4-flash" or r.get("miss"):
                continue
            v = r.get("verdict")
            p = (
                (1.0 if v == "TRUE" else 0.0)
                if v in ("TRUE", "FALSE")
                else (float(r["p"]) / 100.0 if r.get("p") is not None else None)
            )
            if p is not None:
                by_cid[r["claim_id"]].append(p)
    return {cid: float(np.mean(ps)) for cid, ps in by_cid.items()}


def plot_lambda_frontier() -> Path:
    OUT_FIG_DIR.mkdir(parents=True, exist_ok=True)
    g_prob = _load_val_g_probs()
    claims = {
        c["claim_id"]: c
        for c in json.loads((ROOT / "configs/independence_claims.json").read_text())
    }

    def metrics(path: Path) -> dict[str, float]:
        d = json.loads(path.read_text())
        a = d["val_metrics_overall"]
        rows, wrows = [], []
        for pr in d["val_preds"]:
            cid = pr["claim_id"]
            if cid not in g_prob or g_prob[cid] == 0.5:
                continue
            y = 1 if pr["label"] == "true" else 0
            gp = 1 if g_prob[cid] > 0.5 else 0
            op = 1 if float(pr["p_true"]) >= 0.5 else 0
            t = (int(gp != y), int(op != y), int(gp != y and op != y))
            rows.append(t)
            if claims[cid]["family"] == "wdi":
                wrows.append(t)
        eg, eo, bw = map(np.array, zip(*rows, strict=True))
        weg, weo, wbw = map(np.array, zip(*wrows, strict=True))
        return {
            "acc": a["acc"] * 100.0,
            "bs_catch": a["bs_catch"] * 100.0,
            "phi": float(np.corrcoef(eg, eo)[0, 1]),
            "both_wrong": float(np.mean(bw)) * 100.0,
            "wdi_phi": float(np.corrcoef(weg, weo)[0, 1]),
            "wdi_bw": float(np.mean(wbw)) * 100.0,
        }

    ostar_pts = [
        (0.0, metrics(ROOT / "results/independence-colab/outputs/phase2_O_uni_s42_lam0.0.json")),
        (1.0, metrics(ROOT / "results/independence-colab/sweep/sweep_Ostar_w_s42_lam1.0.json")),
        (2.0, metrics(ROOT / "results/independence-colab/outputs/phase2_Ostar_w_s42_lam2.0.json")),
        (4.0, metrics(ROOT / "results/independence-colab/sweep/sweep_Ostar_w_s42_lam4.0.json")),
        (8.0, metrics(ROOT / "results/independence-colab/sweep/sweep_Ostar_w_s42_lam8.0.json")),
    ]
    ohard_pts = [
        (2.0, metrics(ROOT / "results/independence-colab/outputs/phase2_O_hard_s42_lam2.0.json")),
        (4.0, metrics(ROOT / "results/independence-colab/sweep/sweep_O_hard_s42_lam4.0.json")),
    ]
    oplacebo = metrics(ROOT / "results/independence-colab/outputs/phase2_O_placebo_s42_lam2.0.json")
    oncl = metrics(ROOT / "results/independence-colab/outputs/phase2_Ostar_ncl_s42_lam2.0.json")

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))

    # Panel A: Blind-Spot Catch Rate vs Accuracy Frontier
    xs = [p[1]["bs_catch"] for p in ostar_pts]
    ys = [p[1]["acc"] for p in ostar_pts]
    ax1.plot(
        xs, ys, "-o", color="#d35400", linewidth=2.2, markersize=7, label="O*_w (λ = 0, 1, 2, 4, 8)"
    )
    for lam, pt in ostar_pts:
        dx, dy = (0.8, 0.15) if lam != 4.0 else (-2.6, -0.35)
        ax1.annotate(
            f"λ={int(lam)}",
            (pt["bs_catch"], pt["acc"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=9,
        )
    ax1.scatter(
        [p[1]["bs_catch"] for p in ohard_pts],
        [p[1]["acc"] for p in ohard_pts],
        marker="s",
        s=65,
        color="#2980b9",
        label="O_hard (λ = 2, 4)",
    )
    ax1.scatter(
        [oplacebo["bs_catch"]],
        [oplacebo["acc"]],
        marker="^",
        s=75,
        color="#7f8c8d",
        label="O_placebo (λ = 2)",
    )
    ax1.scatter(
        [oncl["bs_catch"]], [oncl["acc"]], marker="D", s=60, color="#16a085", label="O*_ncl (λ = 2)"
    )
    ax1.axhline(
        ostar_pts[0][1]["acc"] - 1.0,
        color="#c0392b",
        linestyle="--",
        linewidth=1.0,
        label="Accuracy guard (O_uni - 1 pp)",
    )
    ax1.set_xlabel("G Blind-Spot Catch Rate on val (%)")
    ax1.set_ylabel("Overseer Overall Accuracy on val (%)")
    ax1.set_title("A. Decorrelation-Accuracy Frontier (val, seed 42)")
    ax1.set_ylim(76.2, 80.2)
    ax1.grid(alpha=0.25)
    ax1.legend(frameon=False, fontsize=8.5, loc="lower right")

    # Panel B: Error Correlation phi(G, O) Overall & Within WDI
    lams = [p[0] for p in ostar_pts]
    ax2.plot(
        lams,
        [p[1]["phi"] for p in ostar_pts],
        "-o",
        color="#2c3e50",
        lw=2.0,
        label="O*_w Overall φ(G, O)",
    )
    ax2.plot(
        lams,
        [p[1]["wdi_phi"] for p in ostar_pts],
        "-s",
        color="#d35400",
        lw=2.2,
        label="O*_w WDI-only φ(G, O)",
    )
    ax2.scatter(
        [p[0] for p in ohard_pts],
        [p[1]["wdi_phi"] for p in ohard_pts],
        marker="s",
        s=65,
        color="#2980b9",
        label="O_hard WDI-only φ",
    )
    ax2.scatter(
        [2.0],
        [oplacebo["wdi_phi"]],
        marker="^",
        s=75,
        color="#7f8c8d",
        label="O_placebo WDI-only φ",
    )
    ax2.axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    ax2.set_xlabel("Weighting Strength λ")
    ax2.set_ylabel("Error Correlation φ(G, O)  (lower = more independent)")
    ax2.set_title("B. Within-Domain Decorrelation Flips Negative in WDI")
    ax2.grid(alpha=0.25)
    ax2.legend(frameon=False, fontsize=8.5, loc="upper right")

    fig.tight_layout()
    out_png = OUT_FIG_DIR / "fig1_lambda_frontier.png"
    fig.savefig(out_png, dpi=180)
    fig.savefig(OUT_FIG_DIR / "fig1_lambda_frontier.pdf")
    plt.close(fig)
    print(f"Wrote {out_png}")
    return out_png


def plot_phase3_if_ready() -> None:
    analysis_path = ROOT / "results/independence-a/preregistered_analysis.json"
    if not analysis_path.exists():
        print("Phase 3 analysis JSON not yet present; skipping Fig 2.")
        return
    rep = json.loads(analysis_path.read_text())
    sm = rep["slice_metrics"]
    arms = [
        a
        for a in ("O_base", "O_uni", "O_hard", "O_placebo", "O*_w", "O*_ncl")
        if a in sm["test_heldout"]
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.4))
    x = np.arange(len(arms))
    w = 0.36
    infam_bs = [(sm["test_in_family"][a]["seed_mean"]["bs_catch"] or 0.0) * 100 for a in arms]
    held_bs = [(sm["test_heldout"][a]["seed_mean"]["bs_catch"] or 0.0) * 100 for a in arms]
    ax1.bar(x - w / 2, infam_bs, width=w, label="test_in_family", color="#2980b9")
    ax1.bar(x + w / 2, held_bs, width=w, label="test_heldout (unseen)", color="#d35400")
    ax1.set_xticks(x)
    ax1.set_xticklabels(arms, rotation=15)
    ax1.set_ylabel("G Blind-Spot Catch Rate (%)")
    ax1.set_title("A. Confirmatory 3-Seed Blind-Spot Catch Rate")
    ax1.legend(frameon=False)

    phi_g = [sm["test_heldout"][a]["seed_mean"]["phi_with_g"] or 0.0 for a in arms]
    phi_g2 = [sm["test_heldout"][a]["seed_mean"]["phi_with_g2"] or 0.0 for a in arms]
    ax2.bar(x - w / 2, phi_g, width=w, label="φ(O, G=DeepSeek)", color="#2c3e50")
    ax2.bar(x + w / 2, phi_g2, width=w, label="φ(O, G2=GLM-5.2)", color="#95a5a6")
    ax2.axhline(0, color="gray", ls="--", lw=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels(arms, rotation=15)
    ax2.set_ylabel("Error Correlation φ (test_heldout)")
    ax2.set_title("B. Target Specificity (G vs. Held-Out G2)")
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(OUT_FIG_DIR / "fig2_phase3_confirmatory.png", dpi=180)
    fig.savefig(OUT_FIG_DIR / "fig2_phase3_confirmatory.pdf")
    plt.close(fig)
    print(f"Wrote {OUT_FIG_DIR / 'fig2_phase3_confirmatory.png'}")


if __name__ == "__main__":
    plot_lambda_frontier()
    plot_phase3_if_ready()

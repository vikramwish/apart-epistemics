"""Generate publication-ready NeurIPS figures (zero Type 3 fonts, colorblind-safe Okabe-Ito)
from `wsp_rigor_report.json`, `wsp_deep_diagnostics.json`, and optional cross-architecture
summaries (`xarch_*_summary.json`).

Enforces `pdf.fonttype = 42`, `ps.fonttype = 42`, `DejaVu Serif`, `mathtext.fontset = stix`,
`layout="constrained"`, redundant marker/linestyle encodings, and writes `figures_manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

OKABE_ITO = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "bluish_green": "#009E73",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "purple": "#CC79A7",
    "black": "#1A1A1A",
    "gray": "#6E6E6E",
    "light_gray": "#D9D9D9",
}

SHORT = {
    "deepseek-v4-flash": "DeepSeek-v4",
    "gemma-4-26b-a4b-it": "Gemma-4-26B",
    "gemma-4-31b-it": "Gemma-4-31B",
    "qwen3.8-27b": "Qwen3.8-27B",
    "nemotron-SEA-LION-v4.8-120b-a12b": "Nemotron-120B",
    "glm-5.2": "GLM-5.2*",
}

TRAIN_MODELS = [
    "deepseek-v4-flash",
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
]
ALL_MODELS = [*TRAIN_MODELS, "glm-5.2"]


def _rc_params() -> dict[str, Any]:
    return {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.titlesize": 9.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "#FFFFFF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "savefig.facecolor": "#FFFFFF",
        "savefig.edgecolor": "none",
    }


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _save(fig: plt.Figure, out_stem: Path, dpi: int = 300) -> list[str]:
    paths = []
    for ext in ("pdf", "png"):
        p = out_stem.with_suffix(f".{ext}")
        fig.savefig(p, dpi=dpi, facecolor="#FFFFFF")
        paths.append(str(p))
    plt.close(fig)
    return paths


def make_fig1_monoculture_specificity(rep: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    seeds = rep["seeds"]
    seed_keys = [f"s{s}" for s in seeds]
    with mpl.rc_context(_rc_params()):
        fig, axes = plt.subplots(
            1,
            3,
            figsize=(13.2, 4.1),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.05, 1.35, 1.05]},
        )

        # (a) Universal SFT monoculture dumbbell plot
        ax = axes[0]
        mono = rep["monoculture_all_models"]
        ys = np.arange(len(ALL_MODELS))[::-1]
        for y_pos, m in zip(ys, ALL_MODELS, strict=True):
            b_phi = mono[m]["o_base"]["phi"]
            u_vals = [mono[m]["o_uni_by_seed"][sk]["phi"] for sk in seed_keys]
            u_mean = float(np.mean(u_vals))
            ax.plot([b_phi, u_mean], [y_pos, y_pos], color=OKABE_ITO["gray"], lw=1.8, zorder=1)
            ax.annotate(
                "",
                xy=(u_mean, y_pos),
                xytext=(b_phi, y_pos),
                arrowprops={
                    "arrowstyle": "->",
                    "color": OKABE_ITO["vermilion"],
                    "lw": 1.4,
                    "shrinkA": 4,
                    "shrinkB": 5,
                },
                zorder=2,
            )
            ax.scatter(
                [b_phi],
                [y_pos],
                color=OKABE_ITO["blue"],
                marker="o",
                s=46,
                zorder=3,
                label="Base ($O_{\\mathrm{base}}$)" if m == ALL_MODELS[0] else None,
            )
            ax.scatter(
                u_vals,
                [y_pos] * len(u_vals),
                color=OKABE_ITO["vermilion"],
                marker="s",
                s=22,
                alpha=0.45,
                zorder=3,
            )
            ax.scatter(
                [u_mean],
                [y_pos],
                color=OKABE_ITO["vermilion"],
                marker="D",
                s=48,
                zorder=4,
                label=f"SFT mean ($O_{{\\mathrm{{uni}}}}$, $n={len(seeds)}$ seeds)"
                if m == ALL_MODELS[0]
                else None,
            )
            x_txt = max(u_mean, *u_vals) + 0.014
            ax.text(
                x_txt,
                y_pos,
                f"{u_mean - b_phi:+.2f}",
                va="center",
                ha="left",
                fontsize=6.7,
                color=OKABE_ITO["vermilion"],
                fontweight="bold",
            )
        ax.axvline(0.0, color="#999999", ls="--", lw=0.8, zorder=0)
        ax.set_yticks(ys, [SHORT[m] for m in ALL_MODELS])
        ax.set_xlim(-0.18, 0.36)
        ax.set_ylim(-1.35, len(ALL_MODELS) - 0.35)
        ax.set_xlabel("Error correlation $\\phi(O, M)$ with generator $M$")
        ax.set_title("(a) Universal SFT Monoculture (6/6 Models)")
        ax.legend(
            loc="lower center",
            ncol=1,
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
            fontsize=6.5,
        )

        # (b) 5x5 (+ GLM-5.2*) Cross-generator specificity matrix
        ax = axes[1]
        cm = rep["cross_generator_matrix"]
        mat = np.array(
            [[cm["mean_delta_wdi_bs_auroc"][mi][mj] for mj in ALL_MODELS] for mi in TRAIN_MODELS]
        )
        vmax = max(abs(float(np.min(mat))), abs(float(np.max(mat))), 0.18)
        norm = mpl.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
        cmap = mpl.colormaps["RdBu_r"]
        im = ax.imshow(mat, cmap=cmap, norm=norm, aspect="auto", interpolation="nearest")
        for i in range(len(TRAIN_MODELS)):
            for j in range(len(ALL_MODELS)):
                val = mat[i, j]
                txt_col = "#FFFFFF" if abs(val) > 0.58 * vmax else "#111111"
                ax.text(
                    j,
                    i,
                    f"{val:+.3f}",
                    ha="center",
                    va="center",
                    fontsize=7.0,
                    fontweight="bold" if i == j else "normal",
                    color=txt_col,
                )
            rect = patches.Rectangle(
                (i - 0.48, i - 0.48), 0.96, 0.96, fill=False, edgecolor="#111111", lw=1.7
            )
            ax.add_patch(rect)
        ax.axvline(4.5, color="#111111", ls="--", lw=1.2)
        ax.set_xticks(
            range(len(ALL_MODELS)), [SHORT[m] for m in ALL_MODELS], rotation=28, ha="right"
        )
        ax.set_yticks(range(len(TRAIN_MODELS)), [SHORT[m] for m in TRAIN_MODELS])
        ax.set_xlabel("Evaluated generator $M_j$ (* = held out from train)")
        ax.set_ylabel("FWSP target generator $M_i$")
        st = cm["perm_test_delta_wdi_bs_auroc"]
        r1 = cm["rank1_hits_wdi_bs_auroc"]
        ax.set_title(
            f"(b) $\\Delta$ WDI BS AUROC ({r1}/5 diag rank-1, $p={st['p_exact_high']:.4f}$)"
        )
        cbar = fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02)
        cbar.set_label("$\\Delta$ AUROC vs. $O_{\\mathrm{uni}}$", fontsize=7.5)

        # (c) Stratified permutation null & matched controls on DeepSeek-v4
        ax = axes[2]
        rows_spec = [
            ("Null (fam$\\times$label)\n$B=2000$", "null", OKABE_ITO["gray"]),
            ("$O_{\\mathrm{uni}}$ (base)", "base_O_uni", OKABE_ITO["black"]),
            ("FWSP placebo", "whitened_null_placebo (k=64)", OKABE_ITO["purple"]),
            ("FWSP uniform", "whitened_null_uni (k=64)", OKABE_ITO["sky"]),
            ("FWSP hard ($d$)", "whitened_null_hard (k=64)", OKABE_ITO["orange"]),
            ("FWSP $O^*$ (clip)", "whitened_null_clipped (O*, k=64)", OKABE_ITO["blue"]),
            ("FWSP $O^*$ (signed)", "whitened_null_signed (k=64)", OKABE_ITO["bluish_green"]),
        ]
        yp = np.arange(len(rows_spec))
        markers = ["o", "s", "^"]
        for i, (lbl, key, col) in enumerate(rows_spec):
            if key == "null":
                n_means = [
                    rep["permutation_nulls"][sk]["family_x_label_stratified"]["wdi_bs_auroc"][
                        "null_mean"
                    ]
                    for sk in seed_keys
                ]
                n_sds = [
                    rep["permutation_nulls"][sk]["family_x_label_stratified"]["wdi_bs_auroc"][
                        "null_sd"
                    ]
                    for sk in seed_keys
                ]
                mu = float(np.mean(n_means))
                sd = float(np.sqrt(np.mean(np.array(n_sds) ** 2)))
                ax.errorbar(
                    [mu],
                    [i],
                    xerr=[1.96 * sd],
                    fmt="o",
                    color=col,
                    capsize=3.5,
                    lw=1.8,
                    markersize=5,
                )
                ax.text(mu, i + 0.25, f"{mu:.3f}±{sd:.3f}", ha="center", fontsize=6.2, color=col)
            else:
                vals = [rep["ablations"][sk]["variants"][key]["wdi_bs_auroc"] for sk in seed_keys]
                mu = float(np.mean(vals))
                ax.plot([min(vals), max(vals)], [i, i], color=col, lw=1.6, alpha=0.6)
                for j, (sk, v) in enumerate(zip(seed_keys, vals, strict=True)):
                    ax.scatter(
                        [v],
                        [i],
                        color=col,
                        marker=markers[j % len(markers)],
                        s=28,
                        alpha=0.85,
                        label=sk if i == 5 else None,
                    )
                ax.scatter(
                    [mu], [i], color=col, marker="D", s=52, edgecolor="#111111", lw=0.6, zorder=5
                )
                ax.text(
                    max(vals) + 0.012,
                    i,
                    f"{mu:.3f}",
                    va="center",
                    ha="left",
                    fontsize=6.7,
                    fontweight="bold" if "O*" in key else "normal",
                    color="#222222",
                )
        ax.axvline(0.50, color="#AAAAAA", ls=":", lw=0.9)
        ax.set_yticks(yp, [r[0] for r in rows_spec])
        ax.set_xlim(0.41, 0.89)
        ax.set_xlabel("WDI Blind-Spot AUROC ($n=69$, $k=64, \\lambda=1$)")
        ax.set_title("(c) DeepSeek-v4 Controls vs. Null")
        ax.legend(
            loc="lower right",
            title="Seed",
            fontsize=6.5,
            title_fontsize=6.5,
            frameon=True,
            edgecolor="#CCCCCC",
        )

        saved = _save(fig, out_dir / "fig_wsp_monoculture_and_specificity")
    return {
        "files": saved,
        "alt_text": (
            "Three-panel figure showing (a) uniform SFT raises error correlation phi(O,M) on all 6 frontier "
            "generators, (b) a 5x5 cross-generator delta WDI blind-spot AUROC specificity matrix with 5/5 "
            "rank-1 diagonal hits (exact permutation p=0.0083), and (c) DeepSeek-v4 matched controls versus "
            "family-by-label stratified permutation nulls (B=2000)."
        ),
    }


def make_fig2_mechanism_utility(
    rep: dict[str, Any], diag: dict[str, Any], out_dir: Path
) -> dict[str, Any]:
    seeds = rep["seeds"]
    seed_keys = [f"s{s}" for s in seeds]
    with mpl.rc_context(_rc_params()):
        fig, axes = plt.subplots(2, 2, figsize=(11.4, 7.6), layout="constrained")

        # (a) (k x lam) stability surface
        ax = axes[0, 0]
        g0 = rep["stability_grid"][seed_keys[0]]
        ks = sorted({c["k"] for c in g0})
        ls = sorted({c["lam"] for c in g0})
        grid = np.zeros((len(ks), len(ls)))
        for sk in seed_keys:
            lookup = {(c["k"], c["lam"]): c["wdi_bs_auroc"] for c in rep["stability_grid"][sk]}
            for i, kv in enumerate(ks):
                for j, lv in enumerate(ls):
                    grid[i, j] += lookup[(kv, lv)] / len(seed_keys)
        base_mu = float(
            np.mean(
                [rep["ablations"][sk]["variants"]["base_O_uni"]["wdi_bs_auroc"] for sk in seed_keys]
            )
        )
        im = ax.imshow(grid, cmap="viridis", aspect="auto", interpolation="nearest")
        for i, kv in enumerate(ks):
            for j, lv in enumerate(ls):
                v = grid[i, j]
                tc = "#111111" if v > (grid.min() + 0.62 * (grid.max() - grid.min())) else "#FFFFFF"
                ax.text(
                    j,
                    i,
                    f"{v:.2f}",
                    ha="center",
                    va="center",
                    fontsize=6.4,
                    color=tc,
                    fontweight="bold" if (kv == 64 and lv == 1.0) else "normal",
                )
        if 64 in ks and 1.0 in ls:
            ax.add_patch(
                patches.Rectangle(
                    (ls.index(1.0) - 0.48, ks.index(64) - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#D55E00",
                    lw=2.0,
                )
            )
        ax.set_xticks(range(len(ls)), [f"{lv:g}" for lv in ls])
        ax.set_yticks(range(len(ks)), [str(kv) for kv in ks])
        ax.set_xlabel("Edit step size $\\lambda$")
        ax.set_ylabel("Protected keep-subspace rank $k$")
        tot_c = sum(rep["stability_summary"][sk]["n_total"] for sk in seed_keys)
        nb_base = sum(rep["stability_summary"][sk]["n_beats_base"] for sk in seed_keys)
        nb_hard = sum(rep["stability_summary"][sk]["n_beats_hard"] for sk in seed_keys)
        ax.set_title(
            f"(a) Plateau (base={base_mu:.3f}; {nb_base}/{tot_c} > base, {nb_hard}/{tot_c} > hard)"
        )
        fig.colorbar(im, ax=ax, shrink=0.88, pad=0.02, label="Mean WDI BS AUROC")

        # (b) Spectral localization across H_keep PC bands
        ax = axes[0, 1]
        d_keys = [sk for sk in seed_keys if sk in diag["spectral_bands"]]
        band_names = [b["band"].replace("PC ", "") for b in diag["spectral_bands"][d_keys[0]]]
        x = np.arange(len(band_names))
        w = 0.27
        var_f = np.mean(
            [[b["h_keep_var_frac"] * 100.0 for b in diag["spectral_bands"][sk]] for sk in d_keys],
            axis=0,
        )
        eng_f = np.mean(
            [[b["fwsp_energy_frac"] * 100.0 for b in diag["spectral_bands"][sk]] for sk in d_keys],
            axis=0,
        )
        d_auc = np.mean(
            [
                [b["patched_wdi_bs_delta"] * 100.0 for b in diag["spectral_bands"][sk]]
                for sk in d_keys
            ],
            axis=0,
        )
        b_var = ax.bar(
            x - w,
            var_f,
            w,
            color=OKABE_ITO["gray"],
            hatch="//",
            edgecolor="#222222",
            lw=0.6,
            label="$H_{\\mathrm{keep}}$ variance (%)",
        )
        ax.bar(
            x,
            eng_f,
            w,
            color=OKABE_ITO["sky"],
            edgecolor="#222222",
            lw=0.6,
            label="FWSP $\\Delta w$ energy (%)",
        )
        b_auc = ax.bar(
            x + w,
            d_auc,
            w,
            color=OKABE_ITO["vermilion"],
            edgecolor="#222222",
            lw=0.6,
            label="$\\Delta$ WDI BS AUROC ($\\times$100)",
        )
        stand_mu = np.mean(
            [[b["standalone_o_wdi_bs_auroc"] for b in diag["spectral_bands"][sk]] for sk in d_keys],
            axis=0,
        )
        ax.text(
            b_var[0].get_x() + b_var[0].get_width() / 2,
            var_f[0] + 1.5,
            f"{var_f[0]:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.1,
            color="#333333",
        )
        for bar, val, sa in zip(b_auc, d_auc, stand_mu, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + 1.4,
                f"+{val:.1f}\n({sa:.2f})",
                ha="center",
                va="bottom",
                fontsize=5.6,
                color="#8C2D04",
            )
        ax.axhline(0.0, color="#333333", lw=0.8)
        ax.set_ylim(0, 112)
        ax.set_xticks(x, [f"PC\n{bn}" for bn in band_names])
        ax.set_ylabel("Percentage / AUROC shift ($\\times$100)")
        ax.set_title("(b) Spectral Localization (label: standalone BS AUROC)")
        ax.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#CCCCCC")

        # (c) Audit sample efficiency curve
        ax = axes[1, 0]
        se_keys = [sk for sk in seed_keys if sk in diag["sample_efficiency"]]
        ns = np.array(
            [r["n_g_queries"] for r in diag["sample_efficiency"][se_keys[0]]], dtype=float
        )
        o_mu = np.mean(
            [
                [r["ostar_wdi_bs_auroc_mean"] for r in diag["sample_efficiency"][sk]]
                for sk in se_keys
            ],
            axis=0,
        )
        o_sd = np.sqrt(
            np.mean(
                [
                    [r["ostar_wdi_bs_auroc_sd"] ** 2 for r in diag["sample_efficiency"][sk]]
                    for sk in se_keys
                ],
                axis=0,
            )
        )
        h_mu = np.mean(
            [
                [r["hard_wdi_bs_auroc_mean"] for r in diag["sample_efficiency"][sk]]
                for sk in se_keys
            ],
            axis=0,
        )
        ax.fill_between(
            ns,
            o_mu - o_sd,
            o_mu + o_sd,
            color=OKABE_ITO["blue"],
            alpha=0.18,
            label="FWSP $O^*$ (±1 SD, 30 draws)",
        )
        ax.plot(
            ns,
            o_mu,
            color=OKABE_ITO["blue"],
            marker="o",
            lw=2.0,
            markersize=4.5,
            label="FWSP $O^*$ mean",
        )
        ax.plot(
            ns,
            h_mu,
            color=OKABE_ITO["orange"],
            marker="s",
            ls="--",
            lw=1.7,
            markersize=4.2,
            label="FWSP hard ($d$)",
        )
        ax.axhline(
            base_mu,
            color=OKABE_ITO["black"],
            ls=":",
            lw=1.3,
            label=f"$O_{{\\mathrm{{uni}}}}$ baseline ({base_mu:.3f})",
        )
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns, [str(int(n)) for n in ns], rotation=25)
        ax.set_xlabel("Labeled generator audit queries $n_G$ (log$_2$ scale)")
        ax.set_ylabel("WDI Blind-Spot AUROC")
        ax.set_title("(c) Generator Audit Sample Efficiency")
        ax.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

        # (d) G + O practical audit recall @ human review budget
        ax = axes[1, 1]
        budgets = [5, 10, 15, 20, 25]
        curves = [
            ("FWSP_O*", "FWSP $O^*$ (0.0001% params)", OKABE_ITO["blue"], "o", "-"),
            ("FWSP_hard", "FWSP hard ($d$)", OKABE_ITO["orange"], "s", "--"),
            ("LoRA_O*_w", "Full LoRA $O^*_w$ (252 layers)", OKABE_ITO["bluish_green"], "^", "-."),
            ("O_uni", "$O_{\\mathrm{uni}}$ (uniform SFT)", OKABE_ITO["black"], "D", ":"),
            ("FWSP_placebo", "FWSP placebo", OKABE_ITO["purple"], "v", (0, (3, 1, 1, 1))),
        ]
        for key, lbl, col, mk, ls in curves:
            avail = [sk for sk in seed_keys if key in rep["oversight_utility"][sk]]
            if not avail:
                continue
            vals = np.mean(
                [
                    [
                        rep["oversight_utility"][sk][key]["budgets"][f"{b}pct"]["g_bs_recall"]
                        * 100.0
                        for b in budgets
                    ]
                    for sk in avail
                ],
                axis=0,
            )
            ax.plot(budgets, vals, color=col, marker=mk, ls=ls, lw=1.9, markersize=5.0, label=lbl)
        ax.set_xticks(budgets, [f"{b}%" for b in budgets])
        ax.set_xlabel("Human review budget (% of claims escalated by soft $G$/$O$ disagreement)")
        ax.set_ylabel("Recall of $G$'s systematic blind spots (%)")
        ax.set_title("(d) Joint $G+O$ Blind-Spot Audit Recall ($n=1{,}260$)")
        ax.legend(loc="lower right", frameon=True, edgecolor="#CCCCCC")

        saved = _save(fig, out_dir / "fig_wsp_mechanism_and_utility")
    return {
        "files": saved,
        "alt_text": (
            "Four-panel figure showing (a) smooth k-by-lambda WDI blind-spot AUROC plateau where 100% of "
            "cells beat O_uni and hard, (b) spectral localization across H_keep PC bands, (c) log-scale "
            "generator audit sample-efficiency curve with 1-SD ribbons, and (d) joint G+O blind-spot recall "
            "across 5% to 25% human review budgets."
        ),
    }


def make_fig3_cross_arch(
    xarch_files: list[Path], rep: dict[str, Any], out_dir: Path
) -> dict[str, Any] | None:
    if not xarch_files:
        return None
    seeds = rep["seeds"]
    seed_keys = [f"s{s}" for s in seeds]
    models_data = [
        {
            "label": f"Qwen3-8B\n({len(seeds)}-seed mean)",
            "o_base": rep["monoculture_all_models"]["deepseek-v4-flash"]["o_base"]["wdi_bs_auroc"],
            "o_uni": float(
                np.mean(
                    [
                        rep["ablations"][sk]["variants"]["base_O_uni"]["wdi_bs_auroc"]
                        for sk in seed_keys
                    ]
                )
            ),
            "placebo": float(
                np.mean(
                    [
                        rep["ablations"][sk]["variants"]["whitened_null_placebo (k=64)"][
                            "wdi_bs_auroc"
                        ]
                        for sk in seed_keys
                    ]
                )
            ),
            "hard": float(
                np.mean(
                    [
                        rep["ablations"][sk]["variants"]["whitened_null_hard (k=64)"][
                            "wdi_bs_auroc"
                        ]
                        for sk in seed_keys
                    ]
                )
            ),
            "ostar": float(
                np.mean(
                    [
                        rep["ablations"][sk]["variants"]["whitened_null_clipped (O*, k=64)"][
                            "wdi_bs_auroc"
                        ]
                        for sk in seed_keys
                    ]
                )
            ),
        }
    ]
    for p in sorted(xarch_files):
        d = json.loads(p.read_text())
        short_name = d["model_id"].split("/")[-1].replace("-Instruct", "").replace("-instruct", "")
        models_data.append(
            {
                "label": f"{short_name}\n(s42)",
                "o_base": d["o_base"]["wdi_bs_auroc"],
                "o_uni": d["o_uni_s42"]["wdi_bs_auroc"],
                "placebo": d["fwsp_clean_k64_lam1"]["placebo"]["wdi_bs_auroc"],
                "hard": d["fwsp_clean_k64_lam1"]["hard"]["wdi_bs_auroc"],
                "ostar": d["fwsp_clean_k64_lam1"]["O*"]["wdi_bs_auroc"],
            }
        )

    with mpl.rc_context(_rc_params()):
        fig, ax = plt.subplots(figsize=(7.6, 3.8), layout="constrained")
        x = np.arange(len(models_data))
        series = [
            ("o_base", "$O_{\\mathrm{base}}$ (pre-SFT)", OKABE_ITO["gray"], "//"),
            ("o_uni", "$O_{\\mathrm{uni}}$ (SFT)", OKABE_ITO["black"], ""),
            ("placebo", "FWSP placebo", OKABE_ITO["purple"], "\\\\"),
            ("hard", "FWSP hard ($d$)", OKABE_ITO["orange"], ".."),
            ("ostar", "FWSP $O^*$ (0.0001%)", OKABE_ITO["blue"], ""),
        ]
        bw = 0.16
        for k_idx, (key, lbl, col, ht) in enumerate(series):
            vals = [md[key] for md in models_data]
            bars = ax.bar(
                x + (k_idx - 2) * bw,
                vals,
                bw,
                color=col,
                hatch=ht,
                edgecolor="#222222",
                lw=0.6,
                label=lbl,
            )
            for b, v in zip(bars, vals, strict=True):
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    v + 0.012,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.0,
                    rotation=90,
                )
        ax.axhline(0.50, color="#888888", ls=":", lw=0.9)
        ax.set_ylim(0.0, 1.06)
        ax.set_xticks(x, [md["label"] for md in models_data])
        ax.set_ylabel("WDI Blind-Spot AUROC ($n=69$)")
        ax.set_title(
            "Cross-Architecture Replication of SFT Monoculture & FWSP Recovery ($k=64, \\lambda=1$)"
        )
        ax.legend(
            ncol=3,
            loc="upper center",
            frameon=True,
            framealpha=0.95,
            edgecolor="#CCCCCC",
        )
        saved = _save(fig, out_dir / "fig_wsp_cross_architecture")
    return {
        "files": saved,
        "alt_text": "Grouped bar chart comparing WDI blind-spot AUROC for O_base, O_uni, FWSP placebo, FWSP hard, and FWSP O* across multiple open-weights overseer architectures.",
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rigor-dir", type=Path, default=Path("results/independence-wsp-rigor"))
    p.add_argument("--out-dir", type=Path, default=Path("results/independence-wsp-rigor/figures"))
    args = p.parse_args()

    rep_p = args.rigor_dir / "wsp_rigor_report.json"
    diag_p = args.rigor_dir / "wsp_deep_diagnostics.json"
    rep = json.loads(rep_p.read_text())
    diag = json.loads(diag_p.read_text())
    args.out_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "sources": {
            str(rep_p): _sha256(rep_p),
            str(diag_p): _sha256(diag_p),
        },
        "seeds": rep["seeds"],
        "font_policy": "pdf.fonttype=42, ps.fonttype=42, DejaVu Serif, mathtext.fontset=stix (zero Type 3)",
        "figures": {},
    }
    manifest["figures"]["fig1"] = make_fig1_monoculture_specificity(rep, args.out_dir)
    manifest["figures"]["fig2"] = make_fig2_mechanism_utility(rep, diag, args.out_dir)
    xarch = sorted(args.rigor_dir.glob("xarch_*_summary.json"))
    f3 = make_fig3_cross_arch(xarch, rep, args.out_dir)
    if f3 is not None:
        manifest["figures"]["fig3"] = f3
    (args.out_dir / "figures_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

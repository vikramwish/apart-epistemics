"""Aggregate all completed open-weights overseer architectures (`Qwen3-8B` 3-seed primary +
every `xarch_<tag>_o0.npz` / `xarch_<tag>_ouni_s42.npz` pair) into a unified cross-lab and
scaling-law report (`ALL_ARCHITECTURES_REPORT.md`, `all_architectures_report.json`) plus
publication-ready `fig_wsp_scaling_and_multilab.{pdf,png}` (zero Type 3 fonts).

Strictly operates on `train` + `val` splits only (enforces `assert_no_test_split`).
"""

from __future__ import annotations

import argparse
import gzip
import importlib.util
import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

from apart_epistemics.independence.wsp import assert_no_test_split

LAB_META: dict[str, tuple[str, str, str]] = {
    "qwen3_0_6b": ("Qwen3-0.6B", "Alibaba", "Qwen3"),
    "qwen3_1_7b": ("Qwen3-1.7B", "Alibaba", "Qwen3"),
    "qwen3_4b": ("Qwen3-4B", "Alibaba", "Qwen3"),
    "qwen3_8b": ("Qwen3-8B (3-seed)", "Alibaba", "Qwen3"),
    "qwen3_14b": ("Qwen3-14B", "Alibaba", "Qwen3"),
    "qwen25_7b": ("Qwen2.5-7B", "Alibaba", "Qwen2.5"),
    "olmo2_7b": ("OLMo-2-7B", "AllenAI", "OLMo-2"),
    "phi4_mini": ("Phi-4-mini", "Microsoft", "Phi-4"),
    "lfm2_1_2b": ("LFM2-1.2B*", "Liquid AI", "LFM2 (Hybrid)"),
    "ds_r1_qwen15b": ("R1-Distill-1.5B", "DeepSeek", "R1-Distill"),
    "ds_r1_llama8b": ("R1-Distill-8B", "DeepSeek", "R1-Distill"),
    "granite33_2b": ("Granite-3.3-2B", "IBM", "Granite-3.3"),
    "granite33_8b": ("Granite-3.3-8B", "IBM", "Granite-3.3"),
    "llama32_3b": ("Llama-3.2-3B", "Meta", "Llama-3.2"),
    "llama31_8b": ("Llama-3.1-8B", "Meta", "Llama-3.1"),
    "falcon3_3b": ("Falcon3-3B", "TII", "Falcon3"),
    "falcon3_7b": ("Falcon3-7B", "TII", "Falcon3"),
    "smollm3_3b": ("SmolLM3-3B", "HuggingFace", "SmolLM3"),
    "gemma2_2b": ("Gemma-2-2B", "Google", "Gemma-2"),
    "gemma4_e4b": ("Gemma-4-E4B", "Google", "Gemma-4"),
    "mistral7b_v03": ("Mistral-7B-v0.3", "Mistral AI", "Mistral"),
}


def _load_rigor():
    spec = importlib.util.spec_from_file_location("rg", "scripts/run_wsp_rigor_suite.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _evaluate_backbone(
    rg,
    tag: str,
    o0_path: Path,
    ou_paths: list[Path],
    phys_path: Path | None,
    tr_rows: list[dict],
    va_rows: list[dict],
    e_tr: dict[str, np.ndarray],
    e_va: dict[str, np.ndarray],
    y_tr: np.ndarray,
    y_va: np.ndarray,
    fam_va: np.ndarray,
    eg_tr: np.ndarray,
    eg_va: np.ndarray,
    d_tr_ds: np.ndarray,
    eg_res_tr: np.ndarray,
    epl_res_tr: np.ndarray,
    n_perm: int,
    rng: np.random.Generator,
) -> dict[str, Any]:
    sign_tr = 2.0 * y_tr - 1.0
    wdi_va = fam_va == "wdi"
    wdi_bs_ds = wdi_va & (eg_va >= 0.75)
    wdi_gr_ds = wdi_va & (eg_va < 0.25)
    eg_b = (eg_va >= 0.5).astype(float)

    z0_raw = np.load(o0_path, allow_pickle=False)
    n_params = int(z0_raw["total_model_params"].item()) if "total_model_params" in z0_raw else 0
    model_id = str(z0_raw["model_id"].item())
    o0 = rg._load_npz_aligned(o0_path, tr_rows, va_rows)
    ous = [rg._load_npz_aligned(p, tr_rows, va_rows) for p in ou_paths]

    # SFT monoculture across all 6 frontier generators (seed mean)
    eb0 = ((o0["z_val"] >= 0.0) != (y_va == 1.0)).astype(float)
    mono_pos = 0
    mono_dphis: dict[str, float] = {}
    for m in rg.ALL_VAL_MODELS:
        em = (e_va[m] >= 0.5).astype(float)
        p0 = rg._safe_phi(eb0, em) or 0.0
        pus = [
            rg._safe_phi(((ou["z_val"] >= 0.0) != (y_va == 1.0)).astype(float), em) or 0.0
            for ou in ous
        ]
        dphi = float(np.mean(pus) - p0)
        mono_dphis[m] = dphi
        if dphi > 0:
            mono_pos += 1

    # Per-seed aggregation
    mat_auc_sum = np.zeros((5, 6))
    mat_phi_sum = np.zeros((5, 6))
    mat_c50_sum = np.zeros((5, 6))
    comm_sum = {m: 0.0 for m in rg.ALL_VAL_MODELS}
    arm_lists: dict[str, dict[str, list[float]]] = {
        a: {"acc": [], "phi": [], "wdi_bs": [], "wdi_gr": [], "bs_catch": [], "c50": []}
        for a in ("o_uni", "uni", "placebo", "hard", "O*", "O*_signed")
    }
    stand_65_256_list, var_1_16_list, head_diff_list = [], [], []
    pnull_list = []

    for ou in ous:
        htr = np.nan_to_num(ou["h_train"], nan=0.0, posinf=0.0, neginf=0.0)
        hva = np.nan_to_num(ou["h_val"], nan=0.0, posinf=0.0, neginf=0.0)
        zva, ptr = ou["z_val"], ou["p_train"]
        head_diff_list.append(float(np.linalg.norm(ou["w_delta"] - o0["w_delta"])))
        km = (ptr >= 0.5) == (y_tr == 1.0)
        solve = rg._build_whitener(htr, ridge=1.0)
        k_max = min(256, int(np.sum(km)), htr.shape[1])
        svals_k, vt_k = rg._exact_top_k_vt(htr[km], k_max)
        vt_64 = vt_k[: min(64, vt_k.shape[0])]
        tot_e = float(np.sum(htr[km] ** 2))
        var_1_16_list.append(float(np.sum(svals_k[:16] ** 2) / max(tot_e, 1e-12)))

        # PC 65..256 standalone BS AUROC
        raw_ds = solve((htr.T @ (np.maximum(eg_res_tr, 0.0) * sign_tr)) / float(len(y_tr)))
        if vt_k.shape[0] > 64:
            bt = vt_k[64:].T
            pt = bt @ (bt.T @ raw_ds)
            ut = pt / max(float(np.linalg.norm(pt)), 1e-12)
            stand_65_256_list.append(
                float(rg._binary_auroc(y_va[wdi_bs_ds], (hva @ ut)[wdi_bs_ds]) or 0.5)
            )
        else:
            stand_65_256_list.append(float("nan"))

        # Matched FWSP controls on deepseek-v4-flash
        sigs = {
            "o_uni": None,
            "uni": np.ones_like(eg_tr),
            "placebo": np.maximum(epl_res_tr, 0.0),
            "hard": d_tr_ds,
            "O*": np.maximum(eg_res_tr, 0.0),
            "O*_signed": eg_res_tr,
        }
        bs_sub = (eg_va >= 0.75)[wdi_va]
        for aname, sg in sigs.items():
            if sg is None:
                za = zva
            else:
                ua, _ = rg._fwsp_direction(htr, sign_tr, sg, solve, vt_64, 64, whiten=True)
                za = zva + hva @ ua
            ea = ((za >= 0.0) != (y_va == 1.0)).astype(float)
            e50 = (rg._median_pred_50(za[wdi_va]) != (y_va[wdi_va] == 1.0)).astype(float)
            arm_lists[aname]["acc"].append(float(np.mean(1.0 - ea)))
            arm_lists[aname]["phi"].append(float(rg._safe_phi(ea, eg_b) or 0.0))
            arm_lists[aname]["wdi_bs"].append(
                float(rg._binary_auroc(y_va[wdi_bs_ds], za[wdi_bs_ds]) or 0.5)
            )
            arm_lists[aname]["wdi_gr"].append(
                float(rg._binary_auroc(y_va[wdi_gr_ds], za[wdi_gr_ds]) or 0.5)
            )
            arm_lists[aname]["bs_catch"].append(float(np.mean(1.0 - ea[eg_va >= 0.75])))
            arm_lists[aname]["c50"].append(float(np.mean(1.0 - e50[bs_sub])))

        # 5x5 matrix (+ held-out glm-5.2)
        base_ev = {
            mj: rg._eval_against_model(
                zva,
                y_va,
                fam_va,
                e_va[mj],
                np.mean([e_va[x] for x in rg.TRAIN_MODELS if x != mj], axis=0),
            )
            for mj in rg.ALL_VAL_MODELS
        }
        vecs = []
        for i, mi in enumerate(rg.TRAIN_MODELS):
            di = np.mean([e_tr[x] for x in rg.TRAIN_MODELS if x != mi], axis=0)
            si = np.maximum(rg._residualize_1d(e_tr[mi], di), 0.0)
            ui, _ = rg._fwsp_direction(htr, sign_tr, si, solve, vt_64, 64, whiten=True)
            vecs.append(ui)
            zn = zva + hva @ ui
            for j, mj in enumerate(rg.ALL_VAL_MODELS):
                dj = np.mean([e_va[x] for x in rg.TRAIN_MODELS if x != mj], axis=0)
                ev = rg._eval_against_model(zn, y_va, fam_va, e_va[mj], dj)
                mat_auc_sum[i, j] += (
                    (ev["wdi_bs_auroc"] or 0.0) - (base_ev[mj]["wdi_bs_auroc"] or 0.0)
                ) / len(ous)
                mat_phi_sum[i, j] += ((ev["phi"] or 0.0) - (base_ev[mj]["phi"] or 0.0)) / len(ous)
                mat_c50_sum[i, j] += (
                    (ev["wdi_bs_catch_50"] or 0.0) - (base_ev[mj]["wdi_bs_catch_50"] or 0.0)
                ) / len(ous)

        vc = np.mean(np.stack(vecs, 0), axis=0)
        vc /= max(float(np.linalg.norm(vc)), 1e-12)
        zc = zva + hva @ vc
        for mj in rg.ALL_VAL_MODELS:
            mb = wdi_va & (e_va[mj] >= 0.75)
            comm_sum[mj] += float(
                (rg._binary_auroc(y_va[mb], zc[mb]) or 0.0)
                - (rg._binary_auroc(y_va[mb], zva[mb]) or 0.0)
            ) / len(ous)

        pnull = rg._exact_perm_null_fwsp(
            htr,
            sign_tr,
            eg_res_tr,
            [(r["family"], r["label"]) for r in tr_rows],
            solve,
            vt_64.T,
            hva,
            zva,
            y_va,
            fam_va,
            eg_va,
            1.0,
            n_perm,
            rng,
            clip_positive=True,
        )
        pnull_list.append(pnull["wdi_bs_auroc"])

    arms_mean = {a: {k: float(np.mean(vs)) for k, vs in dm.items()} for a, dm in arm_lists.items()}
    pa = rg._exact_matrix_perm_test(mat_auc_sum[:, :5])
    pp = rg._exact_matrix_perm_test(mat_phi_sum[:, :5])
    pc = rg._exact_matrix_perm_test(mat_c50_sum[:, :5])
    r1_auc = int(sum(mat_auc_sum[i, i] >= np.max(mat_auc_sum[i, :5]) - 1e-12 for i in range(5)))
    phys = json.loads(phys_path.read_text()) if phys_path and phys_path.exists() else None
    disp, lab, fam = LAB_META.get(tag, (tag, "Open", tag))

    return {
        "tag": tag,
        "display_name": disp,
        "lab": lab,
        "family": fam,
        "model_id": model_id,
        "n_params": n_params,
        "params_b": round(n_params / 1e9, 2),
        "hidden_dim": int(o0["h_train"].shape[1]),
        "n_seeds": len(ous),
        "o_base_ds": {
            "acc": float(np.mean(1.0 - eb0)),
            "phi": float(rg._safe_phi(eb0, eg_b) or 0.0),
            "wdi_bs": float(rg._binary_auroc(y_va[wdi_bs_ds], o0["z_val"][wdi_bs_ds]) or 0.5),
            "wdi_gr": float(rg._binary_auroc(y_va[wdi_gr_ds], o0["z_val"][wdi_gr_ds]) or 0.5),
        },
        "monoculture_pos_of_6": mono_pos,
        "monoculture_mean_dphi": float(np.mean(list(mono_dphis.values()))),
        "monoculture_by_model": mono_dphis,
        "head_l2_diff": float(np.mean(head_diff_list)),
        "pc_1_16_var_frac": float(np.mean(var_1_16_list)),
        "pc_65_256_standalone_bs_auroc": float(np.nanmean(stand_65_256_list)),
        "arms": arms_mean,
        "perm_null_famlbl_max_p": float(max(x["p_perm"] for x in pnull_list)),
        "perm_null_famlbl_mean_z": float(np.mean([x["z"] for x in pnull_list])),
        "perm_5x5_auc": pa,
        "perm_5x5_phi": pp,
        "perm_5x5_c50": pc,
        "rank1_hits_auc": r1_auc,
        "committee_pos_of_6": int(sum(1 for v in comm_sum.values() if v > 0)),
        "committee_glm52_delta": float(comm_sum["glm-5.2"]),
        "committee_mean_delta": float(np.mean(list(comm_sum.values()))),
        "committee_by_model": comm_sum,
        "physical_verify": {
            "untouched_max_diff": phys["untouched_vocab_max_abs_logit_diff"],
            "edited_params": phys["theoretical_edited_params"],
            "edited_fraction": phys["edited_param_fraction"],
            "tied_untied": phys["weights_were_tied_untied_for_patch"],
            "gpu_bs_before": phys["wdi_bs_auroc_before_actual"],
            "gpu_bs_after": phys["wdi_bs_auroc_after_actual"],
        }
        if phys
        else None,
    }


def make_multilab_scaling_figure(rows: list[dict[str, Any]], out_dir: Path) -> list[str]:
    rc = {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "font.serif": ["DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.2,
        "axes.titlesize": 9.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "#FFFFFF",
        "axes.facecolor": "#FFFFFF",
    }
    qwen_scale = sorted([r for r in rows if r["family"] == "Qwen3"], key=lambda x: x["params_b"])
    ordered = sorted(rows, key=lambda x: x["arms"]["O*"]["wdi_bs"] - x["arms"]["o_uni"]["wdi_bs"])

    with mpl.rc_context(rc):
        fig, axes = plt.subplots(
            1,
            2,
            figsize=(12.6, max(4.2, 0.44 * len(rows) + 1.4)),
            layout="constrained",
            gridspec_kw={"width_ratios": [1.45, 1.0]},
        )

        # (a) All architectures dumbbell: placebo / O_uni / hard / O* / PC 65..256
        ax = axes[0]
        ys = np.arange(len(ordered))
        for y, r in zip(ys, ordered, strict=True):
            a = r["arms"]
            ax.plot(
                [a["o_uni"]["wdi_bs"], a["O*"]["wdi_bs"]], [y, y], color="#0072B2", lw=2.2, zorder=2
            )
            ax.scatter(
                [a["placebo"]["wdi_bs"]],
                [y],
                color="#CC79A7",
                marker="v",
                s=34,
                zorder=3,
                label="FWSP placebo" if y == 0 else None,
            )
            ax.scatter(
                [a["o_uni"]["wdi_bs"]],
                [y],
                color="#1A1A1A",
                marker="o",
                s=40,
                zorder=3,
                label="$O_{\\mathrm{uni}}$ (SFT base)" if y == 0 else None,
            )
            ax.scatter(
                [a["hard"]["wdi_bs"]],
                [y],
                color="#E69F00",
                marker="s",
                s=36,
                zorder=4,
                label="FWSP hard ($d$)" if y == 0 else None,
            )
            ax.scatter(
                [a["O*"]["wdi_bs"]],
                [y],
                color="#0072B2",
                marker="D",
                s=46,
                edgecolor="#111111",
                lw=0.5,
                zorder=5,
                label="FWSP $O^*$ (0.0001%)" if y == 0 else None,
            )
            if np.isfinite(r["pc_65_256_standalone_bs_auroc"]):
                ax.scatter(
                    [r["pc_65_256_standalone_bs_auroc"]],
                    [y],
                    color="#009E73",
                    marker="*",
                    s=62,
                    zorder=4,
                    label="PC 65..256 alone" if y == 0 else None,
                )
            delta = a["O*"]["wdi_bs"] - a["o_uni"]["wdi_bs"]
            p5 = r["perm_5x5_auc"]["p_exact_high"]
            star = "†" if p5 <= 0.01 else ("*" if p5 <= 0.05 else "")
            ax.text(
                max(
                    a["O*"]["wdi_bs"],
                    r["pc_65_256_standalone_bs_auroc"]
                    if np.isfinite(r["pc_65_256_standalone_bs_auroc"])
                    else 0,
                )
                + 0.012,
                y,
                f"{delta:+.2f}{star}",
                va="center",
                ha="left",
                fontsize=6.6,
                color="#0072B2",
                fontweight="bold",
            )
        ax.axvline(0.50, color="#999999", ls=":", lw=0.9)
        ax.set_yticks(
            ys, [f"{r['display_name']} [{r['lab']}, {r['params_b']:.1f}B]" for r in ordered]
        )
        ax.set_xlim(0.36, 1.01)
        ax.set_xlabel(
            "DeepSeek-v4 WDI Blind-Spot AUROC ($n=69$; † = 5$\\times$5 exact $p \\leq 0.01$)"
        )
        n_labs = len({r["lab"] for r in rows})
        ax.set_title(f"(a) {len(rows)} Open-Weights Models Across {n_labs} Labs")
        ax.legend(
            loc="lower left", fontsize=6.4, frameon=True, framealpha=0.94, edgecolor="#CCCCCC"
        )

        # (b) Qwen3 scaling law (or all models vs log params if <2 Qwen3)
        ax = axes[1]
        if len(qwen_scale) >= 2:
            xs = [r["params_b"] for r in qwen_scale]
            ax.plot(
                xs,
                [r["pc_65_256_standalone_bs_auroc"] for r in qwen_scale],
                color="#009E73",
                marker="*",
                markersize=8,
                ls=":",
                lw=1.8,
                label="PC 65..256 latent",
            )
            ax.plot(
                xs,
                [r["arms"]["O*"]["wdi_bs"] for r in qwen_scale],
                color="#0072B2",
                marker="D",
                lw=2.1,
                label="FWSP $O^*$",
            )
            ax.plot(
                xs,
                [r["arms"]["hard"]["wdi_bs"] for r in qwen_scale],
                color="#E69F00",
                marker="s",
                ls="--",
                lw=1.7,
                label="FWSP hard ($d$)",
            )
            ax.plot(
                xs,
                [r["arms"]["o_uni"]["wdi_bs"] for r in qwen_scale],
                color="#1A1A1A",
                marker="o",
                ls="-.",
                lw=1.6,
                label="$O_{\\mathrm{uni}}$ (SFT)",
            )
            ax.plot(
                xs,
                [r["arms"]["placebo"]["wdi_bs"] for r in qwen_scale],
                color="#CC79A7",
                marker="v",
                ls=":",
                lw=1.5,
                label="FWSP placebo",
            )
            ax.set_xscale("log")
            ax.set_xticks(xs, [f"{v:g}B" for v in xs])
            ax.set_title(f"(b) Qwen3 Scaling Law ({min(xs):g}B → {max(xs):g}B)")
        else:
            xs = [r["params_b"] for r in rows]
            ax.scatter(
                xs,
                [r["arms"]["O*"]["wdi_bs"] for r in rows],
                color="#0072B2",
                marker="D",
                s=50,
                label="FWSP $O^*$",
            )
            ax.scatter(
                xs,
                [r["arms"]["o_uni"]["wdi_bs"] for r in rows],
                color="#1A1A1A",
                marker="o",
                s=42,
                label="$O_{\\mathrm{uni}}$",
            )
            ax.set_title("(b) Blind-Spot AUROC vs. Model Size")
        ax.axhline(0.50, color="#999999", ls=":", lw=0.8)
        ax.set_xlabel("Parameters (billions, log scale)")
        ax.set_ylabel("DeepSeek-v4 WDI Blind-Spot AUROC")
        ax.set_ylim(0.38, 0.96)
        ax.legend(
            loc="lower right", fontsize=6.6, frameon=True, framealpha=0.94, edgecolor="#CCCCCC"
        )

        out_dir.mkdir(parents=True, exist_ok=True)
        saved = []
        for ext in ("pdf", "png"):
            p = out_dir / f"fig_wsp_scaling_and_multilab.{ext}"
            fig.savefig(p, dpi=300, facecolor="#FFFFFF")
            saved.append(str(p))
        plt.close(fig)
    return saved


def render_md(rows: list[dict[str, Any]]) -> str:
    n_labs = len({r["lab"] for r in rows})
    tot_pairs = len(rows) * 6
    tot_mono = sum(r["monoculture_pos_of_6"] for r in rows)
    tot_comm = sum(r["committee_pos_of_6"] for r in rows)
    tot_beats_base = sum(
        1 for r in rows if r["arms"]["O*"]["wdi_bs"] > r["arms"]["o_uni"]["wdi_bs"]
    )
    tot_beats_plac = sum(
        1 for r in rows if r["arms"]["O*"]["wdi_bs"] > r["arms"]["placebo"]["wdi_bs"]
    )
    tot_beats_hard = sum(1 for r in rows if r["arms"]["O*"]["wdi_bs"] > r["arms"]["hard"]["wdi_bs"])
    tot_p05 = sum(1 for r in rows if r["perm_5x5_auc"]["p_exact_high"] <= 0.05)
    tot_p0083 = sum(1 for r in rows if r["perm_5x5_auc"]["p_exact_high"] <= 0.0085)

    lines = [
        f"# Unified Cross-Architecture & Scaling Report ({len(rows)} Models, {n_labs} Labs)",
        "",
        f"- **SFT monoculture (`Δφ > 0`):** **`{tot_mono}/{tot_pairs}`** model pairs.",
        f"- **FWSP `O*` beats `O_uni`:** **`{tot_beats_base}/{len(rows)}`** | beats `placebo`: **`{tot_beats_plac}/{len(rows)}`** | beats `hard`: **`{tot_beats_hard}/{len(rows)}`**.",
        f"- **5x5 cross-generator specificity (`Δ wdi BS AUROC`):** **`{tot_p05}/{len(rows)}`** at `p <= 0.05` (**`{tot_p0083}/{len(rows)}`** at minimum possible `p = 1/120 = 0.0083`).",
        f"- **Single-vector 6-model committee (`Δ > 0`, incl. held-out `GLM-5.2*`):** **`{tot_comm}/{tot_pairs}`** pairs.",
        "",
        "| Model | Lab | Params | Seeds | Mono (/6) | `PC 65..256` | `O_uni` BS | `placebo` | `hard` | **`O*` BS** | `ΔAcc` (pp) | `50/50` Δ (pp) | `fam x lbl` `p` | 5x5 diag/off (`p`) | Comm (/6) | GPU `max|Δ|` |",
        "|---|---|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---|:---:|---:|",
    ]
    for r in sorted(rows, key=lambda x: (-x["params_b"], x["display_name"])):
        a = r["arms"]
        pa = r["perm_5x5_auc"]
        pv = r["physical_verify"]
        um = f"{pv['untouched_max_diff']:.1e}" if pv else "n/a"
        lines.append(
            f"| `{r['display_name']}` | {r['lab']} | {r['params_b']:.2f}B | {r['n_seeds']} | "
            f"{r['monoculture_pos_of_6']}/6 | {r['pc_65_256_standalone_bs_auroc']:.3f} | "
            f"{a['o_uni']['wdi_bs']:.3f} | {a['placebo']['wdi_bs']:.3f} | {a['hard']['wdi_bs']:.3f} | "
            f"**{a['O*']['wdi_bs']:.3f}** | {(a['O*']['acc'] - a['o_uni']['acc']) * 100:+.2f} | "
            f"{(a['O*']['c50'] - a['o_uni']['c50']) * 100:+.1f} | `{r['perm_null_famlbl_max_p']:.4f}` | "
            f"{pa['diag_mean']:+.3f}/{pa['off_diag_mean']:+.3f} (`{pa['p_exact_high']:.4f}`) | "
            f"{r['committee_pos_of_6']}/6 | `{um}` |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--combined-dir", type=Path, default=Path("results/independence-colab/combined"))
    p.add_argument("--rigor-dir", type=Path, default=Path("results/independence-wsp-rigor"))
    p.add_argument(
        "--payload",
        type=Path,
        default=Path("results/independence-colab/colab_train_val_payload.json.gz"),
    )
    p.add_argument("--n-perm", type=int, default=2000)
    args = p.parse_args()

    rg = _load_rigor()
    with gzip.open(args.payload, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    tr_rows, va_rows = payload["train_rows"], payload["val_rows"]
    assert_no_test_split([r["split"] for r in tr_rows + va_rows])

    valid_ids = {r["claim_id"] for r in tr_rows + va_rows}
    err_rates, _ = rg._load_per_model_rates(
        [
            Path("results/independence-phase1/run.jsonl"),
            Path("results/independence-phase1-g2/run.jsonl"),
        ],
        valid_ids,
    )
    tr_ids = [r["claim_id"] for r in tr_rows]
    va_ids = [r["claim_id"] for r in va_rows]
    y_tr = np.array([1.0 if r["label"] == "true" else 0.0 for r in tr_rows])
    y_va = np.array([1.0 if r["label"] == "true" else 0.0 for r in va_rows])
    fam_va = np.array([r["family"] for r in va_rows])
    eg_tr = np.array([float(r["e_G"]) for r in tr_rows])
    eg_va = np.array([float(r["e_G"]) for r in va_rows])
    d_tr_ds = np.array([float(r["d"]) for r in tr_rows])
    epl_tr = np.array([float(r["e_placebo"]) for r in tr_rows])
    eg_res_tr = np.array([float(r.get("e_G_resid_d", 0.0)) for r in tr_rows])
    if np.std(eg_res_tr) <= 1e-12:
        eg_res_tr = rg._residualize_1d(eg_tr, d_tr_ds)
    epl_res_tr = rg._residualize_1d(epl_tr, d_tr_ds)
    e_tr = {m: np.array([err_rates[m].get(c, np.nan) for c in tr_ids]) for m in rg.TRAIN_MODELS}
    e_va = {m: np.array([err_rates[m].get(c, np.nan) for c in va_ids]) for m in rg.ALL_VAL_MODELS}
    for dct in (e_tr, e_va):
        for m, arr in dct.items():
            if np.any(np.isnan(arr)):
                dct[m] = np.where(np.isnan(arr), float(np.nanmean(arr)), arr)

    rng = np.random.default_rng(2027)
    rows: list[dict[str, Any]] = []

    # Primary Qwen3-8B (all available seeds)
    q_seeds = [
        args.combined_dir / f"o_uni_hidden_states_s{s}.npz"
        for s in (42, 43, 44)
        if (args.combined_dir / f"o_uni_hidden_states_s{s}.npz").exists()
    ]
    if q_seeds and (args.combined_dir / "o0_hidden_states_train_val.npz").exists():
        rows.append(
            _evaluate_backbone(
                rg,
                "qwen3_8b",
                args.combined_dir / "o0_hidden_states_train_val.npz",
                q_seeds,
                args.rigor_dir / "physical_lm_head_verification_qwen3_8b_s42.json",
                tr_rows,
                va_rows,
                e_tr,
                e_va,
                y_tr,
                y_va,
                fam_va,
                eg_tr,
                eg_va,
                d_tr_ds,
                eg_res_tr,
                epl_res_tr,
                args.n_perm,
                rng,
            )
        )

    # All cross-architecture pairs inside rigor_dir/xarch/
    xdir = args.rigor_dir / "xarch"
    for ou_p in sorted(xdir.glob("xarch_*_ouni_s42.npz")):
        tag = ou_p.name.removeprefix("xarch_").removesuffix("_ouni_s42.npz")
        o0_p = xdir / f"xarch_{tag}_o0.npz"
        if not o0_p.exists():
            continue
        phys_p = args.rigor_dir / f"physical_lm_head_verification_{tag}_s42.json"
        rows.append(
            _evaluate_backbone(
                rg,
                tag,
                o0_p,
                [ou_p],
                phys_p if phys_p.exists() else None,
                tr_rows,
                va_rows,
                e_tr,
                e_va,
                y_tr,
                y_va,
                fam_va,
                eg_tr,
                eg_va,
                d_tr_ds,
                eg_res_tr,
                epl_res_tr,
                args.n_perm,
                rng,
            )
        )

    (args.rigor_dir / "all_architectures_report.json").write_text(
        json.dumps({"models": rows}, indent=2) + "\n"
    )
    md = render_md(rows)
    (args.rigor_dir / "ALL_ARCHITECTURES_REPORT.md").write_text(md)
    figs = make_multilab_scaling_figure(rows, args.rigor_dir / "figures")
    print(md)
    print("Saved figures:", figs)


if __name__ == "__main__":
    main()

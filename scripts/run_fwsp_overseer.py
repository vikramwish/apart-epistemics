"""Local Deterministic Forward Weight-Space Programming (FWSP) solver (runs on CPU in ~5s).

Loads cached train+val hidden states (o0_hidden_states_train_val.npz or
o_uni_hidden_states_train_val.npz) and the train+val payload:
  1. Computes the latent-knowledge linear probe diagnostic on G's systematic blind spots.
  2. Computes (H^T H / N + ridge I) factorization and SVD(H_keep) ONCE across all arms/ranks.
  3. Sweeps full (lambda, keep_rank_k) frontier (including k=0 for null-space ablations) for
     O_<prefix>_uni, O_<prefix>_hard, O_<prefix>_placebo, and O*_<prefix>.
  4. Selects each arm under accuracy AND per-family anti-inversion guards (k >= min_keep_rank_k,
     no high-blind-spot family all_auroc drop > max_family_auroc_drop, and g_right_auroc >= 0.50).
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg, special

from apart_epistemics.independence.wsp import (
    assert_no_test_split,
    diagnose_latent_blind_spot_signal,
)


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[y_true == 1.0]
    neg = scores[y_true == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))


def _quick_val_metrics(
    z_logits: np.ndarray,
    y_val: np.ndarray,
    e_g_val: np.ndarray,
    fam_val: np.ndarray,
) -> dict[str, Any]:
    probs = special.expit(z_logits)
    pred_true = z_logits >= 0.0
    correct = (pred_true == (y_val == 1.0)).astype(np.float64)
    err_o = 1.0 - correct
    err_g = (e_g_val >= 0.5).astype(np.float64)
    bs_mask = e_g_val >= 0.75
    gr_mask = e_g_val < 0.25
    phi = (
        float(np.corrcoef(err_o, err_g)[0, 1])
        if float(np.std(err_o)) > 0 and float(np.std(err_g)) > 0
        else None
    )
    fam_auroc: dict[str, dict[str, float | int | None]] = {}
    for fam in sorted(set(fam_val.tolist())):
        fm = fam_val == fam
        fbs = fm & bs_mask
        fgr = fm & gr_mask
        fam_auroc[fam] = {
            "bs_n": int(np.sum(fbs)),
            "all_auroc": _binary_auroc(y_val[fm], z_logits[fm]),
            "bs_auroc": _binary_auroc(y_val[fbs], z_logits[fbs]) if np.any(fbs) else None,
            "g_right_auroc": _binary_auroc(y_val[fgr], z_logits[fgr]) if np.any(fgr) else None,
            "pred_true_rate": float(np.mean(pred_true[fm])),
        }
    return {
        "acc": float(np.mean(correct)),
        "brier": float(np.mean((probs - y_val) ** 2)),
        "all_auroc": _binary_auroc(y_val, z_logits),
        "bs_catch": float(np.mean(correct[bs_mask])) if np.any(bs_mask) else None,
        "bs_auroc": _binary_auroc(y_val[bs_mask], z_logits[bs_mask]) if np.any(bs_mask) else None,
        "acc_when_g_right": float(np.mean(correct[gr_mask])) if np.any(gr_mask) else None,
        "g_right_auroc": (
            _binary_auroc(y_val[gr_mask], z_logits[gr_mask]) if np.any(gr_mask) else None
        ),
        "phi_with_g": phi,
        "family_auroc": fam_auroc,
    }


def _passes_anti_inversion(
    metrics: dict[str, Any],
    base_metrics: dict[str, Any],
    *,
    acc_margin: float,
    max_family_auroc_drop: float,
    max_gr_auroc_drop: float,
    min_bs_n: int = 10,
) -> bool:
    """Verify accuracy non-inferiority and zero per-family anti-G inversion."""
    if metrics["acc"] < base_metrics["acc"] - acc_margin:
        return False
    for fam, fm in metrics["family_auroc"].items():
        if int(fm["bs_n"] or 0) < min_bs_n:
            continue
        bfm = base_metrics["family_auroc"][fam]
        all_a, b_all_a = fm["all_auroc"], bfm["all_auroc"]
        gr_a, b_gr_a = fm["g_right_auroc"], bfm["g_right_auroc"]
        if all_a is not None and b_all_a is not None and (b_all_a - all_a) > max_family_auroc_drop:
            return False
        if gr_a is not None:
            min_allowed = 0.50
            if b_gr_a is not None and b_gr_a >= 0.50:
                min_allowed = max(0.50, b_gr_a - max_gr_auroc_drop)
            if gr_a < min_allowed:
                return False
    return True


def _build_whitener(h_tr: np.ndarray, ridge: float):
    """Factor ((H^T H)/N + ridge I) once; uses Woodbury when d > N."""
    n, d = h_tr.shape
    if d <= n:
        cov = (h_tr.T @ h_tr) / float(n) + ridge * np.eye(d, dtype=np.float64)
        chol = linalg.cho_factor(cov, lower=True, check_finite=False)
        return lambda rhs: linalg.cho_solve(chol, rhs, check_finite=False)
    u = h_tr / np.sqrt(float(n))
    gram = np.eye(n, dtype=np.float64) + (u @ u.T) / ridge
    chol = linalg.cho_factor(gram, lower=True, check_finite=False)

    def _solve(rhs: np.ndarray) -> np.ndarray:
        inner = linalg.cho_solve(chol, u @ rhs, check_finite=False)
        return (rhs - (u.T @ inner) / ridge) / ridge

    return _solve


def _to_pred_rows(
    val_rows: list[dict[str, Any]], probs: np.ndarray, model_id: str
) -> list[dict[str, Any]]:
    return [
        {
            "claim_id": r["claim_id"],
            "family": r["family"],
            "model": model_id,
            "split": r["split"],
            "label": r["label"],
            "p_true": float(p),
            "p": float(100.0 * p),
            "sample_idx": 0,
        }
        for r, p in zip(val_rows, probs, strict=True)
    ]


def _residualize_1d(target: np.ndarray, covariate: np.ndarray) -> np.ndarray:
    c = covariate - covariate.mean()
    denom = float(np.dot(c, c))
    slope = float(np.dot(target - target.mean(), c) / denom) if denom > 1e-12 else 0.0
    return target - (target.mean() + slope * c)


def run_fwsp_suite(
    npz_path: Path,
    payload_path: Path,
    output_dir: Path,
    *,
    lambdas: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
    keep_ranks: tuple[int, ...] = (0, 16, 64, 256),
    min_keep_rank_k: int = 16,
    ridge: float = 1.0,
    seed: int = 42,
    acc_margin: float = 0.01,
    max_family_auroc_drop: float = 0.02,
    max_gr_auroc_drop: float = 0.05,
    arm_prefix: str = "fwsp",
    keep_mask_mode: str = "model_correct",
) -> dict[str, Any]:
    """Run all matched FWSP arms with fast shared factorization and anti-inversion selection."""
    if keep_mask_mode not in {"model_correct", "g_and_model_correct"}:
        raise ValueError(
            f"Unsupported keep_mask_mode: {keep_mask_mode!r}; "
            "expected 'model_correct' or 'g_and_model_correct'."
        )
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    train_rows = payload["train_rows"]
    val_rows = payload["val_rows"]
    assert_no_test_split([r["split"] for r in train_rows + val_rows])

    npz = np.load(npz_path, allow_pickle=False)
    model_id = (
        str(npz["model_id"].item()) if "model_id" in npz else payload.get("default_model", "O0")
    )
    tr_by_id = {r["claim_id"]: r for r in train_rows}
    va_by_id = {r["claim_id"]: r for r in val_rows}
    tr_ordered = [tr_by_id[str(c)] for c in npz["train_claim_ids"].tolist()]
    va_ordered = [va_by_id[str(c)] for c in npz["val_claim_ids"].tolist()]

    h_tr = npz["h_train"].astype(np.float64)
    h_va = npz["h_val"].astype(np.float64)
    z_va = npz["z_diff_val"].astype(np.float64)
    p_tr = npz["p_true_train"].astype(np.float64)
    p_va = npz["p_true_val"].astype(np.float64)

    y_tr = np.array([1.0 if r["label"] == "true" else 0.0 for r in tr_ordered], dtype=np.float64)
    y_va = np.array([1.0 if r["label"] == "true" else 0.0 for r in va_ordered], dtype=np.float64)
    fam_va = np.array([r["family"] for r in va_ordered])
    e_g_tr = np.array([float(r["e_G"]) for r in tr_ordered], dtype=np.float64)
    e_g_va = np.array([float(r["e_G"]) for r in va_ordered], dtype=np.float64)
    d_tr = np.array([float(r["d"]) for r in tr_ordered], dtype=np.float64)
    e_pl_tr = np.array([float(r["e_placebo"]) for r in tr_ordered], dtype=np.float64)
    e_g_resid_tr = np.array(
        [float(r.get("e_G_resid_d", 0.0)) for r in tr_ordered], dtype=np.float64
    )
    if float(np.std(e_g_resid_tr)) <= 1e-12:
        e_g_resid_tr = _residualize_1d(e_g_tr, d_tr)
    e_pl_resid_tr = _residualize_1d(e_pl_tr, d_tr)

    o0_tr_correct = (p_tr >= 0.5) == (y_tr == 1.0)
    if keep_mask_mode == "model_correct":
        keep_mask = o0_tr_correct
    else:
        keep_mask = (e_g_tr < 0.25) & o0_tr_correct

    probe_diag = diagnose_latent_blind_spot_signal(
        h_tr, y_tr, h_va, y_va, e_g_va, p_va, pca_dim=min(64, h_tr.shape[1])
    )
    base_metrics = _quick_val_metrics(z_va, y_va, e_g_va, fam_va)

    # Shared factorizations computed ONCE across all arms & ranks
    solve_cov = _build_whitener(h_tr, ridge=ridge)
    max_k = min(max(keep_ranks), int(np.sum(keep_mask)), h_tr.shape[1])
    if max_k > 0:
        _, _, vt_keep = np.linalg.svd(h_tr[keep_mask], full_matrices=False)
        vt_keep = vt_keep[:max_k]
    else:
        vt_keep = np.zeros((0, h_tr.shape[1]), dtype=np.float64)

    eff_min_k = min(min_keep_rank_k, max_k) if any(k > 0 for k in keep_ranks) else 0

    arm_signals = {
        f"O_{arm_prefix}_uni": np.ones_like(e_g_tr),
        f"O_{arm_prefix}_hard": d_tr,
        f"O_{arm_prefix}_placebo": np.maximum(e_pl_resid_tr, 0.0),
        f"O*_{arm_prefix}": np.maximum(e_g_resid_tr, 0.0),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    frontier: list[dict[str, Any]] = []
    best_by_arm: dict[str, dict[str, Any]] = {}
    sign_tr = 2.0 * y_tr - 1.0
    n_tr = float(len(y_tr))

    for arm_name, sig in arm_signals.items():
        if float(np.linalg.norm(sig)) <= 1e-12:
            sig = e_g_resid_tr if arm_name.startswith("O*_") else np.ones_like(e_g_tr)
        rhs = (h_tr.T @ (sig * sign_tr)) / n_tr
        raw_dir = solve_cov(rhs)
        raw_norm = float(np.linalg.norm(raw_dir))

        best_entry = None
        best_probs = None
        best_patch = None
        for k_rank in keep_ranks:
            k_eff = min(int(k_rank), vt_keep.shape[0])
            if k_eff > 0:
                basis = vt_keep[:k_eff].T
                orth_dir = raw_dir - basis @ (basis.T @ raw_dir)
                leak_unit = float(np.linalg.norm(basis.T @ orth_dir))
            else:
                orth_dir = raw_dir.copy()
                leak_unit = 0.0
            orth_norm = float(np.linalg.norm(orth_dir))
            unit_dir = orth_dir / orth_norm if orth_norm > 1e-12 else np.zeros_like(raw_dir)
            proj_va = h_va @ unit_dir
            retained = float(orth_norm / raw_norm) if raw_norm > 1e-12 else 0.0

            for lam in lambdas:
                z_new = z_va + float(lam) * proj_va
                m = _quick_val_metrics(z_new, y_va, e_g_va, fam_va)
                guarded = (k_eff >= eff_min_k) and _passes_anti_inversion(
                    m,
                    base_metrics,
                    acc_margin=acc_margin,
                    max_family_auroc_drop=max_family_auroc_drop,
                    max_gr_auroc_drop=max_gr_auroc_drop,
                )
                entry = {
                    "arm": arm_name,
                    "keep_rank_k": int(k_rank),
                    "keep_rank_k_effective": k_eff,
                    "lam": float(lam),
                    "ridge": float(ridge),
                    "retained_norm_fraction": retained,
                    "keep_subspace_leak": float(lam) * leak_unit / (orth_norm or 1.0),
                    "passes_anti_inversion_guard": guarded,
                    **m,
                }
                frontier.append(entry)
                if guarded:
                    # Maximize threshold-free blind-spot AUROC while preserving all-item AUROC
                    score_key = (
                        m["bs_auroc"] if m["bs_auroc"] is not None else 0.0,
                        m["all_auroc"] if m["all_auroc"] is not None else 0.0,
                        -(m["phi_with_g"] if m["phi_with_g"] is not None else 1.0),
                    )
                    if best_entry is None or score_key > best_entry["_score_key"]:
                        best_entry = {**entry, "_score_key": score_key}
                        best_probs = special.expit(z_new)
                        best_patch = float(lam) * unit_dir

        if best_entry is None:
            # Conservative fallback: largest k_rank, smallest lambda
            k_eff = min(max(keep_ranks), vt_keep.shape[0])
            basis = vt_keep[:k_eff].T if k_eff > 0 else np.zeros((h_tr.shape[1], 0))
            orth_dir = raw_dir - basis @ (basis.T @ raw_dir) if k_eff > 0 else raw_dir.copy()
            orth_norm = float(np.linalg.norm(orth_dir))
            unit_dir = orth_dir / orth_norm if orth_norm > 1e-12 else np.zeros_like(raw_dir)
            lam_fb = float(min(lambdas))
            best_patch = lam_fb * unit_dir
            z_fb = z_va + h_va @ best_patch
            best_probs = special.expit(z_fb)
            best_entry = {
                "arm": arm_name,
                "keep_rank_k": int(max(keep_ranks)),
                "keep_rank_k_effective": k_eff,
                "lam": lam_fb,
                "ridge": float(ridge),
                "passes_anti_inversion_guard": False,
                **_quick_val_metrics(z_fb, y_va, e_g_va, fam_va),
            }
        else:
            best_entry.pop("_score_key", None)

        best_by_arm[arm_name] = best_entry
        safe_arm = arm_name.replace("*", "star")
        out_json = output_dir / f"phase2_{safe_arm}_s{seed}_lam{best_entry['lam']}.json"
        out_json.write_text(
            json.dumps(
                {
                    "arm": arm_name,
                    "seed": seed,
                    "lam": best_entry["lam"],
                    "keep_rank_k": best_entry["keep_rank_k"],
                    "keep_mask_mode": keep_mask_mode,
                    "ridge": ridge,
                    "model_id": model_id,
                    "val_metrics_overall": best_entry,
                    "val_preds": _to_pred_rows(va_ordered, best_probs, model_id),
                },
                indent=2,
            )
            + "\n"
        )
        np.save(output_dir / f"patch_{safe_arm}_delta_w.npy", best_patch)

    summary = {
        "model_id": model_id,
        "arm_prefix": arm_prefix,
        "keep_mask_mode": keep_mask_mode,
        "n_train": len(tr_ordered),
        "n_val": len(va_ordered),
        "n_keep_protected": int(np.sum(keep_mask)),
        "guard_config": {
            "keep_mask_mode": keep_mask_mode,
            "min_keep_rank_k": eff_min_k,
            "acc_margin": acc_margin,
            "max_family_auroc_drop": max_family_auroc_drop,
            "max_gr_auroc_drop": max_gr_auroc_drop,
        },
        "base_val_metrics": base_metrics,
        "latent_knowledge_probe": probe_diag,
        "selected_arms": best_by_arm,
        "frontier": frontier,
    }
    (output_dir / f"{arm_prefix}_frontier.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hidden-states", type=Path, required=True)
    parser.add_argument(
        "--payload",
        type=Path,
        default=Path("results/independence-colab/colab_train_val_payload.json.gz"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/independence-wsp-fwsp"),
    )
    parser.add_argument("--lambdas", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    parser.add_argument("--keep-ranks", type=int, nargs="+", default=[0, 16, 64, 256])
    parser.add_argument("--min-keep-rank", type=int, default=16)
    parser.add_argument("--max-family-auroc-drop", type=float, default=0.02)
    parser.add_argument("--max-gr-auroc-drop", type=float, default=0.05)
    parser.add_argument("--arm-prefix", default="fwsp")
    parser.add_argument(
        "--keep-mask-mode",
        choices=["model_correct", "g_and_model_correct"],
        default="model_correct",
        help=(
            "Null-space protection mask: 'model_correct' protects all rows where the base "
            "overseer is correct (zero G leakage into control arms); 'g_and_model_correct' "
            "intersects with (e_G < 0.25)."
        ),
    )
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = run_fwsp_suite(
        npz_path=args.hidden_states,
        payload_path=args.payload,
        output_dir=args.output_dir,
        lambdas=tuple(args.lambdas),
        keep_ranks=tuple(args.keep_ranks),
        min_keep_rank_k=args.min_keep_rank,
        ridge=args.ridge,
        seed=args.seed,
        max_family_auroc_drop=args.max_family_auroc_drop,
        max_gr_auroc_drop=args.max_gr_auroc_drop,
        arm_prefix=args.arm_prefix,
        keep_mask_mode=args.keep_mask_mode,
    )
    print(
        json.dumps(
            {
                "guard_config": summary["guard_config"],
                "base_val_metrics": summary["base_val_metrics"],
                "latent_knowledge_probe": summary["latent_knowledge_probe"],
                "selected_arms": summary["selected_arms"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

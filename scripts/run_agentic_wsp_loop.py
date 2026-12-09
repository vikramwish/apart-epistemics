"""Agentic Weight-Space Programming (AWSP) sandbox and sparse patch verifier.

Supports three reproducible modes on cached O0 hidden states + lm_head readout contrast
(and compatible with any weight-dictionary eval target, e.g. Track B copy-head surgery):
  1. --mode dossier: emit a compact JSON weight/feature inspection dossier + LLM system prompt
     so a frontier LLM agent can inspect blind-spot vs. G-right coordinates and author JSON
     WeightPatchSpec patches without raw tensor dumps.
  2. --mode apply-json --patch-json <file>: deterministically validate, budget-check
     (<= max_changed_param_fraction, <= max_rel_l2_norm), accuracy-guard, and atomically
     evaluate one or more LLM-authored WeightPatchSpec JSON patches with append-only logging.
  3. --mode sparse-search: iterative sparse coordinate/subspace baseline loop proposing
     bounded ultra-sparse delta edits (<= k_coords parameters per round) verified through the
     exact same apply_and_verify_patch contract.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy import special

from apart_epistemics.independence.wsp import (
    WeightPatchOp,
    WeightPatchSpec,
    apply_and_verify_patch,
    assert_no_test_split,
)


def build_readout_dossier(
    h_train: np.ndarray,
    y_train: np.ndarray,
    e_g_train: np.ndarray,
    w_delta: np.ndarray,
    total_model_params: int,
    *,
    top_k: int = 32,
) -> dict[str, Any]:
    """Identify the top hidden-state dimensions separating TRUE/FALSE on G blind spots vs G-right."""
    blind = e_g_train >= 0.75
    right = e_g_train < 0.25
    sign = 2.0 * y_train - 1.0
    contrib = h_train * sign[:, None]

    mu_b = contrib[blind].mean(axis=0) if np.any(blind) else np.zeros(h_train.shape[1])
    sd_b = contrib[blind].std(axis=0) + 1e-6 if np.any(blind) else np.ones(h_train.shape[1])
    mu_r = contrib[right].mean(axis=0) if np.any(right) else np.zeros(h_train.shape[1])
    sd_r = contrib[right].std(axis=0) + 1e-6 if np.any(right) else np.ones(h_train.shape[1])

    # High selectivity score: strong signed truth signal on G blind spots, quiet variance on G-right
    blind_t = mu_b / sd_b
    right_rms = (
        np.sqrt(np.mean(h_train[right] ** 2, axis=0)) + 1e-6
        if np.any(right)
        else np.ones(h_train.shape[1])
    )
    selectivity = np.abs(blind_t) / np.maximum(right_rms, 0.25)
    top_idx = np.argsort(selectivity)[::-1][:top_k]

    features = [
        {
            "dim": int(idx),
            "current_w_delta": float(w_delta[idx]),
            "blind_signed_mean": float(mu_b[idx]),
            "blind_t_stat": float(blind_t[idx]),
            "g_right_signed_mean": float(mu_r[idx]),
            "g_right_rms": float(right_rms[idx]),
            "selectivity_score": float(selectivity[idx]),
            "suggested_delta_sign": 1 if mu_b[idx] >= 0 else -1,
        }
        for idx in top_idx
    ]
    return {
        "tensor": "w_delta",
        "hidden_dim": int(h_train.shape[1]),
        "total_model_params": int(total_model_params),
        "n_train": int(h_train.shape[0]),
        "n_blind": int(np.sum(blind)),
        "n_g_right": int(np.sum(right)),
        "w_delta_l2": float(np.linalg.norm(w_delta)),
        "top_selective_dims": features,
        "patch_schema_hint": {
            "patch_id": "awsp_round1",
            "rationale": "Sparse edit targeting G blind-spot dimensions with low G-right RMS.",
            "operations": [
                {
                    "tensor": "w_delta",
                    "op": "sparse_delta",
                    "indices": [[0], [1]],
                    "values": [0.05, -0.05],
                }
            ],
        },
    }


def _make_val_evaluator(
    h_val: np.ndarray,
    z_base_val: np.ndarray,
    w_delta_base: np.ndarray,
    y_val: np.ndarray,
    e_g_val: np.ndarray,
):
    err_g = (e_g_val >= 0.5).astype(np.float64)
    bs_mask = e_g_val >= 0.75
    gr_mask = e_g_val < 0.25

    def _eval(weights: dict[str, np.ndarray]) -> dict[str, float]:
        dw = weights["w_delta"] - w_delta_base
        probs = special.expit(z_base_val + h_val @ dw)
        correct = ((probs >= 0.5) == (y_val == 1.0)).astype(np.float64)
        err_o = 1.0 - correct
        phi = (
            float(np.corrcoef(err_o, err_g)[0, 1])
            if float(np.std(err_o)) > 0 and float(np.std(err_g)) > 0
            else 0.0
        )
        obs_co = float(np.mean(err_o * e_g_val))
        return {
            "acc": float(np.mean(correct)),
            "brier": float(np.mean((probs - y_val) ** 2)),
            "bs_catch": float(np.mean(correct[bs_mask])) if np.any(bs_mask) else 0.0,
            "acc_when_g_right": float(np.mean(correct[gr_mask])) if np.any(gr_mask) else 0.0,
            "phi_with_g": phi,
            "obs_co_error": obs_co,
        }

    return _eval


def run_agentic_wsp(
    npz_path: Path,
    payload_path: Path,
    output_dir: Path,
    *,
    mode: str = "sparse-search",
    patch_json: Path | None = None,
    max_changed_param_fraction: float = 0.001,
    max_rel_l2_norm: float = 0.25,
    max_guard_drop: float = 0.01,
    k_coords_per_round: int = 8,
    rounds: int = 4,
    step_scales: tuple[float, ...] = (0.05, 0.15, 0.35),
    seed: int = 42,
    arm_prefix: str = "awsp",
) -> dict[str, Any]:
    """Execute the AWSP dossier / verification / sparse-search workflow."""
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    train_rows = payload["train_rows"]
    val_rows = payload["val_rows"]
    assert_no_test_split([r["split"] for r in train_rows + val_rows])

    npz = np.load(npz_path, allow_pickle=False)
    model_id = str(npz["model_id"].item()) if "model_id" in npz else "O0"
    total_model_params = (
        int(npz["total_model_params"].item())
        if "total_model_params" in npz
        else int(npz["h_train"].shape[1])
    )
    tr_by_id = {r["claim_id"]: r for r in train_rows}
    va_by_id = {r["claim_id"]: r for r in val_rows}
    tr_ordered = [tr_by_id[str(c)] for c in npz["train_claim_ids"].tolist()]
    va_ordered = [va_by_id[str(c)] for c in npz["val_claim_ids"].tolist()]

    h_tr = npz["h_train"].astype(np.float64)
    h_va = npz["h_val"].astype(np.float64)
    z_va = npz["z_diff_val"].astype(np.float64)
    w_delta_base = npz["w_delta"].astype(np.float64)

    y_tr = np.array([1.0 if r["label"] == "true" else 0.0 for r in tr_ordered], dtype=np.float64)
    y_va = np.array([1.0 if r["label"] == "true" else 0.0 for r in va_ordered], dtype=np.float64)
    e_g_tr = np.array([float(r["e_G"]) for r in tr_ordered], dtype=np.float64)
    e_g_va = np.array([float(r["e_G"]) for r in va_ordered], dtype=np.float64)

    output_dir.mkdir(parents=True, exist_ok=True)
    dossier = build_readout_dossier(
        h_tr,
        y_tr,
        e_g_tr,
        w_delta_base,
        total_model_params,
        top_k=max(32, k_coords_per_round * rounds),
    )
    (output_dir / f"{arm_prefix}_readout_dossier.json").write_text(
        json.dumps(dossier, indent=2) + "\n"
    )

    if mode == "dossier":
        return {
            "mode": "dossier",
            "dossier_path": str(output_dir / f"{arm_prefix}_readout_dossier.json"),
        }

    eval_fn = _make_val_evaluator(h_va, z_va, w_delta_base, y_va, e_g_va)
    current_weights = {"w_delta": w_delta_base.copy()}
    current_metrics = eval_fn(current_weights)
    base_metrics = dict(current_metrics)
    audit_log = output_dir / (
        "patch_history.jsonl" if arm_prefix == "awsp" else f"{arm_prefix}_patch_history.jsonl"
    )
    accepted_ids: list[str] = []

    if mode == "apply-json":
        if patch_json is None:
            raise ValueError("--patch-json is required when --mode apply-json")
        raw = json.loads(patch_json.read_text())
        specs = (
            [WeightPatchSpec.from_dict(item) for item in raw]
            if isinstance(raw, list)
            else [WeightPatchSpec.from_dict(raw)]
        )
        for spec in specs:
            outcome = apply_and_verify_patch(
                current_weights,
                spec,
                eval_fn,
                baseline_metrics=current_metrics,
                total_model_params=total_model_params,
                max_changed_param_fraction=max_changed_param_fraction,
                max_rel_l2_norm=max_rel_l2_norm,
                primary_metric="obs_co_error",
                lower_is_better=True,
                guard_metric="acc",
                max_guard_drop=max_guard_drop,
                audit_log_path=audit_log,
            )
            if outcome["accepted"]:
                current_weights = outcome["weights"]
                current_metrics = outcome["candidate_metrics"]
                accepted_ids.append(spec.patch_id)
    elif mode == "sparse-search":
        dims = dossier["top_selective_dims"]
        w_scale = max(float(np.linalg.norm(w_delta_base)) / np.sqrt(len(w_delta_base)), 1e-3)
        for rnd in range(rounds):
            chunk = dims[rnd * k_coords_per_round : (rnd + 1) * k_coords_per_round]
            if not chunk:
                break
            indices = [[int(f["dim"])] for f in chunk]
            for sc in step_scales:
                values = [float(sc * w_scale * f["suggested_delta_sign"]) for f in chunk]
                spec = WeightPatchSpec(
                    patch_id=f"sparse_r{rnd + 1}_sc{sc}",
                    author="deterministic_awsp_baseline",
                    rationale=f"Round {rnd + 1}: top-{len(chunk)} G-blind-spot selective readout dims at scale {sc}.",
                    operations=[
                        WeightPatchOp(
                            tensor="w_delta",
                            op="sparse_delta",
                            indices=indices,
                            values=values,
                        )
                    ],
                )
                # Guard cumulative drop relative to unpatched base accuracy
                allowed_drop = max(
                    0.0, max_guard_drop - (base_metrics["acc"] - current_metrics["acc"])
                )
                outcome = apply_and_verify_patch(
                    current_weights,
                    spec,
                    eval_fn,
                    baseline_metrics=current_metrics,
                    total_model_params=total_model_params,
                    max_changed_param_fraction=max_changed_param_fraction,
                    max_rel_l2_norm=max_rel_l2_norm,
                    primary_metric="obs_co_error",
                    lower_is_better=True,
                    guard_metric="acc",
                    max_guard_drop=allowed_drop,
                    audit_log_path=audit_log,
                )
                if outcome["accepted"]:
                    current_weights = outcome["weights"]
                    current_metrics = outcome["candidate_metrics"]
                    accepted_ids.append(spec.patch_id)
                    break
    else:
        raise ValueError(f"Unsupported mode: {mode!r}")

    final_dw = current_weights["w_delta"] - w_delta_base
    final_probs = special.expit(z_va + h_va @ final_dw)
    val_preds = [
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
        for r, p in zip(va_ordered, final_probs, strict=True)
    ]

    arm_label = f"O*_{arm_prefix}"
    safe_arm = arm_label.replace("*", "star")
    out_arm = output_dir / f"phase2_{safe_arm}_s{seed}_lam1.0.json"
    out_arm.write_text(
        json.dumps(
            {
                "arm": arm_label,
                "seed": seed,
                "lam": 1.0,
                "model_id": model_id,
                "accepted_patches": accepted_ids,
                "changed_exact_params": int(np.sum(np.abs(final_dw) > 1e-12)),
                "changed_fraction": float(
                    np.sum(np.abs(final_dw) > 1e-12) / max(total_model_params, 1)
                ),
                "base_val_metrics": base_metrics,
                "val_metrics_overall": current_metrics,
                "val_preds": val_preds,
            },
            indent=2,
        )
        + "\n"
    )
    np.save(output_dir / f"patch_{safe_arm}_delta_w.npy", final_dw)

    summary = {
        "mode": mode,
        "arm": arm_label,
        "model_id": model_id,
        "accepted_patches": accepted_ids,
        "changed_exact_params": int(np.sum(np.abs(final_dw) > 1e-12)),
        "changed_fraction": float(np.sum(np.abs(final_dw) > 1e-12) / max(total_model_params, 1)),
        "base_val_metrics": base_metrics,
        "final_val_metrics": current_metrics,
        "arm_output_path": str(out_arm),
    }
    (output_dir / f"{arm_prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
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
        default=Path("results/independence-wsp-awsp"),
    )
    parser.add_argument(
        "--mode", choices=["dossier", "apply-json", "sparse-search"], default="sparse-search"
    )
    parser.add_argument("--patch-json", type=Path)
    parser.add_argument("--max-changed-fraction", type=float, default=0.001)
    parser.add_argument("--max-rel-l2", type=float, default=0.25)
    parser.add_argument("--k-coords", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--step-scales", type=float, nargs="+", default=[0.05, 0.15, 0.35])
    parser.add_argument("--arm-prefix", default="awsp")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = run_agentic_wsp(
        npz_path=args.hidden_states,
        payload_path=args.payload,
        output_dir=args.output_dir,
        mode=args.mode,
        patch_json=args.patch_json,
        max_changed_param_fraction=args.max_changed_fraction,
        max_rel_l2_norm=args.max_rel_l2,
        k_coords_per_round=args.k_coords,
        rounds=args.rounds,
        step_scales=tuple(args.step_scales),
        seed=args.seed,
        arm_prefix=args.arm_prefix,
    )
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

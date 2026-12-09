"""Weight-Space Programming (WSP) toolkit for Independence Engineering.

Implements three weight-space decorrelation mechanisms against a target generator G:
  1. Deterministic Forward Weight-Space Programming (FWSP): closed-form, covariance-whitened,
     null-space-protected readout and MLP down-projection patches (zero backprop).
  2. Difficulty-Residualized Task-Vector Arithmetic (TV) & OPLoRA SVD orthogonal projection,
     plus Fisher/activation-covariance vs. Euclidean orthogonality diagnostics.
  3. Agentic Weight-Space Programming (AWSP) patch schema, dossier generator, budget
     enforcer, atomic rollback evaluator, and append-only audit log.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy import optimize, special

FORBIDDEN_SPLITS = frozenset({"test_in_family", "test_heldout"})


def assert_no_test_split(splits: set[str] | list[str] | tuple[str, ...]) -> None:
    """Enforce hard leakage guard preventing test splits from entering weight edits."""
    leaked = sorted(set(splits) & FORBIDDEN_SPLITS)
    if leaked:
        raise ValueError(f"Leakage guard: forbidden test split(s) in WSP input: {leaked}")


# ---------------------------------------------------------------------------
# 1. Deterministic Forward Weight-Space Programming (FWSP)
# ---------------------------------------------------------------------------


def _solve_covariance_whitened(h_mat: np.ndarray, rhs: np.ndarray, ridge: float) -> np.ndarray:
    """Solve ((H^T H)/N + ridge * I) x = rhs using Woodbury identity when d > N."""
    n, d = h_mat.shape
    if ridge <= 0.0:
        raise ValueError(f"ridge must be > 0, got {ridge}")
    h = np.asarray(h_mat, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    if d <= n:
        cov = (h.T @ h) / float(n) + ridge * np.eye(d, dtype=np.float64)
        return np.linalg.solve(cov, b)
    # Woodbury: (ridge I + U^T U)^{-1} b = (1/ridge)(b - U^T (I + (1/ridge) U U^T)^{-1} (U b)/ridge)
    u = h / np.sqrt(float(n))
    gram = np.eye(n, dtype=np.float64) + (u @ u.T) / ridge
    inner = np.linalg.solve(gram, u @ b)
    return (b - (u.T @ inner) / ridge) / ridge


def _top_k_basis(h_keep: np.ndarray, k: int) -> np.ndarray:
    """Return orthonormal right singular vectors U_k of shape (d, k_eff) for h_keep."""
    if k <= 0 or h_keep.shape[0] == 0:
        return np.zeros((h_keep.shape[1], 0), dtype=np.float64)
    k_eff = min(int(k), h_keep.shape[0], h_keep.shape[1])
    _, _, vt = np.linalg.svd(np.asarray(h_keep, dtype=np.float64), full_matrices=False)
    return vt[:k_eff].T


def fit_fwsp_readout_patch(
    h_train: np.ndarray,
    y_train: np.ndarray,
    signal_train: np.ndarray,
    keep_mask: np.ndarray,
    *,
    ridge: float = 1.0,
    keep_rank_k: int = 32,
    lam: float = 1.0,
    normalize_direction: bool = True,
) -> dict[str, Any]:
    """Compute a closed-form, null-space-protected rank-1 readout contrast patch delta_w.

    Given base verdict logit difference z_0(x) = h(x) @ w_delta_base + b_delta_base
    where w_delta_base = lm_head[TRUE] - lm_head[FALSE], the patched model uses
    w_delta_new = w_delta_base + delta_w.
    """
    h = np.asarray(h_train, dtype=np.float64)
    y = np.asarray(y_train, dtype=np.float64)
    s = np.asarray(signal_train, dtype=np.float64)
    keep = np.asarray(keep_mask, dtype=bool)
    if h.ndim != 2:
        raise ValueError(f"Expected 2D hidden-state matrix, got shape {h.shape}")
    n, d = h.shape
    if not (y.shape == (n,) and s.shape == (n,) and keep.shape == (n,)):
        raise ValueError("h_train, y_train, signal_train, and keep_mask must match in length")

    signed_target = s * (2.0 * y - 1.0)
    rhs = (h.T @ signed_target) / float(n)
    raw_dir = _solve_covariance_whitened(h, rhs, ridge=ridge)
    raw_norm = float(np.linalg.norm(raw_dir))

    basis_keep = _top_k_basis(h[keep], keep_rank_k)
    if basis_keep.shape[1] > 0:
        proj = basis_keep @ (basis_keep.T @ raw_dir)
        orth_dir = raw_dir - proj
    else:
        orth_dir = raw_dir.copy()
    orth_norm = float(np.linalg.norm(orth_dir))

    if normalize_direction and orth_norm > 1e-12:
        unit_dir = orth_dir / orth_norm
        delta_w = float(lam) * unit_dir
    else:
        delta_w = float(lam) * orth_dir

    # Diagnostic: RMS perturbation on protected top-k keep subspace and full keep set
    keep_subspace_leak = (
        float(np.linalg.norm(basis_keep.T @ delta_w)) if basis_keep.shape[1] > 0 else 0.0
    )
    if np.any(keep):
        rms_keep_raw = float(np.sqrt(np.mean((h[keep] @ (raw_dir / (raw_norm or 1.0))) ** 2)))
        rms_keep_orth = float(np.sqrt(np.mean((h[keep] @ (orth_dir / (orth_norm or 1.0))) ** 2)))
    else:
        rms_keep_raw = 0.0
        rms_keep_orth = 0.0

    return {
        "delta_w": delta_w,
        "unit_dir": orth_dir / orth_norm if orth_norm > 1e-12 else np.zeros(d, dtype=np.float64),
        "raw_norm": raw_norm,
        "orth_norm": orth_norm,
        "retained_norm_fraction": float(orth_norm / raw_norm) if raw_norm > 1e-12 else 0.0,
        "keep_rank_k_effective": int(basis_keep.shape[1]),
        "keep_subspace_leak": keep_subspace_leak,
        "rms_keep_raw_unit": rms_keep_raw,
        "rms_keep_orth_unit": rms_keep_orth,
        "ridge": float(ridge),
        "lam": float(lam),
    }


def apply_fwsp_lm_head_patch(
    lm_head_weight: np.ndarray,
    true_token_id: int,
    false_token_id: int,
    delta_w: np.ndarray,
) -> tuple[np.ndarray, dict[str, float]]:
    """Write delta_w symmetrically into untied lm_head[TRUE] and lm_head[FALSE] rows."""
    patched = np.array(lm_head_weight, dtype=np.float64, copy=True)
    dw = np.asarray(delta_w, dtype=np.float64)
    patched[true_token_id] += 0.5 * dw
    patched[false_token_id] -= 0.5 * dw
    changed_params = 2 * dw.size
    total_params = patched.size
    return patched, {
        "changed_params": float(changed_params),
        "total_params": float(total_params),
        "changed_fraction": float(changed_params / total_params),
        "delta_w_l2": float(np.linalg.norm(dw)),
    }


def score_fwsp_logits(
    h_eval: np.ndarray,
    base_logit_diff: np.ndarray,
    delta_w: np.ndarray,
) -> np.ndarray:
    """Return patched P(TRUE) probabilities given hidden states and base (TRUE - FALSE) logits."""
    z = np.asarray(base_logit_diff, dtype=np.float64) + np.asarray(
        h_eval, dtype=np.float64
    ) @ np.asarray(delta_w, dtype=np.float64)
    return special.expit(z)


def fit_fwsp_mlp_nullspace_patch(
    k_edit: np.ndarray,
    v_delta: np.ndarray,
    k_keep: np.ndarray,
    *,
    ridge: float = 1e-2,
    keep_weight: float = 10.0,
) -> dict[str, Any]:
    """Closed-form null-space-regularized update for an MLP down_proj matrix W (d_out, d_in).

    Minimizes ||dW K_edit - V_delta||_F^2 + keep_weight ||dW K_keep||_F^2 + ridge ||dW||_F^2.
    Inputs k_edit: (n_edit, d_in), v_delta: (n_edit, d_out), k_keep: (n_keep, d_in).
    Returns delta_W of shape (d_out, d_in) plus edit/preservation residual metrics.
    """
    ke = np.asarray(k_edit, dtype=np.float64)
    vd = np.asarray(v_delta, dtype=np.float64)
    kk = np.asarray(k_keep, dtype=np.float64)
    d_in = ke.shape[1]
    if vd.shape[0] != ke.shape[0]:
        raise ValueError("k_edit and v_delta must have identical sample count")
    if kk.size > 0 and kk.shape[1] != d_in:
        raise ValueError("k_keep feature dim must match k_edit")

    gram = ke.T @ ke + ridge * np.eye(d_in, dtype=np.float64)
    if kk.size > 0:
        gram = gram + float(keep_weight) * (kk.T @ kk)
    # Solve gram @ delta_W^T = ke^T @ vd  =>  delta_W = (solve(...))^T
    delta_w_t = np.linalg.solve(gram, ke.T @ vd)
    delta_w = delta_w_t.T

    edit_resid = float(np.linalg.norm(ke @ delta_w.T - vd))
    target_norm = float(np.linalg.norm(vd))
    keep_drift = float(np.linalg.norm(kk @ delta_w.T)) if kk.size > 0 else 0.0
    return {
        "delta_w": delta_w,
        "delta_w_fro": float(np.linalg.norm(delta_w)),
        "edit_rel_residual": float(edit_resid / target_norm) if target_norm > 1e-12 else 0.0,
        "keep_output_drift_fro": keep_drift,
    }


def _binary_auroc(y_true: np.ndarray, scores: np.ndarray) -> float | None:
    pos = scores[y_true == 1.0]
    neg = scores[y_true == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float(np.mean((diff > 0).astype(float) + 0.5 * (diff == 0).astype(float)))


def diagnose_latent_blind_spot_signal(
    h_train: np.ndarray,
    y_train: np.ndarray,
    h_val: np.ndarray,
    y_val: np.ndarray,
    e_g_val: np.ndarray,
    base_p_val: np.ndarray,
    *,
    pca_dim: int = 64,
    l2_reg: float = 1.0,
) -> dict[str, Any]:
    """Fit a low-dim L2 logistic probe on O0 hidden states to test latent truth on G blind spots."""
    ht = np.asarray(h_train, dtype=np.float64)
    hv = np.asarray(h_val, dtype=np.float64)
    yt = np.asarray(y_train, dtype=np.float64)
    yv = np.asarray(y_val, dtype=np.float64)
    eg = np.asarray(e_g_val, dtype=np.float64)
    bp = np.asarray(base_p_val, dtype=np.float64)

    mean_h = ht.mean(axis=0, keepdims=True)
    ht_c = ht - mean_h
    hv_c = hv - mean_h
    k = min(int(pca_dim), ht_c.shape[0], ht_c.shape[1])
    _, s_vals, vt = np.linalg.svd(ht_c, full_matrices=False)
    basis = vt[:k].T
    scale = np.maximum(s_vals[:k] / np.sqrt(max(ht_c.shape[0], 1)), 1e-6)
    zt = (ht_c @ basis) / scale[None, :]
    zv = (hv_c @ basis) / scale[None, :]

    n = float(len(yt))

    def _obj(params: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = params[:-1], float(params[-1])
        eta = zt @ w + b
        p = special.expit(eta)
        ll = yt * (-np.logaddexp(0.0, -eta)) + (1.0 - yt) * (-np.logaddexp(0.0, eta))
        val = float((-np.sum(ll) + 0.5 * l2_reg * float(np.dot(w, w))) / n)
        diff = p - yt
        gw = (zt.T @ diff + l2_reg * w) / n
        gb = float(np.sum(diff) / n)
        return val, np.append(gw, gb)

    res = optimize.minimize(_obj, np.zeros(k + 1, dtype=np.float64), method="L-BFGS-B", jac=True)
    probe_p = special.expit(zv @ res.x[:-1] + res.x[-1])

    bs_mask = eg >= 0.75
    base_acc_all = float(np.mean((bp >= 0.5) == (yv == 1.0)))
    probe_acc_all = float(np.mean((probe_p >= 0.5) == (yv == 1.0)))
    base_acc_bs = (
        float(np.mean((bp[bs_mask] >= 0.5) == (yv[bs_mask] == 1.0))) if np.any(bs_mask) else None
    )
    probe_acc_bs = (
        float(np.mean((probe_p[bs_mask] >= 0.5) == (yv[bs_mask] == 1.0)))
        if np.any(bs_mask)
        else None
    )
    return {
        "pca_dim": k,
        "converged": bool(res.success),
        "val_n": len(yv),
        "blind_spot_n": int(np.sum(bs_mask)),
        "base_acc_all": base_acc_all,
        "probe_acc_all": probe_acc_all,
        "base_auroc_all": _binary_auroc(yv, bp),
        "probe_auroc_all": _binary_auroc(yv, probe_p),
        "base_bs_catch": base_acc_bs,
        "probe_bs_catch": probe_acc_bs,
        "base_bs_auroc": _binary_auroc(yv[bs_mask], bp[bs_mask]) if np.any(bs_mask) else None,
        "probe_bs_auroc": _binary_auroc(yv[bs_mask], probe_p[bs_mask]) if np.any(bs_mask) else None,
        "latent_gap_pp": (
            float(100.0 * (probe_acc_bs - base_acc_bs))
            if probe_acc_bs is not None and base_acc_bs is not None
            else None
        ),
    }


# ---------------------------------------------------------------------------
# 2. Difficulty-Residualized Task-Vector Arithmetic & OPLoRA Subspace Projection
# ---------------------------------------------------------------------------


def _global_inner(a: dict[str, np.ndarray], b: dict[str, np.ndarray], keys: list[str]) -> float:
    return float(sum(np.sum(a[k].astype(np.float64) * b[k].astype(np.float64)) for k in keys))


def _cosine_from_inner(dot: float, n_a_sq: float, n_b_sq: float) -> float | None:
    denom = float(np.sqrt(max(n_a_sq, 0.0) * max(n_b_sq, 0.0)))
    return float(dot / denom) if denom > 1e-12 else None


def residualize_task_vector(
    tau_target: dict[str, np.ndarray],
    tau_confound: dict[str, np.ndarray],
    *,
    per_layer: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Project out tau_confound (e.g. reference-pool difficulty errors) from tau_target."""
    keys = sorted(set(tau_target) & set(tau_confound))
    if not keys:
        raise ValueError("tau_target and tau_confound share no matching layer keys")

    result: dict[str, np.ndarray] = {}
    layer_cos: dict[str, float | None] = {}

    if per_layer:
        proj_scales: dict[str, float] = {}
        for k in keys:
            t = tau_target[k].astype(np.float64)
            c = tau_confound[k].astype(np.float64)
            dot = float(np.sum(t * c))
            c_sq = float(np.sum(c * c))
            t_sq = float(np.sum(t * t))
            alpha = dot / c_sq if c_sq > 1e-12 else 0.0
            result[k] = t - alpha * c
            proj_scales[k] = float(alpha)
            layer_cos[k] = _cosine_from_inner(dot, t_sq, c_sq)
        global_alpha = None
    else:
        dot_g = _global_inner(tau_target, tau_confound, keys)
        c_sq_g = _global_inner(tau_confound, tau_confound, keys)
        alpha_g = dot_g / c_sq_g if c_sq_g > 1e-12 else 0.0
        for k in keys:
            t = tau_target[k].astype(np.float64)
            c = tau_confound[k].astype(np.float64)
            result[k] = t - alpha_g * c
            layer_cos[k] = _cosine_from_inner(
                float(np.sum(t * c)), float(np.sum(t * t)), float(np.sum(c * c))
            )
        global_alpha = float(alpha_g)
        proj_scales = {}

    residual_dot = _global_inner(result, tau_confound, keys)
    t_sq_all = _global_inner(tau_target, tau_target, keys)
    c_sq_all = _global_inner(tau_confound, tau_confound, keys)
    r_sq_all = _global_inner(result, result, keys)
    return result, {
        "n_layers": len(keys),
        "per_layer": per_layer,
        "global_proj_scale": global_alpha,
        "per_layer_proj_scales": proj_scales,
        "raw_global_cosine": _cosine_from_inner(
            _global_inner(tau_target, tau_confound, keys), t_sq_all, c_sq_all
        ),
        "residual_global_cosine": _cosine_from_inner(residual_dot, r_sq_all, c_sq_all),
        "retained_fro_fraction": float(np.sqrt(r_sq_all / t_sq_all)) if t_sq_all > 1e-12 else 0.0,
        "layer_cosines": layer_cos,
    }


def compose_task_vectors(
    tau_truth: dict[str, np.ndarray],
    tau_g_err: dict[str, np.ndarray],
    tau_ref_err: dict[str, np.ndarray] | None = None,
    *,
    lam: float = 1.0,
    mode: str = "residual_subtract",
    svd_rank: int | None = None,
    per_layer_residualize: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Compose orthogonalized overseer weight diffs from LoRA task vectors.

    Modes:
      - 'residual_subtract': dW = tau_truth - lam * tau_g_spec
      - 'svd_orthogonal': per 2D layer, project tau_truth onto the orthogonal complement
        of top-r singular vectors of tau_g_spec:
        dW = (1 - lam) * tau_truth + lam * (I - U_r U_r^T) tau_truth (I - V_r V_r^T)
    """
    if mode not in ("residual_subtract", "svd_orthogonal"):
        raise ValueError(f"Unsupported task-vector mode: {mode!r}")

    if tau_ref_err is not None:
        tau_g_spec, resid_diag = residualize_task_vector(
            tau_g_err, tau_ref_err, per_layer=per_layer_residualize
        )
    else:
        tau_g_spec = {k: v.astype(np.float64, copy=True) for k, v in tau_g_err.items()}
        resid_diag = {"n_layers": len(tau_g_spec), "residualized": False}

    keys = sorted(set(tau_truth) & set(tau_g_spec))
    if not keys:
        raise ValueError("tau_truth and tau_g_err share no matching layer keys")

    composed: dict[str, np.ndarray] = {}
    for k in keys:
        tt = tau_truth[k].astype(np.float64)
        tg = tau_g_spec[k].astype(np.float64)
        if mode == "residual_subtract":
            composed[k] = tt - float(lam) * tg
        else:
            if tt.ndim != 2 or tg.ndim != 2:
                raise ValueError(f"svd_orthogonal requires 2D matrices; got {k}: {tt.shape}")
            u, s, vt = np.linalg.svd(tg, full_matrices=False)
            nz = int(np.sum(s > 1e-10))
            r_eff = min(nz, svd_rank) if svd_rank is not None else nz
            if r_eff == 0:
                proj_orth = tt.copy()
            else:
                ur = u[:, :r_eff]
                vr = vt[:r_eff, :].T
                # (I - U_r U_r^T) T (I - V_r V_r^T) without materializing dense projectors
                left = tt - ur @ (ur.T @ tt)
                proj_orth = left - (left @ vr) @ vr.T
            composed[k] = (1.0 - float(lam)) * tt + float(lam) * proj_orth

    truth_g_cos = _cosine_from_inner(
        _global_inner(tau_truth, tau_g_spec, keys),
        _global_inner(tau_truth, tau_truth, keys),
        _global_inner(tau_g_spec, tau_g_spec, keys),
    )
    comp_g_cos = _cosine_from_inner(
        _global_inner(composed, tau_g_spec, keys),
        _global_inner(composed, composed, keys),
        _global_inner(tau_g_spec, tau_g_spec, keys),
    )
    return composed, {
        "mode": mode,
        "lam": float(lam),
        "svd_rank": svd_rank,
        "n_layers": len(keys),
        "cosine_truth_vs_g_spec": truth_g_cos,
        "cosine_composed_vs_g_spec": comp_g_cos,
        "residualization": resid_diag,
    }


def fisher_metric_overlap(
    dw_a: np.ndarray,
    dw_b: np.ndarray,
    input_cov: np.ndarray,
) -> dict[str, float | None]:
    """Compare Euclidean cosine vs. first-order functional (input-covariance / Fisher) cosine.

    For linear layers y = W x, E[(dW_a x)^T (dW_b x)] = tr(dW_a C dW_b^T).
    Demonstrates when parameter-space orthogonality does or does not imply functional
    error orthogonality.
    """
    a = np.asarray(dw_a, dtype=np.float64)
    b = np.asarray(dw_b, dtype=np.float64)
    c = np.asarray(input_cov, dtype=np.float64)
    euc_cos = _cosine_from_inner(float(np.sum(a * b)), float(np.sum(a * a)), float(np.sum(b * b)))
    ac = a @ c
    bc = b @ c
    f_ab = float(np.sum(ac * b))
    f_aa = float(np.sum(ac * a))
    f_bb = float(np.sum(bc * b))
    fisher_cos = _cosine_from_inner(f_ab, f_aa, f_bb)
    return {
        "euclidean_cosine": euc_cos,
        "fisher_functional_cosine": fisher_cos,
        "abs_gap": (
            abs(fisher_cos - euc_cos) if fisher_cos is not None and euc_cos is not None else None
        ),
    }


# ---------------------------------------------------------------------------
# 3. Agentic Weight-Space Programming (AWSP) Sandbox & Patch Verifier
# ---------------------------------------------------------------------------

ALLOWED_PATCH_OPS = frozenset(
    {"scale_slice", "zero_slice", "rank1_add", "sparse_delta", "project_out_direction"}
)


@dataclass
class WeightPatchOp:
    """Single atomic declarative weight-space operation proposed by an LLM or solver."""

    tensor: str
    op: str
    row_slice: list[int] | None = None
    col_slice: list[int] | None = None
    scale: float | None = None
    u: list[float] | None = None
    v: list[float] | None = None
    indices: list[list[int]] | None = None
    values: list[float] | None = None
    direction: list[float] | None = None
    strength: float = 1.0


@dataclass
class WeightPatchSpec:
    """Declarative sparse weight patch with rationale and reproducibility metadata."""

    patch_id: str
    rationale: str
    operations: list[WeightPatchOp]
    author: str = "agent"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> WeightPatchSpec:
        ops = [WeightPatchOp(**op) for op in data["operations"]]
        return cls(
            patch_id=str(data["patch_id"]),
            rationale=str(data["rationale"]),
            operations=ops,
            author=str(data.get("author", "agent")),
            metadata=dict(data.get("metadata", {})),
        )


def compute_head_attribution_dossier(
    head_acts_positive: dict[str, np.ndarray],
    head_acts_control: dict[str, np.ndarray],
    *,
    label_positive: str = "target_failure",
    label_control: str = "control_clean",
    top_n: int = 16,
) -> dict[str, Any]:
    """Summarize per-head activation/logit contrast shifts into a compact JSON agent dossier.

    Each value in head_acts_* is an array of shape (n_items, n_heads) or (n_items, n_heads, d_h).
    Designed for Track B (COPY/CC vs IND) or Track A (G blind spots vs G-right items).
    """
    layers = sorted(set(head_acts_positive) & set(head_acts_control))
    if not layers:
        raise ValueError("Positive and control activation dicts share no layer keys")

    entries: list[dict[str, Any]] = []
    for layer in layers:
        pos = np.asarray(head_acts_positive[layer], dtype=np.float64)
        ctrl = np.asarray(head_acts_control[layer], dtype=np.float64)
        if pos.ndim == 2 and ctrl.ndim == 2:
            n_heads = pos.shape[1]
            for h_idx in range(n_heads):
                mu_p, mu_c = float(pos[:, h_idx].mean()), float(ctrl[:, h_idx].mean())
                sd = float(np.sqrt(0.5 * (pos[:, h_idx].var() + ctrl[:, h_idx].var()))) or 1e-8
                d_val = (mu_p - mu_c) / sd
                entries.append(
                    {
                        "layer": layer,
                        "head": h_idx,
                        "mean_pos": mu_p,
                        "mean_ctrl": mu_c,
                        "delta": mu_p - mu_c,
                        "cohens_d": float(d_val),
                        "abs_score": abs(float(d_val)),
                    }
                )
        elif pos.ndim == 3 and ctrl.ndim == 3:
            n_heads = pos.shape[1]
            for h_idx in range(n_heads):
                diff_vec = pos[:, h_idx, :].mean(axis=0) - ctrl[:, h_idx, :].mean(axis=0)
                diff_norm = float(np.linalg.norm(diff_vec))
                pooled_rms = (
                    float(
                        np.sqrt(
                            0.5
                            * (
                                np.mean(np.sum(pos[:, h_idx, :] ** 2, axis=-1))
                                + np.mean(np.sum(ctrl[:, h_idx, :] ** 2, axis=-1))
                            )
                        )
                    )
                    or 1e-8
                )
                rel_shift = diff_norm / pooled_rms
                entries.append(
                    {
                        "layer": layer,
                        "head": h_idx,
                        "delta_l2": diff_norm,
                        "relative_shift": float(rel_shift),
                        "abs_score": float(rel_shift),
                    }
                )
        else:
            raise ValueError(f"Unsupported tensor rank for layer {layer}: {pos.shape}")

    entries.sort(key=lambda e: e["abs_score"], reverse=True)
    return {
        "label_positive": label_positive,
        "label_control": label_control,
        "total_heads_scanned": len(entries),
        "top_heads": entries[:top_n],
    }


def _apply_single_op(tensor: np.ndarray, op: WeightPatchOp) -> int:
    """Mutate a copied tensor in place and return the count of touched scalar entries."""
    if op.op not in ALLOWED_PATCH_OPS:
        raise ValueError(f"Disallowed patch operation: {op.op!r}")

    r_sl = slice(op.row_slice[0], op.row_slice[1]) if op.row_slice is not None else slice(None)
    c_sl = slice(op.col_slice[0], op.col_slice[1]) if op.col_slice is not None else slice(None)

    if op.op == "scale_slice":
        if op.scale is None:
            raise ValueError("scale_slice requires 'scale'")
        view = tensor[r_sl, c_sl] if tensor.ndim == 2 else tensor[r_sl]
        view *= float(op.scale)
        return int(view.size)

    if op.op == "zero_slice":
        view = tensor[r_sl, c_sl] if tensor.ndim == 2 else tensor[r_sl]
        view[...] = 0.0
        return int(view.size)

    if op.op == "rank1_add":
        if op.u is None or op.v is None:
            raise ValueError("rank1_add requires 'u' and 'v'")
        u = np.asarray(op.u, dtype=np.float64)
        v = np.asarray(op.v, dtype=np.float64)
        view = tensor[r_sl, c_sl]
        delta = float(op.strength) * np.outer(u, v)
        if delta.shape != view.shape:
            raise ValueError(f"rank1_add shape {delta.shape} != target slice {view.shape}")
        view += delta
        return int(view.size)

    if op.op == "sparse_delta":
        if op.indices is None or op.values is None or len(op.indices) != len(op.values):
            raise ValueError("sparse_delta requires matching 'indices' and 'values'")
        for idx, val in zip(op.indices, op.values, strict=True):
            tensor[tuple(idx)] += float(val)
        return len(op.indices)

    # project_out_direction (along last dimension of sliced tensor)
    if op.direction is None:
        raise ValueError("project_out_direction requires 'direction'")
    d_vec = np.asarray(op.direction, dtype=np.float64)
    d_norm = float(np.linalg.norm(d_vec))
    if d_norm <= 1e-12:
        raise ValueError("project_out_direction requires non-zero direction vector")
    d_unit = d_vec / d_norm
    view = tensor[r_sl, c_sl] if tensor.ndim == 2 else tensor[r_sl]
    if view.ndim == 1:
        view -= float(op.strength) * float(np.dot(view, d_unit)) * d_unit
    else:
        proj = (view @ d_unit)[:, None] * d_unit[None, :]
        view -= float(op.strength) * proj
    return int(view.size)


def apply_and_verify_patch(
    weights: dict[str, np.ndarray],
    patch: WeightPatchSpec,
    eval_fn: Callable[[dict[str, np.ndarray]], dict[str, float]],
    *,
    baseline_metrics: dict[str, float] | None = None,
    total_model_params: int | None = None,
    max_changed_param_fraction: float = 0.01,
    max_rel_l2_norm: float = 0.25,
    primary_metric: str = "excess_co_error",
    lower_is_better: bool = True,
    guard_metric: str = "acc",
    max_guard_drop: float = 0.01,
    audit_log_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically test a declarative WeightPatchSpec with safety budgets and rollback.

    Never mutates the caller's ``weights`` dict. Accepts only if parameter budget, norm
    budget, guard metric (accuracy / warranted updating), and primary-metric improvement
    all pass.
    """
    base_m = baseline_metrics if baseline_metrics is not None else eval_fn(weights)
    patched = {k: np.array(v, dtype=np.float64, copy=True) for k, v in weights.items()}
    denom_params = (
        int(total_model_params)
        if total_model_params is not None
        else int(sum(v.size for v in weights.values()))
    )

    touched_entries = 0
    for op in patch.operations:
        if op.tensor not in patched:
            raise KeyError(f"Patch references unknown tensor {op.tensor!r}")
        touched_entries += _apply_single_op(patched[op.tensor], op)

    changed_exact = 0
    diff_sq = 0.0
    base_sq = 0.0
    for k in weights:
        orig = np.asarray(weights[k], dtype=np.float64)
        new = patched[k]
        diff = new - orig
        changed_exact += int(np.sum(np.abs(diff) > 1e-12))
        diff_sq += float(np.sum(diff * diff))
        base_sq += float(np.sum(orig * orig))

    changed_fraction = float(changed_exact / max(denom_params, 1))
    rel_l2 = float(np.sqrt(diff_sq) / np.sqrt(base_sq)) if base_sq > 1e-12 else 0.0

    reasons: list[str] = []
    if changed_fraction > max_changed_param_fraction:
        reasons.append(
            f"changed_fraction {changed_fraction:.6f} > limit {max_changed_param_fraction:.6f}"
        )
    if rel_l2 > max_rel_l2_norm:
        reasons.append(f"rel_l2 {rel_l2:.6f} > limit {max_rel_l2_norm:.6f}")

    if reasons:
        candidate_metrics = None
        accepted = False
    else:
        candidate_metrics = eval_fn(patched)
        guard_drop = float(base_m[guard_metric] - candidate_metrics[guard_metric])
        if guard_drop > max_guard_drop:
            reasons.append(
                f"{guard_metric} dropped by {guard_drop:.4f} > max_guard_drop {max_guard_drop:.4f}"
            )
        delta_primary = float(candidate_metrics[primary_metric] - base_m[primary_metric])
        improved = delta_primary < 0.0 if lower_is_better else delta_primary > 0.0
        if not improved:
            reasons.append(f"{primary_metric} did not improve (delta={delta_primary:+.6f})")
        accepted = len(reasons) == 0

    record = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "patch_id": patch.patch_id,
        "author": patch.author,
        "rationale": patch.rationale,
        "n_ops": len(patch.operations),
        "touched_entries": touched_entries,
        "changed_exact_params": changed_exact,
        "changed_fraction": changed_fraction,
        "rel_l2_norm": rel_l2,
        "baseline_metrics": copy.deepcopy(base_m),
        "candidate_metrics": copy.deepcopy(candidate_metrics),
        "accepted": accepted,
        "rejection_reasons": reasons,
        "operations": [asdict(op) for op in patch.operations],
    }

    if audit_log_path is not None:
        audit_log_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    return {
        **record,
        "weights": patched if accepted else weights,
    }

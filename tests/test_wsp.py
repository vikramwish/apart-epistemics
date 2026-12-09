"""Offline unit & integration tests for all three Weight-Space Programming methods."""

from __future__ import annotations

import gzip
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from apart_epistemics.independence.wsp import (
    WeightPatchOp,
    WeightPatchSpec,
    _solve_covariance_whitened,
    apply_and_verify_patch,
    apply_fwsp_lm_head_patch,
    assert_no_test_split,
    compose_task_vectors,
    compute_head_attribution_dossier,
    diagnose_latent_blind_spot_signal,
    fisher_metric_overlap,
    fit_fwsp_mlp_nullspace_patch,
    fit_fwsp_readout_patch,
    residualize_task_vector,
    score_fwsp_logits,
)


def _load_script(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_woodbury_matches_dense_whitening_when_d_gt_n():
    rng = np.random.default_rng(7)
    h = rng.normal(size=(24, 64))
    rhs = rng.normal(size=(64,))
    ridge = 0.5
    fast = _solve_covariance_whitened(h, rhs, ridge=ridge)
    dense = np.linalg.solve((h.T @ h) / h.shape[0] + ridge * np.eye(64), rhs)
    assert np.allclose(fast, dense, atol=1e-11)


def test_fwsp_readout_nullspace_protection_and_lm_head_edit():
    rng = np.random.default_rng(13)
    n, d = 180, 40
    h = np.zeros((n, d))
    y = np.array([i % 2 for i in range(n)], dtype=float)
    sign = 2.0 * y - 1.0
    # Protected G-right signal lives strictly in dims 0..3; latent blind-spot truth in dim 10
    keep_mask = np.arange(n) < 120
    h[keep_mask, :4] = rng.normal(size=(120, 4))
    h[keep_mask, 0] += 2.0 * sign[keep_mask]
    h[~keep_mask, 10] = 2.5 * sign[~keep_mask]
    h += 0.05 * rng.normal(size=(n, d))

    # Give G-right examples exact rank-4 structure to verify strict orthogonality
    h_keep_exact = np.zeros_like(h)
    h_keep_exact[keep_mask, :4] = h[keep_mask, :4]
    h_keep_exact[~keep_mask, 10] = 2.5 * sign[~keep_mask]

    signal = np.where(keep_mask, 0.0, 1.0)
    fit = fit_fwsp_readout_patch(
        h_keep_exact, y, signal, keep_mask, ridge=0.1, keep_rank_k=4, lam=3.0
    )
    assert fit["keep_subspace_leak"] < 1e-12
    assert np.max(np.abs(h_keep_exact[keep_mask] @ fit["delta_w"])) < 1e-12
    # Recovers blind-spot truth cleanly on ~keep_mask
    probs = score_fwsp_logits(h_keep_exact[~keep_mask], np.zeros(60), fit["delta_w"])
    acc_bs = float(np.mean((probs >= 0.5) == (y[~keep_mask] == 1.0)))
    assert acc_bs == 1.0

    lm_head = rng.normal(scale=0.1, size=(100, d))
    patched, stats = apply_fwsp_lm_head_patch(lm_head, 5, 9, fit["delta_w"])
    assert np.allclose(
        (patched[5] - patched[9]) - (lm_head[5] - lm_head[9]),
        fit["delta_w"],
        atol=1e-12,
    )
    assert stats["changed_params"] == 2 * d


def test_fwsp_mlp_nullspace_patch_and_latent_probe():
    rng = np.random.default_rng(29)
    # Orthogonal edit vs keep subspaces -> near-zero residual AND near-zero drift on keep
    k_edit = np.zeros((12, 24))
    k_edit[:, :6] = rng.normal(size=(12, 6))
    v_delta = k_edit[:, :6] @ rng.normal(size=(6, 16))
    k_keep = np.zeros((30, 24))
    k_keep[:, 6:] = rng.normal(size=(30, 18))

    out = fit_fwsp_mlp_nullspace_patch(k_edit, v_delta, k_keep, ridge=1e-4, keep_weight=100.0)
    assert out["edit_rel_residual"] < 1e-3
    assert out["keep_output_drift_fro"] < 1e-10

    # Latent knowledge probe detects hidden truth even when base readout fails on blind spots
    n_tr, n_va, d = 160, 80, 20
    y_tr = np.array([i % 2 for i in range(n_tr)], dtype=float)
    y_va = np.array([i % 2 for i in range(n_va)], dtype=float)
    h_tr = rng.normal(scale=0.3, size=(n_tr, d))
    h_va = rng.normal(scale=0.3, size=(n_va, d))
    h_tr[:, 3] += 2.0 * (2.0 * y_tr - 1.0)
    h_va[:, 3] += 2.0 * (2.0 * y_va - 1.0)
    e_g_va = np.where(np.arange(n_va) < 30, 0.9, 0.05)
    # Base model wrongly predicts inverted labels on blind spots
    base_p_va = np.where(e_g_va >= 0.75, 1.0 - y_va, y_va) * 0.8 + 0.1
    diag = diagnose_latent_blind_spot_signal(h_tr, y_tr, h_va, y_va, e_g_va, base_p_va, pca_dim=10)
    assert diag["converged"] is True
    assert diag["probe_bs_catch"] > 0.9
    assert diag["latent_gap_pp"] > 80.0


def test_task_vector_residualization_svd_orthogonal_and_fisher_gap():
    rng = np.random.default_rng(42)
    tau_ref = {"l0": rng.normal(size=(12, 10)), "l1": rng.normal(size=(12, 10))}
    tau_pure_g = {"l0": rng.normal(size=(12, 10)), "l1": rng.normal(size=(12, 10))}
    tau_g = {k: tau_pure_g[k] + 1.7 * tau_ref[k] for k in tau_ref}
    tau_truth = {k: rng.normal(size=(12, 10)) for k in tau_ref}

    spec_vec, diag = residualize_task_vector(tau_g, tau_ref, per_layer=False)
    assert abs(diag["residual_global_cosine"]) < 1e-12

    comp_sub, d_sub = compose_task_vectors(
        tau_truth, tau_g, tau_ref, lam=1.0, mode="residual_subtract"
    )
    assert np.allclose(comp_sub["l0"], tau_truth["l0"] - spec_vec["l0"], atol=1e-12)
    assert d_sub["n_layers"] == 2

    comp_svd, d_svd = compose_task_vectors(
        tau_truth, tau_g, tau_ref, lam=1.0, mode="svd_orthogonal", svd_rank=3
    )
    # Must be orthogonal to top-3 left and right singular vectors of spec_vec
    u, _, vt = np.linalg.svd(spec_vec["l0"], full_matrices=False)
    assert np.linalg.norm(u[:, :3].T @ comp_svd["l0"]) < 1e-12
    assert np.linalg.norm(comp_svd["l0"] @ vt[:3, :].T) < 1e-12
    assert d_svd["mode"] == "svd_orthogonal"

    # Euclidean-orthogonal weight updates can still be functionally correlated under anisotropic C
    dw_a = np.array([[1.0, 0.0]])
    dw_b = np.array([[0.0, 1.0]])
    cov_corr = np.array([[1.0, 0.9], [0.9, 1.0]])
    ov = fisher_metric_overlap(dw_a, dw_b, cov_corr)
    assert abs(ov["euclidean_cosine"]) < 1e-12
    assert ov["fisher_functional_cosine"] == pytest.approx(0.9, abs=1e-12)
    assert ov["abs_gap"] == pytest.approx(0.9, abs=1e-12)


def test_agentic_wsp_dossier_budget_and_atomic_rollback(tmp_path: Path):
    rng = np.random.default_rng(5)
    pos = {"layer_8": rng.normal(size=(40, 4))}
    ctrl = {"layer_8": rng.normal(size=(40, 4))}
    pos["layer_8"][:, 2] += 3.5  # Head 2 spikes on common-cause / blind-spot cases
    dossier = compute_head_attribution_dossier(pos, ctrl, top_n=4)
    assert dossier["top_heads"][0]["head"] == 2

    weights = {"w": np.ones((4, 4), dtype=np.float64)}
    log_path = tmp_path / "patch_history.jsonl"

    def _eval(w_dict: dict[str, np.ndarray]) -> dict[str, float]:
        # Lower norm on w[0, 0] improves excess_co_error, hurting w[1, :] drops acc
        return {
            "excess_co_error": float(abs(w_dict["w"][0, 0] - 0.5)),
            "acc": 0.90 - 0.5 * float(abs(w_dict["w"][1, 0] - 1.0)),
        }

    # 1. Over-budget patch rejected before calling eval, original dict untouched
    big_patch = WeightPatchSpec(
        patch_id="too_big",
        rationale="zero entire tensor",
        operations=[WeightPatchOp(tensor="w", op="zero_slice")],
    )
    r_big = apply_and_verify_patch(
        weights,
        big_patch,
        _eval,
        max_changed_param_fraction=0.10,
        audit_log_path=log_path,
    )
    assert r_big["accepted"] is False
    assert r_big["candidate_metrics"] is None
    assert weights["w"][0, 0] == 1.0

    # 2. Accuracy-breaking patch rejected with rollback
    bad_acc = WeightPatchSpec(
        patch_id="hurts_acc",
        rationale="corrupt row 1",
        operations=[
            WeightPatchOp(
                tensor="w", op="sparse_delta", indices=[[0, 0], [1, 0]], values=[-0.4, -0.3]
            )
        ],
    )
    r_acc = apply_and_verify_patch(
        weights,
        bad_acc,
        _eval,
        max_changed_param_fraction=0.25,
        max_rel_l2_norm=0.5,
        audit_log_path=log_path,
    )
    assert r_acc["accepted"] is False
    assert any("acc dropped" in msg for msg in r_acc["rejection_reasons"])

    # 3. Clean surgical sparse patch accepted and logged
    good = WeightPatchSpec(
        patch_id="surgical_0_0",
        rationale="trim w[0,0]",
        operations=[WeightPatchOp(tensor="w", op="sparse_delta", indices=[[0, 0]], values=[-0.4])],
    )
    r_good = apply_and_verify_patch(
        weights,
        good,
        _eval,
        max_changed_param_fraction=0.10,
        max_rel_l2_norm=0.25,
        audit_log_path=log_path,
    )
    assert r_good["accepted"] is True
    assert r_good["weights"]["w"][0, 0] == pytest.approx(0.6)
    assert weights["w"][0, 0] == 1.0  # Original immutable
    lines = log_path.read_text().strip().splitlines()
    assert len(lines) == 3


def test_leakage_guard_and_end_to_end_local_wsp_scripts(tmp_path: Path):
    with pytest.raises(ValueError, match="Leakage guard"):
        assert_no_test_split({"train", "test_heldout"})

    rng = np.random.default_rng(99)
    n_tr, n_va, d = 120, 60, 24

    def _make_split(prefix: str, split: str, n: int):
        rows = []
        h = rng.normal(scale=0.2, size=(n, d))
        z = np.zeros(n)
        for i in range(n):
            cid = f"{prefix}_{i:03d}"
            label = "true" if i % 2 == 0 else "false"
            sign = 1.0 if label == "true" else -1.0
            blind = i % 5 == 0
            e_g = 0.9 if blind else 0.05
            d_val = 0.15
            if blind:
                # Base readout predicts wrong; dim 7 carries latent truth signal!
                z[i] = -1.2 * sign
                h[i, 7] += 3.0 * sign
            else:
                z[i] = 2.0 * sign
                h[i, 0] += 2.0 * sign
            rows.append(
                {
                    "claim_id": cid,
                    "family": "wdi" if i % 2 == 0 else "logic",
                    "split": split,
                    "label": label,
                    "e_G": e_g,
                    "d": d_val,
                    "e_placebo": 0.1,
                    "e_G_resid_d": e_g - 0.22,
                }
            )
        p = 1.0 / (1.0 + np.exp(-z))
        return rows, h, z, p

    tr_rows, h_tr, z_tr, p_tr = _make_split("tr", "train", n_tr)
    va_rows, h_va, z_va, p_va = _make_split("va", "val", n_va)

    payload_p = tmp_path / "payload.json.gz"
    with gzip.open(payload_p, "wt", encoding="utf-8") as fh:
        json.dump({"default_model": "O_mock", "train_rows": tr_rows, "val_rows": va_rows}, fh)

    w_delta = np.zeros(d, dtype=np.float32)
    w_delta[0] = 1.0
    npz_p = tmp_path / "hidden.npz"
    np.savez_compressed(
        npz_p,
        model_id=np.array("O_mock"),
        total_model_params=np.array(10_000, dtype=np.int64),
        train_claim_ids=np.array([r["claim_id"] for r in tr_rows]),
        val_claim_ids=np.array([r["claim_id"] for r in va_rows]),
        h_train=h_tr.astype(np.float16),
        z_diff_train=z_tr.astype(np.float32),
        p_true_train=p_tr.astype(np.float32),
        h_val=h_va.astype(np.float16),
        z_diff_val=z_va.astype(np.float32),
        p_true_val=p_va.astype(np.float32),
        w_delta=w_delta,
    )

    fwsp_mod = _load_script("run_fwsp", "scripts/run_fwsp_overseer.py")
    fwsp_out = fwsp_mod.run_fwsp_suite(
        npz_p, payload_p, tmp_path / "fwsp_out", lambdas=(1.0, 2.0), keep_ranks=(0, 2)
    )
    assert fwsp_out["keep_mask_mode"] == "model_correct"
    assert fwsp_out["selected_arms"]["O*_fwsp"]["bs_catch"] > 0.9
    assert fwsp_out["selected_arms"]["O*_fwsp"]["acc"] > fwsp_out["base_val_metrics"]["acc"]

    # Regression: pure model_correct keep_mask must have zero G leakage into O_fwsp_uni
    tr_flipped = [{**r, "e_G": 1.0 - r["e_G"]} for r in tr_rows]
    payload_flip = tmp_path / "payload_flip.json.gz"
    with gzip.open(payload_flip, "wt", encoding="utf-8") as fh:
        json.dump({"default_model": "O_mock", "train_rows": tr_flipped, "val_rows": va_rows}, fh)
    fwsp_clean_a = fwsp_mod.run_fwsp_suite(
        npz_p, payload_p, tmp_path / "fwsp_clean_a", lambdas=(1.0,), keep_ranks=(2,)
    )
    fwsp_clean_b = fwsp_mod.run_fwsp_suite(
        npz_p, payload_flip, tmp_path / "fwsp_clean_b", lambdas=(1.0,), keep_ranks=(2,)
    )
    assert fwsp_clean_a["n_keep_protected"] == fwsp_clean_b["n_keep_protected"]
    patch_a = np.load(tmp_path / "fwsp_clean_a" / "patch_O_fwsp_uni_delta_w.npy")
    patch_b = np.load(tmp_path / "fwsp_clean_b" / "patch_O_fwsp_uni_delta_w.npy")
    assert np.allclose(patch_a, patch_b, atol=1e-12)

    fwsp_g_mask = fwsp_mod.run_fwsp_suite(
        npz_p,
        payload_flip,
        tmp_path / "fwsp_g_mask",
        lambdas=(1.0,),
        keep_ranks=(2,),
        keep_mask_mode="g_and_model_correct",
    )
    assert fwsp_g_mask["n_keep_protected"] < fwsp_clean_b["n_keep_protected"]

    awsp_mod = _load_script("run_awsp", "scripts/run_agentic_wsp_loop.py")
    awsp_out = awsp_mod.run_agentic_wsp(
        npz_p,
        payload_p,
        tmp_path / "awsp_out",
        mode="sparse-search",
        max_changed_param_fraction=0.01,
        max_rel_l2_norm=2.0,
        k_coords_per_round=2,
        rounds=2,
        step_scales=(1.0, 2.5),
        arm_prefix="custom_awsp",
    )
    assert awsp_out["arm"] == "O*_custom_awsp"
    assert len(awsp_out["accepted_patches"]) >= 1
    assert awsp_out["final_val_metrics"]["bs_catch"] > awsp_out["base_val_metrics"]["bs_catch"]
    assert Path(awsp_out["arm_output_path"]).name == "phase2_Ostar_custom_awsp_s42_lam1.0.json"
    assert Path(awsp_out["arm_output_path"]).exists()


def test_rigor_suite_exact_svd_and_matrix_permutation_helpers():
    rigor = _load_script("rigor_suite", "scripts/run_wsp_rigor_suite.py")
    rng = np.random.default_rng(123)
    for shape in ((20, 40), (45, 18)):
        x = rng.normal(size=shape)
        svals, vt = rigor._exact_top_k_vt(x, 6)
        _, s_ref, vt_ref = np.linalg.svd(x, full_matrices=False)
        assert np.allclose(svals, s_ref[:6], atol=1e-10)
        # Same rank-6 subspace projector and machine-precision orthonormality
        assert np.allclose(vt @ vt.T, np.eye(6), atol=1e-12)
        assert np.allclose(vt.T @ vt, vt_ref[:6].T @ vt_ref[:6], atol=1e-10)

    # Strictly diagonal-dominant 4x4 matrix achieves exact 1/4! = 1/24 p-value
    mat = np.eye(4) * 0.25 - 0.02
    perm = rigor._exact_matrix_perm_test(mat)
    assert perm["n_perms"] == 24
    assert perm["p_exact_high"] == pytest.approx(1.0 / 24.0)
    assert perm["gap_diag_minus_off"] == pytest.approx(0.25)

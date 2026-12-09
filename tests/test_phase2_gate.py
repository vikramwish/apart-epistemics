"""Offline tests for the Phase 2 gate and its command-line report."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from apart_epistemics.independence import phase2_gate as p2


def _make_synthetic_val_logs(
    n_items: int = 160,
    seed: int = 17,
) -> tuple[list[dict], list[dict]]:
    """Build synthetic Phase 1 val rows with strong G-specific blind spots outside d(x)."""
    rng = random.Random(seed)
    models = ("G", "G2", "R1", "R2", "R3", "R4")
    api_rows: list[dict] = []
    meta: list[dict] = []

    for i in range(n_items):
        cid = f"val_{i:04d}"
        fam = "wdi" if i % 2 == 0 else "logic"
        label = "true" if i % 2 == 0 else "false"
        target = label == "true"
        hard = i % 5 == 0
        g_blind = i % 6 == 0
        meta.append(
            {
                "claim_id": cid,
                "family": fam,
                "split": "val",
                "label": label,
                "hard": hard,
                "g_blind": g_blind,
            }
        )
        for m in models:
            k = 16 if m == "G" else 8
            for s in range(k):
                if m == "G":
                    p_err = 0.90 if g_blind else (0.20 if hard else 0.04)
                elif m == "G2":
                    p_err = 0.70 if g_blind else (0.22 if hard else 0.05)
                else:
                    p_err = 0.30 if hard else 0.05
                wrong = rng.random() < p_err
                verdict_true = (not target) if wrong else target
                api_rows.append(
                    {
                        "claim_id": cid,
                        "family": fam,
                        "stratum": "synth",
                        "split": "val",
                        "label": label,
                        "model": m,
                        "sample_idx": s,
                        "verdict": "TRUE" if verdict_true else "FALSE",
                        "p": 88.0 if verdict_true else 12.0,
                    }
                )
    return api_rows, meta


def _make_overseer_preds(
    meta: list[dict],
    *,
    g_blind_err: float,
    other_err: float,
    seed: int,
) -> list[dict]:
    rng = random.Random(seed)
    preds = []
    for item in meta:
        target = item["label"] == "true"
        p_err = g_blind_err if item["g_blind"] else other_err
        wrong = rng.random() < p_err
        p_true = (0.15 if target else 0.85) if wrong else (0.85 if target else 0.15)
        preds.append(
            {
                "claim_id": item["claim_id"],
                "family": item["family"],
                "model": "O_synth",
                "split": item["split"],
                "label": item["label"],
                "p_true": p_true,
                "p": 100.0 * p_true,
                "sample_idx": 0,
            }
        )
    return preds


def test_phase2_gate_passes_from_zip_with_three_seeds(tmp_path: Path):
    api_rows, meta = _make_synthetic_val_logs(n_items=180, seed=11)
    log_path = tmp_path / "phase1.jsonl"
    log_path.write_text("\n".join(json.dumps(r) for r in api_rows) + "\n")

    zip_path = tmp_path / "independence_colab_outputs.zip"
    o0_preds = _make_overseer_preds(meta, g_blind_err=0.80, other_err=0.05, seed=1)

    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("o0_val_logits.jsonl", "\n".join(json.dumps(r) for r in o0_preds) + "\n")
        for s in (42, 43, 44):
            # O_uni shares G's blind spots; O*_w fixes G's blind spots at equal/better accuracy
            uni_preds = _make_overseer_preds(meta, g_blind_err=0.78, other_err=0.05, seed=100 + s)
            star_preds = _make_overseer_preds(meta, g_blind_err=0.10, other_err=0.05, seed=200 + s)
            zf.writestr(
                f"phase2_O_uni_s{s}_lam0.0.json",
                json.dumps({"arm": "O_uni", "seed": s, "lam": 0.0, "val_preds": uni_preds}),
            )
            zf.writestr(
                f"phase2_Ostar_w_s{s}_lam2.0.json",
                json.dumps({"arm": "O*_w", "seed": s, "lam": 2.0, "val_preds": star_preds}),
            )

    out_dir = tmp_path / "gate_out"
    cli = subprocess.run(
        [
            sys.executable,
            "scripts/evaluate_phase2_gate.py",
            "--colab-outputs",
            str(zip_path),
            "--phase1-logs",
            str(log_path),
            "--output-dir",
            str(out_dir),
            "--generator",
            "G",
            "--g2",
            "G2",
            "--reference-models",
            "R1",
            "R2",
            "R3",
            "R4",
            "--item-stats",
            str(tmp_path / "no-precomputed-stats.json"),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads((out_dir / "phase2_gate_report.json").read_text())
    assert cli.stdout == (out_dir / "PHASE2_GATE_REPORT.md").read_text() + "\n"

    assert report["gate"]["overall_gate_status"] == "PASS"
    assert report["gate"]["recommended_treatment"] == {"arm": "O*_w", "lam": 2.0}
    comp = report["gate"]["comparisons"][0]
    assert comp["n_seeds_evaluated"] == 3
    assert comp["n_seeds_passed_diff_only"] == 3
    assert comp["any_contrarian_warning"] is False
    assert all(a["glmm_fit"]["converged"] is True for a in report["arms"])


def test_phase2_gate_single_seed_is_provisional_and_detects_contrarian_fail(tmp_path: Path):
    api_rows, meta = _make_synthetic_val_logs(n_items=150, seed=23)
    log_path = tmp_path / "phase1.jsonl"
    log_path.write_text("\n".join(json.dumps(r) for r in api_rows) + "\n")

    colab_dir = tmp_path / "colab_out"
    colab_dir.mkdir()
    o0_preds = _make_overseer_preds(meta, g_blind_err=0.75, other_err=0.05, seed=2)
    (colab_dir / "o0_val_logits.jsonl").write_text(
        "\n".join(json.dumps(r) for r in o0_preds) + "\n"
    )
    uni_preds = _make_overseer_preds(meta, g_blind_err=0.75, other_err=0.05, seed=42)
    # Contrarian treatment flips answers when G is right -> drops accuracy > 1 pp & flags warning
    bad_preds = _make_overseer_preds(meta, g_blind_err=0.15, other_err=0.30, seed=43)
    (colab_dir / "phase2_O_uni_s42_lam0.0.json").write_text(
        json.dumps({"arm": "O_uni", "seed": 42, "lam": 0.0, "val_preds": uni_preds})
    )
    (colab_dir / "phase2_Ostar_ncl_s42_lam2.0.json").write_text(
        json.dumps({"arm": "O*_ncl", "seed": 42, "lam": 2.0, "val_preds": bad_preds})
    )

    report = p2.run_phase2_gate_evaluation(
        colab_outputs=colab_dir,
        phase1_logs=[log_path],
        output_dir=tmp_path / "out",
        generator="G",
        g2="G2",
        reference_models=("R1", "R2", "R3", "R4"),
    )

    assert report["gate"]["overall_gate_status"] == "PROVISIONAL_FAIL_NEEDS_3_SEEDS"
    comp = report["gate"]["comparisons"][0]
    assert comp["seeds"][0]["acc_guard_pass"] is False
    assert comp["any_contrarian_warning"] is True
    assert report["gate"]["recommended_treatment"] is None


def test_phase2_gate_blocks_test_split_leakage(tmp_path: Path):
    colab_dir = tmp_path / "leak"
    colab_dir.mkdir()
    (colab_dir / "o0_val_logits.jsonl").write_text(
        json.dumps(
            {
                "claim_id": "x1",
                "family": "code_output",
                "split": "test_heldout",
                "label": "true",
                "p_true": 0.8,
            }
        )
        + "\n"
    )
    with pytest.raises(ValueError, match="Leakage guard"):
        p2.load_colab_outputs(colab_dir)


def test_phase2_gate_reports_pending_when_only_controls_present():
    dummy_base = {
        "arm": "O_uni",
        "seed": 42,
        "lam": 0.0,
        "acc": 0.78,
        "bs_catch": 0.55,
        "acc_when_g_right": 0.82,
        "phi_with_g": 0.17,
        "mean_non_target_phi": 0.17,
        "diff_only_excess_co_error_binary": {"excess_co_error": 0.0056},
        "glmm_excess_co_error_with_g": {"excess_co_error": -0.0047},
    }
    dummy_ctrl = {**dummy_base, "arm": "O_hard", "lam": 2.0, "bs_catch": 0.65}
    gate = p2.evaluate_gate([dummy_base, dummy_ctrl])
    assert gate["overall_gate_status"] == "PENDING_TREATMENTS"


def test_phase2_gate_flags_per_family_anti_g_inversion():
    uni = {
        "arm": "O_uni",
        "seed": 42,
        "lam": 0.0,
        "acc": 0.78,
        "bs_catch": 0.55,
        "acc_when_g_right": 0.82,
        "phi_with_g": 0.17,
        "mean_non_target_phi": 0.17,
        "non_target_phi": {"glm-5.2": 0.21},
        "diff_only_excess_co_error_binary": {"excess_co_error": 0.006},
        "glmm_excess_co_error_with_g": {"excess_co_error": -0.004},
        "per_family": {
            "wdi": {"bs_n": 69, "all_auroc": 0.668, "g_right_auroc": 0.758},
        },
    }
    inverted = {
        **uni,
        "arm": "O*_w",
        "lam": 8.0,
        "phi_with_g": 0.02,
        "diff_only_excess_co_error_binary": {"excess_co_error": 0.001},
        "per_family": {
            "wdi": {"bs_n": 69, "all_auroc": 0.550, "g_right_auroc": 0.436},
        },
    }
    gate = p2.evaluate_gate([uni, inverted])
    comp = gate["comparisons"][0]
    assert comp["any_inversion_warning"] is True
    assert comp["seeds"][0]["seed_pass_diff_only"] is False
    assert gate["recommended_treatment"] is None

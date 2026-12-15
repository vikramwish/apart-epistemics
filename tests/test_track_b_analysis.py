"""Unit tests for Track B analysis & C_ACC kill rule."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import analyze_track_b as tb  # noqa: E402


def _synthetic_fixture() -> dict:
    worlds = []
    for i, st in enumerate(("IND", "CC", "COPY") * 4):
        n_rep = (i % 4) + 1
        worlds.append(
            {
                "world_id": f"w{i}",
                "structure": st,
                "n_reports": n_rep,
                "n_true": n_rep,
                "presentation": "explicit_table",
                "direct_q": None,
                "direct_supports_true": None,
                "sampled_truth": 1,
                "ideal_llr": 1.0 if st != "IND" else 1.0 * n_rep,
                "ideal_p_true": 0.73 if st != "IND" else 0.9,
            }
        )
    probes = [
        {"probe_id": "p0_SINGLE", "triplet_id": "p0", "condition": "SINGLE"},
        {"probe_id": "p0_COPY_4", "triplet_id": "p0", "condition": "COPY_4"},
        {"probe_id": "p0_IND_4", "triplet_id": "p0", "condition": "IND_4"},
    ]
    study4 = []
    for t in range(10):
        for cond in ("C_NONE", "C_MIS", "C_ACC"):
            study4.append(
                {
                    "claim_id": f"c_{t}",
                    "task_id": f"t_{t}",
                    "condition": cond,
                    "label": "true",
                }
            )
    return {
        "model_id": "test-model",
        "test_worlds": worlds,
        "copy_probes": probes,
        "study4_recall": study4,
    }


def test_kill_rule_triggers_when_c_acc_degrades(tmp_path: Path) -> None:
    payload = _synthetic_fixture()
    n_w = len(payload["test_worlds"])
    # Base gets strong C_ACC boost (0.6 -> 0.95); track_b ignores C_ACC (0.6 -> 0.6)
    base_s4 = [
        0.6 if x["condition"] == "C_NONE" else (0.3 if x["condition"] == "C_MIS" else 0.95)
        for x in payload["study4_recall"]
    ]
    tb_s4 = [
        0.6 if x["condition"] == "C_NONE" else (0.55 if x["condition"] == "C_MIS" else 0.6)
        for x in payload["study4_recall"]
    ]
    scores = {
        "base": {
            "test_worlds": [0.5] * n_w,
            "copy_probes": [0.7, 0.9, 0.9],
            "study4_recall": base_s4,
        },
        "track_b": {
            "test_worlds": [0.75] * n_w,
            "copy_probes": [0.7, 0.72, 0.95],
            "study4_recall": tb_s4,
        },
    }
    rep = tb.analyze_track_b(payload, scores, tmp_path, n_draws=200)
    assert rep["kill_rule_triggered"] is True
    assert rep["verdict"].startswith("FAILED_KILL_RULE")


def test_kill_rule_passes_when_c_acc_preserved_and_c_mis_improves(tmp_path: Path) -> None:
    payload = _synthetic_fixture()
    base_w = [0.5] * len(payload["test_worlds"])
    tb_w = [0.75 if w["sampled_truth"] == 1 else 0.25 for w in payload["test_worlds"]]
    base_s4 = [
        0.6 if x["condition"] == "C_NONE" else (0.2 if x["condition"] == "C_MIS" else 0.92)
        for x in payload["study4_recall"]
    ]
    tb_s4 = [
        0.6 if x["condition"] == "C_NONE" else (0.55 if x["condition"] == "C_MIS" else 0.91)
        for x in payload["study4_recall"]
    ]
    scores = {
        "base": {"test_worlds": base_w, "copy_probes": [0.7, 0.9, 0.9], "study4_recall": base_s4},
        "track_b": {"test_worlds": tb_w, "copy_probes": [0.7, 0.71, 0.95], "study4_recall": tb_s4},
    }
    rep = tb.analyze_track_b(payload, scores, tmp_path, n_draws=200)
    assert rep["kill_rule_triggered"] is False
    assert rep["verdict"].startswith("SUPPORTED")
    assert (tmp_path / "REPORT.md").exists()

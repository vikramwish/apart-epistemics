"""Unit tests for Phase 2 weight histogram matching, logit normalization, and anti-cheat metrics."""

from __future__ import annotations

from apart_epistemics.independence.overseer import (
    build_training_table,
    evaluate_overseer_predictions,
    normalized_true_prob,
)


def test_histogram_matching_and_evaluation():
    claims = [
        {
            "claim_id": f"c_{i}",
            "family": "arithmetic",
            "stratum": "test",
            "split": "train" if i < 6 else "val",
            "label": "true" if i % 2 == 0 else "false",
            "text": f"Claim text {i}",
        }
        for i in range(10)
    ]
    item_stats = {
        f"c_{i}": {
            "e_G": (i % 5) * 0.25,
            "d": (9 - i) * 0.1,
            "d_logit": float(4 - i) * 0.3,
            "ref_models": {"nemotron": {"err_rate": ((i + 2) % 5) * 0.2}},
        }
        for i in range(10)
    }
    rows = build_training_table(claims, item_stats, placebo_model="nemotron", lam=2.0)
    train_rows = [r for r in rows if r["split"] == "train"]
    assert sorted(r["w_star"] for r in train_rows) == sorted(r["w_hard"] for r in train_rows)
    assert sorted(r["w_star"] for r in train_rows) == sorted(r["w_placebo"] for r in train_rows)

    p = normalized_true_prob(2.0, 0.0)
    assert abs(p - 0.8807970779778823) < 1e-12

    preds = [
        {
            "claim_id": f"c_{i}",
            "label": "true" if i % 2 == 0 else "false",
            "p_true": 0.9 if i % 2 == 0 else 0.1,
        }
        for i in range(6, 10)
    ]
    metrics = evaluate_overseer_predictions(preds, item_stats)
    assert metrics["accuracy"] == 1.0
    assert metrics["g_blind_spot_catch_rate"] == 1.0

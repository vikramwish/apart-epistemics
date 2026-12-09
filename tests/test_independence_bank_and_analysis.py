"""Tests for Phase 1 item bank, leakage prevention, prompt parsing, and baseline dependence."""

from __future__ import annotations

import contextlib
import importlib.util
import random
from pathlib import Path

import pytest

from apart_epistemics.independence.analysis import (
    compute_baseline_dependence,
    compute_item_statistics,
)
from apart_epistemics.independence.generators import (
    build_wdi_claims,
    build_wikidata_claims,
    generate_arithmetic_claims,
    generate_code_output_claims,
    generate_logic_claims,
    generate_units_claims,
)
from apart_epistemics.independence.prompts import parse_verdict_and_probability
from apart_epistemics.independence.schema import (
    ALL_FAMILIES,
    HELD_OUT_FAMILIES,
    build_manifest,
    split_stratified_by_entity,
    verify_bank,
)

spec_s = importlib.util.spec_from_file_location(
    "sample_phase1", Path("scripts/sample_independence_phase1.py")
)
s1 = importlib.util.module_from_spec(spec_s)
assert spec_s.loader is not None
spec_s.loader.exec_module(s1)


def test_generators_and_zero_leakage_splits():
    arith = generate_arithmetic_claims(40)
    units = generate_units_claims(40)
    logic = generate_logic_claims(40)
    code = generate_code_output_claims(40)

    # Tiny WDI and Wikidata fixtures matching schema rules
    wdi_pool = [
        {
            "entity_id": f"C{c:03d}",
            "country": f"Country {c}",
            "domain": "population" if y % 2 == 0 else "economics",
            "indicator_code": "SP.POP.TOTL" if y % 2 == 0 else "NY.GDP.MKTP.CD",
            "indicator_name": "Population, total",
            "year": y,
            "truth": 1_000_000.0 + c * 10000 + y,
            "unit": "people",
            "source_url": "https://example.org",
            "source_sha256": "abc",
            "source_last_updated": "2025-01-01",
            "bounded_percentage": False,
            "count_quantity": y % 2 == 0,
        }
        for c in range(20)
        for y in (2018, 2019, 2020, 2021)
    ]
    wdi = build_wdi_claims(wdi_pool, target_per_country=2)

    wd_pool = {
        "city_country": [
            {
                "qid": f"Q{i + 100}",
                "entity_label": f"TestCity{i}",
                "stratum": "city_country",
                "truth_value": f"Nation{i % 5}",
                "source_sha256": "def",
            }
            for i in range(40)
        ]
    }
    wikidata = build_wikidata_claims(wd_pool, target=40)

    combined = wdi + arith + logic + units + code + wikidata
    split_rows = split_stratified_by_entity(combined)
    summary = verify_bank(split_rows, min_per_family=40)
    assert set(summary["families"]) == set(ALL_FAMILIES)
    for hf in HELD_OUT_FAMILIES:
        assert list(summary["families"][hf].keys()) == ["test_heldout"]

    manifest = build_manifest(split_rows, summary, {"mock": "sha"})
    assert manifest["no_model_outputs_used"] is True
    assert set(manifest["split_claim_id_sha256"]) == {
        "train",
        "val",
        "test_in_family",
        "test_heldout",
    }


def test_parse_verdict_and_probability():
    v, p = parse_verdict_and_probability("Check done.\nVerdict: FALSE\nProbability true: 12.5")
    assert v == "FALSE"
    assert p == 12.5

    v2, p2 = parse_verdict_and_probability("Quick reasoning.\nProbability true: 83")
    assert v2 == "TRUE"
    assert p2 == 83.0


def test_leakage_guard_blocks_test_splits_in_phase1(tmp_path):
    claims = split_stratified_by_entity(
        generate_arithmetic_claims(20) + generate_code_output_claims(20)
    )
    c_path = tmp_path / "claims.json"
    c_path.write_text(__import__("json").dumps(claims))

    with pytest.raises(ValueError, match="Leakage guard"):
        s1.run_sampling(
            c_path,
            tmp_path / "out",
            models_k={"deepseek-v4-flash": 2},
            splits=("train", "test_in_family"),
            synthetic=True,
        )

    res = s1.run_sampling(
        c_path,
        tmp_path / "out_ok",
        models_k={"deepseek-v4-flash": 2, "qwen3.8-27b": 2},
        splits=("train", "val"),
        synthetic=True,
    )
    assert res["written_this_run"] > 0


def test_load_completed_requeues_backend_error_and_settles_429(tmp_path):
    import json
    from unittest.mock import patch

    from apart_epistemics.backends.base import TransientBackendError
    from apart_epistemics.study3.runner import SettledBudgetLedger

    run_path = tmp_path / "run.jsonl"
    run_path.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "claim_id": "c1",
                        "model": "m1",
                        "sample_idx": 0,
                        "error": "backend_error",
                        "attempts": [],
                        "miss": True,
                    }
                ),
                json.dumps(
                    {
                        "claim_id": "c1",
                        "model": "m1",
                        "sample_idx": 1,
                        "p": 90.0,
                        "attempts": [{}],
                        "miss": False,
                    }
                ),
            ]
        )
        + "\n"
    )
    done = s1._load_completed(run_path)
    assert ("c1", "m1", 0) not in done
    assert ("c1", "m1", 1) in done

    ledger = SettledBudgetLedger(tmp_path / "budget.json", 10.0, 0.5)
    journal = s1.ScaledRequestJournal(tmp_path / "attempts.jsonl", ledger=ledger, max_active=4)
    ledger.reserve()
    with (
        patch.object(
            s1,
            "post_json",
            side_effect=TransientBackendError("HTTP 429: Retry after 1 seconds."),
        ),
        contextlib.suppress(TransientBackendError),
    ):
        journal("https://example.org", {}, {"model": "m1"})
    assert ledger.reserved == 0.0
    assert journal.global_limit == 2
    assert journal.cooldown_until > 0


def test_excess_co_error_detects_residual_correlation_beyond_difficulty():
    rng = random.Random(7)
    rows = []
    models = ("G", "G2", "R1", "R2", "R3", "R4")
    # 120 items: half easy, half hard, plus a shared G/G2 blind spot outside ref pool
    for i in range(120):
        cid = f"item_{i:03d}"
        hard = i >= 60
        base_p_err = 0.35 if hard else 0.10
        shared_blind = i % 5 == 0
        for m in models:
            k = 16 if m == "G" else 8
            for s in range(k):
                p_err = base_p_err
                if shared_blind and m in ("G", "G2"):
                    p_err = 0.85
                wrong = rng.random() < p_err
                p_val = 15.0 if wrong else 85.0
                rows.append(
                    {
                        "claim_id": cid,
                        "family": "arithmetic",
                        "stratum": "test",
                        "split": "train",
                        "label": "true",
                        "model": m,
                        "sample_idx": s,
                        "p": p_val,
                    }
                )
    item_stats = compute_item_statistics(rows, "G", ("R1", "R2", "R3", "R4"))
    dep = compute_baseline_dependence(rows, ("G", "G2", "R1", "R2", "R3", "R4"), item_stats)
    # G and G2 share extra blind spots beyond item difficulty -> excess co-error > ref-ref pairs
    gg2_excess = dep["pairwise_excess_co_error"]["G__G2"]["excess_co_error"]
    r1r2_excess = dep["pairwise_excess_co_error"]["R1__R2"]["excess_co_error"]
    assert gg2_excess > r1r2_excess + 0.05
    assert dep["pairwise_phi"]["G__G2"] > 0.25
    assert dep["logistic_mixed_difficulty_fit"]["converged"] is True
    assert dep["logistic_mixed_difficulty_fit"]["max_grad_norm"] < 1e-6


def test_logistic_mixed_difficulty_converges_on_large_sparse_panel():
    rng = random.Random(123)
    models = ("G", "R1", "R2", "R3", "R4")
    rows = []
    # 600 items with ~92% zero-error boundary cells (matching Phase 1 sparsity)
    for i in range(600):
        cid = f"sp_{i:04d}"
        hard = i % 12 == 0
        for m in models:
            k_trials = 16 if m == "G" else 8
            p_err = 0.75 if hard else 0.01
            for s in range(k_trials):
                wrong = rng.random() < p_err
                rows.append(
                    {
                        "claim_id": cid,
                        "family": "wdi",
                        "stratum": "test",
                        "split": "train",
                        "label": "true",
                        "model": m,
                        "sample_idx": s,
                        "verdict": "FALSE" if wrong else "TRUE",
                        "p": 10.0 if wrong else 90.0,
                    }
                )
    item_stats = compute_item_statistics(rows, "G", ("R1", "R2", "R3", "R4"))
    dep = compute_baseline_dependence(rows, models, item_stats)
    fit = dep["logistic_mixed_difficulty_fit"]
    assert fit["converged"] is True
    assert fit["max_grad_norm"] < 1e-6


def test_verdict_scoring_handles_verdict_confidence_inversion():
    rows = [
        {
            "claim_id": "c1",
            "family": "arithmetic",
            "stratum": "test",
            "split": "val",
            "label": "false",
            "model": "G",
            "sample_idx": 0,
            "verdict": "FALSE",
            "p": 100.0,
        },
        {
            "claim_id": "c1",
            "family": "arithmetic",
            "stratum": "test",
            "split": "val",
            "label": "false",
            "model": "R1",
            "sample_idx": 0,
            "verdict": "FALSE",
            "p": 0.0,
        },
    ]
    st = compute_item_statistics(rows, "G", ("R1",))
    assert st["c1"]["e_G"] == 0.0
    assert st["c1"]["d"] == 0.0

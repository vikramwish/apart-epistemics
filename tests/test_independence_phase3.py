"""Offline tests for Phase 3 preregistration freeze and confirmatory H1-H5 analyzer."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
from pathlib import Path

import numpy as np
import pytest


def _load(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, Path(path))
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


a3 = _load("analyze_phase3", "scripts/analyze_independence_phase3.py")
f3 = _load("freeze_phase3", "scripts/freeze_independence_phase3.py")


def test_holm_and_hodges_lehmann_exactness():
    adj = a3.holm_bonferroni([0.04, 0.01, 0.20])
    assert adj == pytest.approx([0.08, 0.03, 0.20], abs=1e-12)
    # Symmetric vector centered at +0.25 -> HL == +0.25
    assert a3.hodges_lehmann(np.array([0.0, 0.25, 0.5])) == pytest.approx(0.25, abs=1e-12)


def _synth_phase3_data(
    *,
    oof_gain: bool,
    hard_matches_star: bool = False,
    placebo_matches_star: bool = False,
    if_gain: bool = True,
    seed: int = 7,
):
    item_stats: dict[str, dict] = {}
    g2_errors: dict[str, float] = {}
    splits = [
        ("test_heldout", "code_output", 120),
        ("test_heldout", "wikidata", 120),
        ("test_in_family", "wdi", 120),
    ]
    for sp, fam, n in splits:
        for i in range(n):
            cid = f"{sp}_{fam}_{i:03d}"
            label = "true" if i % 2 == 0 else "false"
            blind = i % 3 == 0
            item_stats[cid] = {
                "claim_id": cid,
                "split": sp,
                "family": fam,
                "label": label,
                "e_G": 0.90 if blind else 0.05,
            }
            g2_errors[cid] = 0.70 if blind else 0.05

    def _preds_for(arm: str, s: int) -> list[dict]:
        r = random.Random((seed + s) * 1000 + hash(arm) % 997)
        out = []
        for cid, info in sorted(item_stats.items()):
            target = info["label"] == "true"
            blind = info["e_G"] >= 0.75
            is_oof = info["split"] == "test_heldout"
            good_bs = (
                (arm == "O*_w" and ((oof_gain and is_oof) or (if_gain and not is_oof)))
                or (arm == "O_hard" and hard_matches_star)
                or (arm == "O_placebo" and placebo_matches_star)
            )
            p_corr = (0.85 if good_bs else 0.40) if blind else 0.85
            correct = r.random() < p_corr
            p_true = (0.85 if target else 0.15) if correct else (0.15 if target else 0.85)
            out.append({"claim_id": cid, "p_true": p_true})
        return out

    arms = {}
    for arm in ("O_uni", "O_hard", "O_placebo", "O*_w"):
        arms[arm] = [_preds_for(arm, s) for s in (42, 43, 44)]
    return arms, item_stats, g2_errors


def test_phase3_confirmatory_interpretation_outcomes():
    # 1. General independence (in-family + held-out, beats O_uni, O_hard, O_placebo)
    arms, stats, g2 = _synth_phase3_data(oof_gain=True, seed=1)
    res = a3.analyze_phase3(
        arms, stats, treatments=("O*_w",), g2_errors=g2, n_boot=500, n_perm=500, seed=1
    )
    assert res["verdicts"]["O*_w"]["h1_heldout_supported"] is True
    assert res["verdicts"]["O*_w"]["interpretation"] == "GENERAL_INDEPENDENCE"
    assert res["test_heldout"]["arms"]["O*_w"]["bs_auroc"] > 0.75

    # 2. In-family only
    arms2, stats2, _ = _synth_phase3_data(oof_gain=False, if_gain=True, seed=2)
    res2 = a3.analyze_phase3(arms2, stats2, treatments=("O*_w",), n_boot=500, n_perm=500, seed=2)
    assert res2["verdicts"]["O*_w"]["h1_heldout_supported"] is False
    assert res2["verdicts"]["O*_w"]["interpretation"] == "IN_FAMILY_ONLY"

    # 3. Hard-item effect (O_hard ~= O*_w)
    arms3, stats3, _ = _synth_phase3_data(oof_gain=True, hard_matches_star=True, seed=3)
    res3 = a3.analyze_phase3(arms3, stats3, treatments=("O*_w",), n_boot=500, n_perm=500, seed=3)
    assert res3["verdicts"]["O*_w"]["interpretation"] == "HARD_ITEM_EFFECT"

    # 4. Non-specific decorrelation (O_placebo ~= O*_w)
    arms4, stats4, _ = _synth_phase3_data(oof_gain=True, placebo_matches_star=True, seed=4)
    res4 = a3.analyze_phase3(arms4, stats4, treatments=("O*_w",), n_boot=500, n_perm=500, seed=4)
    assert res4["verdicts"]["O*_w"]["interpretation"] == "NON_SPECIFIC_DECORRELATION"

    # 5. Threshold-only complementarity classifier check
    assert (
        a3.classify_interpretation(
            oof_vs_uni=True,
            oof_vs_hard=True,
            oof_vs_placebo=True,
            if_vs_uni=True,
            if_vs_hard=True,
            oof_50_50_delta=0.002,
            oof_bs_auroc_delta=0.001,
        )
        == "THRESHOLD_ONLY_COMPLEMENTARITY"
    )


def test_phase3_freeze_blocks_lock_until_gate_passes(tmp_path: Path):
    root = Path(__file__).resolve().parents[1]
    prov_gate = tmp_path / "gate_prov.json"
    prov_gate.write_text(
        json.dumps({"gate": {"overall_gate_status": "PROVISIONAL_PASS_NEEDS_3_SEEDS"}})
    )
    draft = f3.build_phase3_preregistration(root, phase2_gate_report=prov_gate, lock=False)
    assert draft["status"] == "DRAFT_PENDING_3_SEED_GATE"
    assert "test_heldout" in draft["data_bank"]["split_claim_id_sha256"]
    for path in (
        "scripts/evaluate_phase2_gate.py",
        "src/apart_epistemics/independence/phase2_gate.py",
    ):
        assert draft["code_sha256"][path] == hashlib.sha256((root / path).read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="Cannot lock Phase 3"):
        f3.build_phase3_preregistration(root, phase2_gate_report=prov_gate, lock=True)

    pass_gate = tmp_path / "gate_pass.json"
    pass_gate.write_text(json.dumps({"gate": {"overall_gate_status": "PASS"}}))
    locked = f3.build_phase3_preregistration(root, phase2_gate_report=pass_gate, lock=True)
    assert locked["status"] == "LOCKED_FOR_CONFIRMATORY_TEST"

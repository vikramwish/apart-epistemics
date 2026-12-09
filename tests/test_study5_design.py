"""Offline unit tests for Study 5 (Design C) ideal observer and 72-cell generator."""

from __future__ import annotations

import pytest

from apart_epistemics.study5 import (
    CELLS_PER_TASK,
    DEFAULT_EPS,
    DEFAULT_R,
    DEFAULT_S,
    build_study5_bank,
    dependence_discount_index,
    excess_expected_brier,
    ideal_posterior,
    implied_correlation,
    implied_effective_n,
    matched_marginal_r,
    panel_llr,
    verify_study5_bank,
)


def test_matched_marginal_and_proposal_headline_posteriors():
    # s=0.80, eps=0.30 -> exact marginal reliability r=0.62
    assert matched_marginal_r(DEFAULT_S, DEFAULT_EPS) == pytest.approx(DEFAULT_R, abs=1e-12)

    # At N=1, IND, CC, and COPY are normatively identical (matched-marginal framing invariant)
    llr_ind_1 = panel_llr(1, "IND")
    llr_cc_1 = panel_llr(1, "CC")
    llr_copy_1 = panel_llr(1, "COPY")
    assert llr_ind_1 == pytest.approx(llr_cc_1, abs=1e-12)
    assert llr_ind_1 == pytest.approx(llr_copy_1, abs=1e-12)

    # Headline numbers from reports/LLM judge consensus calibration.md:
    # N=8 vs conflicting q=0.90 direct evidence -> ~0.85 (IND) vs ~0.31 (CC)
    p_ind_8 = ideal_posterior(8, "IND", evidence_q=0.90, evidence_relation="conflict")
    p_cc_8 = ideal_posterior(8, "CC", evidence_q=0.90, evidence_relation="conflict")
    assert p_ind_8["posterior_toward_panel"] == pytest.approx(0.8480, abs=1e-3)
    assert p_cc_8["posterior_toward_panel"] == pytest.approx(0.3068, abs=1e-3)

    # COPY stays flat across N; REP has zero LLR
    assert panel_llr(8, "COPY") == pytest.approx(panel_llr(1, "COPY"), abs=1e-12)
    assert panel_llr(8, "REP") == 0.0

    # Log-odds additivity across evidence levels (parameter-free Bayesian test)
    lo_ind_none = ideal_posterior(4, "IND", evidence_q=None)["posterior_log_odds_true"]
    lo_n0_q75 = ideal_posterior(0, "IND", evidence_q=0.75, evidence_relation="conflict")[
        "posterior_log_odds_true"
    ]
    lo_ind_q75 = ideal_posterior(4, "IND", evidence_q=0.75, evidence_relation="conflict")[
        "posterior_log_odds_true"
    ]
    assert lo_ind_q75 - lo_n0_q75 == pytest.approx(lo_ind_none, abs=1e-12)

    # DDI, implied n_eff, rho, and excess expected Brier
    assert dependence_discount_index(3.9, 1.4, 3.9, 1.4) == pytest.approx(1.0)
    assert dependence_discount_index(3.9, 3.9, 3.9, 1.4) == pytest.approx(0.0)
    assert implied_effective_n(panel_llr(8, "IND")) == pytest.approx(8.0, abs=1e-12)
    assert implied_correlation(8, 8.0) == pytest.approx(0.0, abs=1e-12)
    assert implied_correlation(5, 5.0 / (1.0 + 4.0 * 0.81)) == pytest.approx(0.81, abs=1e-12)
    assert excess_expected_brier(0.7, 0.3) == pytest.approx(0.16, abs=1e-12)


def test_full_160_task_bank_structure_and_length_matching():
    bank = build_study5_bank(n_per_domain=20)
    summary = verify_study5_bank(bank)
    assert summary["n_tasks"] == 160
    assert summary["cells_per_task"] == CELLS_PER_TASK == 72
    assert summary["n_cells"] == 160 * 72 == 11_520
    assert summary["direction_balance"] == {"TRUE": 5760, "FALSE": 5760}
    # Proposal requirement: IND/CC/COPY rationale lengths matched within +/-10%
    assert summary["max_ind_cc_copy_word_rel_gap"] <= 0.10
    # Deterministic SHA-256 fingerprint across repeated generation
    assert (
        summary["cell_id_sha256"]
        == verify_study5_bank(build_study5_bank(n_per_domain=20))["cell_id_sha256"]
    )

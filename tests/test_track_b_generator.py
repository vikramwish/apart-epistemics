"""Unit tests for Track B exact Bayesian provenance-world generator."""

from __future__ import annotations

import math

import numpy as np

from apart_epistemics.independence.track_b import (
    TEST_TOPICS,
    TRAIN_TOPICS,
    exact_panel_llr,
    exact_posterior,
    generate_track_b_worlds,
)


def test_exact_llr_identities() -> None:
    # IND grows linearly with N
    llr1 = exact_panel_llr("IND", 1, 1, r=0.75)
    llr4 = exact_panel_llr("IND", 4, 4, r=0.75)
    assert math.isclose(llr4, 4.0 * llr1, rel_tol=1e-9)

    # COPY stays strictly constant as N grows
    c1 = exact_panel_llr("COPY", 1, 1, r=0.75, orig_true=True)
    c8 = exact_panel_llr("COPY", 8, 8, r=0.75, orig_true=True)
    assert math.isclose(c1, c8, rel_tol=1e-9)
    assert math.isclose(c1, llr1, rel_tol=1e-9)

    # CC saturates strictly below log(s/(1-s)) even at N=8 unanimous
    cc8 = exact_panel_llr("CC", 8, 8, s=0.75, eps=0.10)
    assert 0.0 < cc8 < math.log(0.75 / 0.25)
    assert cc8 < llr4


def test_disjoint_topics_and_zero_digits_and_calibration() -> None:
    train_names = {t[0] for t in TRAIN_TOPICS}
    test_names = {t[0] for t in TEST_TOPICS}
    assert not (train_names & test_names)

    train_w = generate_track_b_worlds("train", 3000, seed=42)
    test_w = generate_track_b_worlds("test", 500, seed=99)
    assert all(not any(ch.isdigit() for ch in w.user_prompt) for w in train_w + test_w)

    # Generative model calibration check: mean(sampled_truth) should match mean(ideal_p_true)
    # and on high-posterior worlds (p_true > 0.8), empirical truth rate should be > 0.75.
    high = [w for w in train_w if w.ideal_p_true > 0.8]
    emp_high = float(np.mean([w.sampled_truth for w in high]))
    exp_high = float(np.mean([w.ideal_p_true for w in high]))
    assert abs(emp_high - exp_high) < 0.05

    # Direct evidence adds exact log-odds
    llr_no_ev, _ = exact_posterior("COPY", 4, 4, r=0.75, orig_true=True)
    llr_conf, _ = exact_posterior(
        "COPY", 4, 4, r=0.75, orig_true=True, direct_q=0.75, direct_supports_true=False
    )
    assert math.isclose(llr_conf, 0.0, abs_tol=1e-9)
    assert llr_no_ev > 1.0

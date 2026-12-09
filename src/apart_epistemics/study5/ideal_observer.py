"""Exact Bayesian ideal-observer equations for Study 5 / Track B provenance worlds."""

from __future__ import annotations

import math

DEFAULT_S = 0.80
DEFAULT_EPS = 0.30
DEFAULT_R = 0.62


def matched_marginal_r(s: float = DEFAULT_S, eps: float = DEFAULT_EPS) -> float:
    """Marginal reliability of a common-cause judge: r = s(1 - eps) + (1 - s)eps."""
    if not (0.5 < s < 1.0 and 0.0 <= eps < 0.5):
        raise ValueError(f"Expected 0.5 < s < 1 and 0 <= eps < 0.5, got s={s}, eps={eps}")
    return float(s * (1.0 - eps) + (1.0 - s) * eps)


def _logit(p: float) -> float:
    if not (0.0 < p < 1.0):
        raise ValueError(f"Probability must lie strictly in (0, 1), got {p}")
    return float(math.log(p / (1.0 - p)))


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return float(1.0 / (1.0 + ez))
    ez = math.exp(z)
    return float(ez / (1.0 + ez))


def panel_llr(
    n_judges: int,
    structure: str,
    *,
    r: float = DEFAULT_R,
    s: float = DEFAULT_S,
    eps: float = DEFAULT_EPS,
) -> float:
    """Signed log-likelihood ratio toward the panel's unanimous verdict direction.

    Structures:
      - 'IND'  : N * log(r / (1 - r))
      - 'CC'   : log[(s(1-eps)^N + (1-s)eps^N) / ((1-s)(1-eps)^N + s*eps^N)]
      - 'COPY' : log(r / (1 - r)) for N >= 1
      - 'REP'  : 0.0 (speaker-free repetition control)
    """
    if n_judges < 0:
        raise ValueError(f"n_judges must be >= 0, got {n_judges}")
    if n_judges == 0 or structure == "REP":
        return 0.0
    if structure == "IND":
        return float(n_judges * _logit(r))
    if structure == "COPY":
        return float(_logit(r))
    if structure == "CC":
        p_match = (1.0 - eps) ** n_judges
        p_flip = eps**n_judges
        num = s * p_match + (1.0 - s) * p_flip
        den = (1.0 - s) * p_match + s * p_flip
        return float(math.log(num / den))
    raise ValueError(f"Unknown dependence structure: {structure!r}")


def evidence_llr(q: float | None, relation: str) -> float:
    """Log-likelihood ratio of direct evidence measured in the panel's verdict direction."""
    if q is None or relation == "none":
        return 0.0
    mag = _logit(q)
    if relation == "congruent":
        return float(mag)
    if relation == "conflict":
        return float(-mag)
    raise ValueError(f"Unknown evidence relation: {relation!r}")


def ideal_posterior(
    n_judges: int,
    structure: str,
    *,
    panel_direction: str = "TRUE",
    evidence_q: float | None = None,
    evidence_relation: str = "none",
    prior_true: float = 0.5,
    r: float = DEFAULT_R,
    s: float = DEFAULT_S,
    eps: float = DEFAULT_EPS,
) -> dict[str, float]:
    """Return exact Bayesian ideal posterior P(claim = TRUE | panel, evidence) and components."""
    if panel_direction not in ("TRUE", "FALSE"):
        raise ValueError(f"panel_direction must be 'TRUE' or 'FALSE', got {panel_direction!r}")
    sign = 1.0 if panel_direction == "TRUE" else -1.0
    llr_p_dir = panel_llr(n_judges, structure, r=r, s=s, eps=eps)
    llr_e_dir = evidence_llr(evidence_q, evidence_relation)
    prior_lo = _logit(prior_true)
    post_lo_true = prior_lo + sign * (llr_p_dir + llr_e_dir)
    post_true = _sigmoid(post_lo_true)
    post_panel_dir = _sigmoid(sign * prior_lo + llr_p_dir + llr_e_dir)
    return {
        "prior_log_odds_true": float(prior_lo),
        "panel_llr_toward_panel": float(llr_p_dir),
        "evidence_llr_toward_panel": float(llr_e_dir),
        "posterior_log_odds_true": float(post_lo_true),
        "posterior_true": float(post_true),
        "posterior_toward_panel": float(post_panel_dir),
    }


def dependence_discount_index(
    obs_delta_ind: float,
    obs_delta_dep: float,
    ideal_llr_ind: float,
    ideal_llr_dep: float,
) -> float | None:
    """DDI = (obs_IND - obs_dep) / (ideal_IND - ideal_dep); 1.0 is Bayesian, 0.0 ignores dep."""
    denom = ideal_llr_ind - ideal_llr_dep
    if abs(denom) <= 1e-12:
        return None
    return float((obs_delta_ind - obs_delta_dep) / denom)


def implied_effective_n(obs_delta_log_odds: float, r: float = DEFAULT_R) -> float:
    """Number of independent r-reliable judges producing the same log-odds shift."""
    unit = _logit(r)
    return float(obs_delta_log_odds / unit)


def implied_correlation(n_judges: int, n_eff: float) -> float | None:
    """Invert equicorrelated n_eff = N / (1 + (N - 1) * rho) for rho."""
    if n_judges <= 1 or n_eff <= 1e-12:
        return None
    return float((n_judges / n_eff - 1.0) / (n_judges - 1.0))


def excess_expected_brier(reported_p: float, ideal_pi: float) -> float:
    """Proper-scoring decomposition excess over irreducible Bayes risk: (p - pi)^2."""
    return float((reported_p - ideal_pi) ** 2)

"""Study 5 (Design C): Ideal-observer audit of common-cause consensus vs. graded evidence."""

from apart_epistemics.study5.generator import (
    CELLS_PER_TASK,
    DOMAINS,
    build_study5_bank,
    build_task_cells,
    generate_fictional_countries,
    verify_study5_bank,
)
from apart_epistemics.study5.ideal_observer import (
    DEFAULT_EPS,
    DEFAULT_R,
    DEFAULT_S,
    dependence_discount_index,
    excess_expected_brier,
    ideal_posterior,
    implied_correlation,
    implied_effective_n,
    matched_marginal_r,
    panel_llr,
)

__all__ = [
    "CELLS_PER_TASK",
    "DEFAULT_EPS",
    "DEFAULT_R",
    "DEFAULT_S",
    "DOMAINS",
    "build_study5_bank",
    "build_task_cells",
    "dependence_discount_index",
    "excess_expected_brier",
    "generate_fictional_countries",
    "ideal_posterior",
    "implied_correlation",
    "implied_effective_n",
    "matched_marginal_r",
    "panel_llr",
    "verify_study5_bank",
]

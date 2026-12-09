"""Pre-data power scenarios for a fresh judge-panel study; no model calls.

Normal and symmetric heavy-tailed task differences are planning assumptions,
not measurements from the proposed evidence-based experiment. Conservative
Bonferroni thresholds lower-bound Holm power for a single contrast. Monte Carlo
rank tests use the asymptotic approximation; final exact tests remain separate.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats


def plan(draws=4000):
    rng = np.random.default_rng(20261117)
    records = []
    for n in (64, 96, 128, 160, 192, 216, 256, 320, 384, 512):
        for shape in ("normal", "student_t5"):
            base = (
                rng.normal(size=(draws, n))
                if shape == "normal"
                else rng.standard_t(5, size=(draws, n)) / math.sqrt(5 / 3)
            )
            for sd in (0.04, 0.06, 0.08, 0.12):
                for effect in (0, 0.02, 0.04):
                    p = stats.wilcoxon(base * sd + effect, axis=1, method="approx").pvalue
                    for multiplicity in (6, 14, 15):
                        power = float(np.mean(p < 0.05 / multiplicity))
                        records.append(
                            {
                                "n_tasks": n,
                                "shape": shape,
                                "task_difference_sd": sd,
                                "effect": effect,
                                "holm_family_size": multiplicity,
                                "rejection_rate": power,
                                "monte_carlo_se": math.sqrt(power * (1 - power) / draws),
                            }
                        )
    return {
        "seed": 20261117,
        "simulations_per_scenario": draws,
        "status": "PLANNING SCENARIOS, not a frozen sample-size decision",
        "assumptions": [
            "Independent task differences conditional on domain sampling",
            "Symmetric normal or Student t5 distributions before adding a constant effect",
            "SD is stipulated: evidence provision may change it substantially",
            "Rank-test power is distribution-dependent; more judges do not replace more tasks",
            "m=6 covers pooled H1-H6; m=14 also includes four family H3 and four family H4 tests",
            "m=15 also includes H3 pooled across the three non-GLM families; evidence is confirmatory, recall secondary",
            "Effect-zero scenarios estimate rejection rates, not power",
        ],
        "cells_per_task_per_mode": 320,
        "scenarios": records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/study4-planning/power.json"))
    parser.add_argument("--draws", type=int, default=4000)
    args = parser.parse_args()
    result = plan(args.draws)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "scenarios": len(result["scenarios"])}))

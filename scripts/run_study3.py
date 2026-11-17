"""Run the preregistered judge panels, with an explicit synthetic/live gate."""

import argparse
import json
import subprocess
from pathlib import Path

from apart_epistemics.study3.runner import run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=Path("configs/study3_claims.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--prereg-commit", required=True)
    parser.add_argument("--provider-limit-evidence", type=Path)
    parser.add_argument("--no-budget-cap", action="store_true")
    args = parser.parse_args()
    for artifact in (
        "docs/PREREGISTRATION_study3_judge_panels.md",
        "scripts/analyze_study3.py",
        "configs/study3_claims.json",
        "tests/test_study3_analysis.py",
    ):
        subprocess.run(["git", "cat-file", "-e", f"{args.prereg_commit}:{artifact}"], check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", args.prereg_commit, "HEAD"], check=True)
    print(
        json.dumps(
            run(
                args.claims,
                args.output,
                synthetic=args.synthetic,
                prereg_hash=args.prereg_commit,
                provider_limit_evidence=args.provider_limit_evidence,
                no_budget_cap=args.no_budget_cap,
            ),
            indent=2,
        )
    )

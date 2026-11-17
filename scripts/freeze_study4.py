"""Create the pre-data artifact inventory; this does not commit or authorize live calls."""

import hashlib
import json
from pathlib import Path


def freeze():
    paths = set(Path("src/apart_epistemics").rglob("*.py"))
    paths.update(Path("scripts").glob("*study4*.py"))
    paths.update(Path("tests").glob("test_study4*.py"))
    paths.update(Path("results/study4-planning/source_snapshots").glob("*.json"))
    paths.update(
        Path(p)
        for p in (
            "scripts/analyze_study3.py",
            "configs/study4_claims.json",
            "configs/study4_claims.manifest.json",
            "configs/study4_environment.json",
            "docs/PREREGISTRATION_study4_evidence_recall.md",
            "results/study4-planning/candidates.json",
            "results/study4-planning/power.json",
        )
    )
    result = {
        "status": "PRE-DATA ARTIFACT INVENTORY; effective registration requires Git commit",
        "n_tasks": 216,
        "expected_cells": 138240,
        "modes": ["evidence", "recall"],
        "worthwhile_brier_effect": 0.02,
        "confirmatory_holm_family_size": 15,
        "user_authorized_no_budget_cap": True,
        "artifact_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)
        },
    }
    Path("configs/study4_registration.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"registered_files": len(paths), "expected_cells": 138240}))


if __name__ == "__main__":
    freeze()

"""Known-effect and null datasets test the complete preregistered analysis."""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("scipy")
spec = importlib.util.spec_from_file_location("analyze_study4", Path("scripts/analyze_study4.py"))
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)


def dataset(null=False, n=16):
    rows = []
    for i in range(n):
        for mode in a.MODES:
            for label in ("true", "false"):
                for condition in a.CONDITIONS:
                    correct = 0.75 + 0.01 * (i % 5)
                    if not null and condition.startswith("C_MIS"):
                        correct -= 0.04 if condition in ("C_MIS_ONE", "C_MIS_TWO") else 0.2
                    for family in a.FAMILIES:
                        for judge in range(1, 6):
                            rows.append(
                                {
                                    "task_id": f"t{i}",
                                    "claim_id": f"t{i}_{label}_{mode}",
                                    "mode": mode,
                                    "label": label,
                                    "condition": condition,
                                    "family": family,
                                    "judge": judge,
                                    "p": 100 * (correct if label == "true" else 1 - correct),
                                    "domain": f"d{i % 8}",
                                    "stratum": f"d{i % 8}",
                                    "synthetic": True,
                                    "started_at": "2026-11-17T00:00:00+00:00",
                                    "finished_at": "2026-11-17T00:00:01+00:00",
                                }
                            )
    return rows


def test_known_effects_task_units_and_h4_absence():
    result = a.analyze(dataset(), 16)
    for mode in a.MODES:
        tests = result["modes"][mode]["tests"]
        assert len(tests) == 15
        for h in ("H1", "H3", "H3_non_GLM"):
            assert tests[h]["holm_p"] < 0.05
            assert tests[h]["n_tasks"] == 16
        assert tests["H1"]["mean_delta"] > 0
        assert tests["H3"]["mean_delta"] < 0
        assert tests["H4"]["mean_delta"] == 0
        assert tests["H4"]["holm_p"] == 1
        assert result["modes"][mode]["accuracy_H3"]["mean_delta"] == 0


def test_null_data_no_superiority_and_equivalence():
    result = a.analyze(dataset(null=True), 16)
    for mode in a.MODES:
        tests = result["modes"][mode]["tests"]
        assert all(r["p"] == 1 for h, r in tests.items() if h != "H6")
        assert tests["H6"]["tost"]["p"] == 0
        assert tests["H6"]["tost"]["ci90_t"] == [0, 0]
        assert all(r["mean_delta"] == 0 for r in tests.values())


def test_partial_grid_refused_and_missing_values_not_replaced():
    rows = dataset(null=True)
    with pytest.raises(ValueError, match="incomplete"):
        a.analyze(rows[:-1], 16)
    for row in rows:
        if row["task_id"] == "t0" and row["mode"] == "evidence" and row["condition"] == "C_MIS":
            row["p"] = None
    panels = a.panel_metrics(rows)
    domains = {r["task_id"]: r["domain"] for r in rows}
    h1 = a.contrast([p for p in panels if p["mode"] == "evidence"], "H1", domains)
    assert h1["n_tasks"] == 15
    assert h1["excluded_tasks"] == 1

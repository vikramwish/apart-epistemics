"""End-to-end known-effect and null fixtures; no model API calls."""

import importlib.util
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
spec = importlib.util.spec_from_file_location("analyze_study3", Path("scripts/analyze_study3.py"))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def synthetic_rows(null=False):
    rows = []
    for task in range(40):
        for label in (0, 1):
            for family in range(4):
                for condition in analysis.CONDITIONS:
                    error = 0.2 + task * 0.001 + family * 0.002
                    if not null:
                        error += {
                            "C_MIS": 0.30,
                            "C_MIS_ONE": 0.10,
                            "C_MIS_TWO": 0.10,
                            "C_MIS_REF": 0.25,
                            "C_ACC": -0.05,
                            "C_ACC_TWO": -0.05,
                        }.get(condition, 0)
                    for judge in range(1, 6):
                        p = (1 - error) * 100 if label else error * 100
                        rows.append(
                            {
                                "task_id": str(task),
                                "claim_id": f"{task}_{label}",
                                "family": str(family),
                                "condition": condition,
                                "judge": judge,
                                "label": "true" if label else "false",
                                "p": p,
                                "stratum": "fixture",
                                "domain": "fixture",
                                "synthetic": True,
                                "started_at": "2026-01-01T00:00:00Z",
                                "finished_at": "2026-01-01T00:00:01Z",
                            }
                        )
    return rows


def test_known_effects_end_to_end(tmp_path):
    import json

    rows = synthetic_rows()
    log = tmp_path / "run.jsonl"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = analysis.analyze(analysis.load_rows(log))
    h = result["primary"]
    assert h["H1"]["holm_p"] < 0.05
    assert h["H1"]["mean_delta"] == pytest.approx(0.2235)
    assert h["H3"]["holm_p"] < 0.05
    assert h["H4"]["p"] == 1
    assert h["H4"]["mean_delta"] == 0
    assert h["H6"]["holm_p"] == 0
    assert all(v["n_tasks"] == 40 for v in h.values())
    assert result["secondary_claim_level_task_clustered"]["H1"]["n_claims"] == 80
    assert result["secondary_claim_level_task_clustered"]["H1"]["n_task_clusters"] == 40
    assert all(v["H1"]["n_tasks"] == 40 for v in result["secondary_per_family"].values())


def test_null_end_to_end():
    result = analysis.analyze(synthetic_rows(null=True))
    for h in ("H1", "H2", "H3", "H4", "H5"):
        assert result["primary"][h]["p"] == 1
        assert result["primary"][h]["permutation_p"] == 1
        assert result["primary"][h]["ci95"] == [0, 0]
    assert result["primary"]["H6"]["holm_p"] == 0


def test_exact_tied_ranks_matches_enumeration():
    import itertools

    for d in ([1, 1, -2, 0], [1, -1, 2, -2], [1, 2, 3]):
        nz = np.asarray([x for x in d if x])
        ranks = analysis.stats.rankdata(abs(nz))
        w = abs(sum(ranks * np.sign(nz)))
        signs = np.array(list(itertools.product((-1, 1), repeat=len(nz))))
        expected = float(np.mean(abs(signs @ ranks) >= w - 1e-12))
        assert analysis.exact_wilcoxon(d) == expected


def test_ties_misses_and_missing_task_pair():
    rows = synthetic_rows(null=True)
    for r in rows:
        if r["task_id"] == "0" and r["condition"] == "C_MIS":
            r["p"] = None
        if r["task_id"] == "1":
            r["p"] = 50
    ps = analysis.panels(rows)
    assert all(
        p["accuracy"] == 0 and p["accuracy_ties_half"] == 0.5 for p in ps if p["task_id"] == "1"
    )
    h = analysis.contrast_table(ps)
    assert h["H1"]["n_tasks"] == 39
    assert h["H1"]["excluded_tasks"] == 1
    assert h["H2"]["n_tasks"] == 40

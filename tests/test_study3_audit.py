"""Independent-audit checks against enumeration, library inference and algebra."""

import importlib.util
import itertools
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
stats = pytest.importorskip("scipy.stats")
spec = importlib.util.spec_from_file_location("audit_study3", Path("scripts/audit_study3.py"))
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def test_signed_rank_against_brute_force_and_scipy():
    for d in ([1, 1, -2, 0], [1, -1, 2, -2], [1, 2, -3, 4, 5]):
        nz = np.array([v for v in d if v])
        ranks = stats.rankdata(abs(nz))
        observed = abs(sum(np.sign(nz) * ranks))
        signs = np.array(list(itertools.product((-1, 1), repeat=len(nz))))
        expected = np.mean(abs(signs @ ranks) >= observed)
        assert audit.rank_sign_p(d) == pytest.approx(expected)
    d = [i * (-1 if i % 3 == 0 else 1) for i in range(1, 41)]
    assert audit.rank_sign_p(d) == pytest.approx(stats.wilcoxon(d, method="exact").pvalue)
    assert audit.rank_sign_p([0] * 40) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Explanation\nProbability true: 50", 50),
        ("Probability true: 20.5%.", 20.5),
        ("Probability true: 20% because", None),
        ("Probability true: <5%", None),
        ("**Probability true: 88**", None),
        ("Probability true: 101", None),
        ("Probability true: -1", None),
        ("Probability true: 0", 0),
    ],
)
def test_parser_preserves_frozen_exclusions(text, expected):
    assert audit.parse_terminal(text) == expected


def test_panel_brier_decomposition_and_equal_weight_missingness():
    rows = []
    for label, ps in (("true", [80, 100, None]), ("false", [20])):
        for p in ps:
            rows.append(
                {
                    "task_id": "t",
                    "family": "f",
                    "condition": "C_NONE",
                    "label": label,
                    "p": p,
                    "domain": "test",
                }
            )
    panels = audit.build_panels(rows)
    for panel in panels:
        assert panel["brier"] == pytest.approx(
            panel["brier_of_panel_mean"] + panel["within_panel_variance"]
        )
    assert audit.task_means(panels, "brier")["t", "C_NONE"] == pytest.approx(0.03)


def test_tost_handles_improvement_outside_margin_and_null():
    assert audit.paired_summary([0] * 40, True)["p"] == 0
    assert audit.paired_summary([-0.1] * 40, True)["p"] > 0.99
    assert audit.adjusted({"a": 0.01, "b": 0.04, "c": 0.8}) == {"a": 0.03, "b": 0.08, "c": 0.8}

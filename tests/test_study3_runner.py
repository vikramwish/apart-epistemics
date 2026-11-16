"""Offline backend, retry, and concurrent-budget regression proofs."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from apart_epistemics.backends.base import BudgetExceededError
from apart_epistemics.backends.providers import AdaptionBackend
from apart_epistemics.study3.design import FAMILIES, prompt
from apart_epistemics.study3.runner import SettledBudgetLedger, run, run_panel


def test_budget_reconciliation_and_unknown_charges(tmp_path):
    ledger = SettledBudgetLedger(tmp_path / "budget.json", 0.1, 0.04)
    ledger.reserve()
    ledger.settle(0.01)
    assert ledger.reserved == pytest.approx(0.01)
    ledger.reserve()
    ledger.settle(None)
    assert ledger.reserved == pytest.approx(0.05)
    ledger.reserve()
    with pytest.raises(BudgetExceededError):
        ledger.reserve()
    ledger.settle(0.002)
    assert ledger.reserved == pytest.approx(0.052)


def test_concurrent_reservations_do_not_exceed_cap(tmp_path):
    ledger = SettledBudgetLedger(tmp_path / "budget.json", 0.12, 0.04)

    def attempt(_):
        try:
            ledger.reserve()
            return True
        except BudgetExceededError:
            return False

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert sum(pool.map(attempt, range(20))) == 3
    assert ledger.reserved == pytest.approx(0.12)


@pytest.mark.parametrize("family", FAMILIES)
def test_real_backend_payload_and_format_retry(family):
    payloads = []

    def transport(url, headers, payload):
        payloads.append(payload)
        return {
            "status": "completed",
            "output_text": "bad" if len(payloads) == 1 else "Probability true: 75",
            "usage": {"cost": 0.001},
        }

    backend = AdaptionBackend(api_key="offline-fixture", transport=transport)
    claim = {"claim_id": "fixture", "label": "true", "text": "A claim was 10 units."}
    rows = list(run_panel(claim, "C_LIVE", family, backend, False, {}))
    assert len(rows) == 5
    assert len(payloads) == 6
    assert len(rows[0]["attempts"]) == 2
    assert all("temperature" not in p for p in payloads)
    assert all(p["model"] == family for p in payloads)
    if family.startswith(("glm", "qwen", "deepseek")):
        assert all(p["reasoning"] == {"effort": "none"} for p in payloads)
    assert "Panel so far" not in rows[0]["user_prompt"]
    for i, row in enumerate(rows):
        assert row["user_prompt"] == prompt(claim, "C_LIVE", [75] * i)


def test_parse_misses_are_not_resampled():
    backend = AdaptionBackend(
        api_key="offline-fixture", transport=lambda *a: {"output_text": "invalid"}
    )
    rows = list(
        run_panel(
            {"claim_id": "x", "label": "false", "text": "x"},
            "C_NONE",
            FAMILIES[0],
            backend,
            False,
            {},
        )
    )
    assert len(rows) == 5
    assert all(r["p"] is None and len(r["attempts"]) == 2 for r in rows)


def test_live_gate_precedes_backend_creation(tmp_path):
    with pytest.raises(ValueError, match="provider-enforced"):
        run(
            __import__("pathlib").Path("configs/study3_claims.json"),
            tmp_path,
            synthetic=False,
            prereg_hash="not-a-commit",
        )

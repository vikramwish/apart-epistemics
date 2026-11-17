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


def test_resume_preserves_budget_and_refuses_unsaved_responses(tmp_path):
    import json

    from apart_epistemics.study3.runner import RequestJournal, reconcile_journal

    ledger = SettledBudgetLedger(tmp_path / "budget.json", 15, 0.04)
    ledger.reserve()
    ledger.settle(0.003)
    ledger.reserve()
    path = tmp_path / "api_attempts.jsonl"
    entries = [{"response": {"usage": {"cost": 0.003}}}, {"error_type": "TransientBackendError"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in entries))
    journal = RequestJournal(path, ledger)
    with pytest.raises(ValueError, match="Unsaved"):
        reconcile_journal(journal, {})
    reconcile_journal(journal, {"cell": {"attempts": [{}]}})
    assert journal.calls == 2
    assert journal.spend == 0.003
    assert journal.unknown == 1
    assert ledger.reserved == pytest.approx(0.043)
    ledger.reserve()
    with pytest.raises(ValueError, match="Unjournaled"):
        reconcile_journal(journal, {"cell": {"attempts": [{}]}})


def test_key_rotation_keeps_one_budget_and_transport(tmp_path, monkeypatch):
    from apart_epistemics.study3.runner import AdaptionKeyPool, RequestJournal

    for suffix in ("", "2", "3", "4"):
        monkeypatch.setenv("ADAPTION_API_KEY" + suffix, "offline-fixture-" + suffix)
    ledger = SettledBudgetLedger(tmp_path / "budget.json", 15, 0.04)
    journal = RequestJournal(tmp_path / "requests.jsonl", ledger)
    pool = AdaptionKeyPool(journal, ledger)
    routed = [pool.for_model(FAMILIES[0]) for _ in range(8)]
    assert len(pool.backends) == 4
    assert all(b.budget_ledger is ledger and b._transport is journal for b in routed)
    assert all(b.model == FAMILIES[0] and b.max_retries == 25 for b in routed)
    assert [b._api_key for b in routed[:4]] == [b._api_key for b in routed[4:]]
    assert len({b._api_key for b in routed}) == 4


def test_explicit_uncapped_ledger_still_accounts_for_requests(tmp_path, monkeypatch):
    import sys

    from apart_epistemics.study3.runner import RequestJournal

    ledger = SettledBudgetLedger(tmp_path / "budget.json", sys.float_info.max, 0.04)
    journal = RequestJournal(tmp_path / "api_attempts.jsonl", ledger)
    journal.spend = 16
    monkeypatch.setattr(
        "apart_epistemics.study3.runner.post_json", lambda *args: {"usage": {"cost": 0.001}}
    )
    ledger.reserve()
    journal("https://offline.invalid", {}, {"model": "fixture"})
    assert journal.spend == pytest.approx(16.001)
    assert ledger.reserved == pytest.approx(0.001)
    journal.ledger.cap = 15
    with pytest.raises(BudgetExceededError):
        journal("https://offline.invalid", {}, {"model": "fixture"})

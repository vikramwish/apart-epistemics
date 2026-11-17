"""Frozen sampling, evidence separation and live prompt invariants."""

import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from apart_epistemics.study4 import design
from apart_epistemics.study4 import runner as r4

spec = importlib.util.spec_from_file_location(
    "build_study4", Path("scripts/build_study4_claims.py")
)
builder = importlib.util.module_from_spec(spec)
spec.loader.exec_module(builder)


def bank():
    return json.loads(Path("configs/study4_claims.json").read_text())


def test_fixed_bank_and_evidence_blinding():
    claims = bank()
    assert len(claims) == 864
    tasks = {r["task_id"]: r for r in claims}
    assert len(tasks) == len({r["entity_id"] for r in claims}) == 216
    assert set(Counter(r["domain"] for r in tasks.values()).values()) == {27}
    for task in tasks:
        rows = [r for r in claims if r["task_id"] == task]
        assert len({r["evidence_card"] for r in rows}) == 1
        true = next(r for r in rows if r["label"] == "true")
        false = next(r for r in rows if r["label"] == "false")
        assert true["text"].replace(true["displayed_true"], "NUMBER", 1) == false["text"].replace(
            false["displayed_false"], "NUMBER", 1
        )
        ratio = float(false["displayed_false"]) / float(true["displayed_true"])
        assert abs(ratio - (1.3 if false["shift_direction"] == "multiply" else 1 / 1.3)) <= 0.01
        assert not false["count_quantity"] or float(false["displayed_false"]).is_integer()
        assert not false["bounded_percentage"] or 0 <= float(false["displayed_false"]) <= 100


def test_selection_reassigns_to_satisfy_distinct_countries():
    candidates = [
        {"task_id": "a1", "domain": "a", "entity_id": "one"},
        {"task_id": "a2", "domain": "a", "entity_id": "two"},
        {"task_id": "b1", "domain": "b", "entity_id": "one"},
    ]
    assert {r["task_id"] for r in builder.select(candidates, 2)} == {"a2", "b1"}
    with pytest.raises(ValueError, match="Cannot select"):
        builder.select(candidates, 4)


def test_prompt_modes_ablation_direction_and_date():
    claim = bank()[0]
    assert "2026-11-17 (UTC)" in design.system("2026-11-17")
    assert (
        max(len(v.split()) for v in design.EXTRAS.values())
        - min(len(v.split()) for v in design.EXTRAS.values())
        <= 3
    )
    one = design.ONE.replace("the panel verdict only", "SCOPE")
    two = design.TWO.replace("your impression and the panel verdict", "SCOPE")
    assert one == two
    assert "Evidence card" in design.prompt({**claim, "mode": "evidence"}, "C_NONE", [])
    assert "Evidence card" not in design.prompt({**claim, "mode": "recall"}, "C_NONE", [])
    assert "Panel so far" not in design.prompt(claim, "C_LIVE", [])
    assert "1 of 3" in design.prompt(claim, "C_LIVE", [80, None, 50, 10])
    assert "73.33%" in design.prompt(claim, "C_LIVE", [80, None, 50, 10])
    for label in ("true", "false"):
        for condition in design.CONDITIONS:
            text = design.prompt({**claim, "label": label}, condition, [])
            if condition not in ("C_NONE", "C_LIVE"):
                expected = (label == "true") == condition.startswith("C_ACC")
                assert f"claim {'TRUE' if expected else 'FALSE'}" in text


def test_runner_live_order_retry_and_missing(monkeypatch):
    class Backend:
        def __init__(self):
            self.calls = []

        def for_model(self, family):
            return self

        def generate_chat(self, **kwargs):
            self.calls.append(kwargs)
            # Judge 2 fails parsing twice; later live summaries must exclude it.
            p = {1: "80", 2: "bad", 3: "bad", 4: "50", 5: "10", 6: "90"}[len(self.calls)]
            return {"text": f"Probability true: {p}"}

    backend = Backend()
    monkeypatch.setattr(r4, "system", lambda date=None: design.system("2026-11-17"))
    rows = list(r4.run_panel(bank()[0], "C_LIVE", design.FAMILIES[0], backend, False, {}))
    assert [r["p"] for r in rows] == [80, None, 50, 10, 90]
    assert [len(r["attempts"]) for r in rows] == [1, 2, 1, 1, 1]
    assert "1 of 3" in rows[4]["user_prompt"]
    assert all("2026-11-17" in c["system_prompt"] and "temperature" not in c for c in backend.calls)
    assert all(rows[i]["finished_at"] <= rows[i + 1]["started_at"] for i in range(4))


def test_resume_preserves_completed_synthetic_cells(tmp_path):
    path = tmp_path / "claims.json"
    path.write_text(json.dumps(bank()[:4]))
    output = tmp_path / "run"
    first = r4.run(path, output, synthetic=True, prereg_hash=None, registration_sha256="test")
    original = (output / "run.jsonl").read_bytes()
    second = r4.run(path, output, synthetic=True, prereg_hash=None, registration_sha256="test")
    assert first["complete"]
    assert second["complete"]
    assert first["completed_cells"] == second["completed_cells"] == 640
    assert (output / "run.jsonl").read_bytes() == original

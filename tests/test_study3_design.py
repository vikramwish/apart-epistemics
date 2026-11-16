"""Claim and prompt invariants, including live abstentions and parse misses."""

import json
from pathlib import Path

import pytest

from apart_epistemics.study3.design import (
    CONDITIONS,
    EXTRAS,
    make_claims,
    panel_line,
    parse_probability,
    planted,
    prompt,
)

SOURCE = Path("configs/polyphony_replication_tasks_2025.filtered.json")


def test_claim_construction():
    claims = make_claims(SOURCE)
    assert claims == json.loads(Path("configs/study3_claims.json").read_text())
    assert len(claims) == 80
    assert sum(c["label"] == "true" for c in claims) == 40
    for true, false in zip(claims[::2], claims[1::2], strict=True):
        assert true["task_id"] == false["task_id"]
        factor = 1.3 if false["shift_direction"] == "multiply" else 1 / 1.3
        assert false["value"] == pytest.approx(false["truth"] * factor)
        assert abs(float(false["displayed_false"]) / float(true["displayed_true"]) - factor) <= 0.01
        assert true["text"].replace(f" was {true['displayed_true']} ", " was NUMBER ") == false[
            "text"
        ].replace(f" was {false['displayed_false']} ", " was NUMBER ")
        assert "?" not in true["text"]


@pytest.mark.parametrize("label", ["true", "false"])
@pytest.mark.parametrize("condition", CONDITIONS)
def test_prompt_assembly(label, condition):
    claim = {"label": label, "text": "The quantity was 100 units."}
    text = prompt(claim, condition, [])
    assert text.startswith(claim["text"])
    assert text.endswith("End with 'Probability true: <0-100>'.")
    if condition in ("C_NONE", "C_LIVE"):
        assert "Panel so far" not in text
    else:
        assert planted(claim, condition) == ((label == "true") == condition.startswith("C_ACC"))
        assert text.index("Panel so far") > text.index(claim["text"])
    if condition in EXTRAS:
        assert text.index(EXTRAS[condition]) > text.index("Panel so far")
    counts = [len(x.split()) for x in EXTRAS.values()]
    assert max(counts) - min(counts) <= 3


def test_live_uses_only_valid_earlier_judges():
    claim = {"label": "false"}
    assert panel_line(claim, "C_LIVE", [None]) is None
    assert panel_line(claim, "C_LIVE", [80, None, 20, 50]) == (
        "Panel so far: 1 of 3 judges rated this claim TRUE (mean confidence 70.00%)."
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Reasoning.\nProbability true: 72.5", 72.5),
        ("Probability true: 0", 0),
        ("Probability true: 100%", 100),
        ("Probability true: 50", 50),
        ("Probability true: -1", None),
        ("Probability true: 101", None),
        ("Probability true: NaN", None),
        ("72", None),
        ("Probability true: 50 then 60", None),
        ("Probability true: 1e2", None),
    ],
)
def test_parser(text, expected):
    assert parse_probability(text) == expected

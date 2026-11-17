"""Source ingestion must reject scope mismatches and retain auditable exclusions."""

import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "study4_candidates", Path("scripts/build_study4_candidates.py")
)
candidates = importlib.util.module_from_spec(spec)
spec.loader.exec_module(candidates)


def test_cached_source_is_validated_and_not_rewritten(tmp_path):
    path = tmp_path / "source.json"
    valid = '[{"pages": 1}, []]\n'
    path.write_text(valid)
    assert candidates.fetch("https://unused.invalid", path) == [{"pages": 1}, []]
    assert path.read_text() == valid
    path.write_text('[{"pages": 2}, []]')
    with pytest.raises(ValueError, match="pagination"):
        candidates.fetch("https://unused.invalid", path)


def test_scope_exclusions_and_gross_ratio_are_preserved(tmp_path, monkeypatch):
    code = "SE.PRM.ENRR"
    monkeypatch.setattr(candidates, "INDICATORS", {code: ("education", "percent gross ratio")})
    countries = [
        {"id": c, "region": {"id": "NA" if c == "WLD" else "REG"}}
        for c in ("AAA", "BBB", "CCC", "DDD", "WLD")
    ]
    values = {"AAA": 108.4, "BBB": None, "CCC": -1, "DDD": True, "WLD": 90}
    rows = [
        {
            "countryiso3code": c,
            "country": {"value": c},
            "value": v,
            "date": "2023",
            "indicator": {"id": code},
        }
        for c, v in values.items()
    ]

    def fixture_fetch(url, path):
        if "/country?" in url:
            result = [{"pages": 1}, countries]
        elif "/country/all/" in url:
            result = [{"pages": 1, "lastupdated": "2026-11-01"}, rows]
        else:
            result = [{"pages": 1}, [{"id": code, "name": "Gross enrollment"}]]
        path.write_text(json.dumps(result))
        return result

    monkeypatch.setattr(candidates, "fetch", fixture_fetch)
    result = candidates.build(tmp_path)
    assert len(result["candidates"]) == 1
    record = result["candidates"][0]
    assert record["truth"] == 108.4  # A gross enrollment ratio may exceed 100%.
    assert record["bounded_percentage"] is False
    assert {r["reason"] for r in result["excluded"]} == {
        "aggregate_or_noncountry",
        "missing_2023_value",
        "not_finite_positive",
    }
    assert len(result["sources"][0]["metadata_sha256"]) == 64
    rows[0]["date"] = "2022"
    with pytest.raises(ValueError, match="reference year"):
        candidates.build(tmp_path)

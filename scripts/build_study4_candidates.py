"""Download and freeze a fresh, versioned candidate pool; no LLM/provider calls.

This constructs candidates, not a selected or preregistered sample. Each fact is
explicitly attributed to the archived WDI release. Country/indicator dependence
must be handled by the final sampling plan before any live judges are called.
"""

import argparse
import hashlib
import json
import math
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

INDICATORS = {
    "SP.POP.TOTL": ("population", "people"),
    "NY.GDP.MKTP.CD": ("economics", "current US dollars"),
    "SE.PRM.ENRR": ("education", "percent gross enrollment ratio"),
    "SP.DYN.LE00.IN": ("health", "years"),
    "AG.YLD.CREL.KG": ("agriculture", "kilograms per hectare"),
    "IT.NET.USER.ZS": ("communications", "percent of population"),
    "EG.ELC.ACCS.ZS": ("energy", "percent of population with access to electricity"),
    "IS.AIR.PSGR": ("aviation", "passengers carried by registered air carriers"),
}


def fetch(url, path):
    if path.exists():
        raw = path.read_bytes()
    else:
        req = urllib.request.Request(url, headers={"User-Agent": "Study4-source-audit/1.0"})
        with urllib.request.urlopen(req, timeout=45) as response:
            raw = response.read()
    parsed = json.loads(raw)
    if not isinstance(parsed, list) or len(parsed) != 2 or parsed[0].get("pages") != 1:
        raise ValueError(f"Unexpected response or unhandled pagination: {url}")
    if not path.exists():
        path.write_bytes(raw)
    return parsed


def build(output):
    snapshots = output / "source_snapshots"
    snapshots.mkdir(parents=True, exist_ok=True)
    base = "https://api.worldbank.org/v2"
    country_url = f"{base}/country?format=json&per_page=1000"
    countries = fetch(country_url, snapshots / "countries.json")
    real = {r["id"]: r for r in countries[1] if r["region"]["id"] != "NA"}
    candidates, exclusions, sources = [], [], []
    for code, (domain, unit) in INDICATORS.items():
        metadata_url = f"{base}/indicator/{code}?format=json&source=2"
        data_url = (
            f"{base}/country/all/indicator/{code}?date=2023&format=json&per_page=20000&source=2"
        )
        meta_path = snapshots / f"{code}.metadata.json"
        meta = fetch(metadata_url, meta_path)[1][0]
        if meta["id"] != code:
            raise ValueError(f"Indicator metadata mismatch: {code}")
        data_path = snapshots / f"{code}.data.json"
        data = fetch(data_url, data_path)
        source_hash = hashlib.sha256(data_path.read_bytes()).hexdigest()
        sources.append(
            {
                "indicator": code,
                "metadata_url": metadata_url,
                "data_url": data_url,
                "data_sha256": source_hash,
                "metadata_sha256": hashlib.sha256(meta_path.read_bytes()).hexdigest(),
                "last_updated": data[0].get("lastupdated"),
                "source_organization": meta.get("sourceOrganization"),
                "definition": meta.get("sourceNote"),
            }
        )
        for row in data[1]:
            if row["date"] != "2023" or row["indicator"]["id"] != code:
                raise ValueError(f"Unexpected reference year or indicator in {code}")
            country = row["countryiso3code"]
            v = row["value"]
            reason = None
            if country not in real:
                reason = "aggregate_or_noncountry"
            elif v is None:
                reason = "missing_2023_value"
            elif (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v <= 0
            ):
                reason = "not_finite_positive"
            elif code in ("SP.POP.TOTL", "IS.AIR.PSGR") and v < 1000:
                reason = "count_too_small_for_three_significant_figure_claims"
            if reason:
                exclusions.append({"country": country, "indicator": code, "reason": reason})
                continue
            candidates.append(
                {
                    "task_id": f"wdi_{country}_{code.lower().replace('.', '_')}_2023",
                    "entity_id": country,
                    "country": row["country"]["value"],
                    "domain": domain,
                    "indicator_code": code,
                    "indicator_name": meta["name"],
                    "year": 2023,
                    "truth": v,
                    "unit": unit,
                    "source_url": data_url,
                    "metadata_url": metadata_url,
                    "source_sha256": source_hash,
                    "source_last_updated": data[0].get("lastupdated"),
                    "source_organization": meta.get("sourceOrganization"),
                    "definition": meta.get("sourceNote"),
                    "bounded_percentage": code in ("IT.NET.USER.ZS", "EG.ELC.ACCS.ZS"),
                    "count_quantity": code in ("SP.POP.TOTL", "IS.AIR.PSGR"),
                }
            )
        print(
            json.dumps(
                {"domain": domain, "candidates": sum(r["domain"] == domain for r in candidates)}
            ),
            flush=True,
        )
    result = {
        "status": "CANDIDATE POOL ONLY; not registered or collected",
        "built_at": datetime.now(UTC).isoformat(),
        "reference_year": 2023,
        "selection_uses_model_outputs": False,
        "country_metadata_sha256": hashlib.sha256(
            (snapshots / "countries.json").read_bytes()
        ).hexdigest(),
        "sources": sources,
        "candidates": sorted(candidates, key=lambda r: r["task_id"]),
        "excluded": exclusions,
    }
    if {r["domain"] for r in candidates} != {domain for domain, _ in INDICATORS.values()}:
        raise ValueError("At least one prespecified domain has no eligible candidates")
    (output / "candidates.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/study4-planning"))
    args = ap.parse_args()
    result = build(args.output)
    print(
        json.dumps(
            {
                "candidates": len(result["candidates"]),
                "countries": len({r["entity_id"] for r in result["candidates"]}),
            }
        )
    )

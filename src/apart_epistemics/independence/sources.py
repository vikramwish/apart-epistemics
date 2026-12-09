"""Authoritative institutional snapshot fetchers for WDI (2018-2022) and Wikidata."""

from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Any

WDI_INDICATORS: dict[str, tuple[str, str]] = {
    "SP.POP.TOTL": ("population", "people"),
    "NY.GDP.MKTP.CD": ("economics", "current US dollars"),
    "SE.PRM.ENRR": ("education", "percent gross enrollment ratio"),
    "SP.DYN.LE00.IN": ("health", "years"),
    "AG.YLD.CREL.KG": ("agriculture", "kilograms per hectare"),
    "IT.NET.USER.ZS": ("communications", "percent of population"),
    "EG.ELC.ACCS.ZS": ("energy", "percent of population with access to electricity"),
    "IS.AIR.PSGR": ("aviation", "passengers carried by registered air carriers"),
    "NY.GDP.PCAP.CD": ("gdp_per_capita", "current US dollars"),
    "SP.DYN.TFRT.IN": ("fertility", "births per woman"),
    "SP.URB.TOTL.IN.ZS": ("urbanization", "percent of total population"),
    "SL.UEM.TOTL.ZS": ("unemployment", "percent of total labor force"),
}

BOUNDED_PERCENT_INDICATORS = {
    "IT.NET.USER.ZS",
    "EG.ELC.ACCS.ZS",
    "SP.URB.TOTL.IN.ZS",
    "SL.UEM.TOTL.ZS",
}
COUNT_INDICATORS = {"SP.POP.TOTL", "IS.AIR.PSGR"}

WIKIDATA_UNION_QUERY = """
SELECT ?kind ?e ?eLabel ?v ?vLabel ?extra WHERE {
  {
    SELECT ("sovereign_capital" AS ?kind) ?e ?v ("" AS ?extra) WHERE {
      ?e wdt:P31 wd:Q3624078; wdt:P36 ?v .
      FILTER NOT EXISTS { ?e p:P36 ?st . ?st ps:P36 ?v; pq:P582 ?end . }
    } LIMIT 400
  }
  UNION
  {
    SELECT ("chemical_element" AS ?kind) ?e ?v (?num AS ?extra) WHERE {
      ?e wdt:P31 wd:Q11344; wdt:P246 ?v; wdt:P1086 ?num .
    } LIMIT 200
  }
  UNION
  {
    SELECT ("city_country" AS ?kind) ?e ?v ("" AS ?extra) WHERE {
      ?e wdt:P31 wd:Q515; wdt:P17 ?v; wdt:P1082 ?pop .
      FILTER(?pop > 150000)
    } LIMIT 2500
  }
  UNION
  {
    SELECT ("mountain_country" AS ?kind) ?e ?v ("" AS ?extra) WHERE {
      ?e wdt:P31 wd:Q8502; wdt:P17 ?v; wdt:P2044 ?elev .
      FILTER(?elev > 1500)
    } LIMIT 2500
  }
  UNION
  {
    SELECT ("river_country" AS ?kind) ?e ?v ("" AS ?extra) WHERE {
      ?e wdt:P31 wd:Q4022; wdt:P17 ?v; wdt:P2043 ?len .
      FILTER(?len > 150)
    } LIMIT 2000
  }
  UNION
  {
    SELECT ("airport_country" AS ?kind) ?e ?v ("" AS ?extra) WHERE {
      ?e wdt:P31 wd:Q1248784; wdt:P17 ?v; wdt:P238 ?iata .
    } LIMIT 2500
  }
  UNION
  {
    SELECT ("nobel_year" AS ?kind) ?e (STR(YEAR(?t)) AS ?v) ("" AS ?extra) WHERE {
      ?e wdt:P31 wd:Q5; p:P166 ?st .
      ?st ps:P166 ?aw . ?aw wdt:P361* wd:Q7191 .
      ?st pq:P585 ?t .
    } LIMIT 1200
  }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
}
""".strip()

_QID_RE = re.compile(r"^Q\d+$")


def _cached_fetch_json(url: str, path: Path, timeout: int = 45) -> tuple[Any, str]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raw = path.read_bytes()
    else:
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "apart-epistemics-independence-bank/1.0",
                "Accept": "application/json",
            },
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    return json.loads(raw), sha


def fetch_wdi_pool(
    snapshot_dir: Path,
    study4_claims_path: Path | None = None,
    years: tuple[int, ...] = (2018, 2019, 2020, 2021, 2022),
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Fetch frozen multi-year World Bank WDI observations excluding Study 4 exact cells."""
    base = "https://api.worldbank.org/v2"
    date_span = f"{min(years)}:{max(years)}"
    countries_raw, countries_sha = _cached_fetch_json(
        f"{base}/country?format=json&per_page=1000",
        snapshot_dir / "countries.json",
    )
    real_countries = {r["id"]: r for r in countries_raw[1] if r["region"]["id"] != "NA"}
    hashes: dict[str, str] = {"wdi_countries": countries_sha}

    excluded_triples: set[tuple[str, str, int]] = set()
    if study4_claims_path and study4_claims_path.exists():
        for row in json.loads(study4_claims_path.read_text()):
            excluded_triples.add((row["entity_id"], row["indicator_code"], int(row["year"])))

    pool: list[dict[str, Any]] = []
    seen_obs: set[tuple[str, str, int]] = set()
    year_strs = {str(y) for y in years}

    for code, (domain, unit) in WDI_INDICATORS.items():
        meta_url = f"{base}/indicator/{code}?format=json&source=2"
        data_url = (
            f"{base}/country/all/indicator/{code}?date={date_span}"
            "&format=json&per_page=20000&source=2"
        )
        meta_raw, meta_sha = _cached_fetch_json(meta_url, snapshot_dir / f"{code}.metadata.json")
        data_raw, data_sha = _cached_fetch_json(data_url, snapshot_dir / f"{code}.data.json")
        if not isinstance(data_raw, list) or len(data_raw) != 2 or data_raw[0].get("pages") != 1:
            raise ValueError(f"Unexpected pagination or WDI payload for {code}")
        meta = meta_raw[1][0]
        hashes[f"wdi_{code}_meta"] = meta_sha
        hashes[f"wdi_{code}_data"] = data_sha
        last_updated = data_raw[0].get("lastupdated")

        for row in data_raw[1]:
            iso = row.get("countryiso3code")
            yr = row.get("date")
            val = row.get("value")
            if iso not in real_countries or yr not in year_strs:
                continue
            y_int = int(yr)
            obs_key = (iso, code, y_int)
            if obs_key in excluded_triples or obs_key in seen_obs:
                continue
            if (
                val is None
                or isinstance(val, bool)
                or not isinstance(val, int | float)
                or not math.isfinite(val)
                or val <= 0
            ):
                continue
            if code in COUNT_INDICATORS and val < 1000:
                continue
            seen_obs.add(obs_key)
            pool.append(
                {
                    "entity_id": iso,
                    "country": row["country"]["value"],
                    "domain": domain,
                    "indicator_code": code,
                    "indicator_name": meta["name"],
                    "year": y_int,
                    "truth": float(val),
                    "unit": unit,
                    "source_url": data_url,
                    "source_sha256": data_sha,
                    "source_last_updated": last_updated,
                    "bounded_percentage": code in BOUNDED_PERCENT_INDICATORS,
                    "count_quantity": code in COUNT_INDICATORS,
                }
            )
    pool.sort(key=lambda r: (r["entity_id"], r["indicator_code"], r["year"]))
    return pool, hashes


def fetch_wikidata_pool(
    snapshot_dir: Path,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    """Fetch a frozen Wikidata SPARQL snapshot filtered to strict single-valued QIDs."""
    url = "https://query.wikidata.org/sparql?format=json&query=" + urllib.parse.quote(
        WIKIDATA_UNION_QUERY
    )
    raw, sha = _cached_fetch_json(url, snapshot_dir / "wikidata_union.json", timeout=60)
    hashes = {"wikidata_union": sha}
    bindings = raw.get("results", {}).get("bindings", [])

    by_kind_qid: dict[str, dict[str, list[tuple[str, str, dict[str, Any]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in bindings:
        kind = row["kind"]["value"]
        qid = row["e"]["value"].rsplit("/", 1)[-1]
        e_label = row.get("eLabel", {}).get("value", "").strip()
        if not e_label or _QID_RE.match(e_label):
            continue
        if kind == "chemical_element":
            sym = row.get("v", {}).get("value", "").strip()
            num = row.get("extra", {}).get("value", "").strip()
            if not sym or not num.isdigit() or not (1 <= int(num) <= 118):
                continue
            val_str = f"{sym} (atomic number {num})"
            extra: dict[str, Any] = {"symbol": sym, "atomic_number": int(num)}
        elif kind == "nobel_year":
            yr = row.get("v", {}).get("value", "").strip()
            if not yr.isdigit():
                continue
            val_str = yr
            extra = {"year": int(yr)}
        else:
            v_label = row.get("vLabel", {}).get("value", "").strip()
            if not v_label or _QID_RE.match(v_label):
                continue
            val_str = v_label
            extra = {}
        by_kind_qid[kind][qid].append((e_label, val_str, extra))

    pools: dict[str, list[dict[str, Any]]] = {}
    seen_qids: set[str] = set()
    for kind in sorted(by_kind_qid):
        cleaned: list[dict[str, Any]] = []
        for qid in sorted(by_kind_qid[kind]):
            if qid in seen_qids:
                continue
            vals = {v for _, v, _ in by_kind_qid[kind][qid]}
            if len(vals) != 1:
                continue
            e_label, val_str, extra = by_kind_qid[kind][qid][0]
            seen_qids.add(qid)
            cleaned.append(
                {
                    "qid": qid,
                    "entity_label": e_label,
                    "stratum": kind,
                    "truth_value": val_str,
                    "source_sha256": sha,
                    **extra,
                }
            )
        pools[kind] = cleaned
    return pools, hashes

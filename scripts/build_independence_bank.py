"""Build and freeze the 6-family, >=12,000-claim Independence Engineering bank with split hashes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apart_epistemics.independence.generators import (
    build_wdi_claims,
    build_wikidata_claims,
    generate_arithmetic_claims,
    generate_code_output_claims,
    generate_logic_claims,
    generate_units_claims,
)
from apart_epistemics.independence.schema import (
    build_manifest,
    split_stratified_by_entity,
    verify_bank,
)
from apart_epistemics.independence.sources import fetch_wdi_pool, fetch_wikidata_pool


def build_all(
    output_claims: Path = Path("configs/independence_claims.json"),
    output_manifest: Path = Path("configs/independence_claims.manifest.json"),
    snapshot_dir: Path = Path("results/independence-a/snapshots"),
    study4_claims: Path = Path("configs/study4_claims.json"),
) -> dict:
    wdi_pool, wdi_hashes = fetch_wdi_pool(snapshot_dir / "wdi", study4_claims)
    wd_pools, wd_hashes = fetch_wikidata_pool(snapshot_dir / "wikidata")

    raw_claims = (
        build_wdi_claims(wdi_pool, target_per_country=10)
        + generate_arithmetic_claims(2000)
        + generate_logic_claims(2000)
        + generate_units_claims(2000)
        + generate_code_output_claims(2000)
        + build_wikidata_claims(wd_pools, target=2000)
    )

    claims = split_stratified_by_entity(raw_claims)
    summary = verify_bank(claims, study4_claims_path=study4_claims, min_per_family=2000)
    manifest = build_manifest(claims, summary, {**wdi_hashes, **wd_hashes})

    output_claims.parent.mkdir(parents=True, exist_ok=True)
    output_claims.write_text(json.dumps(claims, indent=2) + "\n")
    output_manifest.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-claims", type=Path, default=Path("configs/independence_claims.json")
    )
    parser.add_argument(
        "--output-manifest",
        type=Path,
        default=Path("configs/independence_claims.manifest.json"),
    )
    parser.add_argument(
        "--snapshot-dir", type=Path, default=Path("results/independence-a/snapshots")
    )
    args = parser.parse_args()
    manifest = build_all(args.output_claims, args.output_manifest, args.snapshot_dir)
    print(
        json.dumps(
            {"summary": manifest["summary"], "split_sha256": manifest["split_claim_id_sha256"]},
            indent=2,
        )
    )

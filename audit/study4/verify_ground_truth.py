#!/usr/bin/env python3
"""Independent B4 ground-truth audit for Study 4 against archived WDI snapshots."""

from __future__ import annotations

import hashlib
import json
import math
import random
from pathlib import Path

WORKTREE = Path("/Users/vikramviswanath/study4_audit")
CLAIMS_PATH = WORKTREE / "configs/study4_claims.json"
SNAP_DIR = WORKTREE / "results/study4-planning/source_snapshots"
OUT_PATH = WORKTREE / "audit/study4/ground_truth_audit.json"


def round_sig(val: float, sig: int = 3) -> float:
    if val == 0:
        return 0.0
    return float(f"{val:.{sig}g}")


def check_tasks(tasks: list[dict], snap_cache: dict, snap_sha: dict, countries_by_id: dict) -> dict:
    errors = []
    warnings = []
    approx_missing = 0
    sigfig_missing = 0
    rounding_mismatch = 0
    false_ratio_oob = 0
    bounded_violation = 0
    count_non_int = 0
    truth_mismatch = 0
    aggregate_entity = 0
    evidence_leak = 0
    sha_mismatch = 0

    for t in tasks:
        tid = t["task_id"]
        ind = t["indicator_code"]
        iso3 = t["entity_id"]
        year = str(t["year"])
        truth = float(t["truth"])

        if snap_sha.get(ind) != t["source_sha256"]:
            sha_mismatch += 1
            errors.append({"task_id": tid, "issue": "source_sha256_mismatch"})

        # Lookup in snapshot
        snap_val = snap_cache[ind].get((iso3, year))
        if snap_val is None or abs(float(snap_val) - truth) > 1e-9 * max(1.0, abs(truth)):
            truth_mismatch += 1
            errors.append(
                {"task_id": tid, "issue": "truth_mismatch", "claimed": truth, "snapshot": snap_val}
            )

        # Check not an aggregate in countries.json
        cmeta = countries_by_id.get(iso3)
        if not cmeta or cmeta.get("region", {}).get("id") == "NA":
            aggregate_entity += 1
            errors.append({"task_id": tid, "issue": "aggregate_or_unknown_entity", "iso3": iso3})

        # Check true/false texts for approximation wording
        for label in ("true", "false"):
            txt = t[f"text_{label}"]
            if "approximately" not in txt.lower():
                approx_missing += 1
                errors.append({"task_id": tid, "label": label, "issue": "missing_approximately"})
            if "three significant figures" not in txt.lower():
                sigfig_missing += 1
                errors.append({"task_id": tid, "label": label, "issue": "missing_sigfig_wording"})

        # Check displayed_true and displayed_false parsing & rounding
        disp_true_num = float(str(t["displayed_true"]).replace(",", ""))
        disp_false_num = float(str(t["displayed_false"]).replace(",", ""))
        expected_true = round_sig(truth, 3)
        if abs(disp_true_num - expected_true) > 1e-6 * max(1.0, abs(expected_true)):
            rounding_mismatch += 1
            errors.append(
                {
                    "task_id": tid,
                    "issue": "displayed_true_rounding_mismatch",
                    "displayed": t["displayed_true"],
                    "expected": expected_true,
                    "raw_truth": truth,
                }
            )

        # Check false value ratio
        ratio = disp_false_num / disp_true_num if disp_true_num != 0 else float("nan")
        expected_ratio = 1.30 if t["false_shift_direction"] == "multiply" else 1.0 / 1.30
        deviation = abs(ratio - expected_ratio)
        if deviation > 0.01:
            warnings.append({"task_id": tid, "issue": "displayed_ratio_gt_0.01", "ratio": ratio})
        if not (deviation <= 0.015):
            false_ratio_oob += 1
            errors.append({"task_id": tid, "issue": "false_ratio_oob", "ratio": ratio})

        if t["bounded_percentage"] and (
            disp_true_num > 100.0 + 1e-9 or disp_false_num > 100.0 + 1e-9
        ):
            bounded_violation += 1
            errors.append(
                {
                    "task_id": tid,
                    "issue": "bounded_pct_gt_100",
                    "dt": disp_true_num,
                    "df": disp_false_num,
                }
            )

        if t["count_quantity"] and not (
            math.isclose(disp_true_num, round(disp_true_num))
            and math.isclose(disp_false_num, round(disp_false_num))
        ):
            count_non_int += 1
            errors.append(
                {
                    "task_id": tid,
                    "issue": "count_non_int",
                    "dt": t["displayed_true"],
                    "df": t["displayed_false"],
                }
            )

        # Check evidence card does not leak true/false label or panel
        ec = t["evidence_card"].lower()
        if "panel so far" in ec or "label:" in ec:
            evidence_leak += 1
            errors.append({"task_id": tid, "issue": "evidence_card_leak"})

    return {
        "n_checked": len(tasks),
        "error_count": len(errors),
        "truth_mismatch": truth_mismatch,
        "sha_mismatch": sha_mismatch,
        "aggregate_entity": aggregate_entity,
        "approx_missing": approx_missing,
        "sigfig_missing": sigfig_missing,
        "rounding_mismatch": rounding_mismatch,
        "false_ratio_oob": false_ratio_oob,
        "bounded_violation": bounded_violation,
        "count_non_int": count_non_int,
        "evidence_leak": evidence_leak,
        "warnings_count": len(warnings),
        "warnings_sample": warnings[:10],
        "errors": errors[:20],
    }


def main() -> None:
    raw_claims = json.loads(CLAIMS_PATH.read_text(encoding="utf-8"))
    by_task: dict[str, dict] = {}
    for item in raw_claims:
        tid = item["task_id"]
        if tid not in by_task:
            by_task[tid] = dict(item)
        by_task[tid][f"text_{item['label']}"] = item["text"]

    sorted_tids = sorted(by_task.keys())
    all_tasks = [by_task[tid] for tid in sorted_tids]

    # Load snapshots
    countries_raw = json.loads((SNAP_DIR / "countries.json").read_text(encoding="utf-8"))
    countries_by_id = {c["id"]: c for c in countries_raw[1]}

    snap_cache: dict[str, dict[tuple[str, str], float | None]] = {}
    snap_sha: dict[str, str] = {}
    for p in SNAP_DIR.glob("*.data.json"):
        ind = p.name.replace(".data.json", "")
        raw_bytes = p.read_bytes()
        snap_sha[ind] = hashlib.sha256(raw_bytes).hexdigest()
        data = json.loads(raw_bytes.decode("utf-8"))
        lookup = {}
        for row in data[1]:
            iso3 = row.get("countryiso3code")
            yr = str(row.get("date"))
            if iso3:
                lookup[(iso3, yr)] = row.get("value")
        snap_cache[ind] = lookup

    rng = random.Random(0)
    sample_50 = rng.sample(all_tasks, 50)

    res_50 = check_tasks(sample_50, snap_cache, snap_sha, countries_by_id)
    res_all = check_tasks(all_tasks, snap_cache, snap_sha, countries_by_id)

    # Check scientific notation usage in displayed values (potential readability/rounding nuance)
    sci_notation_count = sum(
        1
        for t in all_tasks
        if "e+" in str(t["displayed_true"]).lower() or "e+" in str(t["displayed_false"]).lower()
    )

    out = {
        "network_requests_made": 0,
        "snapshot_source": str(SNAP_DIR),
        "total_unique_tasks": len(all_tasks),
        "sample_50_seed0": res_50,
        "all_216_tasks": res_all,
        "sci_notation_tasks_count": sci_notation_count,
        "sample_50_task_ids": [t["task_id"] for t in sample_50],
    }
    OUT_PATH.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        f"Sample 50 (seed 0): errors={res_50['error_count']}, warnings={res_50['warnings_count']}"
    )
    print(
        f"All 216 tasks: errors={res_all['error_count']}, warnings={res_all['warnings_count']}, "
        f"sci_notation_tasks={sci_notation_count}"
    )


if __name__ == "__main__":
    main()

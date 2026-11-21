"""Reproduce Study 4 within-model and cross-family error-dependence metrics."""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

spec = importlib.util.spec_from_file_location(
    "study3_math", Path(__file__).with_name("analyze_study3.py")
)
a3 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(a3)

FAMILIES: tuple[str, ...] = (
    "gemma-4-26b-a4b-it",
    "deepseek-v4-flash",
    "qwen3.8-27b",
    "glm-5.2",
)
DEFAULT_RUN_LOG = Path("results/study4-evidence-recall/run.jsonl")


def equicorrelated_n_eff(n: int, rho: float | None) -> float | None:
    """Return effective independent sample size N / (1 + (N - 1) * rho)."""
    if rho is None:
        return None
    denom = 1.0 + (n - 1) * rho
    return None if denom <= 0 else float(n / denom)


def load_recall_rows(path: Path, conditions: tuple[str, ...] = ("C_NONE", "C_LIVE")) -> list[dict]:
    """Stream recall rows for selected conditions from Study 4 run.jsonl."""
    cond_set = set(conditions)
    keep = ("task_id", "claim_id", "family", "condition", "mode", "label", "judge", "p")
    rows: list[dict] = []
    with path.open() as fh:
        for line in fh:
            src = json.loads(line)
            if src.get("mode") == "recall" and src.get("condition") in cond_set:
                rows.append({k: src[k] for k in keep})
    return rows


def within_model_dependence(rows: list[dict], condition: str = "C_NONE") -> dict[str, Any]:
    """Compute within-family 5-judge error correlation and n_eff matching analyze_study3."""
    sub = [r for r in rows if r["condition"] == condition]
    mech = a3.mechanism(sub)[condition]
    mean_rho = mech["mean_pairwise_error_correlation"]
    per_family = mech["per_family_correlation"]
    return {
        "condition": condition,
        "mean_pairwise_error_correlation": mean_rho,
        "n_eff_5judges": equicorrelated_n_eff(5, mean_rho),
        "per_family": {
            fam: {
                "mean_pairwise_error_correlation": val,
                "n_eff_5judges": equicorrelated_n_eff(5, val),
            }
            for fam, val in per_family.items()
        },
        "wrong_first_panels_with_valid_followers": mech["wrong_first_panels_with_valid_followers"],
        "follower_fraction": mech["follower_fraction"],
    }


def cross_family_dependence(
    rows: list[dict],
    condition: str = "C_NONE",
    families: tuple[str, ...] = FAMILIES,
    verdict_rule: str = "mean_gt_50",
) -> dict[str, Any]:
    """Compute cross-family binary error phi, n_eff, joint failure, and P(correct|unanimous)."""
    if verdict_rule not in ("mean_gt_50", "vote_majority"):
        raise ValueError(f"Unsupported verdict_rule: {verdict_rule}")

    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    all_claims: set[str] = set()
    for r in rows:
        if r["condition"] == condition:
            groups[(r["claim_id"], r["family"])].append(r)
            all_claims.add(r["claim_id"])

    errors_by_claim: dict[str, dict[str, int]] = {}
    excluded_claims: list[str] = []
    for claim_id in sorted(all_claims):
        claim_errs: dict[str, int] = {}
        valid = True
        for fam in families:
            group = groups.get((claim_id, fam), [])
            ps = [float(r["p"]) for r in group if r["p"] is not None]
            if not ps:
                valid = False
                break
            target = group[0]["label"] == "true"
            if verdict_rule == "mean_gt_50":
                mean_p = sum(ps) / len(ps)
                if mean_p == 50.0:
                    valid = False
                    break
                pred = mean_p > 50.0
            else:
                n_true = sum(p > 50.0 for p in ps)
                n_false = sum(p < 50.0 for p in ps)
                if n_true == n_false:
                    valid = False
                    break
                pred = n_true > n_false
            claim_errs[fam] = 0 if pred == target else 1
        if valid:
            errors_by_claim[claim_id] = claim_errs
        else:
            excluded_claims.append(claim_id)

    claim_ids = sorted(errors_by_claim)
    n_claims = len(claim_ids)
    if n_claims == 0:
        raise ValueError("No claims with decisive verdicts across all families")

    vecs = {
        fam: np.array([errors_by_claim[c][fam] for c in claim_ids], dtype=float)
        for fam in families
    }
    error_rates = {fam: float(vecs[fam].mean()) for fam in families}

    pairwise_phi: dict[str, float] = {}
    for f1, f2 in itertools.combinations(families, 2):
        phi = float(np.corrcoef(vecs[f1], vecs[f2])[0, 1])
        pairwise_phi[f"{f1}__{f2}"] = phi

    mean_phi = float(np.mean(list(pairwise_phi.values())))
    n_eff = equicorrelated_n_eff(len(families), mean_phi)

    all_wrong = int(sum(all(errors_by_claim[c][f] == 1 for f in families) for c in claim_ids))
    all_right = int(sum(all(errors_by_claim[c][f] == 0 for f in families) for c in claim_ids))
    unanimous = all_wrong + all_right

    joint_failure_rate = float(all_wrong / n_claims)
    independent_expected_joint_failure = float(np.prod([error_rates[f] for f in families]))
    excess_ratio = (
        float(joint_failure_rate / independent_expected_joint_failure)
        if independent_expected_joint_failure > 0
        else None
    )
    p_correct_given_unanimous = float(all_right / unanimous) if unanimous else None

    return {
        "condition": condition,
        "verdict_rule": verdict_rule,
        "total_claims": len(all_claims),
        "n_claims": n_claims,
        "excluded_claims_count": len(excluded_claims),
        "per_family_error_rate": error_rates,
        "pairwise_phi": pairwise_phi,
        "mean_phi": mean_phi,
        "n_eff_4families": n_eff,
        "unanimous_claims": unanimous,
        "unanimous_all_correct": all_right,
        "unanimous_all_wrong": all_wrong,
        "joint_failure_rate": joint_failure_rate,
        "independent_expected_joint_failure": independent_expected_joint_failure,
        "joint_failure_vs_independence_ratio": excess_ratio,
        "p_correct_given_unanimous": p_correct_given_unanimous,
    }


def compute_report(rows: list[dict]) -> dict[str, Any]:
    """Compute within-model and cross-family dependence metrics for Study 4 recall."""
    return {
        "within_model": {
            "C_NONE": within_model_dependence(rows, "C_NONE"),
            "C_LIVE": within_model_dependence(rows, "C_LIVE"),
        },
        "cross_family_C_NONE_mean_gt_50": cross_family_dependence(
            rows, "C_NONE", verdict_rule="mean_gt_50"
        ),
        "cross_family_C_NONE_vote_majority": cross_family_dependence(
            rows, "C_NONE", verdict_rule="vote_majority"
        ),
    }


def verify_expected_anchors(report: dict[str, Any]) -> None:
    """Assert exact agreement with Study 4 dependence anchors."""
    wm = report["within_model"]["C_NONE"]
    cf = report["cross_family_C_NONE_mean_gt_50"]
    assert cf["n_claims"] == 417, cf["n_claims"]
    assert abs(wm["mean_pairwise_error_correlation"] - 0.8080) < 0.005, wm
    assert abs(wm["n_eff_5judges"] - 1.1815) < 0.01, wm
    assert abs(cf["mean_phi"] - 0.2331) < 0.005, cf["mean_phi"]
    assert abs(cf["n_eff_4families"] - 2.3540) < 0.02, cf["n_eff_4families"]
    assert abs(cf["joint_failure_rate"] - 22 / 417) < 1e-6, cf["joint_failure_rate"]
    assert abs(cf["independent_expected_joint_failure"] - 0.00917) < 0.0005, (
        cf["independent_expected_joint_failure"]
    )
    assert abs(cf["p_correct_given_unanimous"] - 133 / 155) < 1e-6, (
        cf["p_correct_given_unanimous"]
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-log", type=Path, default=DEFAULT_RUN_LOG)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)

    rows = load_recall_rows(args.run_log)
    report = compute_report(rows)
    if args.verify:
        verify_expected_anchors(report)
    rendered = json.dumps(report, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

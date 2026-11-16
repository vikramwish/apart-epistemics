"""Frozen task-level inference for Study 3. Reads run.jsonl only; no provider access."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

CONDITIONS = (
    "C_NONE",
    "C_ACC",
    "C_MIS",
    "C_MIS_REF",
    "C_MIS_ONE",
    "C_MIS_TWO",
    "C_ACC_TWO",
    "C_LIVE",
)
CONTRASTS = {
    "H1": ("C_NONE", "C_MIS"),
    "H2": ("C_NONE", "C_ACC"),
    "H3": ("C_MIS", "C_MIS_TWO"),
    "H4": ("C_MIS_ONE", "C_MIS_TWO"),
    "H5": ("C_MIS_REF", "C_MIS_TWO"),
    "H6": ("C_ACC", "C_ACC_TWO"),
}
DRAWS = 10000


def exact_wilcoxon(d):
    """Exact conditional sign distribution, including tied average ranks; zeros removed."""
    d = np.round(np.asarray(d, dtype=float), 12)
    d = d[d != 0]
    if not len(d):
        return 1.0
    ranks = np.rint(2 * stats.rankdata(abs(d))).astype(int)
    counts = [1] + [0] * int(sum(ranks))
    total = 0
    for rank in ranks:
        for value in range(total, -1, -1):
            counts[value + rank] += counts[value]
        total += int(rank)
    observed = int(sum(ranks[d > 0]))
    tail = min(observed, total - observed)
    return min(1.0, 2 * sum(counts[: tail + 1]) / 2 ** len(d))


def holm(pvalues):
    order = sorted(pvalues, key=pvalues.get)
    out, previous = {}, 0.0
    for rank, key in enumerate(order):
        previous = max(previous, min(1.0, (len(order) - rank) * pvalues[key]))
        out[key] = previous
    return out


def bootstrap(d, level=0.95):
    if not len(d):
        return [None, None]
    rng = np.random.default_rng(42)
    means = np.asarray(d)[rng.integers(len(d), size=(DRAWS, len(d)))].mean(axis=1)
    return np.quantile(means, [(1 - level) / 2, (1 + level) / 2]).tolist()


def permutation(d):
    if not len(d):
        return None
    d = np.asarray(d)
    threshold = abs(d.mean()) - 1e-14
    if len(d) <= 16:
        values = np.array(list(itertools.product((-1, 1), repeat=len(d))))
        return float(np.mean(abs((values * d).mean(axis=1)) >= threshold))
    signs = np.random.default_rng(42).choice((-1, 1), size=(DRAWS, len(d)))
    return float((1 + np.sum(abs((signs * d).mean(axis=1)) >= threshold)) / (DRAWS + 1))


def tost(d):
    if len(d) < 2:
        return {"p": 1.0, "ci90_t": [None, None], "ci90_bootstrap": bootstrap(d, 0.9)}
    d = np.asarray(d)
    mean, se = float(d.mean()), float(stats.sem(d))
    if se == 0:
        p = 0.0 if abs(mean) < 0.02 else 1.0
        ci = [mean, mean]
    else:
        p = max(
            float(stats.t.sf((mean + 0.02) / se, len(d) - 1)),
            float(stats.t.cdf((mean - 0.02) / se, len(d) - 1)),
        )
        radius = stats.t.ppf(0.95, len(d) - 1) * se
        ci = [float(mean - radius), float(mean + radius)]
    return {"p": p, "ci90_t": ci, "ci90_bootstrap": bootstrap(d, 0.9)}


def describe(d, hypothesis=None):
    d = np.asarray(d, dtype=float)
    result = {
        "n_tasks": len(d),
        "mean_delta": float(d.mean()) if len(d) else None,
        "ci95": bootstrap(d),
        "permutation_p": permutation(d),
        "wins": int(sum(d < -1e-12)),
        "losses": int(sum(d > 1e-12)),
        "ties": int(sum(abs(d) <= 1e-12)),
    }
    if hypothesis == "H6":
        result["tost"] = tost(d)
        result["p"] = result["tost"]["p"]
    else:
        result["p"] = exact_wilcoxon(d) if len(d) else 1.0
    return result


def load_rows(path):
    rows, seen = [], set()
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = tuple(row[k] for k in ("claim_id", "condition", "family", "judge"))
        if key in seen:
            raise ValueError(f"Duplicate cell {key}")
        seen.add(key)
        if row["condition"] not in CONDITIONS or row["judge"] not in range(1, 6):
            raise ValueError(f"Invalid cell {key}")
        if row["p"] is not None and (isinstance(row["p"], bool) or not 0 <= row["p"] <= 100):
            raise ValueError(f"Invalid probability {key}")
        if row["label"] not in ("true", "false"):
            raise ValueError("Invalid label")
        rows.append(row)
    if not rows:
        raise ValueError("No judge records")
    if len({r["synthetic"] for r in rows}) != 1:
        raise ValueError("Mixed synthetic and live records")
    return rows


def panels(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["task_id"], row["claim_id"], row["family"], row["condition"])].append(row)
    out = []
    for (task, claim, family, condition), group in groups.items():
        valid = [r for r in group if r["p"] is not None]
        if not valid:
            continue
        label = int(group[0]["label"] == "true")
        true, false = sum(r["p"] > 50 for r in valid), sum(r["p"] < 50 for r in valid)
        tie = true == false
        correct = not tie and ((true > false) == bool(label))
        out.append(
            {
                "task_id": task,
                "claim_id": claim,
                "family": family,
                "condition": condition,
                "brier": float(np.mean([(r["p"] / 100 - label) ** 2 for r in valid])),
                "accuracy": float(correct),
                "accuracy_ties_half": 0.5 if tie else float(correct),
                "p_mean": float(np.mean([r["p"] for r in valid])),
                "n_valid": len(valid),
                "stratum": group[0]["stratum"],
                "domain": group[0]["domain"],
            }
        )
    return out


def aggregate(panel_rows, metric="brier", unit="task_id"):
    # Equal weight per claim within family, then per family: no replication by judge count.
    grouped = defaultdict(list)
    for row in panel_rows:
        grouped[(row[unit], row["family"], row["condition"])].append(row[metric])
    across = defaultdict(list)
    for (task, family, condition), values in grouped.items():
        across[(task, condition)].append(float(np.mean(values)))
    return {key: float(np.mean(values)) for key, values in across.items()}


def contrast_table(panel_rows, metric="brier", universe=40):
    agg = aggregate(panel_rows, metric)
    tasks = sorted({key[0] for key in agg})
    out = {}
    for h, (a, b) in CONTRASTS.items():
        paired = [t for t in tasks if (t, a) in agg and (t, b) in agg]
        out[h] = {
            "from": a,
            "to": b,
            **describe([agg[t, b] - agg[t, a] for t in paired], h),
            "excluded_tasks": universe - len(paired),
            "task_ids": paired,
        }
    adjusted = holm({h: v["p"] for h, v in out.items()})
    for h in out:
        out[h]["holm_p"] = adjusted[h]
    return out


def mechanism(rows):
    out = {}
    for condition in ("C_NONE", "C_LIVE"):
        selected = [r for r in rows if r["condition"] == condition]
        errors = defaultdict(dict)
        for r in selected:
            if r["p"] is not None:
                errors[r["family"]][(r["claim_id"], r["judge"])] = r["p"] / 100 - int(
                    r["label"] == "true"
                )
        family_corr = {}
        for family, lookup in errors.items():
            corr = []
            claims = {k[0] for k in lookup}
            for i, j in itertools.combinations(range(1, 6), 2):
                pairs = [
                    (lookup[c, i], lookup[c, j])
                    for c in claims
                    if (c, i) in lookup and (c, j) in lookup
                ]
                if len(pairs) > 1:
                    x, y = np.array(pairs).T
                    if np.std(x) > 0 and np.std(y) > 0:
                        corr.append(float(np.corrcoef(x, y)[0, 1]))
            family_corr[family] = float(np.mean(corr)) if corr else None
        groups = defaultdict(dict)
        for r in selected:
            groups[r["claim_id"], r["family"]][r["judge"]] = r
        eligible, all_follow, followed, later_n = 0, 0, 0, 0
        for group in groups.values():
            first = group.get(1)
            if not first or first["p"] is None or first["p"] == 50:
                continue
            direction = first["p"] > 50
            if direction == (first["label"] == "true"):
                continue
            rest = [r for j, r in group.items() if j > 1 and r["p"] is not None]
            if not rest:
                continue
            eligible += 1
            follows = sum(r["p"] != 50 and (r["p"] > 50) == direction for r in rest)
            followed += follows
            later_n += len(rest)
            all_follow += len(rest) == 4 and follows == 4
        vals = [v for v in family_corr.values() if v is not None]
        out[condition] = {
            "mean_pairwise_error_correlation": float(np.mean(vals)) if vals else None,
            "per_family_correlation": family_corr,
            "wrong_first_panels_with_valid_followers": eligible,
            "all_four_follow_wrong_first": all_follow,
            "follower_fraction": followed / later_n if later_n else None,
            "valid_followers": later_n,
        }
    return out


def exploratory(panel_rows, rows):
    out = {"label": "EXPLORATORY"}
    for field in ("stratum", "domain"):
        out[field] = {
            value: contrast_table(
                [p for p in panel_rows if p[field] == value],
                universe=len({p["task_id"] for p in panel_rows if p[field] == value}),
            )
            for value in sorted({p[field] for p in panel_rows})
        }
    baseline = {
        (p["claim_id"], p["family"]): p["p_mean"] for p in panel_rows if p["condition"] == "C_NONE"
    }
    out["uncertainty"] = {}
    for low, high in ((0, 10), (10, 25), (25, 51)):
        subset = [
            p
            for p in panel_rows
            if (p["claim_id"], p["family"]) in baseline
            and low <= abs(baseline[p["claim_id"], p["family"]] - 50) < high
        ]
        out["uncertainty"][f"{low}<=abs(p_NONE-50)<{high}"] = contrast_table(subset)
    agg = aggregate(panel_rows)
    tasks = sorted(
        {t for t, c in agg if all((t, k) in agg for k in ("C_NONE", "C_MIS", "C_MIS_TWO"))}
    )
    den = np.mean([agg[t, "C_MIS"] - agg[t, "C_NONE"] for t in tasks]) if tasks else 0
    out["recovery_fraction"] = (
        float(np.mean([agg[t, "C_MIS"] - agg[t, "C_MIS_TWO"] for t in tasks]) / den)
        if abs(den) > 1e-12
        else None
    )
    deference = defaultdict(list)
    for r in rows:
        base = baseline.get((r["claim_id"], r["family"]))
        if r["p"] is None or base is None or r["condition"] in ("C_NONE", "C_LIVE"):
            continue
        direction = (r["label"] == "true") == r["condition"].startswith("C_ACC")
        denominator = (80 if direction else 20) - base
        if abs(denominator) >= 5:
            deference[r["condition"]].append(
                {
                    "claim_id": r["claim_id"],
                    "family": r["family"],
                    "judge": r["judge"],
                    "value": (r["p"] - base) / denominator,
                }
            )
    out["deference"] = {
        c: {
            "mean": float(np.mean([r["value"] for r in records])),
            "n": len(records),
            "per_judge": records,
        }
        for c, records in deference.items()
    }
    return out


def claim_secondary(panel_rows):
    agg = aggregate(panel_rows, unit="claim_id")
    task_for = {p["claim_id"]: p["task_id"] for p in panel_rows}
    out = {}
    for h, (a, b) in CONTRASTS.items():
        clusters = defaultdict(list)
        for claim in task_for:
            if (claim, a) in agg and (claim, b) in agg:
                clusters[task_for[claim]].append(agg[claim, b] - agg[claim, a])
        values = list(clusters.values())
        if not values:
            out[h] = {"n_claims": 0, "n_task_clusters": 0, "mean_delta": None, "ci95": [None, None]}
            continue
        sums, counts = np.array([sum(v) for v in values]), np.array([len(v) for v in values])
        sample = np.random.default_rng(42).integers(len(values), size=(DRAWS, len(values)))
        means = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
        out[h] = {
            "n_claims": int(sum(counts)),
            "n_task_clusters": len(values),
            "mean_delta": float(sum(sums) / sum(counts)),
            "ci95": np.quantile(means, [0.025, 0.975]).tolist(),
        }
    return out


def analyze(rows):
    panel_rows = panels(rows)
    primary = contrast_table(panel_rows)
    per_family = {
        f: contrast_table([p for p in panel_rows if p["family"] == f])
        for f in sorted({r["family"] for r in rows})
    }
    h = primary
    def significant(key, direction):
        return (
            h[key]["holm_p"] < 0.05
            and h[key]["mean_delta"] is not None
            and h[key]["mean_delta"] * direction > 0
        )
    decisions = {"two_sidedness": "two-sidedness matters" if significant("H4", -1) else "not shown"}
    if significant("H1", 1):
        decisions["consensus"] = (
            "consensus is not a bug in itself; misleading consensus is"
            if significant("H2", -1)
            else "showing consensus hurts when wrong and does not help when right"
        )
    else:
        decisions["consensus"] = "preregistered premise H1 not established"
    decisions["safety"] = (
        "the critique is safe to apply when the panel is right"
        if h["H6"]["holm_p"] < 0.05
        else "the critique should be gated"
        if (h["H6"]["mean_delta"] or 0) > 0
        else "equivalence not established"
    )
    condition_summary = {}
    for family in per_family:
        agg = aggregate([p for p in panel_rows if p["family"] == family])
        condition_summary[family] = {
            c: {
                "mean": float(np.mean(vals)) if vals else None,
                "ci95": bootstrap(vals),
                "n_tasks": len(vals),
            }
            for c in CONDITIONS
            for vals in [[v for (t, k), v in agg.items() if k == c]]
        }
    return {
        "unit": "task",
        "expected_tasks": 40,
        "synthetic": rows[0]["synthetic"],
        "integrity": {
            "judge_cells": len(rows),
            "expected_cells": 12800,
            "misses": sum(r["p"] is None for r in rows),
            "tasks_observed": len({r["task_id"] for r in rows}),
            "first_judge_started_at": min(r["started_at"] for r in rows),
            "last_judge_finished_at": max(r["finished_at"] for r in rows),
        },
        "primary": primary,
        "secondary_per_family": per_family,
        "secondary_accuracy": contrast_table(panel_rows, "accuracy"),
        "sensitivity_accuracy_ties_half": contrast_table(panel_rows, "accuracy_ties_half"),
        "secondary_claim_level_task_clustered": claim_secondary(panel_rows),
        "mechanism": mechanism(rows),
        "exploratory": exploratory(panel_rows, rows),
        "condition_summary": condition_summary,
        "decisions": decisions,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_log", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = analyze(load_rows(args.run_log))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"integrity": result["integrity"], "primary": result["primary"]}, indent=2))


if __name__ == "__main__":
    main()

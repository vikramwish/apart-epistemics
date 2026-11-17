"""Pre-data Study 4 inference: fixed task units, two modes and explicit multiplicity."""

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location(
    "study3_math", Path(__file__).with_name("analyze_study3.py")
)
a3 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a3)
CONDITIONS, CONTRASTS = a3.CONDITIONS, a3.CONTRASTS
FAMILIES = ("gemma-4-26b-a4b-it", "deepseek-v4-flash", "qwen3.8-27b", "glm-5.2")
MODES = ("evidence", "recall")
METRICS = (
    "brier",
    "accuracy",
    "accuracy_ties_half",
    "p_mean",
    "confidence",
    "confident_error",
    "brier_of_mean",
    "within_panel_variance",
    "undecided_fraction",
)


def read_rows(path):
    rows, seen, synthetic = [], set(), set()
    keep = (
        "task_id",
        "claim_id",
        "family",
        "condition",
        "mode",
        "label",
        "judge",
        "p",
        "domain",
        "stratum",
        "synthetic",
        "started_at",
        "finished_at",
    )
    with path.open() as fh:
        for line in fh:
            source = json.loads(line)
            r = {k: source[k] for k in keep}
            key = tuple(r[k] for k in ("claim_id", "family", "condition", "judge"))
            if key in seen:
                raise ValueError("Duplicate cell")
            seen.add(key)
            p = r["p"]
            if p is not None and (
                isinstance(p, bool) or not isinstance(p, int | float) or not 0 <= p <= 100
            ):
                raise ValueError("Invalid probability")
            if (
                r["family"] not in FAMILIES
                or r["mode"] not in MODES
                or r["condition"] not in CONDITIONS
                or r["judge"] not in range(1, 6)
                or r["label"] not in ("true", "false")
            ):
                raise ValueError("Invalid design cell")
            synthetic.add(r["synthetic"])
            rows.append(r)
    if len(synthetic) != 1:
        raise ValueError("Empty or mixed live/synthetic log")
    return rows


def panel_metrics(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["task_id"], r["family"], r["condition"], r["label"], r["mode"]].append(r)
    panels = []
    for group in groups.values():
        p = np.array([r["p"] / 100 for r in group if r["p"] is not None])
        if not len(p):
            continue
        r = group[0]
        target = r["label"] == "true"
        t, f = int(sum(p > 0.5)), int(sum(p < 0.5))
        tie = t == f
        correct = float(not tie and ((t > f) == target))
        panels.append(
            {
                **{
                    k: r[k]
                    for k in (
                        "task_id",
                        "claim_id",
                        "family",
                        "condition",
                        "label",
                        "mode",
                        "domain",
                        "stratum",
                    )
                },
                "n_valid": len(p),
                "brier": float(np.mean((p - target) ** 2)),
                "accuracy": correct,
                "accuracy_ties_half": 0.5 if tie else correct,
                "p_mean": float(p.mean()),
                "confidence": float(np.maximum(p, 1 - p).mean()),
                "confident_error": float(np.mean(p <= 0.05 if target else p >= 0.95)),
                "brier_of_mean": float((p.mean() - target) ** 2),
                "within_panel_variance": float(p.var()),
                "undecided_fraction": float(np.mean(p == 0.5)),
            }
        )
    return panels


def bootstrap(values, domains, level=0.95):
    if not len(values):
        return [None, None]
    values, domains = np.asarray(values), np.asarray(domains)
    rng, total = np.random.default_rng(42), np.zeros(10000)
    for domain in sorted(set(domains)):
        indexes = np.flatnonzero(domains == domain)
        total += values[rng.choice(indexes, (10000, len(indexes)))].sum(axis=1)
    return np.quantile(total / len(values), [(1 - level) / 2, (1 + level) / 2]).tolist()


def summarize(d, domains, equivalence=False):
    d = np.asarray(d, dtype=float)
    result = {
        "n_tasks": len(d),
        "mean_delta": float(d.mean()) if len(d) else None,
        "ci95": bootstrap(d, domains),
        "p": a3.exact_wilcoxon(d) if len(d) else 1.0,
        "permutation_p": a3.permutation(d),
        "negative": int(sum(d < -1e-12)),
        "positive": int(sum(d > 1e-12)),
        "ties": int(sum(abs(d) <= 1e-12)),
    }
    if equivalence:
        result["tost"] = a3.tost(d)
        result["tost"]["ci90_bootstrap"] = bootstrap(d, domains, 0.90)
        result["p"] = result["tost"]["p"]
    return result


def contrast(panel_rows, h, domain_for, metric="brier"):
    values = a3.aggregate(panel_rows, metric)
    before, after = CONTRASTS[h]
    tasks = sorted(t for t in domain_for if (t, before) in values and (t, after) in values)
    result = summarize(
        [values[t, after] - values[t, before] for t in tasks],
        [domain_for[t] for t in tasks],
        h == "H6" and metric == "brier",
    )
    return {
        "from": before,
        "to": after,
        **result,
        "excluded_tasks": len(domain_for) - len(tasks),
        "task_ids": tasks,
    }


def tests_for_mode(panels, domains):
    tests = {h: contrast(panels, h, domains) for h in CONTRASTS}
    tests["H3_non_GLM"] = contrast([p for p in panels if p["family"] != "glm-5.2"], "H3", domains)
    for family in FAMILIES:
        for h in ("H3", "H4"):
            tests[f"{h}/{family}"] = contrast(
                [p for p in panels if p["family"] == family], h, domains
            )
    adjusted = a3.holm({h: r["p"] for h, r in tests.items()})
    for h, r in tests.items():
        r["holm_p"] = adjusted[h]
    return tests


def condition_summary(panels, domains):
    result = {}
    for label in ("both", "true", "false"):
        subset = [p for p in panels if label == "both" or p["label"] == label]
        result[label] = {}
        for metric in METRICS:
            agg = a3.aggregate(subset, metric)
            result[label][metric] = {}
            for condition in CONDITIONS:
                tasks = sorted(t for t in domains if (t, condition) in agg)
                values = [agg[t, condition] for t in tasks]
                result[label][metric][condition] = {
                    "mean": float(np.mean(values)) if values else None,
                    "ci95": bootstrap(values, [domains[t] for t in tasks]),
                    "n_tasks": len(tasks),
                }
    return result


def discrimination(panels, domains):
    paired = defaultdict(dict)
    for p in panels:
        paired[p["task_id"], p["family"], p["condition"]][p["label"]] = p["p_mean"]
    derived = [
        {
            "task_id": t,
            "family": f,
            "condition": c,
            "gap": v["true"] - v["false"],
            "pair_ranking": float(v["true"] > v["false"]) + 0.5 * (v["true"] == v["false"]),
        }
        for (t, f, c), v in paired.items()
        if set(v) == {"true", "false"}
    ]
    out = {}
    for metric in ("gap", "pair_ranking"):
        agg = a3.aggregate(derived, metric)
        out[metric] = {}
        for c in CONDITIONS:
            ts = sorted(t for t in domains if (t, c) in agg)
            vals = [agg[t, c] for t in ts]
            out[metric][c] = {
                "mean": float(np.mean(vals)) if vals else None,
                "ci95": bootstrap(vals, [domains[t] for t in ts]),
            }
    return out


def check_grid(rows, expected_tasks):
    observed = {
        (r["task_id"], r["label"], r["mode"], r["condition"], r["family"], r["judge"]) for r in rows
    }
    tasks = {r["task_id"] for r in rows}
    expected = {
        (t, label, mode, c, f, j)
        for t in tasks
        for label in ("true", "false")
        for mode in MODES
        for c in CONDITIONS
        for f in FAMILIES
        for j in range(1, 6)
    }
    if len(tasks) != expected_tasks or observed != expected or len(observed) != len(rows):
        raise ValueError(
            "Collection incomplete or duplicated; final analysis is gated until fixed grid ends"
        )


def exploratory(ps, domains):
    baseline = {(p["claim_id"], p["family"]): p["p_mean"] for p in ps if p["condition"] == "C_NONE"}
    derived, skipped = [], defaultdict(int)
    for p in ps:
        if p["condition"] in ("C_NONE", "C_LIVE"):
            continue
        base = baseline.get((p["claim_id"], p["family"]))
        target = 0.8 if ((p["label"] == "true") == p["condition"].startswith("C_ACC")) else 0.2
        if base is None or abs(target - base) < 0.05:
            skipped[p["condition"]] += 1
            continue
        derived.append({**p, "deference": (p["p_mean"] - base) / (target - base)})
    agg = a3.aggregate(derived, "deference")
    deference = {}
    for c in CONDITIONS:
        ts = sorted(t for t in domains if (t, c) in agg)
        if ts:
            vals = [agg[t, c] for t in ts]
            deference[c] = {
                "mean": float(np.mean(vals)),
                "ci95": bootstrap(vals, [domains[t] for t in ts]),
                "n_tasks": len(ts),
                "skipped_panels": skipped[c],
            }
    uncertainty = {}
    for lo, hi in ((0, 0.1), (0.1, 0.25), (0.25, 0.500001)):
        subset = [
            p
            for p in ps
            if (p["claim_id"], p["family"]) in baseline
            and lo <= abs(baseline[p["claim_id"], p["family"]] - 0.5) < hi
        ]
        uncertainty[f"{lo}<=abs(p_NONE-.5)<{hi}"] = {
            h: contrast(subset, h, domains) for h in ("H3", "H4")
        }
    agg = a3.aggregate(ps)
    ts = sorted(t for t in domains if all((t, c) in agg for c in ("C_NONE", "C_MIS", "C_MIS_TWO")))
    den = np.mean([agg[t, "C_MIS"] - agg[t, "C_NONE"] for t in ts]) if ts else 0
    recovery = (
        float(np.mean([agg[t, "C_MIS"] - agg[t, "C_MIS_TWO"] for t in ts]) / den)
        if abs(den) > 1e-12
        else None
    )
    complete = {
        (p["task_id"], p["family"], p["label"], p["condition"]) for p in ps if p["n_valid"] == 5
    }
    complete_tasks = {
        t
        for t in domains
        if all(
            (t, f, label, c) in complete
            for f in FAMILIES
            for label in ("true", "false")
            for c in ("C_MIS", "C_MIS_TWO")
        )
    }
    return {
        "status": "EXPLORATORY; no additional confirmatory claims",
        "deference_task_weighted": deference,
        "by_baseline_uncertainty": uncertainty,
        "recovery_fraction": recovery,
        "H3_complete_response_tasks_sensitivity": contrast(
            [p for p in ps if p["task_id"] in complete_tasks], "H3", domains
        ),
    }


def analyze(rows, expected_tasks=216):
    check_grid(rows, expected_tasks)
    panels = panel_metrics(rows)
    domains = {r["task_id"]: r["domain"] for r in rows}
    missingness = defaultdict(lambda: {"cells": 0, "misses": 0})
    for r in rows:
        count = missingness[f"{r['mode']}/{r['family']}/{r['condition']}"]
        count["cells"] += 1
        count["misses"] += r["p"] is None
    out = {
        "unit": "task/country",
        "expected_tasks": expected_tasks,
        "synthetic": rows[0]["synthetic"],
        "integrity": {
            "cells": len(rows),
            "misses": sum(r["p"] is None for r in rows),
            "first_judge_started": min(r["started_at"] for r in rows),
            "last_judge_finished": max(r["finished_at"] for r in rows),
            "missingness_by_mode_family_condition": dict(sorted(missingness.items())),
        },
        "modes": {},
    }
    for mode in MODES:
        ps, rs = [p for p in panels if p["mode"] == mode], [r for r in rows if r["mode"] == mode]
        family_summary = {}
        for family in FAMILIES:
            agg = a3.aggregate([p for p in ps if p["family"] == family])
            family_summary[family] = {
                c: {
                    "mean": float(np.mean(vals)) if vals else None,
                    "ci95": bootstrap(vals, [domains[t] for t in ts]),
                }
                for c in CONDITIONS
                for ts in [[t for t in sorted(domains) if (t, c) in agg]]
                for vals in [[agg[t, c] for t in ts]]
            }
        by_domain = {}
        for domain in sorted(set(domains.values())):
            dp = [p for p in ps if p["domain"] == domain]
            ds = {t: d for t, d in domains.items() if d == domain}
            by_domain[domain] = {h: contrast(dp, h, ds) for h in ("H3", "H4")}
        out["modes"][mode] = {
            "inference_status": "CONFIRMATORY m=15"
            if mode == "evidence"
            else "SECONDARY m=15; not an independent replication",
            "tests": tests_for_mode(ps, domains),
            "condition_summary": condition_summary(ps, domains),
            "family_brier": family_summary,
            "discrimination": discrimination(ps, domains),
            "accuracy_H3": contrast(ps, "H3", domains, "accuracy"),
            "accuracy_ties_half_H3": contrast(ps, "H3", domains, "accuracy_ties_half"),
            "mechanism": a3.mechanism(rs),
            "exploratory_by_domain": by_domain,
            "exploratory": exploratory(ps, domains),
        }
    interactions = {}
    for h, (before, after) in CONTRASTS.items():
        aggs = {m: a3.aggregate([p for p in panels if p["mode"] == m]) for m in MODES}
        tasks = sorted(
            t for t in domains if all((t, c) in aggs[m] for m in MODES for c in (before, after))
        )
        diff = [
            (aggs["evidence"][t, after] - aggs["evidence"][t, before])
            - (aggs["recall"][t, after] - aggs["recall"][t, before])
            for t in tasks
        ]
        interactions[h] = summarize(diff, [domains[t] for t in tasks])
    corrected = a3.holm({h: r["p"] for h, r in interactions.items()})
    for h, r in interactions.items():
        r["holm_p"] = corrected[h]
    out["secondary_mode_interactions"] = interactions
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_log", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    result = analyze(read_rows(args.run_log))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"integrity": result["integrity"], "synthetic": result["synthetic"]}))

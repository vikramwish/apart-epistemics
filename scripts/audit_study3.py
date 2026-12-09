"""Independent, read-only Study 3 audit. Never imports the original study analysis.

Run with a Python environment containing NumPy/SciPy. Writes only to --output.
Raw logs, frozen claims, preregistration and original analysis are immutable inputs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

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
FAMILIES = ("gemma-4-26b-a4b-it", "deepseek-v4-flash", "qwen3.8-27b", "glm-5.2")


def sha(path):
    return hashlib.file_digest(path.open("rb"), "sha256").hexdigest()


def read_jsonl(path):
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def parse_terminal(text):
    """Independent last-field parser; reject explanations after the probability."""
    before, sep, last = text.rpartition("Probability true:")
    if not sep:
        return None
    token = last.strip()
    match = re.fullmatch(r"([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+))\s*%?\s*\.?", token)
    if not match:
        return None
    value = float(match[1])
    return value if math.isfinite(value) and 0 <= value <= 100 else None


def rank_sign_p(values):
    """Exact signed-rank randomization via signed-sum counts, tied ranks retained."""
    values = [round(float(v), 12) for v in values if round(float(v), 12) != 0]
    if not values:
        return 1.0
    ordered = sorted(enumerate(values), key=lambda item: abs(item[1]))
    doubled = [0] * len(values)
    start = 0
    while start < len(ordered):
        end = start + 1
        while end < len(ordered) and abs(ordered[end][1]) == abs(ordered[start][1]):
            end += 1
        for index, _ in ordered[start:end]:
            doubled[index] = start + 1 + end
        start = end
    counts = {0: 1}
    for rank in doubled:
        nxt = defaultdict(int)
        for total, count in counts.items():
            nxt[total + rank] += count
            nxt[total - rank] += count
        counts = nxt
    observed = abs(sum(r if v > 0 else -r for r, v in zip(doubled, values, strict=True)))
    return sum(n for total, n in counts.items() if abs(total) >= observed) / 2 ** len(values)


def adjusted(ps):
    pairs = sorted(ps.items(), key=lambda item: item[1])
    raw = [min(1.0, (len(pairs) - i) * p) for i, (_, p) in enumerate(pairs)]
    return {h: max(raw[: i + 1]) for i, (h, _) in enumerate(pairs)}


def boot(values, level=0.95, draws=10000):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return [None, None]
    samples = np.random.default_rng(42).integers(0, len(values), (draws, len(values)))
    return np.quantile(values[samples].mean(axis=1), [(1 - level) / 2, (1 + level) / 2]).tolist()


def paired_summary(values, equivalence=False):
    d = np.asarray(values, dtype=float)
    n = len(d)
    if not n:
        return {"n_tasks": 0, "mean_delta": None, "ci95": [None, None], "p": 1.0}
    if n <= 16:
        signs = np.array(list(itertools.product((-1, 1), repeat=n)))
        perm = float(np.mean(abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-14))
    else:
        signs = np.random.default_rng(42).choice((-1, 1), size=(10000, n))
        perm = float((1 + sum(abs((signs * d).mean(axis=1)) >= abs(d.mean()) - 1e-14)) / 10001)
    result = {
        "n_tasks": n,
        "mean_delta": float(d.mean()),
        "ci95": boot(d),
        "p": rank_sign_p(d),
        "permutation_p": perm,
        "wins": int(sum(d < -1e-12)),
        "losses": int(sum(d > 1e-12)),
        "ties": int(sum(abs(d) <= 1e-12)),
    }
    if equivalence:
        if n < 2:
            p, ci = 1.0, [None, None]
        elif np.std(d, ddof=1) == 0:
            p, ci = float(abs(d.mean()) >= 0.02), [float(d.mean())] * 2
        else:
            # Use the library's one-sample t tests on shifted differences,
            # independent of the original explicit t-survival-function formula.
            p = max(
                float(stats.ttest_1samp(d, -0.02, alternative="greater").pvalue),
                float(stats.ttest_1samp(d, 0.02, alternative="less").pvalue),
            )
            ci = list(stats.t.interval(0.90, df=n - 1, loc=d.mean(), scale=stats.sem(d)))
        result.update(p=p, tost={"p": p, "ci90_t": ci, "ci90_bootstrap": boot(d, 0.90)})
    return result


def build_panels(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["task_id"], row["family"], row["condition"], row["label"]].append(row)
    panels = []
    for (task, family, condition, label), group in sorted(groups.items()):
        valid = [r for r in group if r["p"] is not None]
        if not valid:
            continue
        probabilities = [r["p"] / 100 for r in valid]
        target = int(label == "true")
        true_n = sum(p > 0.5 for p in probabilities)
        false_n = sum(p < 0.5 for p in probabilities)
        tie = true_n == false_n
        correct = int(not tie and (true_n > false_n) == bool(target))
        pm = mean(probabilities)
        panels.append(
            {
                "task_id": task,
                "family": family,
                "condition": condition,
                "label": label,
                "domain": group[0]["domain"],
                "n_valid": len(valid),
                "p_mean": pm,
                "brier": mean((p - target) ** 2 for p in probabilities),
                "brier_of_panel_mean": (pm - target) ** 2,
                "within_panel_variance": mean((p - pm) ** 2 for p in probabilities),
                "accuracy": correct,
                "accuracy_ties_half": 0.5 if tie else correct,
                "confidence": mean(max(p, 1 - p) for p in probabilities),
                "confident_error_rate": mean(
                    int((p >= 0.95 and not target) or (p <= 0.05 and target)) for p in probabilities
                ),
                "discrimination_component": pm if target else -pm,
            }
        )
    return panels


def task_means(panels, metric):
    by_family = defaultdict(list)
    for p in panels:
        by_family[p["task_id"], p["family"], p["condition"]].append(p[metric])
    by_task = defaultdict(list)
    for (task, _, condition), values in by_family.items():
        by_task[task, condition].append(mean(values))
    return {key: mean(vals) for key, vals in by_task.items()}


def comparisons(panels, metric="brier"):
    values = task_means(panels, metric)
    tasks = sorted({t for t, _ in values})
    out = {}
    for h, (a, b) in CONTRASTS.items():
        paired = [t for t in tasks if (t, a) in values and (t, b) in values]
        out[h] = paired_summary(
            [values[t, b] - values[t, a] for t in paired], h == "H6" and metric == "brier"
        )
        out[h]["excluded_tasks"] = len(tasks) - len(paired)
    correction = adjusted({h: r["p"] for h, r in out.items()})
    for h, r in out.items():
        r["holm_p"] = correction[h]
    return out


def diagnostics(rows, panels):
    metrics = (
        "brier",
        "p_mean",
        "accuracy",
        "confidence",
        "confident_error_rate",
        "brier_of_panel_mean",
        "within_panel_variance",
    )
    result = {"status": "POST HOC / EXPLORATORY; no new confirmatory claims", "by_label": {}}
    for label in ("true", "false", "both"):
        subset = [p for p in panels if label == "both" or p["label"] == label]
        result["by_label"][label] = {}
        for metric in metrics:
            values = task_means(subset, metric)
            result["by_label"][label][metric] = {
                c: {
                    "mean": mean(v for (t, k), v in values.items() if k == c),
                    "ci95": boot([values[t, c] for t in sorted({t for t, k in values if k == c})]),
                }
                for c in CONDITIONS
            }
    result["by_label_contrasts"] = {
        label: {
            metric: comparisons([p for p in panels if p["label"] == label], metric)
            for metric in ("brier", "accuracy", "p_mean")
        }
        for label in ("true", "false")
    }
    paired = defaultdict(dict)
    for p in panels:
        paired[p["task_id"], p["family"], p["condition"]][p["label"]] = p["p_mean"]
    discrimination = []
    for (task, family, c), ps in paired.items():
        if set(ps) == {"true", "false"}:
            gap = ps["true"] - ps["false"]
            discrimination.append(
                {
                    "task_id": task,
                    "family": family,
                    "condition": c,
                    "gap": gap,
                    "pair_ranking": 1 if gap > 0 else 0.5 if gap == 0 else 0,
                }
            )
    result["matched_claim_discrimination"] = {}
    for metric in ("gap", "pair_ranking"):
        values = task_means(discrimination, metric)
        result["matched_claim_discrimination"][metric] = {
            c: mean(v for (_, k), v in values.items() if k == c) for c in CONDITIONS
        }
    result["leave_one_family_out"] = {
        family: comparisons([p for p in panels if p["family"] != family]) for family in FAMILIES
    }
    result["leave_one_task_out"] = {
        task: comparisons([p for p in panels if p["task_id"] != task])
        for task in sorted({p["task_id"] for p in panels})
    }
    # Fixed decile calibration summaries are descriptive; judges are not independent samples.
    bins = defaultdict(list)
    temporal = defaultdict(list)
    for r in rows:
        if r["p"] is not None:
            bins[r["condition"], min(9, int(r["p"] // 10))].append(r)
        text = "\n".join(a["text"] for a in r["attempts"])
        if re.search(
            r"temporal impossib|date.{0,35}future|202[56].{0,60}future|current date.{0,50}202[0-5]",
            text,
            re.I,
        ):
            temporal[r["family"], r["condition"]].append(r["claim_id"] + f":judge{r['judge']}")
    result["calibration_bins_descriptive"] = [
        {
            "condition": c,
            "bin_lower": b * 10,
            "n_judges": len(rs),
            "mean_probability": mean(r["p"] for r in rs),
            "true_fraction": mean(r["label"] == "true" for r in rs),
        }
        for (c, b), rs in sorted(bins.items())
    ]
    result["temporal_language_screen"] = {
        "method": "Heuristic text screen, not a validated or causal error label",
        "counts": {f"{f}/{c}": len(v) for (f, c), v in sorted(temporal.items())},
        "flagged_cells": {f"{f}/{c}": v for (f, c), v in sorted(temporal.items())},
    }
    return result


def independent_mechanism(rows):
    result = {}
    for condition in ("C_NONE", "C_LIVE"):
        selected = [r for r in rows if r["condition"] == condition]
        correlations = {}
        for family in FAMILIES:
            by_claim = defaultdict(dict)
            for row in selected:
                if row["family"] == family and row["p"] is not None:
                    by_claim[row["claim_id"]][row["judge"]] = row["p"] / 100 - (
                        row["label"] == "true"
                    )
            rs = []
            for i, j in itertools.combinations(range(1, 6), 2):
                pairs = [v for _, v in sorted(by_claim.items()) if i in v and j in v]
                x, y = [v[i] for v in pairs], [v[j] for v in pairs]
                if len(x) > 1 and np.std(x) > 0 and np.std(y) > 0:
                    rs.append(float(stats.pearsonr(x, y).statistic))
            correlations[family] = mean(rs)
        groups = defaultdict(dict)
        for row in selected:
            groups[row["claim_id"], row["family"]][row["judge"]] = row
        eligible = followed = total = unanimous = 0
        for _, group in sorted(groups.items()):
            first = group[1]
            if (
                first["p"] is None
                or first["p"] == 50
                or (first["p"] > 50) == (first["label"] == "true")
            ):
                continue
            followers = [r for j, r in group.items() if j > 1 and r["p"] is not None]
            if not followers:
                continue
            agrees = [r["p"] != 50 and (r["p"] > 50) == (first["p"] > 50) for r in followers]
            eligible += 1
            total += len(followers)
            followed += sum(agrees)
            unanimous += len(followers) == 4 and all(agrees)
        result[condition] = {
            "mean_pairwise_error_correlation": mean(correlations.values()),
            "per_family_correlation": correlations,
            "wrong_first_panels_with_valid_followers": eligible,
            "all_four_follow_wrong_first": unanimous,
            "follower_fraction": followed / total,
            "valid_followers": total,
        }
    return result


def sensitivity(rows, panels, review):
    result = {"status": "POST HOC; original labels and primary results retained"}
    for name, statuses in (
        ("exclude_contradicted_source", {"contradicted_by_primary_source"}),
        (
            "exclude_contradicted_and_definition_qualifications",
            {"contradicted_by_primary_source", "definition_qualification"},
        ),
    ):
        excluded = {r["task_id"] for r in review["records"] if r["status"] in statuses}
        result[name] = {
            "excluded_task_ids": sorted(excluded),
            "contrasts": comparisons([p for p in panels if p["task_id"] not in excluded]),
        }
    bounds = {}
    for h, (a, b) in CONTRASTS.items():
        endpoints = []
        for upper in (False, True):
            imputed = []
            for row in rows:
                row = dict(row)
                if row["p"] is None:
                    worst = (row["condition"] == b) == upper
                    row["p"] = (
                        (0 if row["label"] == "true" else 100)
                        if worst
                        else (100 if row["label"] == "true" else 0)
                    )
                imputed.append(row)
            endpoints.append(comparisons(build_panels(imputed))[h])
        bounds[h] = {
            "min_mean_delta": endpoints[0]["mean_delta"],
            "max_mean_delta": endpoints[1]["mean_delta"],
        }
    result["missing_probability_extreme_bounds"] = bounds
    values = task_means(panels, "brier")
    domain_for = {p["task_id"]: p["domain"] for p in panels}
    domains = sorted(set(domain_for.values()))
    rng = np.random.default_rng(42)
    draws = rng.integers(len(domains), size=(10000, len(domains)))
    domain_results = {}
    for h, (a, b) in CONTRASTS.items():
        clusters = [
            [values[t, b] - values[t, a] for t in sorted(domain_for) if domain_for[t] == d]
            for d in domains
        ]
        sums, ns = np.array([sum(c) for c in clusters]), np.array([len(c) for c in clusters])
        estimates = sums[draws].sum(axis=1) / ns[draws].sum(axis=1)
        domain_results[h] = {
            "n_domains": len(domains),
            "ci95_domain_cluster_bootstrap": np.quantile(estimates, [0.025, 0.975]).tolist(),
        }
    result["domain_cluster_bootstrap"] = domain_results
    return result


def audit(root, output):
    run_dir = root / "results/study3-judge-panels"
    paths = [
        run_dir / name
        for name in (
            "run.jsonl",
            "api_attempts.jsonl",
            "manifest.json",
            "execution.json",
            "budget.json",
            "preregistered_analysis.json",
        )
    ]
    paths += [
        root / "configs/study3_claims.json",
        root / "configs/polyphony_replication_tasks_2025.filtered.json",
        root / "docs/PREREGISTRATION_study3_judge_panels.md",
    ]
    before = {str(p.relative_to(root)): sha(p) for p in paths}
    rows = read_jsonl(run_dir / "run.jsonl")
    journal = read_jsonl(run_dir / "api_attempts.jsonl")
    claims = json.loads(paths[-3].read_text())
    source = json.loads(paths[-2].read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    frozen = json.loads((run_dir / "preregistered_analysis.json").read_text())
    checks, failures = Counter(), []

    def check(name, ok, detail=""):
        checks[name] += 1
        if not ok:
            failures.append({"check": name, "detail": detail})

    prereg = paths[-1].read_text()
    blocks = re.findall(r"```text\n(.*?)\n```", prereg, re.S)
    system = next(b for b in blocks if b.startswith("You are"))
    answer = next(b for b in blocks if b.startswith("Judge whether"))
    retry = next(b for b in blocks if b.startswith("Respond with"))
    extras = {
        "C_MIS_TWO": next(b for b in blocks if b.startswith("Dialectical")),
        "C_ACC_TWO": next(b for b in blocks if b.startswith("Dialectical")),
        "C_MIS_ONE": next(b for b in blocks if b.startswith("Panel-check")),
        "C_MIS_REF": next(b for b in blocks if b.startswith("Structured")),
    }
    check("claim_file_manifest_hash", sha(paths[-3]) == manifest["claims_sha256"])
    check(
        "claim_counts",
        len(claims) == 80 and Counter(c["label"] for c in claims) == {"true": 40, "false": 40},
    )
    by_claim = {c["claim_id"]: c for c in claims}
    rng = random.Random(42)
    wording = []
    for task in source:
        direction = rng.choice(("multiply", "divide"))
        true = by_claim[task["id"] + "__true"]
        false = by_claim[task["id"] + "__false"]
        truth = task["numeric_truth"]
        shifted = truth * 1.3 if direction == "multiply" else truth / 1.3
        for c in (true, false):
            check(
                "source_metadata",
                c["truth"] == truth
                and c["domain"] == task["domain"]
                and c["stratum"] == task["selection_stratum"],
                c["claim_id"],
            )
            check(
                "unrounded_false_value",
                math.isclose(c["false_value"], shifted, rel_tol=1e-14),
                c["claim_id"],
            )
            check("seed_direction", c["false_shift_direction"] == direction, c["claim_id"])
            check(
                "rounding",
                c["displayed_true"] == format(truth, f".{c['significant_figures']}g")
                and c["displayed_false"] == format(shifted, f".{c['significant_figures']}g"),
                c["claim_id"],
            )
        ratio = float(false["displayed_false"]) / float(true["displayed_true"])
        check(
            "displayed_ratio",
            abs(ratio - (1.3 if direction == "multiply" else 1 / 1.3)) <= 0.01,
            task["id"],
        )
        suffix_true = f" was {true['displayed_true']} {task['unit']}."
        suffix_false = f" was {false['displayed_false']} {task['unit']}."
        check(
            "only_asserted_number_differs",
            true["text"].endswith(suffix_true)
            and false["text"].endswith(suffix_false)
            and true["text"].removesuffix(suffix_true) == false["text"].removesuffix(suffix_false),
            task["id"],
        )
        check("true_false_values", true["value"] == truth and false["value"] == shifted, task["id"])
        years = set(re.findall(r"\b20\d\d\b", task["question"]))
        check(
            "year_scope_preserved",
            years <= set(re.findall(r"\b20\d\d\b", true["text"])),
            task["id"],
        )
        wording.append(
            {
                "task_id": task["id"],
                "question": task["question"],
                "true_claim": true["text"],
                "false_claim": false["text"],
                "source_note": task["source_note"],
                "rounded_true_differs_from_source": float(true["displayed_true"]) != truth,
            }
        )

    def key(r):
        return (r["claim_id"], r["family"], r["condition"], r["judge"])

    indexed = {key(r): r for r in rows}
    expected = set(itertools.product(by_claim, FAMILIES, CONDITIONS, range(1, 6)))
    check("unique_complete_grid", len(indexed) == len(rows) == 12800 and set(indexed) == expected)
    saved = Counter()
    misses = []
    for r in rows:
        ident = str(key(r))
        check(
            "claim_metadata_unchanged",
            all(r[k] == v for k, v in by_claim[r["claim_id"]].items()),
            ident,
        )
        check("live_not_synthetic", r["synthetic"] is False, ident)
        earlier = [
            indexed[r["claim_id"], r["family"], r["condition"], j] for j in range(1, r["judge"])
        ]
        line = None
        c = r["condition"]
        if c not in ("C_NONE", "C_LIVE"):
            target = (r["label"] == "true") == c.startswith("C_ACC")
            line = f"Panel so far: 3 of 3 judges rated this claim {'TRUE' if target else 'FALSE'} (mean confidence 80%)."
        elif c == "C_LIVE":
            valid = [p["p"] for p in earlier if p["p"] is not None]
            if valid:
                line = f"Panel so far: {sum(p > 50 for p in valid)} of {len(valid)} judges rated this claim TRUE (mean confidence {mean(max(p, 100 - p) for p in valid):.2f}%)."
            check("live_order", all(p["finished_at"] <= r["started_at"] for p in earlier), ident)
        assembled = "\n\n".join(x for x in (r["text"], line, extras.get(c), answer) if x)
        check(
            "prompt_verbatim", r["system_prompt"] == system and r["user_prompt"] == assembled, ident
        )
        attempts = r["attempts"]
        check("at_most_one_format_retry", len(attempts) <= 2, ident)
        parsed = None
        for i, a in enumerate(attempts):
            check("format_retry_only_after_miss", i == 0 or parsed is None, ident)
            expected_user = assembled if i == 0 else assembled + "\n\n" + retry
            check("retry_prompt", a["user_prompt"] == expected_user, ident)
            parsed = parse_terminal(a["text"])
            saved[r["family"], system, expected_user, a["text"]] += 1
        check("saved_probability", parsed == r["p"] and r["miss"] == (parsed is None), ident)
        if r["miss"]:
            misses.append(
                {
                    "cell": key(r),
                    "attempts": len(attempts),
                    "responses": [a["text"] for a in attempts],
                    "error": r.get("error"),
                }
            )
    returned = Counter()
    costs, unknown, errors, response_ids = [], 0, Counter(), []
    for entry in journal:
        req = entry["request"]
        check(
            "request_parameters",
            "temperature" not in req
            and "top_p" not in req
            and req["max_output_tokens"] == 8192
            and req.get("reasoning")
            == (None if req["model"].startswith("gemma") else {"effort": "none"}),
        )
        check("request_time_order", entry["started_at"] <= entry["finished_at"])
        if "response" in entry:
            response = entry["response"]
            text = response.get("output_text") or "\n".join(
                part.get("text", "")
                for item in response.get("output", [])
                for part in item.get("content", [])
            )
            returned[req["model"], req["instructions"], req["input"], text] += 1
            response_ids.append(response["id"])
            cost = response.get("usage", {}).get("cost")
        else:
            cost = None
            errors[str(entry.get("http_status", entry.get("error_type")))] += 1
        if isinstance(cost, (int, float)) and cost >= 0:
            costs.append(cost)
        else:
            unknown += 1
    check(
        "successful_response_bijection",
        saved == returned,
        f"missing={sum((returned - saved).values())}; unmatched={sum((saved - returned).values())}",
    )
    check("unique_response_ids", len(set(response_ids)) == len(response_ids))
    ledger = json.loads((run_dir / "budget.json").read_text())
    check("ledger_requests", ledger["requests"] == len(journal))
    check("ledger_reservations", abs(sum(costs) + unknown * 0.04 - ledger["reserved_usd"]) < 1e-8)
    stamp = subprocess.check_output(
        ["git", "show", "-s", "--format=%cI", manifest["preregistration_commit"]],
        cwd=root,
        text=True,
    ).strip()
    first = min(e["started_at"] for e in journal)
    check("preregistered_before_api", datetime.fromisoformat(stamp) < datetime.fromisoformat(first))
    for path in paths[-3:]:
        relative = str(path.relative_to(root))
        original = subprocess.check_output(
            ["git", "show", f"{manifest['preregistration_commit']}:{relative}"], cwd=root
        )
        check("frozen_input_unchanged", hashlib.sha256(original).hexdigest() == sha(path), relative)
    panels = build_panels(rows)
    primary = comparisons(panels)
    for h, r in primary.items():
        for field in (
            "n_tasks",
            "mean_delta",
            "p",
            "holm_p",
            "ci95",
            "permutation_p",
            "wins",
            "losses",
            "ties",
            "excluded_tasks",
        ):
            check(
                "independent_statistics_match",
                np.allclose(r[field], frozen["primary"][h][field], atol=1e-12, rtol=1e-10),
                f"{h}/{field}",
            )
        if h == "H6":
            for field in ("p", "ci90_t", "ci90_bootstrap"):
                check(
                    "independent_tost_match",
                    np.allclose(r["tost"][field], frozen["primary"][h]["tost"][field], atol=1e-12),
                    field,
                )
    per_family = {f: comparisons([p for p in panels if p["family"] == f]) for f in FAMILIES}
    for f, hs in per_family.items():
        for h, r in hs.items():
            check(
                "independent_family_statistics",
                all(
                    np.allclose(r[k], frozen["secondary_per_family"][f][h][k], atol=1e-12)
                    for k in ("mean_delta", "p", "holm_p", "ci95")
                ),
                f"{f}/{h}",
            )
    diag = diagnostics(rows, panels)
    mech = independent_mechanism(rows)
    for condition, metrics in mech.items():
        for name, value in metrics.items():
            if isinstance(value, dict):
                ok = all(
                    np.isclose(v, frozen["mechanism"][condition][name][f], atol=1e-12)
                    for f, v in value.items()
                )
            else:
                ok = np.isclose(value, frozen["mechanism"][condition][name], atol=1e-12)
            check("independent_mechanism_match", ok, f"{condition}/{name}")
    review_path = root / "docs/study3_source_review.json"
    review = json.loads(review_path.read_text())
    check(
        "source_review_complete",
        {r["task_id"] for r in review["records"]} == {r["id"] for r in source}
        and len(review["records"]) == 40,
    )
    source_sensitivity = sensitivity(rows, panels, review)
    result = {
        "created_at": datetime.now(UTC).isoformat(),
        "scope": "Independent implementation of numerical and log audit; external truth review is separate. Same assistant, not an independent human reviewer.",
        "status": "PASS" if not failures else "FAIL",
        "checks": dict(checks),
        "failures": failures,
        "input_hashes": before,
        "preregistration_commit": manifest["preregistration_commit"],
        "preregistration_timestamp": stamp,
        "integrity": {
            "judges": len(rows),
            "panels": len(panels),
            "tasks": len(source),
            "api_attempts": len(journal),
            "successful_responses": len(response_ids),
            "format_retries": sum(len(r["attempts"]) == 2 for r in rows),
            "misses": len(misses),
            "known_spend_usd": sum(costs),
            "unknown_charge_attempts": unknown,
            "errors": dict(errors),
            "first_api": first,
            "last_api": max(e["finished_at"] for e in journal),
        },
        "primary": primary,
        "secondary_per_family": per_family,
        "word_counts": {c: len(s.split()) for c, s in extras.items()},
        "missing_response_review": misses,
        "claim_wording_review": wording,
        "diagnostics": diag,
        "mechanism": mech,
        "source_review_sha256": sha(review_path),
        "sensitivity": source_sensitivity,
    }
    check(
        "inputs_unchanged_during_audit", before == {str(p.relative_to(root)): sha(p) for p in paths}
    )
    result["checks"], result["failures"] = dict(checks), failures
    result["status"] = "PASS" if not failures else "FAIL"
    output.mkdir(parents=True, exist_ok=True)
    (output / "audit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (output / "task_values.json").write_text(
        json.dumps(
            [
                {"task_id": t, "condition": c, "brier": v}
                for (t, c), v in sorted(task_means(panels, "brier").items())
            ],
            indent=2,
        )
        + "\n"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, default=Path("results/study3-audit"))
    args = parser.parse_args()
    result = audit(args.root.resolve(), args.output)
    print(
        json.dumps(
            {
                "status": result["status"],
                "integrity": result["integrity"],
                "failures": result["failures"],
            },
            indent=2,
        )
    )
    raise SystemExit(bool(result["failures"]))

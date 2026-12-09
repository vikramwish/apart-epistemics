"""Post hoc Study 2 sensitivity to parse misses, preserving seeded pairs.

Run: python reports/manuscript/paired_complete_cases.py [numeric_runs.jsonl[.gz]]
Writes only paired_complete_cases.json. Requires no package installation or API.
"""

import argparse
import gzip
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_controls_preregistered as frozen  # noqa: E402


def paired(errors, tasks, replicates, a, b, omit):
    """Exclude the same task-replicate keys on both sides; weight tasks equally."""
    diffs = []
    n_pairs = 0
    for q in tasks:
        keys = [(q, r) for r in replicates if (q, r) not in omit]
        if not keys:
            raise ValueError(f"No paired replicates left for {q}")
        diffs.append(fmean(errors[b][k] - errors[a][k] for k in keys))
        n_pairs += len(keys)
    p, _ = frozen.exact_wilcoxon_p(diffs)
    return dict(a=a, b=b, n_tasks=len(diffs), n_pairs=n_pairs, mean=fmean(diffs), p_exact=p)


def analyze(raw_path):
    compact = json.loads((HERE / "task_metrics.json").read_text())
    nominal = json.loads((HERE / "s2_results.json").read_text())
    idx = defaultdict(lambda: defaultdict(dict))
    missing = defaultdict(set)
    misses = []
    digest = hashlib.sha256()
    truth = None
    opener = gzip.open if raw_path.suffix == ".gz" else open
    with opener(raw_path, "rb") as stream:
        for line in stream:
            digest.update(line)  # hash the JSONL content even if supplied gzipped
            row = json.loads(line)
            if truth is None:
                spec = row["run_spec"]
                truth = {t["id"]: math.log10(t["numeric_truth"]) for t in spec["tasks"]}
                reps = range(spec["replicates"])
                n_agents, rnd = spec["n_agents"], spec["n_rounds"]
            c, q, r, t, seat = (
                row[key]
                for key in ("condition_id", "question_id", "replicate", "round_idx", "agent_id")
            )
            panel = idx[c][q, r, t]
            if seat in panel:
                raise ValueError(f"Duplicate {c}/{q}/{r}/{t}/{seat}")
            panel[seat] = {
                k: row[k] for k in ("agent_log10_after", "agent_log10_before", "model_slug")
            }
            if row["miss"]:
                missing[c].add((q, r))
                misses.append(dict(arm=c, task=q, replicate=r, round=t, seat=seat))
    if digest.hexdigest() != compact["source_sha256"]:
        raise ValueError("Raw log differs from the frozen source of the task-level supplement")
    tasks = compact["tasks"]
    keys = {(q, r) for q in tasks for r in reps}
    if set(truth) != set(tasks) or len(idx) != 13 or len(keys) != 120:
        raise ValueError("Unexpected Study 2 design")
    errors = {c: frozen.condition_errors(idx, c, truth, rnd, n_agents) for c in idx}
    for virtual, template, source in (
        (frozen.VIRTUAL_SOCIAL, "P3", frozen.K1_SOCIAL),
        (frozen.VIRTUAL_SILENT, "P0_POLY", frozen.K1_SILENT),
    ):
        errors[virtual], problems = frozen.virtual_panel_errors(
            idx, template, source, truth, rnd, n_agents
        )
        if problems:
            raise ValueError(problems)
        # A first-round miss in a source panel can change the telemetry of its other seats.
        missing[virtual] = set().union(*(missing[c] for c in source.values()))
    for c, e in errors.items():
        if set(e) != keys or any(
            abs(fmean(e[q, r] for r in reps) - expected) > 1e-12
            for q, expected in zip(tasks, compact["E2"][c], strict=True)
        ):
            raise ValueError(f"Nominal task-level errors disagree for {c}")

    all_misses = set().union(*missing.values())
    results = {}
    for mode in ("common_all_arms", "paired_within_contrast"):
        families = {}
        for family, contrasts in nominal["contrasts"].items():
            rows = []
            for full in contrasts:
                a, b = full["a"], full["b"]
                omit = all_misses if mode == "common_all_arms" else missing[a] | missing[b]
                rows.append(paired(errors, tasks, reps, a, b, omit))
            for row, ph in zip(rows, frozen.holm([s["p_exact"] for s in rows]), strict=True):
                row["p_holm"] = ph
            families[family] = rows
        results[mode] = families
    return dict(
        scope=(
            "post hoc; exact task-level signed rank; full-precision Holm within original families"
        ),
        common_all_arms=(
            "remove each task-replicate with any miss in any physical arm from all comparisons"
        ),
        paired_within_contrast=(
            "remove each task-replicate with a miss in either arm or a virtual source arm "
            "from both sides"
        ),
        source_sha256=digest.hexdigest(),
        nominal_parity=(
            "all 15 arms including both virtual panels, all 40 task means, tolerance 1e-12"
        ),
        misses=sorted(misses, key=lambda x: (x["task"], x["replicate"], x["round"], x["seat"])),
        common_excluded_task_replicates=sorted(all_misses),
        contrasts=results,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "raw",
        nargs="?",
        type=Path,
        default=ROOT / "results/polyphony-replication-2025/numeric_runs.jsonl",
    )
    args = parser.parse_args()
    result = analyze(args.raw)
    dest = HERE / "paired_complete_cases.json"
    dest.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(
        f"Wrote {dest.name}: {len(result['misses'])} misses; "
        f"{len(result['common_excluded_task_replicates'])} excluded seeds"
    )

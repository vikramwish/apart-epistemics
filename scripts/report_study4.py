"""Render completed Study 4 results, integrity, figure and raw-file provenance."""

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def report(output):
    a = json.loads((output / "preregistered_analysis.json").read_text())
    execution = json.loads((output / "execution.json").read_text())
    if not execution["complete"] or a["integrity"]["cells"] != execution["expected_cells"]:
        raise ValueError("Report requires completed fixed grid")
    manifest = json.loads((output / "manifest.json").read_text())
    first, last, attempts, known, unknown = None, None, 0, 0.0, 0
    journal = output / "api_attempts.jsonl"
    if journal.exists():
        with journal.open() as fh:
            for line in fh:
                r = json.loads(line)
                attempts += 1
                first = min(first or r["started_at"], r["started_at"])
                last = max(last or r["finished_at"], r["finished_at"])
                cost = r.get("response", {}).get("usage", {}).get("cost")
                if isinstance(cost, int | float) and cost >= 0:
                    known += cost
                else:
                    unknown += 1
    lines = [
        "# Study 4: dated evidence and recall judge panels",
        "**SYNTHETIC HARNESS — not scientific findings.**"
        if a["synthetic"]
        else "Completed fixed-design collection. Evidence is confirmatory; recall is a paired secondary control.",
        f"Registration commit: `{manifest['preregistration_commit']}`. Tasks: {a['expected_tasks']}. Cells: {a['integrity']['cells']:,}. Missing probabilities: {a['integrity']['misses']}.",
        f"HTTP attempts: {attempts:,}. Known charges: ${known:.6f}; unresolved-charge attempts: {unknown:,}. Known charges are a lower bound when unresolved attempts exist. First/last API timestamps: {first} / {last}.",
        "Negative Brier delta is better. Task bootstraps resample within domain. Family comparisons retain 216 task units, never independent judge observations. Evidence p-values are Holm adjusted across 15 prespecified tests. H6 uses TOST ±0.02; its failure is not automatically evidence of harm.",
    ]
    for mode, result in a["modes"].items():
        lines += [f"## {mode.capitalize()}: {result['inference_status']}"]
        table = [
            "| Test | n tasks | Delta Brier | 95% task CI | Holm p |",
            "|---|---:|---:|---|---:|",
        ]
        for h, r in result["tests"].items():
            if r["mean_delta"] is None:
                table.append(f"| {h} | 0 | unavailable | unavailable | {r['holm_p']:.6g} |")
            else:
                table.append(
                    f"| {h} | {r['n_tasks']} | {r['mean_delta']:+.5f} | [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] | {r['holm_p']:.6g} |"
                )
        lines.append("\n".join(table))
        table = [
            "| Condition | True Brier | False Brier | p(true) on true | p(true) on false | Majority accuracy | Confidence |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        d = result["condition_summary"]
        for c in result["family_brier"][next(iter(result["family_brier"]))]:
            values = [
                d[label][metric][c]["mean"]
                for label, metric in [
                    ("true", "brier"),
                    ("false", "brier"),
                    ("true", "p_mean"),
                    ("false", "p_mean"),
                    ("both", "accuracy"),
                    ("both", "confidence"),
                ]
            ]
            table.append(
                "| "
                + c
                + " | "
                + " | ".join("NA" if v is None else f"{v:.4f}" for v in values)
                + " |"
            )
        lines += [
            "\n".join(table),
            "Probabilities, accuracy and confidence are shown on the 0-1 scale. True/false separation, matched-claim ranking, confident errors, undecided rates and the Brier/within-panel-variance decomposition are in the analysis JSON.",
            "H3 majority-accuracy contrast: `" + json.dumps(result["accuracy_H3"]) + "`",
            "H6 equivalence intervals: `" + json.dumps(result["tests"]["H6"]["tost"]) + "`",
            "Mechanism summaries (descriptive; common labels/difficulty can induce error correlation):\n```json\n"
            + json.dumps(result["mechanism"], indent=2)
            + "\n```",
            f"Exploratory recovery fraction: {result['exploratory']['recovery_fraction']}. Domain, baseline-uncertainty, task-weighted deference and complete-response sensitivities are explicitly exploratory and available in the JSON.",
        ]
    tests = a["modes"]["evidence"]["tests"]

    def benefit(h):
        r = tests[h]
        return r["holm_p"] < 0.05 and r["mean_delta"] is not None and r["mean_delta"] < 0

    lines += [
        "## Prespecified interpretation",
        "Evidence-based critique benefit: "
        + ("supported" if benefit("H3") else "not established")
        + ".",
        "Benefit pooled beyond GLM: "
        + ("supported" if benefit("H3_non_GLM") else "not established")
        + ". Individual-family tests must be consulted before claiming replication in every family.",
        "Two-sided advantage over one-sided: "
        + ("supported" if benefit("H4") else "not established")
        + ". Compare its effect and interval against the 0.02 worthwhile-effect target; nonsignificance is not equivalence.",
        "H4's unadjusted 95% interval: `"
        + json.dumps(tests["H4"]["ci95"])
        + "`. An interval entirely below -0.02 supports a practically meaningful advantage at this descriptive interval level; an interval spanning -0.02 leaves that magnitude unresolved.",
        "Brier improvement alone is not majority-accuracy recovery. H6 equivalence concerns Brier only; it does not establish broad safety. Evidence/recall interactions do not isolate the causal effect of supplying the current date.",
        "## Deviations and limits",
        "Any deviations must be entered in DEVIATIONS.md; absence of that file is not an assertion that none occurred. Missing responses remain unresampled. This is a fixed bank of archived country statistics with directly supplied evidence, not a general test of complex judicial reasoning. Power assumptions, shared-source/domain dependence and lower power for high-variance individual models limit generalization.",
        "Secondary mode interactions are saved in the analysis JSON (six-test Holm family). No between-mode comparison changes the evidence confirmatory conclusions.",
    ]
    deviations = output / "DEVIATIONS.md"
    if deviations.exists():
        lines.append(deviations.read_text())
    (output / "REPORT.md").write_text("\n\n".join(lines) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(18, 8), sharey=True, layout="constrained")
    for row, mode in enumerate(("evidence", "recall")):
        for col, (family, values) in enumerate(a["modes"][mode]["family_brier"].items()):
            ax = axes[row, col]
            conditions = list(values)
            means = [values[c]["mean"] for c in conditions]
            if all(v is not None for v in means):
                ax.errorbar(
                    range(8),
                    means,
                    yerr=[
                        [max(0, means[i] - values[c]["ci95"][0]) for i, c in enumerate(conditions)],
                        [max(0, values[c]["ci95"][1] - means[i]) for i, c in enumerate(conditions)],
                    ],
                    fmt="o",
                    capsize=3,
                )
            ax.set_xticks(range(8), [c[2:] for c in conditions], rotation=55)
            ax.set_title(f"{mode}: {family}")
            ax.set_ylabel("Mean judge Brier")
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Study 4 — task means and stratified 95% bootstrap CIs"
        + (" (synthetic)" if a["synthetic"] else "")
    )
    for ext in ("png", "pdf"):
        fig.savefig(output / f"study4_main.{ext}", dpi=180)
    plt.close(fig)
    provenance = {
        p.name: {
            "bytes": p.stat().st_size,
            "sha256": digest(p),
            "exclude_from_git_over_100MB": p.stat().st_size > 100_000_000,
        }
        for p in output.iterdir()
        if p.is_file() and p.name not in ("PROVENANCE.json", "run.lock", "console.log")
    }
    (output / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    report(ap.parse_args().output)

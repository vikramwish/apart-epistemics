"""Render the frozen analysis and request audit into the Study 3 report and figure."""

import argparse
import hashlib
import json
from pathlib import Path


def table(primary):
    lines = [
        "| Hypothesis | n tasks | Mean Δ Brier | 95% task bootstrap CI | Raw p | Holm p | W/L/T |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for h, r in primary.items():
        lines.append(
            f"| {h} | {r['n_tasks']} | {r['mean_delta']} | {r['ci95']} | {r['p']:.6g} | {r['holm_p']:.6g} | {r['wins']}/{r['losses']}/{r['ties']} |"
        )
    return "\n".join(lines)


def render(output):
    result = json.loads((output / "preregistered_analysis.json").read_text())
    manifest = json.loads((output / "manifest.json").read_text())
    execution = json.loads((output / "execution.json").read_text())
    requests = (
        [json.loads(s) for s in (output / "api_attempts.jsonl").read_text().splitlines()]
        if (output / "api_attempts.jsonl").exists()
        else []
    )
    integrity = {
        **result["integrity"],
        **execution,
        "first_api_call": min((r["started_at"] for r in requests), default=None),
        "last_api_call": max((r["finished_at"] for r in requests), default=None),
    }
    deviations = []
    if integrity["judge_cells"] != 12800:
        deviations.append(
            f"Incomplete budget-limited collection: {integrity['judge_cells']}/12800 judge cells. Stopping is preregistered; full target sample not achieved."
        )
    if integrity.get("unknown_charges"):
        deviations.append(
            "Some request charges are unknown; reported spend is a lower bound. Provider billing reconciliation is required for actual total spend."
        )
    for name in ("OPERATIONS.md", "INTERPRETATION.md"):
        if (output / name).exists():
            deviations.append((output / name).read_text())
    report = [
        "# Study 3: AI judge panels",
        "SYNTHETIC HARNESS ONLY — not scientific findings."
        if result["synthetic"]
        else "Live LLM judge results.",
        "## Integrity",
        "```json\n" + json.dumps(integrity, indent=2) + "\n```",
        f"Pre-registration: `{manifest['preregistration_commit']}`.",
        "## H1-H6",
        "Δ = destination minus source; lower Brier is better. W/L/T counts lower/higher/equal Brier. H6 uses TOST; other primary p-values use exact Wilcoxon.",
        table(result["primary"]),
        "H6 intervals: " + json.dumps(result["primary"]["H6"]["tost"]),
        "## Secondary per-family H1/H3",
    ]
    family_table = [
        "| Family | H | n tasks | Δ | 95% CI | p | Holm p (within family) |",
        "|---|---|---:|---:|---|---:|---:|",
    ]
    for family, hs in result["secondary_per_family"].items():
        for h in ("H1", "H3"):
            r = hs[h]
            family_table.append(
                f"| {family} | {h} | {r['n_tasks']} | {r['mean_delta']} | {r['ci95']} | {r['p']} | {r['holm_p']} |"
            )
    report.append("\n".join(family_table))
    report += [
        "## Mechanisms",
        "```json\n" + json.dumps(result["mechanism"], indent=2) + "\n```",
        "## Decision rules",
        *result["decisions"].values(),
        "## Secondary accuracy and task-clustered claim results",
        "See `preregistered_analysis.json` for full accuracy contrasts, tie sensitivity, and claim-level task-clustered CIs.",
        "## Exploratory results",
        "EXPLORATORY: stratum, domain and baseline uncertainty results are in `preregistered_analysis.json`. These are not additional confirmatory claims.",
        f"Recovery fraction: {result['exploratory']['recovery_fraction']}",
        "## Prompt word counts",
        "TWO_SIDED: 54; ONE_SIDED: 51; REFLECTION: 51 (whitespace-delimited).",
        "## Deviations",
        *(deviations or ["None. User clarifications are part of the specification."]),
    ]
    (output / "REPORT.md").write_text("\n\n".join(report) + "\n")
    artifacts = []
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name != "PROVENANCE.md":
            artifacts.append(
                f"- `{path.name}`: SHA-256 `{hashlib.sha256(path.read_bytes()).hexdigest()}`, {path.stat().st_size} bytes"
                + ("; excluded from git (>100 MB)" if path.stat().st_size > 100_000_000 else "")
            )
    (output / "PROVENANCE.md").write_text("# Provenance\n\n" + "\n".join(artifacts) + "\n")
    return result


def figure(result, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    families = result["condition_summary"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharey=True, layout="constrained")
    order = (
        "C_NONE",
        "C_ACC",
        "C_MIS",
        "C_MIS_REF",
        "C_MIS_ONE",
        "C_MIS_TWO",
        "C_ACC_TWO",
        "C_LIVE",
    )
    for ax, (family, values) in zip(axes.flat, families.items(), strict=False):
        points = [(i, values[c]) for i, c in enumerate(order) if values[c]["mean"] is not None]
        for i, v in points:
            ax.plot([i, i], v["ci95"], color="#24647a", linewidth=2)
            ax.plot(i, v["mean"], "o", color="#24647a")
        ax.set(
            title=family,
            ylabel="Panel Brier score (task mean)",
            xticks=range(8),
            xticklabels=[c[2:] for c in order],
        )
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle(
        "Study 3: panel Brier and 95% task-bootstrap CIs"
        + (" — SYNTHETIC" if result["synthetic"] else "")
    )
    for extension in ("pdf", "png"):
        fig.savefig(output / f"study3_main.{extension}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    result = render(args.output)
    figure(result, args.output)
    render(args.output)  # Include figure hashes in provenance.

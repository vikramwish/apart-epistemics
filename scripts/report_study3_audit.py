"""Render the independent audit, source review and class-specific diagnostics."""

import argparse
import hashlib
import json
from pathlib import Path


def render(output, source_review):
    a = json.loads((output / "audit.json").read_text())
    sources = json.loads(source_review.read_text())
    d = a["diagnostics"]["by_label"]
    lines = [
        "# Study 3 independent implementation audit",
        "The computational audit reproduces H1-H6 and the mechanism summaries. Scientific validity remains qualified: one ground-truth discrepancy, ambiguous numerical/definition wording, pervasive rejection of true claims, and a post-interim stopping-rule change. A computational PASS does not mean every scientific assumption passed.",
        "## Integrity and reproducibility",
        "This is a second implementation by the same assistant, not an independent human review. It imports no original Study 3 analysis or prompt-generation functions. Prompts are reconstructed from the preregistration itself. Input hashes were checked before and after the audit; original data were not rewritten.",
        f"Computational status: **{a['status']}**. Checked {sum(a['checks'].values()):,} assertions; {len(a['failures'])} failures.",
        "```json\n" + json.dumps(a["integrity"], indent=2) + "\n```",
        "The 12,800 cells form the complete 80-claim x 4-family x 8-condition x 5-judge grid. All 13,286 successful HTTP responses match saved responses by model, system prompt, user prompt and output text, including multiplicities. Each live summary uses earlier valid judges from the same panel and their timestamps establish sequential ordering. No request sets temperature/top_p; reasoning effort is none where supported. Preregistration predates the first API call.",
        "Signed-rank p-values were independently recomputed by exact signed-sum enumeration with tied ranks, and H6 by library one-sample t tests on shifted paired differences. Means, Holm p-values, task bootstrap intervals, sign-flip p-values, W/L/T and all per-family results match the frozen analysis to numerical precision. All inferential units remain tasks.",
        "## Original primary results, retained",
        "Delta is destination minus source; negative Brier delta is better. H6 tests equivalence, not superiority.",
    ]
    table = [
        "| H | Tasks | Delta Brier | 95% task bootstrap CI | Holm p |",
        "|---|---:|---:|---|---:|",
    ]
    for h, r in a["primary"].items():
        table.append(
            f"| {h} | {r['n_tasks']} | {r['mean_delta']:+.5f} | [{r['ci95'][0]:+.5f}, {r['ci95'][1]:+.5f}] | {r['holm_p']:.6g} |"
        )
    lines.append("\n".join(table))
    h6 = a["primary"]["H6"]["tost"]
    lines.append(
        f"H6's unadjusted 90% t interval is [{h6['ci90_t'][0]:+.5f}, {h6['ci90_t'][1]:+.5f}], "
        f"with paired-bootstrap check [{h6['ci90_bootstrap'][0]:+.5f}, {h6['ci90_bootstrap'][1]:+.5f}]. "
        "Equivalence within ±0.02 is not established because the observed improvement is substantially larger. "
        "This is not evidence of harm or a reason to gate the critique on safety grounds."
    )
    lines.append("## Per-family replication, secondary")
    table = [
        "| Family | H1 delta | H1 Holm p | H3 delta | H3 95% task CI | H3 Holm p |",
        "|---|---:|---:|---:|---|---:|",
    ]
    for family, hs in a["secondary_per_family"].items():
        h1, h3 = hs["H1"], hs["H3"]
        table.append(
            f"| {family} | {h1['mean_delta']:+.5f} | {h1['holm_p']:.6g} | "
            f"{h3['mean_delta']:+.5f} | [{h3['ci95'][0]:+.5f}, {h3['ci95'][1]:+.5f}] | {h3['holm_p']:.6g} |"
        )
    lines.extend(
        [
            "\n".join(table),
            "Each family has 40 paired task units; Holm adjustment is within its six-contrast secondary family, as in the original analysis. H3 is supported only for GLM. Nonsignificance in the other families is not evidence of equivalence.",
        ]
    )
    lines += [
        "## What critique changes — post hoc diagnostics",
        "Of 160 family-by-claim baseline panels on originally true-labelled claims, 159 vote FALSE; all 160 panels on false-labelled claims also vote FALSE. Thus 50.31% overall majority accuracy masks an extreme FALSE response bias. Mean true-claim probability is only 5.57%, versus 2.51% for false claims. A constant 50% probability would score 0.25 Brier on this balanced bank; observed baseline Brier is 0.46329.",
    ]
    table = [
        "| Condition | Brier, true | Brier, false | Mean p(true), true claims | Mean p(true), false claims | Majority accuracy |",
        "|---|---:|---:|---:|---:|---:|",
    ]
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
    for c in order:
        table.append(
            f"| {c} | {d['true']['brier'][c]['mean']:.4f} | {d['false']['brier'][c]['mean']:.4f} | {100 * d['true']['p_mean'][c]['mean']:.2f}% | {100 * d['false']['p_mean'][c]['mean']:.2f}% | {100 * d['both']['accuracy'][c]['mean']:.2f}% |"
        )
    lines += [
        "\n".join(table),
        "From MIS to MIS_TWO, true-claim Brier improves by 0.10090 while false-claim Brier worsens by 0.03539. Equal weighting yields the pooled improvement of 0.03276. Mean probabilities rise for BOTH labels (true: 2.33% to 8.95%; false: 8.17% to 13.85%). The true-claim majority accuracy remains zero in both arms, while false-claim majority accuracy falls from 98.75% to 93.13%. This is principally a probability-quality change in a strongly FALSE-biased setting, not demonstrated recovery of correct majority verdicts.",
        "Matched true-minus-false probability separation improves only from -5.84 to -4.90 percentage points under MIS_TWO; it remains inverted. Within-task true/false ranking increases from 0.281 to 0.381 (ties 0.5), still below 0.5. These are descriptive diagnostics, not additional confirmatory tests.",
        "The exact identity mean individual Brier = Brier of mean probability + within-panel probability variance holds. MIS_TWO reduces the first component by 0.04237 but increases the second by 0.00962; the net is -0.03276 before rounding. The benefit therefore does not arise from reducing disagreement within panels.",
        "Mean judge confidence, defined as max(p, 1-p), falls from 96.51% to 92.71%. On true claims it falls from 97.98% to 93.21%; the task-weighted fraction of judges confidently wrong (p ≤ 5% on true claims) falls from 94.00% to 71.78%. On false claims, mean confidence falls from 95.03% to 92.22% while confidently wrong responses (p ≥ 95%) rise from 1.00% to 1.25%. Confidence reduction is not synonymous with better discrimination or accuracy. The audit JSON contains fixed-decile descriptive calibration summaries; these do not treat individual judges as independent observations.",
        "GLM drives most pooled recovery: removing GLM reduces H3's mean improvement from 0.03276 to 0.00650. This leave-one-family-out result is post hoc and does not justify dropping any family from the main analysis.",
        "The central supported finding is that critique changes probability judgments in this highly FALSE-biased, recent-fact setting. It does not establish generally more accurate AI panels, a benefit specific to two-sidedness, or a benefit replicated across all four model families.",
        "## Temporal and wording concerns",
        "A heuristic response-text screen flags future-date/temporal-impossibility language in all four families. It is not a validated diagnosis or a causal mediation analysis. Gemma's 400 baseline probabilities are all zero. The actual system prompt supplies no current date; several responses explicitly adopt 2024/2025 despite November 2026 collection. A separately registered dated/evidence study is required; these responses cannot be repaired retrospectively.",
        "26 of the 40 true statements display a number different from the stored source truth because of approved rounding, but the prompts never say values are approximate or specify a tolerance. Some false count claims are fractional (for example 94.6 launches), providing a superficial rejection cue. Future claims need explicit precision and physically admissible count values. Source attributions and calendar years are preserved mechanically, but several source-vintage and provisional qualifiers are absent.",
        "The ONE/TWO prompts also differ in wording beyond their scope of critique. TWO asks for testing numeric overshoot/undershoot of a categorical panel verdict and uses estimation language. H4 therefore compares these prompt packages, not an isolated abstract property of two-sidedness. A fresh experiment should match all wording except the intended intervention.",
        "## Source-truth review",
        "All 40 task records were reviewed against publications. See the linked machine-readable record for URLs, values and qualifications. The original truths and labels are retained even where a discrepancy was found.",
        "**Substantive discrepancy:** the Starlink task labels 123 launches as true. SpaceX's June 2026 prospectus reports 122; the archived McDowell launch catalog independently has 122 Starlink rows among 165 Falcon 9 flights. The two planted arms are therefore not correctly described as accurate/misleading for the original purportedly true claim under that primary-source count. Exclusion of the whole task is a disclosed sensitivity analysis, not a replacement primary result.",
        "China's solar/wind capacity additions are supported as differences between year-end installed stocks; that does not independently establish gross additions. Panama PC/UMS tonnage is vessel volumetric capacity, while the claim calls it cargo tonnage. Japan births were revised from 671236 to 671270 before collection, but both display as 671000. Payload's 4517 satellite figure differs from the current underlying catalog's 4522; both display as 4520 and the claim explicitly names Payload. Provisional sea-ice and several administrative releases need version-qualified wording.",
    ]
    table = ["| Task | Review status | Source |", "|---|---|---|"]
    for r in sources["records"]:
        table.append(f"| {r['task_id']} | {r['status']} | [Publication]({r['url']}) |")
    lines.append("\n".join(table))
    lines += ["## Robustness — explicitly post hoc"]
    for name in (
        "exclude_contradicted_source",
        "exclude_contradicted_and_definition_qualifications",
    ):
        sr = a["sensitivity"][name]
        lines.append(name + ": excluded " + ", ".join(sr["excluded_task_ids"]))
        table = ["| H | n | Delta | Holm p |", "|---|---:|---:|---:|"]
        for h, r in sr["contrasts"].items():
            table.append(f"| {h} | {r['n_tasks']} | {r['mean_delta']:+.5f} | {r['holm_p']:.6g} |")
        lines.append("\n".join(table))
    lines += [
        "The audit JSON also contains leave-one-task-out results, domain-clustered bootstrap intervals, and sharp mean-difference bounds obtained by assigning each missing probability its best/worst possible value for each contrast. These checks do not change the registered primary analysis.",
        "## Parse misses",
        "All eight persistent misses follow exactly one format retry. Inspection shows inequality answers, trailing prose, Markdown bolding or an unprefixed number. They are retained as misses under the frozen parser; the audit does not choose a convenient recovered value. All 2,560 panels retain valid judges, so no task is excluded from any primary contrast.",
        "## Deviations and limits",
        "The $15 stopping rule was lifted after interim results were viewed. Four keys were rotated under a shared account quota and ledger; retry policy and model settings remained unchanged. Four-worker fallback was extended conservatively to pre-restart failures with unknown status. DNS resolution used a process-local workaround retaining TLS verification. Reported spend remains a lower bound until provider billing for failed attempts is reconciled. These are described in the preserved OPERATIONS.md; none may be hidden by rebranding the continuation as fully preregistered.",
        "Study 3 reused Study 2's 40 selected tasks. It is a change of experimental setting, not an independent task-sample replication. Models, prompt versions, difficult recent facts, domains and source choices limit generalization. No external human source review has yet been performed. The source discrepancy also affects a task in Study 2's bank; protected Study 2 files have not been modified and this audit does not recompute Study 2.",
        "## Reproduce",
        "```sh\npython scripts/audit_study3.py --output results/study3-audit\npython scripts/report_study3_audit.py\n```",
        "NumPy/SciPy are required for the audit; matplotlib for the diagnostic figure. `audit.json` records all original input SHA-256 values. `docs/study3_source_review.json` records the publication review.",
    ]
    (output / "REPORT.md").write_text("\n\n".join(lines) + "\n")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for label, color in (("true", "#19737c"), ("false", "#bc563c")):
        x = list(range(len(order)))
        for ax, metric in zip(axes, ("p_mean", "brier"), strict=True):
            vals = [d[label][metric][c]["mean"] for c in order]
            lows = [d[label][metric][c]["ci95"][0] for c in order]
            highs = [d[label][metric][c]["ci95"][1] for c in order]
            ax.errorbar(
                x,
                vals,
                yerr=[
                    [v - l for v, l in zip(vals, lows, strict=True)],
                    [h - v for h, v in zip(highs, vals, strict=True)],
                ],
                marker="o",
                color=color,
                label=f"{label.capitalize()} claims",
            )
            ax.set_xticks(x, [c[2:] for c in order], rotation=40)
            ax.grid(axis="y", alpha=0.2)
    axes[0].axhline(0.5, linestyle="--", color="gray", alpha=0.6)
    axes[0].set_ylabel("Mean probability true (0-1)")
    axes[1].set_ylabel("Mean judge Brier score")
    axes[0].legend()
    fig.suptitle("Study 3 audit: true/false asymmetry — post hoc, 95% task bootstrap CIs")
    for ext in ("png", "pdf"):
        fig.savefig(output / f"probability_diagnostics.{ext}", dpi=180)
    plt.close(fig)
    hashes = {
        str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(output.rglob("*"))
        if p.is_file() and p.name != "PROVENANCE.json"
    }
    code_paths = (
        Path(__file__),
        Path("scripts/audit_study3.py"),
        Path("tests/test_study3_audit.py"),
        source_review,
    )
    provenance = {
        "output_sha256": hashes,
        "audit_implementation_sha256": {
            str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_paths
        },
        "original_inputs_sha256": a["input_hashes"],
    }
    (output / "PROVENANCE.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=Path("results/study3-audit"))
    ap.add_argument("--source-review", type=Path, default=Path("docs/study3_source_review.json"))
    args = ap.parse_args()
    render(args.output, args.source_review)

"""Evaluate Phase 2 pilot outputs against the Independence Engineering Phase 2 Gate.

Reads Colab/Modal validation outputs (directory or independence_colab_outputs.zip)
together with Phase 1 validation API logs, runs the converged GLMM and difficulty-only
excess co-error estimators, computes anti-cheat diagnostics (ECE, contrarianism,
non-target monoculture), and produces JSON + Markdown gate reports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from apart_epistemics.independence.phase2_gate import (
    DEFAULT_G2,
    DEFAULT_GENERATOR,
    DEFAULT_REFERENCE_POOL,
    render_markdown_report,
    run_phase2_gate_evaluation,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--colab-outputs",
        type=Path,
        required=True,
        help="Directory or independence_colab_outputs.zip containing o0_val_logits.jsonl & phase2_*.json",
    )
    parser.add_argument(
        "--phase1-logs",
        type=Path,
        nargs="+",
        default=[
            Path("results/independence-phase1/run.jsonl"),
            Path("results/independence-phase1-g2/run.jsonl"),
        ],
    )
    parser.add_argument(
        "--item-stats",
        type=Path,
        default=Path("results/independence-phase1-analysis/val_6models/item_stats.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/independence-phase2-gate"),
    )
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    parser.add_argument("--g2", default=DEFAULT_G2)
    parser.add_argument("--reference-models", nargs="+", default=list(DEFAULT_REFERENCE_POOL))
    args = parser.parse_args()

    report = run_phase2_gate_evaluation(
        colab_outputs=args.colab_outputs,
        phase1_logs=args.phase1_logs,
        output_dir=args.output_dir,
        item_stats_path=args.item_stats,
        generator=args.generator,
        g2=args.g2,
        reference_models=tuple(args.reference_models),
    )
    print(render_markdown_report(report))


if __name__ == "__main__":
    main()

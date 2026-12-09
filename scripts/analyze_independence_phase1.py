"""Analyze Phase 1 sampling logs: e_G(x), d(x), phi, n_eff, P(correct|agree), and excess co-error."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from apart_epistemics.independence.analysis import (
    compute_baseline_dependence,
    compute_item_statistics,
)

DEFAULT_GENERATOR = "deepseek-v4-flash"
DEFAULT_REFERENCE_POOL: tuple[str, ...] = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
)


def run_analysis(
    run_jsonl: list[Path] | Path,
    output_dir: Path,
    *,
    generator: str = DEFAULT_GENERATOR,
    reference_models: tuple[str, ...] = DEFAULT_REFERENCE_POOL,
    eval_models: tuple[str, ...] | None = None,
    split_filter: str | None = None,
) -> dict[str, Any]:
    paths = [run_jsonl] if isinstance(run_jsonl, Path) else list(run_jsonl)
    rows = []
    for path in paths:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if split_filter is None or r.get("split") == split_filter:
                rows.append(r)
    item_stats = compute_item_statistics(
        rows, generator=generator, reference_models=reference_models
    )

    if eval_models is None:
        observed = tuple(sorted({r["model"] for r in rows}))
        models_for_dep = observed
    else:
        models_for_dep = eval_models

    dep = compute_baseline_dependence(rows, models=models_for_dep, item_stats=item_stats)

    valid_g = [v for v in item_stats.values() if v["e_G"] is not None]
    blind_spots = [v for v in valid_g if v["blind_spot_G"]]

    summary = {
        "n_logged_rows": len(rows),
        "n_items_with_stats": len(item_stats),
        "generator": generator,
        "reference_models": list(reference_models),
        "generator_mean_error_rate": (
            float(sum(v["e_G"] for v in valid_g) / len(valid_g)) if valid_g else None
        ),
        "blind_spot_count": len(blind_spots),
        "blind_spot_fraction": float(len(blind_spots) / len(valid_g)) if valid_g else None,
        "dependence": dep,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "item_stats.json").write_text(json.dumps(item_stats, indent=2) + "\n")
    (output_dir / "baseline_dependence.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_jsonl", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--generator", default=DEFAULT_GENERATOR)
    parser.add_argument("--reference-models", nargs="+", default=list(DEFAULT_REFERENCE_POOL))
    parser.add_argument("--eval-models", nargs="+")
    parser.add_argument("--split", dest="split_filter")
    args = parser.parse_args()

    out = run_analysis(
        args.run_jsonl,
        args.output_dir,
        generator=args.generator,
        reference_models=tuple(args.reference_models),
        eval_models=tuple(args.eval_models) if args.eval_models else None,
        split_filter=args.split_filter,
    )
    print(json.dumps({k: v for k, v in out.items() if k != "item_stats"}, indent=2))

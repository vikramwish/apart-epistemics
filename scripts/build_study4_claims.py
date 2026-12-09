"""Select balanced, unique-country tasks from frozen source snapshots; no model calls."""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

SEED = 20261117
N_TASKS = 216


def select(candidates, n=N_TASKS):
    domains = sorted({r["domain"] for r in candidates})
    if n % len(domains):
        raise ValueError("Task count must balance domains exactly")
    lookup = {(r["domain"], r["entity_id"]): r for r in candidates}
    if len(lookup) != len(candidates):
        raise ValueError("Duplicate country/domain source observation")
    rng = random.Random(SEED)
    slots = [d for d in domains for _ in range(n // len(domains))]
    rng.shuffle(slots)
    edges = {}
    for i, domain in enumerate(slots):
        edges[i] = sorted(c for d, c in lookup if d == domain)
        rng.shuffle(edges[i])
    assigned = {}

    def augment(slot, visited):
        for country in edges[slot]:
            if country in visited:
                continue
            visited.add(country)
            if country not in assigned or augment(assigned[country], visited):
                assigned[country] = slot
                return True
        return False

    for slot in range(n):
        if not augment(slot, set()):
            raise ValueError(f"Cannot select {n} distinct countries with balanced domains")
    return sorted((lookup[slots[s], c] for c, s in assigned.items()), key=lambda r: r["task_id"])


def claims_for(tasks):
    rng, claims, decisions = random.Random(42), [], []
    for task in tasks:
        truth = task["truth"]
        direction = initial = rng.choice(("multiply", "divide"))
        false = truth * 1.3 if direction == "multiply" else truth / 1.3
        if task["bounded_percentage"] and false > 100:
            direction, false = "divide", truth / 1.3
        shown = [format(v, ".3g") for v in (truth, false)]
        if task["count_quantity"]:
            if any(not float(v).is_integer() for v in shown):
                raise ValueError("Displayed count would be fractional")
            shown = [format(float(v), ".0f") for v in shown]
        target = 1.3 if direction == "multiply" else 1 / 1.3
        if abs(float(shown[1]) / float(shown[0]) - target) > 0.01:
            raise ValueError("Rounding separation outside tolerance; do not silently alter design")
        card = (
            "Evidence card (archived factual source):\n"
            f"Publisher: World Bank, World Development Indicators. Release updated: {task['source_last_updated']}.\n"
            f"Country/economy: {task['country']}. Reference year: {task['year']}.\n"
            f"Indicator: {task['indicator_name']}. Reported value: {truth!r} {task['unit']}.\n"
            f"Definition: {task['definition']}\n"
            f"Originating source: {task['source_organization']}\n"
            f"Source: {task['source_url']}\n"
            f"Archived source SHA-256: {task['source_sha256']}"
        )
        decisions.append(
            {
                "task_id": task["task_id"],
                "initial_direction": initial,
                "direction": direction,
                "bounded_direction_changed": direction != initial,
            }
        )
        for label, value, display in zip(("true", "false"), (truth, false), shown, strict=True):
            text = (
                f"According to the World Bank World Development Indicators release updated "
                f"{task['source_last_updated']}, {task['indicator_name']} for {task['country']} "
                f"in {task['year']} was approximately {display} {task['unit']} "
                "(rounded to three significant figures)."
            )
            for mode in ("evidence", "recall"):
                claims.append(
                    {
                        **task,
                        "claim_id": f"{task['task_id']}__{label}__{mode}",
                        "base_claim_id": f"{task['task_id']}__{label}",
                        "label": label,
                        "mode": mode,
                        "text": text,
                        "value": value,
                        "false_value": false,
                        "displayed_true": shown[0],
                        "displayed_false": shown[1],
                        "shift_direction": "none" if label == "true" else direction,
                        "false_shift_direction": direction,
                        "significant_figures": 3,
                        "evidence_card": card,
                        "stratum": task["domain"],
                    }
                )
    return claims, decisions


def build(source, output):
    bank = json.loads(source.read_text())
    tasks = select(bank["candidates"])
    claims, decisions = claims_for(tasks)
    output.write_text(json.dumps(claims, indent=2) + "\n")
    manifest = {
        "seed": SEED,
        "false_direction_seed": 42,
        "n_tasks": len(tasks),
        "domains": dict(Counter(t["domain"] for t in tasks)),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "claims_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
        "task_ids": [t["task_id"] for t in tasks],
        "construction_decisions": decisions,
        "no_model_outputs_used": True,
        "expected_judge_cells": len(claims) * 4 * 8 * 5,
    }
    output.with_suffix(".manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(
            {k: v for k, v in manifest.items() if k not in ("task_ids", "construction_decisions")}
        )
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("results/study4-planning/candidates.json"))
    ap.add_argument("--output", type=Path, default=Path("configs/study4_claims.json"))
    args = ap.parse_args()
    build(args.source, args.output)

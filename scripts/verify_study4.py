"""Verify source extraction and the complete logged grid without model calls."""

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from apart_epistemics.study4.design import (
    CONDITIONS,
    FAMILIES,
    MODES,
    parse_probability,
    prompt,
    system,
)


def verify(run_log, output):
    claims = json.loads(Path("configs/study4_claims.json").read_text())
    lookup = {c["claim_id"]: c for c in claims}
    source_dir = Path("results/study4-planning/source_snapshots")
    source_values = {}
    for code in sorted({c["indicator_code"] for c in claims}):
        raw = (source_dir / f"{code}.data.json").read_bytes()
        source_values[code] = (
            {r["countryiso3code"]: r["value"] for r in json.loads(raw)[1]},
            hashlib.sha256(raw).hexdigest(),
        )
    for c in claims:
        vals, sha = source_values[c["indicator_code"]]
        assert c["truth"] == vals[c["entity_id"]]
        assert c["source_sha256"] == sha
        assert c["text"].count("(rounded to three significant figures)") == 1
    expected = {
        (c["claim_id"], condition, family, j)
        for c in claims
        for condition in CONDITIONS
        for family in FAMILIES
        for j in range(1, 6)
    }
    seen, earlier, finished, counts = set(), defaultdict(list), {}, Counter()
    samples = defaultdict(list)
    rng = random.Random(42)
    with run_log.open() as fh:
        for line in fh:
            r = json.loads(line)
            key = r["claim_id"], r["condition"], r["family"], r["judge"]
            panel = key[:3]
            assert key in expected
            assert key not in seen
            seen.add(key)
            c = lookup[r["claim_id"]]
            assert all(r[k] == v for k, v in c.items())
            assert r["judge"] == len(earlier[panel]) + 1
            assert r["user_prompt"] == prompt(c, r["condition"], earlier[panel])
            assert panel not in finished or finished[panel] <= r["started_at"]
            assert len(r["attempts"]) <= 2
            for i, attempt in enumerate(r["attempts"]):
                assert attempt["system_prompt"] == system(attempt["started_at"][:10])
                expected_prompt = (
                    r["user_prompt"]
                    if i == 0
                    else r["user_prompt"]
                    + "\n\nRespond with a single number from 0 to 100 prefixed by 'Probability true: '."
                )
                assert attempt["user_prompt"] == expected_prompt
                if i:
                    assert parse_probability(r["attempts"][i - 1]["text"]) is None
            assert r["p"] == (
                parse_probability(r["attempts"][-1]["text"]) if r["attempts"] else None
            )
            earlier[panel].append(r["p"])
            finished[panel] = r["finished_at"]
            bucket = (r["mode"], r["condition"])
            counts[bucket] += 1
            sample = {
                k: r[k]
                for k in (
                    "claim_id",
                    "family",
                    "judge",
                    "mode",
                    "condition",
                    "system_prompt",
                    "user_prompt",
                )
            }
            if len(samples[bucket]) < 5:
                samples[bucket].append(sample)
            else:
                index = rng.randrange(counts[bucket])
                if index < 5:
                    samples[bucket][index] = sample
    assert seen == expected
    assert set(counts) == {(m, c) for m in MODES for c in CONDITIONS}
    result = {
        "status": "PASS",
        "cells": len(seen),
        "panels": len(earlier),
        "tasks": len({c["task_id"] for c in claims}),
        "source_values_checked": len(claims),
        "counts": {f"{m}/{c}": v for (m, c), v in sorted(counts.items())},
        "source_claims_sha256": hashlib.sha256(
            Path("configs/study4_claims.json").read_bytes()
        ).hexdigest(),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "verification.json").write_text(json.dumps(result, indent=2) + "\n")
    (output / "sampled_prompts.json").write_text(
        json.dumps([r for group in samples.values() for r in group], indent=2) + "\n"
    )
    print(json.dumps(result))
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_log", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    verify(args.run_log, args.output)

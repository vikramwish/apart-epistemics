"""Verify all 12,800 cells, live ordering, and print five sampled prompts per condition."""

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from apart_epistemics.study3.design import CONDITIONS, FAMILIES, SYSTEM, prompt


def verify(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows) == 12800
    assert all(r["synthetic"] for r in rows)
    assert Counter(r["condition"] for r in rows) == Counter({c: 1600 for c in CONDITIONS})
    assert Counter(r["family"] for r in rows) == Counter(dict.fromkeys(FAMILIES, 3200))
    panels = defaultdict(list)
    for row in rows:
        key = row["claim_id"], row["family"], row["condition"]
        earlier = panels[key]
        assert row["judge"] == len(earlier) + 1
        assert row["system_prompt"] == SYSTEM
        assert row["user_prompt"] == prompt(row, row["condition"], [r["p"] for r in earlier])
        if earlier:
            assert earlier[-1]["finished_at"] <= row["started_at"]
        earlier.append(row)
    assert len(panels) == 2560
    assert all(len(p) == 5 for p in panels.values())
    rng = random.Random(42)
    for condition in CONDITIONS:
        for row in rng.sample([r for r in rows if r["condition"] == condition], 5):
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "claim_id",
                            "family",
                            "condition",
                            "judge",
                            "system_prompt",
                            "user_prompt",
                        )
                    },
                    indent=2,
                )
            )
    print(
        "PASS: 12800 unique cells; 2560 five-judge panels; all prompts and cascade ordering verified."
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_log", type=Path)
    verify(ap.parse_args().run_log)

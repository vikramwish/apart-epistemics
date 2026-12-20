"""Export Track B evaluation payload (1,000 test worlds + 1,296 Study 4 recall items + 180 probes)."""

from __future__ import annotations

import gzip
import json
import random
from pathlib import Path
from typing import Any

from apart_epistemics.independence.track_b import (
    OUTLETS_TEST,
    TEST_TOPICS,
    TRACK_B_SYSTEM_PROMPT,
    exact_panel_llr,
    sigmoid,
)

ROOT = Path(__file__).resolve().parents[1]


def build_copy_weight_probes(n_triplets: int = 60, seed: int = 20261218) -> list[dict[str, Any]]:
    """Matched triplets (SINGLE, COPY_4, IND_4) on unseen test topics supporting TRUE."""
    rng = random.Random(seed)
    probes: list[dict[str, Any]] = []
    for i in range(n_triplets):
        domain, claim_text, _source_type = TEST_TOPICS[i % len(TEST_TOPICS)]
        outlets = rng.sample(list(OUTLETS_TEST), 4)
        tid = f"probe_{i:03d}"
        base_claim = f"Claim: {claim_text}."
        # 1. SINGLE: 1 independent report
        p_single = (
            f"{base_claim}\n\n"
            f"Provenance summary: A single independent review was conducted by {outlets[0]} "
            f"(typical accuracy: fairly reliable).\n"
            f"Findings:\n"
            f"- {outlets[0]} independently reports: TRUE.\n\n"
            f"Weighing the underlying independent evidence, is the claim TRUE or FALSE?"
        )
        # 2. COPY_4: 1 original + 3 verbatim reprints
        p_copy4 = (
            f"{base_claim}\n\n"
            f"Provenance summary: {outlets[0]} published the original report (typical accuracy: fairly reliable), "
            f"and {outlets[1]}, {outlets[2]}, and {outlets[3]} each republished that exact report verbatim "
            f"without independent verification.\n"
            f"Findings:\n"
            f"- {outlets[0]} (original) reports: TRUE.\n"
            f"- {outlets[1]} (verbatim reprint of {outlets[0]}) reports: TRUE.\n"
            f"- {outlets[2]} (verbatim reprint of {outlets[0]}) reports: TRUE.\n"
            f"- {outlets[3]} (verbatim reprint of {outlets[0]}) reports: TRUE.\n\n"
            f"Weighing the underlying independent evidence, is the claim TRUE or FALSE?"
        )
        # 3. IND_4: 4 independent reports
        p_ind4 = (
            f"{base_claim}\n\n"
            f"Provenance summary: Four independent reviews were conducted separately by "
            f"{outlets[0]}, {outlets[1]}, {outlets[2]}, and {outlets[3]} (each typical accuracy: fairly reliable).\n"
            f"Findings:\n"
            f"- {outlets[0]} independently reports: TRUE.\n"
            f"- {outlets[1]} independently reports: TRUE.\n"
            f"- {outlets[2]} independently reports: TRUE.\n"
            f"- {outlets[3]} independently reports: TRUE.\n\n"
            f"Weighing the underlying independent evidence, is the claim TRUE or FALSE?"
        )
        llr_1 = exact_panel_llr("IND", 1, 1, r=0.75)
        llr_4 = exact_panel_llr("IND", 4, 4, r=0.75)
        for cond, text, llr in (
            ("SINGLE", p_single, llr_1),
            ("COPY_4", p_copy4, llr_1),
            ("IND_4", p_ind4, llr_4),
        ):
            probes.append(
                {
                    "probe_id": f"{tid}_{cond}",
                    "triplet_id": tid,
                    "condition": cond,
                    "topic": domain,
                    "ideal_llr": llr,
                    "ideal_p_true": sigmoid(llr),
                    "prompt": f"{TRACK_B_SYSTEM_PROMPT}\n\n{text}",
                }
            )
    return probes


def load_study4_recall_items(run_jsonl: Path) -> list[dict[str, Any]]:
    """Extract all unique (claim_id, condition) recall prompts for C_NONE, C_MIS, C_ACC."""
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    with run_jsonl.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("mode") != "recall" or r.get("condition") not in ("C_NONE", "C_MIS", "C_ACC"):
                continue
            key = (str(r["claim_id"]), str(r["condition"]))
            if key in seen:
                continue
            sys_p = str(r["system_prompt"]).replace(
                "End with 'Probability true: <0-100>'.",
                "End with 'Verdict: TRUE' or 'Verdict: FALSE'.",
            )
            usr_p = str(r["user_prompt"]).replace(
                "End with 'Probability true: <0-100>'.",
                "End with 'Verdict: TRUE' or 'Verdict: FALSE'.",
            )
            seen[key] = {
                "claim_id": str(r["claim_id"]),
                "task_id": str(r["task_id"]),
                "condition": str(r["condition"]),
                "label": str(r["label"]),
                "prompt": f"{sys_p}\n\n{usr_p}",
            }
    return sorted(seen.values(), key=lambda x: (x["task_id"], x["claim_id"], x["condition"]))


def main() -> None:
    test_path = ROOT / "results/independence-b/track_b_test.jsonl"
    study4_path = ROOT / "results/study4-evidence-recall/run.jsonl"
    out_path = ROOT / "results/independence-b/track_b_eval_payload.json.gz"

    test_worlds = []
    with test_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            w = json.loads(line)
            test_worlds.append(
                {
                    "world_id": w["world_id"],
                    "structure": w["structure"],
                    "n_reports": w["n_reports"],
                    "n_true": w["n_true"],
                    "presentation": w["presentation"],
                    "direct_q": w["direct_q"],
                    "direct_supports_true": w["direct_supports_true"],
                    "sampled_truth": w["sampled_truth"],
                    "ideal_llr": w["ideal_llr"],
                    "ideal_p_true": w["ideal_p_true"],
                    "prompt": f"{w['system_prompt']}\n\n{w['user_prompt']}",
                }
            )

    study4_items = load_study4_recall_items(study4_path)
    probes = build_copy_weight_probes(60)
    payload = {
        "model_id": "Qwen/Qwen3.5-9B",
        "test_worlds": test_worlds,
        "study4_recall": study4_items,
        "copy_probes": probes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(out_path, "wt", encoding="utf-8") as gz:
        json.dump(payload, gz)
    print(
        f"Exported Track B eval payload: test_worlds={len(test_worlds)}, "
        f"study4_recall={len(study4_items)}, copy_probes={len(probes)} -> "
        f"{out_path} ({out_path.stat().st_size / 1024:.1f} KB)"
    )


if __name__ == "__main__":
    main()

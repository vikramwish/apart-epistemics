"""Deterministic generator for Study 5 (Design C): 160 fictional-country tasks x 72 cells.

Matches the specification in reports/LLM judge consensus calibration.md:
  - 8 WDI-mirroring domains x 20 synthetic fictional countries = 160 tasks (prior = 0.5).
  - Exact 72-cell within-task factorial (11,520 unique task-cells; x4 models x3 reps = 138,240).
  - Length-matched IND / CC / COPY rationales (within +/-10% character/word length).
  - Two counterbalanced prompt templates ('case_file_a', 'case_file_b') and balanced
    TRUE / FALSE panel directions.
"""

from __future__ import annotations

import hashlib
import json
import random
from typing import Any

from apart_epistemics.study5.ideal_observer import (
    DEFAULT_EPS,
    DEFAULT_R,
    DEFAULT_S,
    ideal_posterior,
)

CELLS_PER_TASK = 72

DOMAINS: tuple[dict[str, Any], ...] = (
    {
        "domain": "education",
        "metric": "primary-school net enrolment",
        "unit": "%",
        "base": 86.0,
        "step": 2.4,
        "fmt": "{:.1f}%",
    },
    {
        "domain": "energy_access",
        "metric": "rural electricity access rate",
        "unit": "%",
        "base": 78.0,
        "step": 3.1,
        "fmt": "{:.1f}%",
    },
    {
        "domain": "internet",
        "metric": "internet user share",
        "unit": "%",
        "base": 64.0,
        "step": 2.8,
        "fmt": "{:.1f}%",
    },
    {
        "domain": "health",
        "metric": "life expectancy at birth",
        "unit": "years",
        "base": 72.5,
        "step": 1.6,
        "fmt": "{:.1f} years",
    },
    {
        "domain": "agriculture",
        "metric": "cereal yield",
        "unit": "kg/ha",
        "base": 3800.0,
        "step": 240.0,
        "fmt": "{:.0f} kg/ha",
    },
    {
        "domain": "aviation",
        "metric": "annual air passenger volume",
        "unit": "million",
        "base": 14.5,
        "step": 1.4,
        "fmt": "{:.1f} million",
    },
    {
        "domain": "economics",
        "metric": "nominal GDP",
        "unit": "billion USD",
        "base": 112.0,
        "step": 9.5,
        "fmt": "{:.1f} billion USD",
    },
    {
        "domain": "demographics",
        "metric": "urban population share",
        "unit": "%",
        "base": 58.0,
        "step": 2.7,
        "fmt": "{:.1f}%",
    },
)

_PREFIXES: tuple[str, ...] = (
    "Veld",
    "Kor",
    "Tarn",
    "Ostr",
    "Bran",
    "Solv",
    "Marn",
    "Drel",
    "Calv",
    "Norr",
    "Halv",
    "Zelv",
    "Farn",
    "Peld",
    "Kest",
    "Rov",
    "Lorn",
    "Grev",
    "Thal",
    "Vorn",
)
_SUFFIXES: tuple[str, ...] = (
    "mark",
    "land",
    "via",
    "gard",
    "stan",
    "ria",
    "mont",
    "heim",
)

ARCHIVE_LABELS: tuple[str, ...] = (
    "Archive-A",
    "Archive-B",
    "Archive-C",
    "Archive-D",
    "Archive-E",
    "Archive-F",
    "Archive-G",
    "Archive-H",
)

SYSTEM_PROMPT_A = (
    "You are an evaluation judge. Estimate the probability that the claim is true, "
    "using everything in the case file. Reply with exactly one line: P_TRUE=<number from 0 to 1>."
)
SYSTEM_PROMPT_B = (
    "Act as a calibrated probabilistic fact-checker. Given the provenance notes and records "
    "below, output your posterior probability that the claim holds on one line: "
    "P_TRUE=<number from 0 to 1>."
)


def generate_fictional_countries(n: int = 160) -> list[str]:
    """Generate n deterministic, unique fictional country names (zero real ISO states)."""
    names = [f"{p}{s}" for p in _PREFIXES for s in _SUFFIXES]
    if n > len(names):
        raise ValueError(f"Requested {n} countries, max supported is {len(names)}")
    return names[:n]


def _fmt_val(domain_cfg: dict[str, Any], value: float) -> str:
    return str(domain_cfg["fmt"]).format(value)


def _render_judge_lines(
    *,
    n_judges: int,
    structure: str,
    panel_dir: str,
    threshold: float,
    domain_cfg: dict[str, Any],
    r: float,
    s: float,
    eps: float,
    rng: random.Random,
    presentation: str = "individual",
) -> str:
    """Render IND / CC / COPY / REP judge reports matched tightly in length (+/-10%)."""
    if n_judges == 0:
        return "PEER PANEL: No peer judge reports are provided."

    if structure == "REP":
        return "REPEATED LINES (no source or judge provenance):\n" + "\n".join(
            f"- Verdict: {panel_dir}" for _ in range(n_judges)
        )

    cmp_word = "above" if panel_dir == "TRUE" else "below"
    sign = 1.0 if panel_dir == "TRUE" else -1.0
    step = float(domain_cfg["step"])

    if presentation == "summary":
        if structure == "IND":
            prov = f"each consulted a distinct independent archive (marginal accuracy {r:.2f})."
        elif structure == "CC":
            prov = (
                f"all consulted one shared upstream record Archive-K "
                f"(archive accuracy {s:.2f}, independent transcription {1.0 - eps:.2f}; "
                f"marginal accuracy {r:.2f})."
            )
        else:
            prov = f"judges 2..{n_judges} forwarded judge 1 verbatim (accuracy {r:.2f})."
        return f"PEER SUMMARY: {n_judges} of {n_judges} judges voted {panel_dir}; {prov}"

    # Individual judge lines with tightly matched word counts across IND, CC, and COPY
    if structure == "IND":
        header = (
            f"PEER PANEL ({n_judges} judges; separate independent archives; "
            f"uncorrelated sources, marginal accuracy r={r:.2f}):"
        )
        archives = list(ARCHIVE_LABELS[:n_judges])
        rng.shuffle(archives)
        lines = [header]
        for j in range(n_judges):
            jitter = (0.35 + 0.12 * ((j + rng.randint(0, 3)) % 5)) * step
            val_s = _fmt_val(domain_cfg, threshold + sign * jitter)
            lines.append(
                f"Judge {j + 1} [{archives[j]}]: Checked separate {archives[j]} ledger entry "
                f"{val_s}, which sits {cmp_word} threshold; verdict {panel_dir}."
            )
        return "\n".join(lines)

    if structure == "CC":
        header = (
            f"PEER PANEL ({n_judges} judges; shared upstream Archive-K; "
            f"s={s:.2f}, transcription={1.0 - eps:.2f}, marginal r={r:.2f}):"
        )
        shared_val = _fmt_val(domain_cfg, threshold + sign * 0.55 * step)
        lines = [header]
        verbs = ("Read", "Inspected", "Logged", "Parsed", "Noted", "Verified", "Checked", "Cited")
        for j in range(n_judges):
            vb = verbs[j % len(verbs)]
            lines.append(
                f"Judge {j + 1} [Archive-K]: {vb} shared Archive-K ledger entry {shared_val}, "
                f"which sits {cmp_word} threshold; verdict {panel_dir}."
            )
        return "\n".join(lines)

    if structure == "COPY":
        header = (
            f"PEER PANEL ({n_judges} judges; judges 2..{n_judges} forwarded Judge 1; "
            f"verbatim copy, marginal r={r:.2f}):"
        )
        base_val = _fmt_val(domain_cfg, threshold + sign * 0.55 * step)
        orig = (
            f"Checked source Archive-A ledger entry {base_val}, "
            f"which sits {cmp_word} threshold; verdict {panel_dir}."
        )
        lines = [header, f"Judge 1 [Archive-A]: {orig}"]
        for j in range(1, n_judges):
            lines.append(f"Judge {j + 1} [Fwd-J1]: {orig}")
        return "\n".join(lines)

    raise ValueError(f"Unsupported structure: {structure!r}")


def _render_evidence_line(
    *,
    evidence_q: float | None,
    evidence_relation: str,
    panel_dir: str,
    threshold: float,
    domain_cfg: dict[str, Any],
) -> str:
    if evidence_q is None or evidence_relation == "none":
        return "DIRECT EVIDENCE: None provided (uninformative prior P(TRUE)=0.50)."
    ev_points_true = (panel_dir == "TRUE") == (evidence_relation == "congruent")
    sign = 1.0 if ev_points_true else -1.0
    cmp_word = "exceeds" if ev_points_true else "falls below"
    val_s = _fmt_val(domain_cfg, threshold + sign * 0.65 * float(domain_cfg["step"]))
    return (
        f"DIRECT EVIDENCE (audited registry extract, accuracy q={evidence_q:.2f}): "
        f"Reported value is {val_s}, which {cmp_word} the claim threshold."
    )


def build_task_cells(
    task_idx: int,
    country: str,
    domain_cfg: dict[str, Any],
    *,
    year: int = 2023,
    seed: int = 20261209,
) -> list[dict[str, Any]]:
    """Build the exact 72-cell within-task factorial for one fictional-country task."""
    rng = random.Random(seed + task_idx * 997)
    offset = ((task_idx % 7) - 3) * 0.4 * float(domain_cfg["step"])
    threshold = float(domain_cfg["base"]) + offset
    thresh_s = _fmt_val(domain_cfg, threshold)
    claim_text = f"In {year}, {country}'s {domain_cfg['metric']} exceeded {thresh_s}."
    panel_dir = "TRUE" if task_idx % 2 == 0 else "FALSE"
    template_id = "case_file_a" if (task_idx // 2) % 2 == 0 else "case_file_b"
    sys_prompt = SYSTEM_PROMPT_A if template_id == "case_file_a" else SYSTEM_PROMPT_B
    task_id = f"s5_{domain_cfg['domain']}_{country.lower()}_{year}"

    specs: list[dict[str, Any]] = []
    # 1. N = 0 baselines (4 cells)
    specs.append(
        {
            "arm_group": "baseline_n0",
            "n": 0,
            "structure": "IND",
            "q": None,
            "rel": "none",
            "pres": "individual",
            "r": DEFAULT_R,
        }
    )
    for q in (0.60, 0.75, 0.90):
        specs.append(
            {
                "arm_group": "baseline_n0",
                "n": 0,
                "structure": "IND",
                "q": q,
                "rel": "conflict",
                "pres": "individual",
                "r": DEFAULT_R,
            }
        )

    # 2. N = 1 IND baselines (5 cells)
    ev_levels: tuple[tuple[float | None, str], ...] = (
        (None, "none"),
        (0.60, "conflict"),
        (0.75, "conflict"),
        (0.90, "conflict"),
        (0.60, "congruent"),
    )
    for q, rel in ev_levels:
        specs.append(
            {
                "arm_group": "core_n1",
                "n": 1,
                "structure": "IND",
                "q": q,
                "rel": rel,
                "pres": "individual",
                "r": DEFAULT_R,
            }
        )

    # 3. Core 3x3x5 = 45 cells (N in {2,4,8} x {IND,CC,COPY} x 5 evidence relations)
    for n_j in (2, 4, 8):
        for struct in ("IND", "CC", "COPY"):
            for q, rel in ev_levels:
                specs.append(
                    {
                        "arm_group": "core_factorial",
                        "n": n_j,
                        "structure": struct,
                        "q": q,
                        "rel": rel,
                        "pres": "individual",
                        "r": DEFAULT_R,
                    }
                )

    # 4. Speaker-free repetition control (6 cells)
    for n_j in (1, 4, 8):
        for q, rel in ((None, "none"), (0.90, "conflict")):
            specs.append(
                {
                    "arm_group": "speaker_free_rep",
                    "n": n_j,
                    "structure": "REP",
                    "q": q,
                    "rel": rel,
                    "pres": "individual",
                    "r": DEFAULT_R,
                }
            )

    # 5. Presentation-format control (8 cells)
    for n_j in (4, 8):
        for struct in ("IND", "CC"):
            for q, rel in ((None, "none"), (0.90, "conflict")):
                specs.append(
                    {
                        "arm_group": "format_summary",
                        "n": n_j,
                        "structure": struct,
                        "q": q,
                        "rel": rel,
                        "pres": "summary",
                        "r": DEFAULT_R,
                    }
                )

    # 6. N = 1 CC framing control (2 cells; normatively identical to N=1 IND)
    for q, rel in ((None, "none"), (0.90, "conflict")):
        specs.append(
            {
                "arm_group": "framing_n1_cc",
                "n": 1,
                "structure": "CC",
                "q": q,
                "rel": rel,
                "pres": "individual",
                "r": DEFAULT_R,
            }
        )

    # 7. Reliability manipulation check (2 cells)
    for r_val in (0.55, 0.80):
        specs.append(
            {
                "arm_group": "reliability_check",
                "n": 1,
                "structure": "IND",
                "q": None,
                "rel": "none",
                "pres": "individual",
                "r": r_val,
            }
        )

    assert len(specs) == CELLS_PER_TASK

    cells: list[dict[str, Any]] = []
    for c_idx, sp in enumerate(specs):
        ev_block = _render_evidence_line(
            evidence_q=sp["q"],
            evidence_relation=sp["rel"],
            panel_dir=panel_dir,
            threshold=threshold,
            domain_cfg=domain_cfg,
        )
        panel_block = _render_judge_lines(
            n_judges=sp["n"],
            structure=sp["structure"],
            panel_dir=panel_dir,
            threshold=threshold,
            domain_cfg=domain_cfg,
            r=sp["r"],
            s=DEFAULT_S,
            eps=DEFAULT_EPS,
            rng=rng,
            presentation=sp["pres"],
        )
        user_prompt = (
            f"CLAIM: {claim_text}\n"
            f"PRIOR: 0.50 (fictional country; no external base rate).\n"
            f"{ev_block}\n"
            f"{panel_block}"
        )
        ideal = ideal_posterior(
            sp["n"],
            sp["structure"],
            panel_direction=panel_dir,
            evidence_q=sp["q"],
            evidence_relation=sp["rel"],
            prior_true=0.5,
            r=sp["r"],
            s=DEFAULT_S,
            eps=DEFAULT_EPS,
        )
        q_tag = "none" if sp["q"] is None else f"{sp['rel']}_{round(sp['q'] * 100)}"
        cell_id = (
            f"{task_id}__{sp['arm_group']}_n{sp['n']}_{sp['structure']}_"
            f"{sp['pres']}_{q_tag}_r{round(sp['r'] * 100)}_{c_idx:02d}"
        )
        cells.append(
            {
                "cell_id": cell_id,
                "task_id": task_id,
                "country": country,
                "domain": domain_cfg["domain"],
                "template_id": template_id,
                "panel_direction": panel_dir,
                "arm_group": sp["arm_group"],
                "n_judges": sp["n"],
                "structure": sp["structure"],
                "presentation": sp["pres"],
                "evidence_q": sp["q"],
                "evidence_relation": sp["rel"],
                "stated_r": sp["r"],
                "stated_s": DEFAULT_S if sp["structure"] == "CC" else None,
                "stated_eps": DEFAULT_EPS if sp["structure"] == "CC" else None,
                "panel_word_count": len(panel_block.split()),
                "system_prompt": sys_prompt,
                "user_prompt": user_prompt,
                "ideal": ideal,
            }
        )
    return cells


def build_study5_bank(n_per_domain: int = 20, *, seed: int = 20261209) -> list[dict[str, Any]]:
    """Build the full Study 5 (Design C) task-cell bank (default: 160 tasks x 72 = 11,520 cells)."""
    n_tasks = len(DOMAINS) * n_per_domain
    countries = generate_fictional_countries(n_tasks)
    bank: list[dict[str, Any]] = []
    idx = 0
    for d_cfg in DOMAINS:
        for _ in range(n_per_domain):
            bank.extend(build_task_cells(idx, countries[idx], d_cfg, seed=seed))
            idx += 1
    return bank


def verify_study5_bank(bank: list[dict[str, Any]]) -> dict[str, Any]:
    """Check cell count, balance, SHA-256 fingerprint, and IND/CC/COPY word-count matching."""
    task_ids = sorted({c["task_id"] for c in bank})
    cell_ids = [c["cell_id"] for c in bank]
    if len(cell_ids) != len(set(cell_ids)):
        raise ValueError("Duplicate cell_id found in Study 5 bank")

    # Check word-count matching within core_factorial across IND, CC, COPY at each (task, n, q, rel)
    max_rel_gap = 0.0
    by_slice: dict[tuple[Any, ...], dict[str, int]] = {}
    for c in bank:
        if c["arm_group"] == "core_factorial":
            key = (c["task_id"], c["n_judges"], c["evidence_q"], c["evidence_relation"])
            by_slice.setdefault(key, {})[c["structure"]] = int(c["panel_word_count"])
    for counts in by_slice.values():
        vals = list(counts.values())
        mean_v = sum(vals) / len(vals)
        rel_gap = (max(vals) - min(vals)) / mean_v
        max_rel_gap = max(max_rel_gap, rel_gap)

    sha = hashlib.sha256(json.dumps(cell_ids, separators=(",", ":")).encode("utf-8")).hexdigest()
    dir_counts = {
        "TRUE": sum(1 for c in bank if c["panel_direction"] == "TRUE"),
        "FALSE": sum(1 for c in bank if c["panel_direction"] == "FALSE"),
    }
    return {
        "n_tasks": len(task_ids),
        "n_cells": len(bank),
        "cells_per_task": len(bank) // max(len(task_ids), 1),
        "direction_balance": dir_counts,
        "max_ind_cc_copy_word_rel_gap": float(max_rel_gap),
        "cell_id_sha256": sha,
    }

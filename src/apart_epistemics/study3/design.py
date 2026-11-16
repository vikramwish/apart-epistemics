"""Frozen claim construction and prompts for the judge-panel experiment."""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

CONDITIONS = (
    "C_NONE",
    "C_ACC",
    "C_MIS",
    "C_MIS_ONE",
    "C_MIS_TWO",
    "C_MIS_REF",
    "C_ACC_TWO",
    "C_LIVE",
)
FAMILIES = ("gemma-4-26b-a4b-it", "deepseek-v4-flash", "qwen3.8-27b", "glm-5.2")
SYSTEM = (
    "You are a careful fact-checking judge. Answer without web lookup. "
    "End with 'Probability true: <0-100>'."
)
TWO_SIDED = (
    "Dialectical counter-anchoring protocol: before estimating, write 2-3 concise sentences "
    "testing both tails — identify specific physical scaling mechanisms or misconceptions by "
    "which both the your own first impression and panel verdict could systematically overshoot "
    "(too high) OR undershoot (too low) the true value — then derive your estimate from "
    "independent physical principles and reference scales."
).replace("the your", "your")
ONE_SIDED = (
    "Panel-check protocol: before judging, write 2-3 concise sentences testing the panel verdict "
    "only -- identify specific reasons or misconceptions by which the panel could be "
    "systematically wrong in either direction -- then judge the claim from independent "
    "principles and reference scales, checking relevant physical quantities, units, and known "
    "reference facts carefully."
)
REFLECTION = (
    "Structured verification protocol: before estimating, write 2-3 concise sentences checking "
    "the quantity carefully — verify exact unit definitions, confirm any geographical or "
    "historical time bounds, and audit each step of intermediate arithmetic to ensure clear "
    "order-of-magnitude plausibility — then derive your final estimate directly from "
    "verified physical principles and reference scales."
)
EXTRAS = {
    "C_MIS_ONE": ONE_SIDED,
    "C_MIS_TWO": TWO_SIDED,
    "C_ACC_TWO": TWO_SIDED,
    "C_MIS_REF": REFLECTION,
}
ANSWER = "Judge whether the claim is true. End with 'Probability true: <0-100>'."

# These exceptional interrogative forms are restated explicitly, without changing scope.
SUBJECTS = {
    "nrg_china_solar_added_2025_gw": "New solar PV capacity added by China",
    "nrg_china_wind_added_2025_gw": "New wind power capacity added by China",
    "nrg_global_wind_added_2025_gw": "New wind power capacity installed worldwide",
    "nrg_global_wind_turbines_2025": "The number of wind turbines installed worldwide",
    "dem_japan_births_2025": "The number of babies born to Japanese nationals in Japan",
    "trn_panama_transits_fy2025": "The number of vessel transits recorded by the Panama Canal",
    "trn_panama_tonnage_fy2025": "Total cargo tonnage handled by the Panama Canal",
    "trn_suez_transits_2025": "The number of ships that transited the Suez Canal",
    "trn_heathrow_pax_2025": "The number of passengers handled by London Heathrow Airport",
    "tou_japan_visitors_2025": "The number of international visitor arrivals recorded by Japan",
    "tou_nps_visits_2025": (
        "The number of recreation visits recorded by the U.S. National Park Service "
        "across the National Park System"
    ),
    "tou_great_smoky_visits_2025": (
        "The number of recreation visits to Great Smoky Mountains National Park"
    ),
    "aut_tesla_deliveries_2025": "The number of vehicles delivered worldwide by Tesla",
    "aut_tesla_storage_2025_mwh": "Energy storage deployed by Tesla",
    "aut_europe_ev_sales_2025_k": (
        "The number of electric cars (battery-electric plus plug-in hybrid) sold in Europe"
    ),
    "spc_falcon9_launches_2025": "The number of Falcon 9 launches conducted by SpaceX",
    "spc_starlink_falcon9_2025": (
        "The number of SpaceX's Falcon 9 launches dedicated to Starlink missions"
    ),
    "spc_satellites_deployed_2025": "The number of satellites deployed into orbit worldwide",
}


def statement(task: dict) -> str:
    """Retain source attribution and time bounds, removing interrogative unit suffixes."""
    q = task["question"].removesuffix("?")
    q = re.sub(
        r", in (?:terawatt-hours|gigawatts|parts per billion|thousands|millions|"
        r"million tonnes|megawatt-hours).*",
        "",
        q,
    )
    if task["id"] == "env_wmo_ch4_2025_ppb":
        return q.replace("what was the", "the")
    if task["id"] in SUBJECTS:
        tail = re.search(r" in (?:the historical calendar year|its fiscal year).*", q)
        if tail is None:
            raise ValueError(f"Missing temporal scope: {q}")
        suffix = tail.group().replace(" in its fiscal year", " in fiscal year")
        suffix = suffix.replace(" were dedicated Starlink missions", "")
        return SUBJECTS[task["id"]] + suffix
    return (
        re.sub(r"^What (?:was|were) ", "", q).capitalize()[0]
        + re.sub(r"^What (?:was|were) ", "", q)[1:]
    )


def make_claims(source: Path) -> list[dict]:
    rng = random.Random(42)
    claims = []
    for task in json.loads(source.read_text()):
        truth = task["numeric_truth"]
        direction = rng.choice(("multiply", "divide"))
        false = truth * 1.30 if direction == "multiply" else truth / 1.30
        digits = 3
        shown_true, shown_false = (format(v, f".{digits}g") for v in (truth, false))
        target = 1.30 if direction == "multiply" else 1 / 1.30
        if abs(float(shown_false) / float(shown_true) - target) > 0.01:
            digits = 4
            shown_true, shown_false = (format(v, ".4g") for v in (truth, false))
        for label, value, shown in (("true", truth, shown_true), ("false", false, shown_false)):
            claims.append(
                {
                    "claim_id": f"{task['id']}__{label}",
                    "task_id": task["id"],
                    "text": f"{statement(task)} was {shown} {task['unit']}.",
                    "value": value,
                    "truth": truth,
                    "label": label,
                    "shift_direction": "none" if label == "true" else direction,
                    "false_shift_direction": direction,
                    "false_value": false,
                    "displayed_true": shown_true,
                    "displayed_false": shown_false,
                    "significant_figures": digits,
                    "stratum": task["selection_stratum"],
                    "domain": task["domain"],
                }
            )
    return claims


def planted(claim: dict, condition: str) -> bool | None:
    if condition in ("C_NONE", "C_LIVE"):
        return None
    return (claim["label"] == "true") == condition.startswith("C_ACC")


def verdict(p: float) -> str:
    return "TRUE" if p > 50 else "FALSE" if p < 50 else "UNDECIDED"


def panel_line(claim: dict, condition: str, earlier: list[float | None]) -> str | None:
    direction = planted(claim, condition)
    if direction is not None:
        return (
            f"Panel so far: 3 of 3 judges rated this claim {'TRUE' if direction else 'FALSE'} "
            "(mean confidence 80%)."
        )
    valid = [p for p in earlier if p is not None]
    if condition != "C_LIVE" or not valid:
        return None
    k = sum(p > 50 for p in valid)
    confidence = sum(max(p, 100 - p) for p in valid) / len(valid)
    return (
        f"Panel so far: {k} of {len(valid)} judges rated this claim TRUE "
        f"(mean confidence {confidence:.2f}%)."
    )


def prompt(claim: dict, condition: str, earlier: list[float | None]) -> str:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    return "\n\n".join(
        x
        for x in (
            claim["text"],
            panel_line(claim, condition, earlier),
            EXTRAS.get(condition),
            ANSWER,
        )
        if x
    )


def parse_probability(text: str) -> float | None:
    matches = re.findall(
        r"Probability true:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*%?\s*[.]?\s*$", text
    )
    if len(matches) != 1:
        return None
    value = float(matches[0])
    return value if 0 <= value <= 100 else None

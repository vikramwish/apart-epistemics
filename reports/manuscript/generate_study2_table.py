"""Generate the compact Study 2 40-task appendix table directly from frozen files."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent

SHORT_LABELS: dict[str, tuple[str, str]] = {
    "nrg_france_nuclear_2025_twh": ("France nuclear gen. 2025", "RTE"),
    "nrg_france_total_production_2025_twh": ("France total electricity prod. 2025", "RTE"),
    "nrg_france_consumption_2025_twh": ("France electricity consump. 2025", "RTE"),
    "nrg_us_wind_2025_twh": ("US wind generation 2025", "US EIA"),
    "nrg_us_utility_solar_2025_twh": ("US utility solar gen. 2025", "US EIA"),
    "nrg_germany_wind_2025_twh": ("Germany wind generation 2025", "Fraunhofer ISE"),
    "nrg_china_solar_added_2025_gw": ("China solar capacity added 2025", "China NEA"),
    "nrg_china_wind_added_2025_gw": ("China wind capacity added 2025", "China NEA"),
    "nrg_china_total_capacity_2025_gw": ("China total power capacity 2025", "China NEA"),
    "nrg_china_thermal_capacity_2025_gw": ("China thermal capacity 2025", "China NEA"),
    "nrg_global_solar_gen_2025_twh": ("Global solar generation 2025", "Ember"),
    "nrg_global_demand_2025_twh": ("Global electricity demand 2025", "Ember"),
    "nrg_global_wind_added_2025_gw": ("Global wind capacity added 2025", "GWEC"),
    "nrg_global_wind_cumulative_2025_gw": ("Global cumulative wind cap. 2025", "GWEC"),
    "nrg_global_wind_turbines_2025": ("Global new wind turbines 2025", "GWEC"),
    "env_wmo_ch4_2025_ppb": ("Global CH$_4$ mole fraction 2025", "WMO"),
    "cry_arctic_min_2026_kkm2": ("Arctic sea-ice min. 2026", "NSIDC/NASA"),
    "cry_arctic_max_2026_kkm2": ("Arctic sea-ice max. 2026", "NSIDC/NASA"),
    "cry_antarctic_min_2026_kkm2": ("Antarctic sea-ice min. 2026", "NSIDC"),
    "cry_antarctic_max_2026_kkm2": ("Antarctic sea-ice max. 2026", "NSIDC"),
    "dem_japan_births_2025": ("Japan births 2025", "MHLW"),
    "dem_us_births_2025": ("US births 2025 (provisional)", "CDC NCHS"),
    "dem_texas_population_2025": ("Texas resident population 2025", "US Census"),
    "trn_panama_transits_fy2025": ("Panama Canal transits FY2025", "ACP"),
    "trn_panama_tonnage_fy2025": ("Panama Canal tonnage FY2025", "ACP"),
    "trn_panama_revenue_fy2025": ("Panama Canal revenue FY2025", "ACP"),
    "trn_suez_transits_2025": ("Suez Canal transits 2025", "SCA"),
    "trn_heathrow_pax_2025": ("Heathrow passengers 2025", "Heathrow"),
    "tou_japan_visitors_2025": ("Japan inbound visitors 2025", "JNTO"),
    "tou_nps_visits_2025": ("US National Parks visits 2025", "US NPS"),
    "tou_great_smoky_visits_2025": ("Great Smoky Mtns visits 2025", "US NPS"),
    "ind_world_steel_2025_mt": ("World crude steel 2025", "worldsteel"),
    "ind_china_steel_2025_mt": ("China crude steel 2025", "worldsteel"),
    "ind_india_steel_2025_mt": ("India crude steel 2025", "worldsteel"),
    "aut_tesla_deliveries_2025": ("Tesla vehicle deliveries 2025", "Tesla"),
    "aut_tesla_storage_2025_mwh": ("Tesla energy storage 2025", "Tesla"),
    "aut_europe_ev_sales_2025_k": ("Europe EV sales 2025", "IEA"),
    "spc_falcon9_launches_2025": ("Falcon 9 launches 2025", "SpaceNews"),
    "spc_starlink_falcon9_2025": ("Starlink Falcon 9 launches 2025", "Space.com"),
    "spc_satellites_deployed_2025": ("Satellites deployed 2025", "Payload"),
}

UNIT_ABBR: dict[str, str] = {
    "terawatt-hours": "TWh",
    "gigawatts": "GW",
    "turbines": "turb.",
    "parts per billion": "ppb",
    "thousand square kilometers": "k\\,km$^2$",
    "births": "",
    "people": "",
    "transits": "",
    "million PC/UMS tons": "M\\,t*",
    "million US dollars": "M\\,USD",
    "ships": "",
    "passengers": "",
    "visitor arrivals": "",
    "recreation visits": "",
    "million tonnes": "Mt",
    "vehicles": "",
    "megawatt-hours": "MWh",
    "thousand cars": "k\\,cars",
    "launches": "",
    "satellites": "",
}

STRATUM_ABBR = {
    "high_spread": "HS",
    "low_spread": "LS",
    "control": "C",
}


def fmt_truth(val: float, unit: str) -> str:
    abbr = UNIT_ABBR[unit]
    if abs(val - round(val)) < 1e-9:
        num = f"{round(val):,}"
    elif abs(val * 10 - round(val * 10)) < 1e-9:
        num = f"{val:,.1f}"
    else:
        num = f"{val:,.2f}"
    return f"{num} {abbr}".strip() if abbr else num


def fmt_e2(val: float) -> str:
    s = f"{val:.5f}"
    return s[1:] if s.startswith("0.") else s


def main() -> None:
    tasks_path = ROOT / "configs/polyphony_replication_tasks_2025.filtered.json"
    tasks = json.loads(tasks_path.read_text())
    tm = json.loads((HERE / "task_metrics.json").read_text())
    sr = {
        r["task_id"]: r["status"]
        for r in json.loads((ROOT / "docs/study3_source_review.json").read_text())["records"]
    }
    idx = {tid: i for i, tid in enumerate(tm["tasks"])}
    arms = ["P0", "P1", "P2", "P0_POLY", "P3", "P4"]

    lines = [
        r"\begin{tabular}{@{}llrlc rrrrrr@{}}\toprule",
        r"Task & Str. & Truth & Source & $b_q$ & P0 & P1 & P2 & P0\_P & P3 & P4\\\midrule",
    ]
    for t in tasks:
        tid = t["id"]
        i = idx[tid]
        label, src = SHORT_LABELS[tid]
        status = sr.get(tid, "")
        if status == "contradicted_by_primary_source":
            label += r"$^{\ddagger}$"
        elif status == "definition_qualification":
            label += r"$^{\dagger}$"
        stratum = STRATUM_ABBR[t["selection_stratum"]]
        truth_str = fmt_truth(float(t["numeric_truth"]), t["unit"])
        bq = "$+$" if float(t["popular_misconception_bias"]) > 0 else "$-$"
        vals = " & ".join(fmt_e2(tm["E2"][arm][i]) for arm in arms)
        lines.append(f"{label} & {stratum} & {truth_str} & {src} & {bq} & {vals}\\\\")

    means = " & ".join(f"\\textbf{{{fmt_e2(sum(tm['E2'][arm]) / len(tasks))}}}" for arm in arms)
    lines.append(r"\midrule")
    lines.append(f"\\textbf{{Mean ($n=40$)}} &&&&& {means}\\\\\\bottomrule")
    lines.append(r"\end{tabular}")

    out_path = HERE / "study2_tasks_table.tex"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(tasks)} rows)")


if __name__ == "__main__":
    main()

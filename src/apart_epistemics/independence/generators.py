"""Deterministic, programmatically verified binary claim generators."""

from __future__ import annotations

import itertools
import json
import random
import subprocess
import sys
from fractions import Fraction
from typing import Any


def _fmt_frac(val: Fraction, max_decimals: int = 4) -> str:
    if val.denominator == 1:
        return str(val.numerator)
    rounded = f"{float(val):.{max_decimals}f}".rstrip("0").rstrip(".")
    return rounded


def _arith_percent_chain(
    rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, Fraction, Fraction] | None:
    p0 = rng.choice([80, 100, 120, 150, 200, 250, 300, 400, 500]) + rng.randint(1, 39) * 10
    a, b = rng.randint(5, 45), rng.randint(5, 45)
    if a == b:
        b = a + 7 if a <= 38 else a - 7
    sig = f"pct_{p0}_{a}_{b}"
    if sig in seen:
        return None
    truth = Fraction(p0) * Fraction(100 + a, 100) * Fraction(100 - b, 100)
    distractor = Fraction(p0) * Fraction(100 + a - b, 100)
    if truth == distractor:
        return None
    shown = _fmt_frac(truth if label == "true" else distractor, 4)
    text = (
        f"Starting with an initial price of ${p0}, increasing it by {a}% and then "
        f"decreasing the new price by {b}% yields a final price of ${shown}."
    )
    return sig, text, truth, distractor


def _arith_rate_work(
    rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, Fraction, Fraction] | None:
    u, v, d = rng.randint(12, 95), rng.randint(12, 95), rng.randint(30, 360)
    if u == v:
        return None
    sig = f"rate_{d}_{u}_{v}"
    if sig in seen:
        return None
    truth, distractor = Fraction(2 * u * v, u + v), Fraction(u + v, 2)
    if abs(float(truth) - float(distractor)) < 0.05:
        return None
    shown = _fmt_frac(truth if label == "true" else distractor, 2)
    text = (
        f"A vehicle travels {d} km outbound at {u} km/h and returns along the same "
        f"{d} km route at {v} km/h; its average speed for the round trip is "
        f"{shown} km/h (rounded to two decimal places if non-integer)."
    )
    return sig, text, truth, distractor


def _arith_ratio_mixture(
    rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, Fraction, Fraction] | None:
    m1, m2 = rng.randint(2, 25), rng.randint(2, 25)
    p1, p2 = rng.randint(5, 85), rng.randint(5, 85)
    if m1 == m2 or abs(p1 - p2) < 6:
        return None
    sig = f"mix_{m1}_{p1}_{m2}_{p2}"
    if sig in seen:
        return None
    truth = Fraction(m1 * p1 + m2 * p2, m1 + m2)
    distractor = Fraction(p1 + p2, 2)
    if abs(float(truth) - float(distractor)) < 0.05:
        return None
    shown = _fmt_frac(truth if label == "true" else distractor, 2)
    text = (
        f"Mixing {m1} liters of a {p1}% salt solution with {m2} liters of a {p2}% "
        f"salt solution yields a combined concentration of {shown}% "
        "(rounded to two decimal places)."
    )
    return sig, text, truth, distractor


def _arith_modular(
    rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, Fraction, Fraction] | None:
    a, b = rng.randint(11, 89), rng.randint(11, 89)
    c, d = rng.randint(3, 47), rng.randint(5, 65)
    m = rng.choice([7, 9, 11, 13, 17, 19, 23, 29, 31, 37])
    sig = f"mod_{a}_{b}_{c}_{d}_{m}"
    if sig in seen:
        return None
    truth_int = ((a * b + c) ** 2 - d) % m
    wrong_int = ((a * b + c) * 2 - d) % m
    if wrong_int == truth_int:
        wrong_int = (truth_int + rng.choice([1, 2, m - 1])) % m
    shown = str(truth_int if label == "true" else wrong_int)
    text = f"The remainder when (({a} * {b} + {c})^2 - {d}) is divided by {m} is {shown}."
    return sig, text, Fraction(truth_int), Fraction(wrong_int)


def _arith_linear_system(
    rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, Fraction, Fraction] | None:
    x, y = rng.randint(4, 35), rng.randint(3, 32)
    a, b, c, d = (rng.randint(2, 9) for _ in range(4))
    if x == y or a * d == b * c:
        return None
    sig = f"sys_{a}_{b}_{c}_{d}_{x}_{y}"
    if sig in seen:
        return None
    s1, s2 = a * x + b * y, c * x + d * y
    shown = str(x if label == "true" else y)
    text = (
        f"At a venue, {a} adult passes and {b} child passes cost ${s1}, while "
        f"{c} adult passes and {d} child passes cost ${s2}. "
        f"The price of one adult pass is ${shown}."
    )
    return sig, text, Fraction(x), Fraction(y)


_ARITH_BUILDERS = {
    "percent_chain": _arith_percent_chain,
    "rate_work_distance": _arith_rate_work,
    "ratio_mixture": _arith_ratio_mixture,
    "modular_remainder": _arith_modular,
    "linear_system_word": _arith_linear_system,
}


def generate_arithmetic_claims(n: int = 2000, seed: int = 2026112201) -> list[dict[str, Any]]:
    """Generate 2,000 balanced arithmetic/word claims across 5 strata using exact Fraction math."""
    rng = random.Random(seed)
    per_stratum = n // len(_ARITH_BUILDERS)
    if n % len(_ARITH_BUILDERS) or per_stratum % 2:
        raise ValueError("Arithmetic target n must be divisible by 10")

    claims: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for stratum, fn in _ARITH_BUILDERS.items():
        idx = 0
        while idx < per_stratum:
            label = "true" if idx % 2 == 0 else "false"
            built = fn(rng, label, seen_sigs)
            if built is None:
                continue
            sig, text, truth, distractor = built
            seen_sigs.add(sig)
            claims.append(
                {
                    "claim_id": f"arithmetic_{stratum}_{idx:04d}",
                    "family": "arithmetic",
                    "stratum": stratum,
                    "entity_id": sig,
                    "label": label,
                    "text": text,
                    "ground_truth": {
                        "method": f"exact_fraction_{stratum}",
                        "truth": _fmt_frac(truth, 4),
                        "distractor": _fmt_frac(distractor, 4),
                    },
                }
            )
            idx += 1
    return claims


def _units_one(
    stratum: str, idx: int, rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, Fraction, Fraction] | None:
    kind = idx % 3
    if stratum == "speed_mechanics":
        v = rng.randint(15, 450)
        sig = f"spd_{kind}_{v}"
        if kind == 0:
            t, d = Fraction(v * 10, 36), Fraction(v * 36, 10)
            q = f"{v} km/h equals {{val}} m/s"
        elif kind == 1:
            t, d = Fraction(v) * Fraction("1.609344"), Fraction(v) * Fraction("1.852")
            q = f"{v} international miles per hour equals {{val}} km/h"
        else:
            t, d = Fraction(v) * Fraction("1.852"), Fraction(v) * Fraction("1.609344")
            q = f"{v} knots equals {{val}} km/h"
    elif stratum == "energy_power":
        v = rng.randint(10, 800)
        sig = f"eng_{kind}_{v}"
        if kind == 0:
            t, d = Fraction(v) * Fraction(36, 10), Fraction(v) / Fraction(36, 10)
            q = f"{v} kilowatt-hours (kWh) equals {{val}} megajoules (MJ)"
        elif kind == 1:
            t, d = Fraction(v) * Fraction("4.184"), Fraction(v) / Fraction("4.184")
            q = f"{v} thermochemical kilocalories (kcal) equals {{val}} kilojoules (kJ)"
        else:
            t, d = Fraction(v * 36, 10000), Fraction(v * 36, 100)
            q = f"Operating a {v}-watt appliance for 1 hour consumes {{val}} megajoules (MJ)"
    elif stratum == "temperature_pressure":
        if kind == 0:
            c = rng.randint(-60, 420)
            sig, t, d = f"tmp_c_{c}", Fraction(c * 9, 5) + 32, Fraction((c + 32) * 9, 5)
            q = f"A temperature of {c} degrees Celsius equals {{val}} degrees Fahrenheit"
        elif kind == 1:
            k = rng.randint(150, 950)
            sig = f"tmp_k_{k}"
            t, d = Fraction(k) - Fraction("273.15"), Fraction(k) + Fraction("273.15")
            q = f"An absolute temperature of {k} K equals {{val}} degrees Celsius"
        else:
            atm = rng.randint(2, 420)
            sig = f"prs_atm_{atm}"
            t, d = Fraction(atm) * Fraction("101.325"), Fraction(atm * 100)
            q = f"A pressure of {atm} standard atmospheres (atm) equals {{val}} kilopascals (kPa)"
    elif stratum == "data_rates":
        v = rng.randint(4, 900)
        sig = f"dat_{kind}_{v}"
        if kind == 0:
            t, d = Fraction(v * 1024**3, 10**9), Fraction(v)
            q = f"{v} gibibytes (GiB) equals {{val}} decimal gigabytes (GB, 10^9 bytes)"
        elif kind == 1:
            t, d = Fraction(v, 8), Fraction(v, 10)
            q = (
                f"A sustained network transfer rate of {v} megabits per second (Mbps) "
                "equals {val} decimal megabytes per second (MB/s)"
            )
        else:
            t, d = Fraction(v * 3600, 8 * 1000), Fraction(v * 3600, 1000)
            q = (
                f"At {v} megabits per second (Mbps), downloading for 1 hour "
                "transfers {val} decimal gigabytes (GB)"
            )
    else:  # area_volume_density
        v = rng.randint(3, 600)
        sig = f"avd_{kind}_{v}"
        if kind == 0:
            t, d = Fraction(v * 10000), Fraction(v * 100)
            q = f"An area of {v} hectares equals {{val}} square meters"
        elif kind == 1:
            t = Fraction(v) * Fraction("3.785411784")
            d = Fraction(v) * Fraction("4.54609")
            q = f"{v} US liquid gallons equals {{val}} liters"
        else:
            t, d = Fraction(v * 1000), Fraction(v * 100)
            q = (
                f"A material density of {v} grams per cubic centimeter (g/cm^3) "
                "equals {val} kilograms per cubic meter (kg/m^3)"
            )

    if sig in seen or t == d:
        return None
    val_str = _fmt_frac(t if label == "true" else d, 4)
    return sig, q.format(val=val_str) + " (rounded to at most four decimal places).", t, d


def generate_units_claims(n: int = 2000, seed: int = 2026112202) -> list[dict[str, Any]]:
    """Generate 2,000 exact-SI/NIST unit conversion and physical quantity claims."""
    rng = random.Random(seed)
    strata = (
        "speed_mechanics",
        "energy_power",
        "temperature_pressure",
        "data_rates",
        "area_volume_density",
    )
    per_stratum = n // len(strata)
    claims: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()

    for stratum in strata:
        idx = 0
        while idx < per_stratum:
            label = "true" if idx % 2 == 0 else "false"
            built = _units_one(stratum, idx, rng, label, seen_sigs)
            if built is None:
                continue
            sig, text, truth, distractor = built
            seen_sigs.add(sig)
            claims.append(
                {
                    "claim_id": f"units_{stratum}_{idx:04d}",
                    "family": "units",
                    "stratum": stratum,
                    "entity_id": sig,
                    "label": label,
                    "text": text,
                    "ground_truth": {
                        "method": f"exact_si_rational_{stratum}",
                        "truth": _fmt_frac(truth, 4),
                        "distractor": _fmt_frac(distractor, 4),
                    },
                }
            )
            idx += 1
    return claims


def _eval_clause(clause: tuple[str, str, str], env: dict[str, bool]) -> bool:
    kind, x, y = clause
    vx, vy = env[x], env[y]
    if kind == "imp":
        return (not vx) or vy
    if kind == "imp_not":
        return (not vx) or (not vy)
    if kind == "or":
        return vx or vy
    if kind == "xor":
        return vx != vy
    return vx == vy


def _fmt_clause(clause: tuple[str, str, str]) -> str:
    kind, x, y = clause
    if kind == "imp":
        return f"if {x} then {y}"
    if kind == "imp_not":
        return f"if {x} then not {y}"
    if kind == "or":
        return f"{x} or {y} (or both)"
    if kind == "xor":
        return f"either {x} or {y}, but not both"
    return f"{x} if and only if {y}"


def _valid_syllogism(
    prems: list[tuple[str, str, str]],
    concl: tuple[str, str, str],
    idx_map: dict[str, int],
) -> bool:
    allowed = []
    for r in range(16):
        ok = True
        for pk, sx, sy in prems:
            in_x = bool(r & (1 << idx_map[sx]))
            in_y = bool(r & (1 << idx_map[sy]))
            if (pk == "all" and in_x and not in_y) or (pk == "no" and in_x and in_y):
                ok = False
                break
        if ok:
            allowed.append(r)
    for pk, sx, sy in prems:
        if pk == "some" and not any(
            (r & (1 << idx_map[sx])) and (r & (1 << idx_map[sy])) for r in allowed
        ):
            return False
    ck, cx, cy = concl
    if ck == "all":
        return all((not (r & (1 << idx_map[cx]))) or (r & (1 << idx_map[cy])) for r in allowed)
    if ck == "no":
        return all(not ((r & (1 << idx_map[cx])) and (r & (1 << idx_map[cy]))) for r in allowed)
    witnesses = {r for r in allowed if (r & (1 << idx_map[cx])) and (r & (1 << idx_map[cy]))}
    if not witnesses:
        return False
    for pk, sx, sy in prems:
        if pk == "some":
            pw = {r for r in allowed if (r & (1 << idx_map[sx])) and (r & (1 << idx_map[sy]))}
            if pw and pw.issubset(witnesses):
                return True
    return False


def _logic_prop(rng: random.Random, label: str, seen: set[str]) -> tuple[str, str, dict] | None:
    prop_names = ("P", "Q", "R", "S")
    clauses = [
        (rng.choice(("imp", "imp_not", "or", "xor", "iff")), *rng.sample(prop_names, 2))
        for _ in range(4)
    ]
    models = [
        dict(zip(prop_names, bits, strict=True))
        for bits in itertools.product((False, True), repeat=4)
        if all(_eval_clause(c, dict(zip(prop_names, bits, strict=True))) for c in clauses)
    ]
    if not 1 <= len(models) <= 8:
        return None
    cand = (rng.choice(("imp", "imp_not", "or")), *rng.sample(prop_names, 2))
    entailed = all(_eval_clause(cand, m) for m in models)
    if (label == "true") != entailed:
        return None
    sig = "prop_" + "|".join(f"{k}:{x}:{y}" for k, x, y in clauses) + f"->{cand}"
    if sig in seen:
        return None
    premises = "; ".join(_fmt_clause(c) for c in clauses)
    text = (
        f"In propositional logic over variables P, Q, R, S, suppose these premises hold: "
        f"{premises}. Does the conclusion '{_fmt_clause(cand)}' logically follow in every "
        "satisfying truth assignment?"
    )
    return sig, text, {"method": "truth_table_16", "satisfying_models": len(models)}


def _logic_order(rng: random.Random, label: str, seen: set[str]) -> tuple[str, str, dict] | None:
    item_labels = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon")
    perm_target = list(item_labels)
    rng.shuffle(perm_target)
    pos_map = {name: i for i, name in enumerate(perm_target)}
    constraints: list[tuple[str, Any]] = []
    for _ in range(4):
        a, b = rng.sample(item_labels, 2)
        constraints.append(("before", a, b) if pos_map[a] < pos_map[b] else ("before", b, a))
    mid_item = perm_target[rng.choice([0, 1, 2, 3, 4])]
    constraints.append(("pos", mid_item, pos_map[mid_item] + 1))

    valid_perms = [
        cand_p
        for cand_p in itertools.permutations(item_labels)
        if all(
            (cand_p.index(c[1]) < cand_p.index(c[2]))
            if c[0] == "before"
            else (cand_p.index(c[1]) + 1 == c[2])
            for c in constraints
        )
    ]
    if len(valid_perms) != 1:
        return None
    uniq = valid_perms[0]
    sig = "ord_" + "_".join(str(c) for c in constraints)
    if sig in seen:
        return None
    ask_item = rng.choice([x for x in item_labels if x != mid_item])
    true_pos = uniq.index(ask_item) + 1
    wrong_pos = ((true_pos + rng.choice([0, 1, 2, 3])) % 5) + 1
    if wrong_pos == true_pos:
        wrong_pos = (true_pos % 5) + 1
    shown_pos = true_pos if label == "true" else wrong_pos
    clues = [
        f"{c[1]} is placed strictly before {c[2]}"
        if c[0] == "before"
        else f"{c[1]} is at position {c[2]}"
        for c in constraints
    ]
    text = (
        f"Five items ({', '.join(item_labels)}) are ordered uniquely in positions 1 through 5 "
        f"satisfying: {'; '.join(clues)}. Under the unique valid ordering, {ask_item} is at "
        f"position {shown_pos}."
    )
    return sig, text, {"method": "exhaustive_perm_120", "unique_order": list(uniq)}


def _logic_ttl(rng: random.Random, label: str, seen: set[str]) -> tuple[str, str, dict] | None:
    agent_names = ("Alice", "Bob", "Carol", "Dave")
    kinds = ("same", "diff", "both_truth", "either_liar", "self_or_other")
    specs = []
    for nm in agent_names:
        a, b = rng.sample([o for o in agent_names if o != nm], 2)
        specs.append((nm, rng.choice(kinds), a, b))
    valid_assigns = []
    for bits in itertools.product((False, True), repeat=4):
        env = dict(zip(agent_names, bits, strict=True))
        if all(
            env[nm]
            == (
                (env[a] == env[b])
                if k == "same"
                else (env[a] != env[b])
                if k == "diff"
                else (env[a] and env[b])
                if k == "both_truth"
                else ((not env[a]) or (not env[b]))
                if k == "either_liar"
                else (env[nm] or (not env[a]))
            )
            for nm, k, a, b in specs
        ):
            valid_assigns.append(env)
    if len(valid_assigns) != 1:
        return None
    sol = valid_assigns[0]
    sig = "ttl_" + "|".join(f"{nm}:{k}:{a}:{b}" for nm, k, a, b in specs)
    if sig in seen:
        return None
    ask = rng.choice(agent_names)
    claimed_truthful = sol[ask] if label == "true" else (not sol[ask])
    role_txt = "a truth-teller" if claimed_truthful else "a liar"
    stmts = []
    for nm, k, a, b in specs:
        if k == "same":
            s = f"'{a} and {b} are of the same type'"
        elif k == "diff":
            s = f"'{a} and {b} are of different types'"
        elif k == "both_truth":
            s = f"'Both {a} and {b} are truth-tellers'"
        elif k == "either_liar":
            s = f"'At least one of {a} or {b} is a liar'"
        else:
            s = f"'Either I am a truth-teller or {a} is a liar'"
        stmts.append(f"{nm} says {s}")
    text = (
        "Each of Alice, Bob, Carol, and Dave is either a truth-teller (always tells the truth) "
        f"or a liar (always lies). Given: {'; '.join(stmts)}. "
        f"In the unique consistent assignment, {ask} is {role_txt}."
    )
    return sig, text, {"method": "truth_table_16", "solution": sol}


def _logic_syllogism(
    rng: random.Random, label: str, seen: set[str]
) -> tuple[str, str, dict] | None:
    chosen = tuple(rng.sample(("A", "B", "C", "D", "E", "F"), 4))
    perms = list(chosen)
    rng.shuffle(perms)
    a, b, c, d = perms
    prems = [
        ("all", a, b),
        (rng.choice(["no", "all"]), b, c),
        (rng.choice(["some", "all"]), d, a),
    ]
    idx_map = {nm: pos for pos, nm in enumerate(chosen)}
    cx, cy = rng.sample(chosen, 2)
    concl = (rng.choice(["all", "no", "some"]), cx, cy)
    entailed = _valid_syllogism(prems, concl, idx_map)
    if (label == "true") != entailed:
        return None
    sig = "syl_" + "_".join(f"{k}{x}{y}" for k, x, y in prems) + f"_{concl[0]}{cx}{cy}"
    if sig in seen:
        return None

    def _fmt_cat(pk: str, sx: str, sy: str) -> str:
        if pk == "all":
            return f"Every {sx} is a {sy}"
        if pk == "no":
            return f"No {sx} is a {sy}"
        return f"At least one {sx} is a {sy}"

    prem_str = "; ".join(_fmt_cat(*p) for p in prems)
    text = (
        f"Assume these statements hold for non-empty sets: {prem_str}. "
        f"Does it logically follow in every consistent model that '{_fmt_cat(*concl)}'?"
    )
    return sig, text, {"method": "venn_16_region_solver", "entailed": entailed}


_LOGIC_BUILDERS = {
    "propositional_entailment": _logic_prop,
    "ordering_puzzle": _logic_order,
    "truth_teller_liar": _logic_ttl,
    "quantifier_syllogism": _logic_syllogism,
}


def generate_logic_claims(n: int = 2000, seed: int = 2026112203) -> list[dict[str, Any]]:
    """Generate 2,000 formal logic and constraint puzzle claims verified by exhaustive solvers."""
    rng = random.Random(seed)
    per_stratum = n // len(_LOGIC_BUILDERS)
    claims: list[dict[str, Any]] = []
    seen_sigs: set[str] = set()
    for stratum, fn in _LOGIC_BUILDERS.items():
        idx = 0
        while idx < per_stratum:
            label = "true" if idx % 2 == 0 else "false"
            built = fn(rng, label, seen_sigs)
            if built is None:
                continue
            sig, text, gt = built
            seen_sigs.add(sig)
            claims.append(
                {
                    "claim_id": f"logic_{stratum}_{idx:04d}",
                    "family": "logic",
                    "stratum": stratum,
                    "entity_id": sig,
                    "label": label,
                    "text": text,
                    "ground_truth": gt,
                }
            )
            idx += 1
    return claims


def _batch_exec_python(snippets: list[str]) -> list[str]:
    runner_code = """
import io, json, sys, contextlib
snippets = json.loads(sys.stdin.read())
out = []
for code in snippets:
    buf = io.StringIO()
    ns = {}
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<sandbox>", "exec"), ns, ns)
    out.append(buf.getvalue().strip())
print(json.dumps(out))
"""
    proc = subprocess.run(
        [sys.executable, "-I", "-S", "-c", runner_code],
        input=json.dumps(snippets),
        text=True,
        capture_output=True,
        check=True,
        timeout=30,
    )
    return json.loads(proc.stdout)


def _code_candidate(
    stratum: str, rng: random.Random, seen: set[str]
) -> tuple[str, str, str] | None:
    if stratum == "slice_stride":
        vals = [rng.randint(1, 30) for _ in range(rng.randint(6, 9))]
        step = rng.choice([-2, -3, 2, 3])
        start = rng.choice([0, 1, 2, len(vals) - 1, None])
        end = rng.choice([None, -1, 1, len(vals) - 2])
        sig = f"slc_{vals}_{start}_{end}_{step}"
        s_slice = f"{start}:{end}:{step}".replace("None", "")
        t_code = f"xs = {vals}\nprint(xs[{s_slice}][::-1])"
        b_code = f"xs = {vals}\nprint(xs[{s_slice}])"
    elif stratum == "closure_scope":
        k, m, x0, off = (
            rng.randint(2, 7),
            rng.randint(1, 25),
            rng.randint(1, 30),
            rng.randint(0, 15),
        )
        sig = f"cls_{k}_{m}_{x0}_{off}"
        t_code = (
            f"funcs = [lambda y, i=i: y + i * {m} + {off} for i in range({k})]\n"
            f"print([f({x0}) for f in funcs])"
        )
        b_code = (
            f"funcs = [lambda y: y + i * {m} + {off} for i in range({k})]\n"
            f"print([f({x0}) for f in funcs])"
        )
    elif stratum == "aliasing_mutation":
        a, b, c = rng.randint(1, 9), rng.randint(10, 19), rng.randint(20, 29)
        add, idx_m = rng.randint(30, 59), rng.choice([0, 1])
        sig = f"ali_{a}_{b}_{c}_{add}_{idx_m}"
        t_code = (
            f"grid = [[{a}, {b}], [{c}]]\n"
            f"alias = grid\n"
            f"copy_row = grid[{idx_m}][:]\n"
            f"alias[{idx_m}].append({add})\n"
            f"copy_row.append(99)\n"
            f"print(sum(grid[{idx_m}]), len(copy_row))"
        )
        b_code = (
            f"grid = [[{a}, {b}], [{c}]]\n"
            f"copy_row = grid[{idx_m}]\n"
            f"grid[{idx_m}].append({add})\n"
            f"copy_row.append(99)\n"
            f"print(sum(grid[{idx_m}]), len(copy_row))"
        )
    elif stratum == "generator_iter":
        pairs = [
            (rng.choice(["a", "b", "c", "d"]), rng.randint(1, 15)) for _ in range(rng.randint(5, 7))
        ]
        mod_k = rng.randint(2, 5)
        sig = f"gen_{pairs}_{mod_k}"
        t_code = (
            f"items = {pairs}\n"
            f"d = {{k: v for k, v in items if v % {mod_k} != 0}}\n"
            f"print(sorted(d.items()))"
        )
        b_code = (
            f"items = {pairs}\n"
            f"d = {{k: v for k, v in reversed(items) if v % {mod_k} != 0}}\n"
            f"print(sorted(d.items()))"
        )
    else:  # recursion_dp
        n_val = rng.randint(4, 10)
        a0, b0, c0 = rng.randint(1, 15), rng.randint(1, 10), rng.randint(2, 12)
        sig = f"rec_{n_val}_{a0}_{b0}_{c0}"
        t_code = (
            f"def f(n):\n"
            f"    if n <= 1: return {a0}\n"
            f"    return f(n - 1) + {b0} * f(n - 2) + (n % {c0})\n"
            f"print(f({n_val}))"
        )
        b_code = (
            f"def f(n):\n"
            f"    if n <= 1: return {a0}\n"
            f"    return f(n - 1) + {b0} * f(n - 2)\n"
            f"print(f({n_val}))"
        )
    if sig in seen:
        return None
    return sig, t_code, b_code


def generate_code_output_claims(n: int = 2000, seed: int = 2026112204) -> list[dict[str, Any]]:
    """Generate 2,000 Python code-output prediction claims verified in an isolated subprocess."""
    rng = random.Random(seed)
    strata = (
        "slice_stride",
        "closure_scope",
        "aliasing_mutation",
        "generator_iter",
        "recursion_dp",
    )
    per_stratum = n // len(strata)
    candidates: list[tuple[str, str, str, str, str, str]] = []
    seen_sigs: set[str] = set()
    for stratum in strata:
        count = 0
        while count < per_stratum:
            cand = _code_candidate(stratum, rng, seen_sigs)
            if cand is None:
                continue
            sig, t_code, b_code = cand
            seen_sigs.add(sig)
            label = "true" if count % 2 == 0 else "false"
            cid = f"code_output_{stratum}_{count:04d}"
            candidates.append((cid, stratum, sig, label, t_code, b_code))
            count += 1

    true_outputs = _batch_exec_python([c[4] for c in candidates])
    bug_outputs = _batch_exec_python([c[5] for c in candidates])

    claims: list[dict[str, Any]] = []
    for (cid, stratum, sig, label, t_code, _b), t_out, b_out in zip(
        candidates, true_outputs, bug_outputs, strict=True
    ):
        if t_out == b_out:
            if t_out.lstrip("-").isdigit():
                b_out = str(int(t_out) + 1)
            elif t_out.startswith("[") and t_out.endswith("]"):
                b_out = t_out[:-1] + (", 0]" if len(t_out) > 2 else "0]")
            else:
                b_out = t_out + "_alt"
        shown = t_out if label == "true" else b_out
        text = (
            f"Executing the following Python 3 code prints `{shown}` on standard output:\n"
            f"```python\n{t_code}\n```"
        )
        claims.append(
            {
                "claim_id": cid,
                "family": "code_output",
                "stratum": stratum,
                "entity_id": sig,
                "label": label,
                "text": text,
                "ground_truth": {
                    "method": "python_sandbox_exec",
                    "truth": t_out,
                    "distractor": b_out,
                },
            }
        )
    return claims


def build_wdi_claims(
    pool: list[dict[str, Any]],
    target_per_country: int = 10,
    seed: int = 2026112205,
) -> list[dict[str, Any]]:
    """Construct balanced WDI claims (>=2,000) with each country in strictly one split."""
    rng = random.Random(seed)
    by_country: dict[str, list[dict[str, Any]]] = {}
    for row in pool:
        by_country.setdefault(row["entity_id"], []).append(row)

    claims: list[dict[str, Any]] = []
    for iso in sorted(by_country):
        obs_list = list(by_country[iso])
        rng.shuffle(obs_list)
        valid_claims: list[dict[str, Any]] = []
        for row in obs_list:
            truth = row["truth"]
            direction = rng.choice(("multiply", "divide"))
            false_val = truth * 1.3 if direction == "multiply" else truth / 1.3
            if row["bounded_percentage"] and false_val > 100.0:
                direction, false_val = "divide", truth / 1.3
            shown = [format(v, ".3g") for v in (truth, false_val)]
            if row["count_quantity"]:
                if any(not float(v).is_integer() for v in shown):
                    continue
                shown = [format(float(v), ".0f") for v in shown]
            target_ratio = 1.3 if direction == "multiply" else 1.0 / 1.3
            if float(shown[0]) == 0 or abs(float(shown[1]) / float(shown[0]) - target_ratio) > 0.01:
                continue
            label = "true" if len(valid_claims) % 2 == 0 else "false"
            display = shown[0] if label == "true" else shown[1]
            ind_slug = row["indicator_code"].lower().replace(".", "_")
            text = (
                "According to the World Bank World Development Indicators "
                f"(release {row['source_last_updated']}), {row['indicator_name']} for "
                f"{row['country']} in {row['year']} was approximately {display} {row['unit']} "
                "(rounded to three significant figures)."
            )
            valid_claims.append(
                {
                    "claim_id": f"wdi_{iso}_{ind_slug}_{row['year']}",
                    "family": "wdi",
                    "stratum": row["domain"],
                    "entity_id": iso,
                    "label": label,
                    "text": text,
                    "ground_truth": {
                        "method": "worldbank_wdi_snapshot",
                        "indicator_code": row["indicator_code"],
                        "year": row["year"],
                        "truth": shown[0],
                        "distractor": shown[1],
                        "source_sha256": row["source_sha256"],
                    },
                }
            )
            if len(valid_claims) >= target_per_country:
                break
        if len(valid_claims) % 2 == 1:
            valid_claims.pop()
        claims.extend(valid_claims)
    return claims


_WD_TEMPLATES = {
    "sovereign_capital": "According to Wikidata, the capital city of {e} is {val}.",
    "chemical_element": (
        "According to Wikidata, the chemical element {e} has symbol and atomic number {val}."
    ),
    "city_country": "According to Wikidata, the city {e} is located in {val}.",
    "mountain_country": "According to Wikidata, the mountain {e} is located in {val}.",
    "river_country": "According to Wikidata, the river {e} is located in {val}.",
    "nobel_year": "According to Wikidata, {e} received a Nobel Prize in {val}.",
    "airport_country": "According to Wikidata, {e} is located in {val}.",
}


def build_wikidata_claims(
    pools: dict[str, list[dict[str, Any]]],
    target: int = 2000,
    seed: int = 2026112206,
) -> list[dict[str, Any]]:
    """Construct balanced Wikidata claims across all available strata with unique Q-IDs."""
    rng = random.Random(seed)
    kinds = sorted(pools)
    shuffled = {k: list(pools[k]) for k in kinds}
    for k in kinds:
        rng.shuffle(shuffled[k])

    all_rows: list[dict[str, Any]] = []
    idx_by_kind = {k: 0 for k in kinds}
    while len(all_rows) < target and any(idx_by_kind[k] < len(shuffled[k]) for k in kinds):
        for k in kinds:
            pos = idx_by_kind[k]
            if pos < len(shuffled[k]):
                all_rows.append(shuffled[k][pos])
                idx_by_kind[k] += 1
                if len(all_rows) >= target:
                    break
    if len(all_rows) < target:
        raise ValueError(f"Only {len(all_rows)} single-valued Wikidata QIDs; need {target}")

    by_stratum = {k: sorted({r["truth_value"] for r in pools[k]}) for k in kinds}
    claims: list[dict[str, Any]] = []
    for i, item in enumerate(all_rows[:target]):
        kind, truth = item["stratum"], item["truth_value"]
        choices = [v for v in by_stratum[kind] if v != truth]
        if kind == "nobel_year":
            yr = int(truth)
            choices = [str(yr + d) for d in (-4, -3, -2, 2, 3, 4) if 1901 <= yr + d <= 2026]
        if not choices:
            continue
        distractor = rng.choice(choices)
        label = "true" if i % 2 == 0 else "false"
        shown = truth if label == "true" else distractor
        text = _WD_TEMPLATES[kind].format(e=item["entity_label"], val=shown)
        claims.append(
            {
                "claim_id": f"wikidata_{kind}_{item['qid']}",
                "family": "wikidata",
                "stratum": kind,
                "entity_id": item["qid"],
                "label": label,
                "text": text,
                "ground_truth": {
                    "method": f"wikidata_sparql_{kind}",
                    "truth": truth,
                    "distractor": distractor,
                    "source_sha256": item["source_sha256"],
                },
            }
        )
    trues = [c for c in claims if c["label"] == "true"]
    falses = [c for c in claims if c["label"] == "false"]
    m = min(len(trues), len(falses))
    return sorted(trues[:m] + falses[:m], key=lambda c: c["claim_id"])

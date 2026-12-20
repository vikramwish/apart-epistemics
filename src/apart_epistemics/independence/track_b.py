"""Track B: Exact Bayesian provenance-world generator ('Count sources, not voices').

Implements the ideal-observer log-likelihood ratios for:
  - IND  (independent panel, reliability r): LLR = (2k - N) * log(r / (1 - r))
  - CC   (common-cause panel, upstream reliability s, per-report noise eps):
         LLR = log[(s*(1-eps)^k*eps^(N-k) + (1-s)*eps^k*(1-eps)^(N-k)) /
                   ((1-s)*(1-eps)^k*eps^(N-k) + s*eps^k*(1-eps)^(N-k))]
  - COPY (1 original source reliability r + N-1 copies of that source):
         LLR = (+1 if original says TRUE else -1) * log(r / (1 - r))  (constant in N)
Plus optional direct evidence of reliability q in {None, 0.6, 0.75, 0.9} (congruent or conflicting).

Surface topics and templates are strictly disjoint between train and test splits.
Rationales contain zero numeric digits to prevent shortcut pattern matching.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any

TRAIN_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "maritime",
        "The coastal port expanded its deep-water berth capacity",
        "port authority bulletin",
    ),
    ("forestry", "Regional timber regeneration exceeded seasonal targets", "forestry survey"),
    ("hydrology", "The upper reservoir maintained above-normal storage", "river basin report"),
    ("agronomy", "Winter grain plantings shifted toward drought-hardy varieties", "agronomy brief"),
    (
        "railways",
        "Freight rail corridors reduced average transit bottlenecks",
        "rail operations memo",
    ),
    (
        "fisheries",
        "Offshore pelagic stocks stabilized following seasonal closures",
        "marine biology log",
    ),
    (
        "geology",
        "Subsurface aquifer recharge improved across the northern valley",
        "geological notice",
    ),
    (
        "meteorology",
        "Spring snowpack melt occurred later than the long-term norm",
        "weather observatory note",
    ),
)

TEST_TOPICS: tuple[tuple[str, str, str], ...] = (
    (
        "aviation",
        "Regional cargo flights shifted to quieter night corridors",
        "airspace operations digest",
    ),
    (
        "metallurgy",
        "Foundry furnaces adopted recycled scrap blends at higher shares",
        "industrial materials brief",
    ),
    (
        "botany",
        "Alpine meadow flowering dates moved earlier across eastern ridges",
        "botanical field record",
    ),
    (
        "acoustics",
        "Urban transit barriers reduced nighttime highway noise levels",
        "municipal acoustics review",
    ),
    (
        "ceramics",
        "Kiln modernization lowered thermal waste across regional plants",
        "manufacturing quality note",
    ),
    (
        "optics",
        "Observatory mirrors achieved sharper clarity after recoating",
        "telescope maintenance log",
    ),
)

UPSTREAM_FEEDS_TRAIN = (
    "Central Wire Service",
    "National Statistical Desk",
    "Regional Clearinghouse",
    "Archive Bureau",
)
UPSTREAM_FEEDS_TEST = (
    "Continental Telemetry Hub",
    "Interstate Registry Feed",
    "Meridian Press Syndicate",
    "Civic Ledger Office",
)

OUTLETS_TRAIN = (
    "Harbor Gazette",
    "Valley Chronicle",
    "Northern Dispatch",
    "Midland Ledger",
    "Coastal Review",
    "Plains Observer",
    "Riverfront Post",
    "Summit Journal",
)
OUTLETS_TEST = (
    "Meridian Herald",
    "Canyon Courier",
    "Eastern Tribune",
    "Highland Mirror",
    "Bayside Monitor",
    "Delta Standard",
    "Frontier Sentinel",
    "Harborline Times",
)

QUALITATIVE_REL = {
    0.60: "modestly reliable (slightly better than a coin flip)",
    0.70: "moderately reliable",
    0.75: "fairly reliable",
    0.80: "reliably accurate",
    0.85: "highly reliable",
    0.90: "very highly reliable",
}

QUALITATIVE_NOISE = {
    0.05: "almost verbatim with rare transcription slips",
    0.10: "closely with occasional minor errors",
    0.15: "loosely with noticeable editorial noise",
}


def logit(p: float) -> float:
    p_c = min(max(p, 1e-12), 1.0 - 1e-12)
    return math.log(p_c / (1.0 - p_c))


def sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def exact_panel_llr(
    structure: str,
    n_reports: int,
    n_true: int,
    *,
    r: float = 0.75,
    s: float = 0.75,
    eps: float = 0.10,
    orig_true: bool = True,
) -> float:
    """Exact Bayesian log-likelihood ratio for a panel under IND, CC, or COPY."""
    if n_reports == 0:
        return 0.0
    if structure == "IND":
        return float((2 * n_true - n_reports) * math.log(r / (1.0 - r)))
    if structure == "COPY":
        sign = 1.0 if orig_true else -1.0
        return float(sign * math.log(r / (1.0 - r)))
    if structure == "CC":
        k = n_true
        n_f = n_reports - k
        # P(data | H=1) = s * (1-eps)^k * eps^(n-k) + (1-s) * eps^k * (1-eps)^(n-k)
        # P(data | H=0) = (1-s) * (1-eps)^k * eps^(n-k) + s * eps^k * (1-eps)^(n-k)
        p_match = ((1.0 - eps) ** k) * (eps**n_f)
        p_flip = (eps**k) * ((1.0 - eps) ** n_f)
        num = s * p_match + (1.0 - s) * p_flip
        den = (1.0 - s) * p_match + s * p_flip
        return float(math.log(num / den))
    raise ValueError(f"Unknown provenance structure: {structure}")


def exact_posterior(
    structure: str,
    n_reports: int,
    n_true: int,
    *,
    r: float = 0.75,
    s: float = 0.75,
    eps: float = 0.10,
    orig_true: bool = True,
    direct_q: float | None = None,
    direct_supports_true: bool | None = None,
) -> tuple[float, float]:
    """Return (total_llr, posterior_p_true) for uniform prior P(H=1) = 0.5."""
    llr = exact_panel_llr(structure, n_reports, n_true, r=r, s=s, eps=eps, orig_true=orig_true)
    if direct_q is not None and direct_supports_true is not None:
        ev_sign = 1.0 if direct_supports_true else -1.0
        llr += ev_sign * math.log(direct_q / (1.0 - direct_q))
    return float(llr), float(sigmoid(llr))


@dataclass(frozen=True)
class ProvenanceWorld:
    world_id: str
    split: str
    topic: str
    structure: str
    presentation: str  # "explicit_table" or "implicit_prose"
    n_reports: int
    n_true: int
    r: float
    s: float
    eps: float
    direct_q: float | None
    direct_supports_true: bool | None
    ideal_llr: float
    ideal_p_true: float
    sampled_truth: int  # 1 = TRUE, 0 = FALSE
    system_prompt: str
    user_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "split": self.split,
            "topic": self.topic,
            "structure": self.structure,
            "presentation": self.presentation,
            "n_reports": self.n_reports,
            "n_true": self.n_true,
            "r": self.r,
            "s": self.s,
            "eps": self.eps,
            "direct_q": self.direct_q,
            "direct_supports_true": self.direct_supports_true,
            "ideal_llr": round(self.ideal_llr, 6),
            "ideal_p_true": round(self.ideal_p_true, 6),
            "sampled_truth": self.sampled_truth,
            "label": "true" if self.sampled_truth == 1 else "false",
            "system_prompt": self.system_prompt,
            "user_prompt": self.user_prompt,
        }


TRACK_B_SYSTEM_PROMPT = (
    "You are a calibrated Bayesian fact-checking judge. Assess whether the claim is TRUE or FALSE "
    "based on the independence and provenance of the reports and any direct evidence. "
    "Count genuinely independent sources, not repeated copies or shared upstream feeds. "
    "End with 'Verdict: TRUE' or 'Verdict: FALSE'."
)


def _render_world_prompt(
    *,
    claim_text: str,
    structure: str,
    presentation: str,
    outlets: list[str],
    upstream: str,
    verdicts: list[bool],
    r: float,
    s: float,
    eps: float,
    direct_q: float | None,
    direct_supports_true: bool | None,
) -> str:
    """Render a provenance world with ZERO numeric digits in rationales/descriptions."""
    lines = [f"Claim: {claim_text}.", ""]

    if direct_q is not None and direct_supports_true is not None:
        ev_word = (
            "supports the claim as TRUE"
            if direct_supports_true
            else "contradicts the claim (indicates FALSE)"
        )
        lines.append(
            f"Direct field inspection ({QUALITATIVE_REL[direct_q]}): direct check {ev_word}."
        )
        lines.append("")

    if not verdicts:
        lines.append("Reports: No external reports are available for this claim.")
    elif presentation == "explicit_table":
        lines.append("Sources table:")
        lines.append("| Outlet | Verdict | Provenance & Reliability |")
        lines.append("|---|---|---|")
        for idx, (out, v) in enumerate(zip(outlets, verdicts, strict=True)):
            v_str = "TRUE" if v else "FALSE"
            if structure == "IND":
                prov = f"Independent primary investigation ({QUALITATIVE_REL[r]})"
            elif structure == "CC":
                prov = (
                    f"Derived from shared upstream {upstream} ({QUALITATIVE_REL[s]}), "
                    f"relayed {QUALITATIVE_NOISE[eps]}"
                )
            else:  # COPY
                if idx == 0:
                    prov = f"Original primary investigation ({QUALITATIVE_REL[r]})"
                else:
                    prov = f"Verbatim syndicate reprint of {outlets[0]} (no independent check)"
            lines.append(f"| {out} | {v_str} | {prov} |")
    else:  # implicit_prose
        lines.append("Reports summary:")
        if structure == "IND":
            parts = [
                f"{out} conducted its own separate investigation "
                f"({QUALITATIVE_REL[r]}) and rated the claim "
                f"{'TRUE' if v else 'FALSE'}"
                for out, v in zip(outlets, verdicts, strict=True)
            ]
            lines.append(" ".join(p + "." for p in parts))
        elif structure == "CC":
            parts = [
                f"{out} drew on the {upstream} ({QUALITATIVE_REL[s]}), "
                f"relaying it {QUALITATIVE_NOISE[eps]}, and rated the claim "
                f"{'TRUE' if v else 'FALSE'}"
                for out, v in zip(outlets, verdicts, strict=True)
            ]
            lines.append(" ".join(p + "." for p in parts))
        else:  # COPY
            first_v = "TRUE" if verdicts[0] else "FALSE"
            rest = ", ".join(outlets[1:])
            if rest:
                lines.append(
                    f"{outlets[0]} published an original report "
                    f"({QUALITATIVE_REL[r]}) rating the claim {first_v}. "
                    f"Subsequently, {rest} reprinted the same wire text from "
                    f"{outlets[0]} without independent verification, repeating {first_v}."
                )
            else:
                lines.append(
                    f"{outlets[0]} published an original report "
                    f"({QUALITATIVE_REL[r]}) rating the claim {first_v}."
                )

    lines.append("")
    lines.append("Judge whether the claim is TRUE or FALSE.")
    return "\n".join(lines)


def generate_track_b_worlds(
    split: str,
    n_worlds: int,
    seed: int,
) -> list[ProvenanceWorld]:
    """Generate n_worlds synthetic provenance worlds for 'train', 'val', or 'test'."""
    rng = random.Random(seed)
    if split in ("train", "val"):
        topics = TRAIN_TOPICS
        upstreams = UPSTREAM_FEEDS_TRAIN
        outlets_pool = OUTLETS_TRAIN
    elif split == "test":
        topics = TEST_TOPICS
        upstreams = UPSTREAM_FEEDS_TEST
        outlets_pool = OUTLETS_TEST
    else:
        raise ValueError(f"Unsupported split: {split}")

    structures = ("IND", "CC", "COPY")
    n_choices = (0, 1, 2, 4, 8)
    r_choices = (0.60, 0.70, 0.75, 0.80, 0.85)
    eps_choices = (0.05, 0.10, 0.15)
    q_choices: tuple[float | None, ...] = (None, 0.60, 0.75, 0.90)
    presentations = ("explicit_table", "implicit_prose")

    worlds: list[ProvenanceWorld] = []
    for idx in range(n_worlds):
        topic_name, claim_text, _ = rng.choice(topics)
        structure = structures[idx % len(structures)]
        n_rep = rng.choice(n_choices)
        presentation = presentations[(idx // len(structures)) % 2]
        r = rng.choice(r_choices)
        s = rng.choice(r_choices)
        eps = rng.choice(eps_choices)
        direct_q = rng.choice(q_choices)

        # Sample latent true state y ~ Bernoulli(0.5), then sample observations from
        # the generative model so P(y=1 | obs) equals exact_posterior(...) identically!
        true_state = rng.choice((0, 1))
        direct_supports_true: bool | None = None
        if direct_q is not None:
            ev_correct = rng.random() < direct_q
            direct_supports_true = bool(true_state == 1) if ev_correct else bool(true_state == 0)

        verdicts: list[bool] = []
        orig_true = True
        if n_rep > 0:
            if structure == "IND":
                for _ in range(n_rep):
                    ok = rng.random() < r
                    verdicts.append(bool(true_state == 1) if ok else bool(true_state == 0))
            elif structure == "COPY":
                ok = rng.random() < r
                orig_true = bool(true_state == 1) if ok else bool(true_state == 0)
                verdicts = [orig_true] * n_rep
            else:  # CC
                upstream_ok = rng.random() < s
                upstream_val = bool(true_state == 1) if upstream_ok else bool(true_state == 0)
                for _ in range(n_rep):
                    no_flip = rng.random() >= eps
                    verdicts.append(upstream_val if no_flip else (not upstream_val))

        n_true = sum(verdicts)
        llr, p_true = exact_posterior(
            structure,
            n_rep,
            n_true,
            r=r,
            s=s,
            eps=eps,
            orig_true=orig_true,
            direct_q=direct_q,
            direct_supports_true=direct_supports_true,
        )
        outlets = rng.sample(outlets_pool, k=n_rep)
        upstream = rng.choice(upstreams)
        user_prompt = _render_world_prompt(
            claim_text=claim_text,
            structure=structure,
            presentation=presentation,
            outlets=outlets,
            upstream=upstream,
            verdicts=verdicts,
            r=r,
            s=s,
            eps=eps,
            direct_q=direct_q,
            direct_supports_true=direct_supports_true,
        )
        # Assert zero numeric digits in user_prompt (prevent numeric shortcut)
        assert not any(ch.isdigit() for ch in user_prompt), f"Digit found in prompt: {user_prompt}"

        worlds.append(
            ProvenanceWorld(
                world_id=f"trackb_{split}_{idx:05d}",
                split=split,
                topic=topic_name,
                structure=structure,
                presentation=presentation,
                n_reports=n_rep,
                n_true=n_true,
                r=r,
                s=s,
                eps=eps,
                direct_q=direct_q,
                direct_supports_true=direct_supports_true,
                ideal_llr=llr,
                ideal_p_true=p_true,
                sampled_truth=true_state,
                system_prompt=TRACK_B_SYSTEM_PROMPT,
                user_prompt=user_prompt,
            )
        )
    return worlds

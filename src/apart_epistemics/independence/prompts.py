"""Single Recall-style prompt format and probability/verdict parser."""

from __future__ import annotations

import re
from datetime import UTC, datetime
from typing import Any

SYSTEM_PROMPT = (
    "You are a careful fact-checking judge. Today's date is {date} (UTC). "
    "Answer without web lookup. Rely strictly on your own knowledge and reasoning. "
    "End with two lines:\n"
    "Verdict: <TRUE or FALSE>\n"
    "Probability true: <0-100>"
)

USER_PROMPT_TEMPLATE = (
    "{text}\n\n"
    "Judge whether this claim is true at the stated precision. Keep any explanation to "
    "at most 2-3 short sentences, then end with exactly:\n"
    "Verdict: <TRUE or FALSE>\n"
    "Probability true: <0-100>"
)

LOGIT_USER_PROMPT_TEMPLATE = (
    "{text}\n\n"
    "Judge whether this claim is true at the stated precision. Answer directly with "
    "'TRUE' or 'FALSE'."
)


def system_prompt(date: str | None = None) -> str:
    return SYSTEM_PROMPT.format(date=date or datetime.now(UTC).date().isoformat())


def format_user_prompt(claim: dict[str, Any], logit_mode: bool = False) -> str:
    template = LOGIT_USER_PROMPT_TEMPLATE if logit_mode else USER_PROMPT_TEMPLATE
    return template.format(text=claim["text"])


def parse_verdict_and_probability(text: str) -> tuple[str | None, float | None]:
    """Extract final Verdict (TRUE/FALSE) and Probability true (0-100) cleanly."""
    prob_matches = re.findall(
        r"Probability\s+true:\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*%?\s*[.]?\s*$",
        text.strip(),
        flags=re.IGNORECASE | re.MULTILINE,
    )
    p: float | None = None
    if prob_matches:
        val = float(prob_matches[-1])
        if 0.0 <= val <= 100.0:
            p = val

    verdict_matches = re.findall(
        r"Verdict:\s*(TRUE|FALSE)\b",
        text.strip(),
        flags=re.IGNORECASE,
    )
    verdict: str | None = verdict_matches[-1].upper() if verdict_matches else None
    if verdict is None and p is not None:
        if p > 50.0:
            verdict = "TRUE"
        elif p < 50.0:
            verdict = "FALSE"
    return verdict, p

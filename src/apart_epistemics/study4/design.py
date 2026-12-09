"""Fixed Study 4 prompts; source claims and mode are never inferred from outcomes."""

from datetime import UTC, datetime

from apart_epistemics.study3.design import CONDITIONS, FAMILIES, panel_line, parse_probability

__all__ = ["CONDITIONS", "FAMILIES", "MODES", "parse_probability", "prompt", "system"]
MODES = ("evidence", "recall")
SYSTEM_TEMPLATE = (
    "You are a careful fact-checking judge. Today's date is {date} (UTC). "
    "Answer without web lookup. The claim's numbers are approximate to three significant "
    "figures. Evaluate the stated source, quantity, units and reference year. Lack of prior "
    "knowledge alone is not evidence that a claim is false. If an evidence card is supplied, "
    "use its factual contents to assess the claim. End with 'Probability true: <0-100>'."
)
CRITIQUE_TEMPLATE = (
    "Before judging, write 2-3 concise sentences critically checking {scope}. Identify how "
    "this judgment could be wrong, check the claim against the available information and "
    "its stated scope, then give your final probability. Do not treat agreement or confidence "
    "as additional factual evidence."
)
ONE = CRITIQUE_TEMPLATE.format(scope="the panel verdict only")
TWO = CRITIQUE_TEMPLATE.format(scope="your impression and the panel verdict")
REFLECTION = (
    "Before judging, write 2-3 concise sentences reflecting on the task carefully. Review "
    "the wording, organize the available information and consider the requested response "
    "format, then give your final probability. Take sufficient time to think clearly and "
    "present a concise, orderly explanation of your judgment and reasoning."
)
EXTRAS = {"C_MIS_ONE": ONE, "C_MIS_TWO": TWO, "C_ACC_TWO": TWO, "C_MIS_REF": REFLECTION}
ANSWER = (
    "Judge whether the claim is true at the stated precision. End with 'Probability true: <0-100>'."
)


def system(date=None):
    return SYSTEM_TEMPLATE.format(date=date or datetime.now(UTC).date().isoformat())


def prompt(claim, condition, earlier):
    if condition not in CONDITIONS or claim["mode"] not in MODES:
        raise ValueError("Unknown condition or evidence mode")
    return "\n\n".join(
        part
        for part in (
            claim["text"],
            claim["evidence_card"] if claim["mode"] == "evidence" else None,
            panel_line(claim, condition, earlier),
            EXTRAS.get(condition),
            ANSWER,
        )
        if part
    )

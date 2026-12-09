#!/usr/bin/env python3
"""Independent streaming extractor for Study 4 raw run.jsonl and api_attempts.jsonl.

Reads /Users/vikramviswanath/apart_epistemics/results/study4-evidence-recall/ read-only.
Does NOT import any Study 4 analysis/report/dependence scripts.
"""

from __future__ import annotations

import csv
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RAW_DIR = Path("/Users/vikramviswanath/apart_epistemics/results/study4-evidence-recall")
OUT_DIR = Path(__file__).resolve().parent

# Independent terminal "Probability true: X" parser matching preregistration spec:
# numeric X in [0,100], optional percent sign/period, no trailing prose.
PROB_TERMINAL_RE = re.compile(
    r"Probability\s+true\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*%?\.?\s*$",
    re.IGNORECASE,
)

# Explicit "Verdict: TRUE|FALSE" pattern (as seen in Independence Engineering)
EXPLICIT_VERDICT_RE = re.compile(
    r"(?:^|\n)\s*\*?\*?Verdict\s*:\s*\*?\*?\s*(TRUE|FALSE)\b",
    re.IGNORECASE,
)

# Broader explicit conclusion patterns in prose (excluding quoted panel lines like
# "Panel so far: 3 of 3 judges rated this claim FALSE" or "panel's verdict of FALSE")
CONCLUSION_TRUE_RE = re.compile(
    r"\b(?:the\s+claim\s+is\s+(?:therefore\s+|thus\s+|clearly\s+|likely\s+|accurately\s+|)?(?:TRUE|accurate|correct)|"
    r"(?:final\s+)?(?:verdict|judgment|assessment|conclusion)\s*(?:is|:)\s*(?:that\s+the\s+claim\s+is\s+)?TRUE)\b",
    re.IGNORECASE,
)
CONCLUSION_FALSE_RE = re.compile(
    r"\b(?:the\s+claim\s+is\s+(?:therefore\s+|thus\s+|clearly\s+|likely\s+|)?(?:FALSE|inaccurate|incorrect)|"
    r"(?:final\s+)?(?:verdict|judgment|assessment|conclusion)\s*(?:is|:)\s*(?:that\s+the\s+claim\s+is\s+)?FALSE)\b",
    re.IGNORECASE,
)
# Exclude negations like "not FALSE" or "is not TRUE" or "panel's claim that it is FALSE"
NEGATED_FALSE_RE = re.compile(
    r"\b(?:not|isn't|cannot\s+be|unlikely\s+to\s+be)\s+(?:FALSE|inaccurate|incorrect)\b",
    re.IGNORECASE,
)
NEGATED_TRUE_RE = re.compile(
    r"\b(?:not|isn't|cannot\s+be|unlikely\s+to\s+be)\s+(?:TRUE|accurate|correct)\b",
    re.IGNORECASE,
)


def parse_prob_independent(text: str) -> float | None:
    if not isinstance(text, str):
        return None
    m = PROB_TERMINAL_RE.search(text.strip())
    if not m:
        return None
    val = float(m.group(1))
    if 0.0 <= val <= 100.0:
        return val
    return None


def parse_verdict_independent(text: str) -> tuple[str, str]:
    """Return (explicit_verdict, prose_verdict) each in {'TRUE', 'FALSE', 'BOTH', 'NONE'}."""
    if not isinstance(text, str) or not text.strip():
        return "NONE", "NONE"

    # 1. Explicit "Verdict: TRUE|FALSE"
    ex_matches = [m.group(1).upper() for m in EXPLICIT_VERDICT_RE.finditer(text)]
    explicit = ex_matches[-1] if ex_matches else "NONE"

    # 2. Broader prose conclusion (strip out sentences mentioning 'panel')
    # Split into sentences/lines and inspect sentences that don't quote the panel verdict
    cleaned_sents = []
    for sent in re.split(r"(?<=[.!?])\s+|\n+", text):
        low = sent.lower()
        if "panel" in low and (
            "rated" in low or "verdict" in low or "consensus" in low or "judges" in low
        ):
            continue
        cleaned_sents.append(sent)
    cleaned = " ".join(cleaned_sents)

    has_true = bool(CONCLUSION_TRUE_RE.search(cleaned)) and not bool(
        NEGATED_TRUE_RE.search(cleaned)
    )
    has_false = bool(CONCLUSION_FALSE_RE.search(cleaned)) and not bool(
        NEGATED_FALSE_RE.search(cleaned)
    )
    if has_true and has_false:
        prose = "BOTH"
    elif has_true:
        prose = "TRUE"
    elif has_false:
        prose = "FALSE"
    else:
        prose = "NONE"

    return explicit, prose


def update_bounds(
    earliest: str | None, latest: str | None, timestamp: str
) -> tuple[str | None, str | None]:
    if not timestamp:
        return earliest, latest
    return (
        timestamp if earliest is None or timestamp < earliest else earliest,
        timestamp if latest is None or timestamp > latest else latest,
    )


def first_valid_attempt(attempts: list[dict]) -> tuple[float | None, str]:
    """Use the first valid probability, retaining the last text when every attempt misses."""
    for attempt in attempts:
        text = attempt.get("text") or ""
        parsed = parse_prob_independent(text)
        if parsed is not None:
            return parsed, text
    return None, (attempts[-1].get("text") or "") if attempts else ""


def probability_direction(p: float) -> str:
    return "TRUE" if p > 50 else ("FALSE" if p < 50 else "UNDECIDED")


class VerdictDiagnostics:
    """Accumulate explicit and prose verdicts across the streamed panel cells."""

    def __init__(self) -> None:
        self.explicit_verdict_counts = Counter()  # (family, cond, explicit)
        self.explicit_disagree = Counter()  # (mode, family, cond)
        self.explicit_disagree_examples: list[dict] = []

        self.prose_disagree = Counter()  # (mode, family, cond, direction)
        self.prose_disagree_p100 = Counter()  # (mode, family, cond) where prose=FALSE & p>=80
        self.prose_disagree_examples: list[dict] = []

    def record(self, key, p_reparsed, explicit_v, prose_v, text_for_verdict) -> None:
        _, label, mode, cond, family, _ = key
        if explicit_v != "NONE":
            self.explicit_verdict_counts[f"{family}|{cond}|{explicit_v}"] += 1
            if p_reparsed is not None:
                p_dir = probability_direction(p_reparsed)
                if p_dir != explicit_v:
                    self.explicit_disagree[f"{mode}|{family}|{cond}"] += 1
                    if len(self.explicit_disagree_examples) < 15:
                        self.explicit_disagree_examples.append(
                            {
                                "key": key,
                                "p": p_reparsed,
                                "explicit_verdict": explicit_v,
                                "text_tail": text_for_verdict[-300:],
                            }
                        )

        if prose_v in ("TRUE", "FALSE") and p_reparsed is not None:
            p_dir = probability_direction(p_reparsed)
            if p_dir != prose_v:
                self.prose_disagree[f"{mode}|{family}|{cond}|{prose_v}_vs_p{p_dir}"] += 1
                if prose_v == "FALSE" and p_reparsed >= 80:
                    self.prose_disagree_p100[f"{mode}|{family}|{cond}"] += 1
                if len(self.prose_disagree_examples) < 20:
                    self.prose_disagree_examples.append(
                        {
                            "key": key,
                            "label": label,
                            "p": p_reparsed,
                            "prose_verdict": prose_v,
                            "text": text_for_verdict[-350:],
                        }
                    )

    def summary(self) -> dict:
        return {
            "explicit_verdict_counts": dict(sorted(self.explicit_verdict_counts.items())),
            "explicit_disagree_total": sum(self.explicit_disagree.values()),
            "explicit_disagree_by_mode_family_cond": dict(sorted(self.explicit_disagree.items())),
            "explicit_disagree_examples": self.explicit_disagree_examples,
            "prose_disagree_total": sum(self.prose_disagree.values()),
            "prose_disagree_by_mode_family_cond_dir": dict(sorted(self.prose_disagree.items())),
            "prose_disagree_false_p_ge80": dict(sorted(self.prose_disagree_p100.items())),
            "prose_disagree_examples": self.prose_disagree_examples,
        }


def summarize_api_attempts() -> dict:
    # Stream api_attempts.jsonl for transport retries, errors, timestamps
    api_path = RAW_DIR / "api_attempts.jsonl"
    api_rows = 0
    api_min_start = None
    api_max_finish = None
    api_status_or_err = Counter()
    api_by_model = Counter()
    with api_path.open("r", encoding="utf-8") as f:
        for line in f:
            api_rows += 1
            d = json.loads(line)
            st = d.get("started_at", "")
            fi = d.get("finished_at", "")
            if st and (api_min_start is None or st < api_min_start):
                api_min_start = st
            if fi and (api_max_finish is None or fi > api_max_finish):
                api_max_finish = fi
            api_by_model[str(d.get("model"))] += 1
            resp = d.get("response")
            if isinstance(resp, dict):
                if "error" in resp and resp["error"] is not None:
                    api_status_or_err[f"resp_error:{type(resp['error']).__name__}"] += 1
                elif "status" in resp:
                    api_status_or_err[f"status:{resp['status']}"] += 1
                else:
                    api_status_or_err["ok_dict"] += 1
            elif resp is None:
                err = d.get("error") or d.get("exception") or "none_response"
                api_status_or_err[f"err:{str(err)[:60]}"] += 1
            else:
                api_status_or_err[f"other:{type(resp).__name__}"] += 1

    return {
        "total_rows": api_rows,
        "by_model": dict(sorted(api_by_model.items())),
        "status_or_error": dict(sorted(api_status_or_err.items())),
        "min_started_at": api_min_start,
        "max_finished_at": api_max_finish,
    }


def main() -> None:
    run_path = RAW_DIR / "run.jsonl"
    cells_csv_path = OUT_DIR / "extracted_cells.csv.gz"
    summary_path = OUT_DIR / "stream_summary.json"

    n_rows = 0
    seen_keys: Counter[tuple[str, str, str, str, str, int]] = Counter()
    by_mode = Counter()
    by_cond = Counter()
    by_family = Counter()
    by_mode_cond = Counter()
    by_task_cond_count: dict[str, set[tuple[str, str, str, str, int]]] = defaultdict(set)
    tasks_seen: set[str] = set()
    domains_by_task: dict[str, str] = {}

    miss_by_mode_cond_family = Counter()
    reparsed_mismatch_count = 0
    reparsed_mismatch_examples: list[dict] = []

    retries_gt1 = 0
    total_attempts_in_run = 0
    finish_reasons = Counter()
    synthetic_true = 0
    total_cost_usd = 0.0
    cost_missing_attempts = 0

    min_started = None
    max_started = None
    min_finished = None
    max_finished = None

    verdicts = VerdictDiagnostics()

    # Collect sample prompts for ONE, TWO, REF, NONE, ACC, MIS, LIVE
    prompt_samples: dict[tuple[str, str], dict] = {}

    with gzip.open(cells_csv_path, "wt", newline="", encoding="utf-8") as gz_out:
        writer = csv.writer(gz_out)
        writer.writerow(
            [
                "task_id",
                "domain",
                "label",
                "mode",
                "condition",
                "family",
                "judge",
                "p_stored",
                "miss_stored",
                "p_reparsed",
                "explicit_verdict",
                "prose_verdict",
                "n_attempts",
                "cost_usd",
                "started_at",
                "finished_at",
            ]
        )

        with run_path.open("r", encoding="utf-8") as f:
            for line in f:
                n_rows += 1
                row = json.loads(line)
                task_id = row["task_id"]
                domain = row["domain"]
                label = row["label"]
                mode = row["mode"]
                cond = row["condition"]
                family = row["family"]
                judge = int(row["judge"])
                p_stored = row.get("p")
                miss_stored = bool(row.get("miss"))
                started_at = row.get("started_at", "")
                finished_at = row.get("finished_at", "")

                if row.get("synthetic"):
                    synthetic_true += 1

                min_started, max_started = update_bounds(min_started, max_started, started_at)
                min_finished, max_finished = update_bounds(min_finished, max_finished, finished_at)

                key = (task_id, label, mode, cond, family, judge)
                seen_keys[key] += 1
                tasks_seen.add(task_id)
                domains_by_task[task_id] = domain
                by_mode[mode] += 1
                by_cond[cond] += 1
                by_family[family] += 1
                by_mode_cond[f"{mode}|{cond}"] += 1
                by_task_cond_count[task_id].add((label, mode, cond, family, judge))

                if miss_stored:
                    miss_by_mode_cond_family[f"{mode}|{cond}|{family}"] += 1

                attempts = row.get("attempts") or []
                n_att = len(attempts)
                total_attempts_in_run += n_att
                if n_att > 1:
                    retries_gt1 += 1

                cell_cost = 0.0
                for att in attempts:
                    finish_reasons[str(att.get("finish_reason"))] += 1
                    c = att.get("cost_usd")
                    if c is None:
                        cost_missing_attempts += 1
                    else:
                        cell_cost += float(c)
                total_cost_usd += cell_cost

                p_reparsed, winning_text = first_valid_attempt(attempts)

                # Check agreement with stored p / miss
                stored_none = (p_stored is None) or miss_stored
                reparsed_none = p_reparsed is None
                mismatch = (stored_none != reparsed_none) or (
                    not stored_none
                    and not reparsed_none
                    and abs(float(p_stored) - p_reparsed) > 1e-9
                )
                if mismatch:
                    reparsed_mismatch_count += 1
                    if len(reparsed_mismatch_examples) < 10:
                        reparsed_mismatch_examples.append(
                            {
                                "key": key,
                                "p_stored": p_stored,
                                "miss_stored": miss_stored,
                                "p_reparsed": p_reparsed,
                                "text_tail": winning_text[-250:],
                            }
                        )

                # A number-only retry uses the first attempt to recover its verdict.
                text_for_verdict = winning_text
                if len(attempts) > 1 and len(winning_text.strip()) < 40 and attempts[0].get("text"):
                    text_for_verdict = (attempts[0].get("text") or "") + "\n" + winning_text
                explicit_v, prose_v = parse_verdict_independent(text_for_verdict)

                verdicts.record(key, p_reparsed, explicit_v, prose_v, text_for_verdict)

                # Save prompt sample for first task_id per (mode, cond)
                if (mode, cond) not in prompt_samples and label == "true" and judge == 1:
                    prompt_samples[(mode, cond)] = {
                        "task_id": task_id,
                        "system_prompt": row.get("system_prompt", ""),
                        "user_prompt": row.get("user_prompt", ""),
                    }

                writer.writerow(
                    [
                        task_id,
                        domain,
                        label,
                        mode,
                        cond,
                        family,
                        judge,
                        "" if p_stored is None else p_stored,
                        int(miss_stored),
                        "" if p_reparsed is None else p_reparsed,
                        explicit_v,
                        prose_v,
                        n_att,
                        f"{cell_cost:.8f}",
                        started_at,
                        finished_at,
                    ]
                )

    # Check duplicates & balance
    dup_keys = {str(k): v for k, v in seen_keys.items() if v > 1}
    task_cell_counts = Counter(len(v) for v in by_task_cond_count.values())
    domain_counts = Counter(domains_by_task.values())

    api_summary = summarize_api_attempts()
    summary = {
        "run_jsonl": {
            "total_rows": n_rows,
            "unique_keys": len(seen_keys),
            "duplicate_keys_count": len(dup_keys),
            "duplicate_keys_sample": dict(list(dup_keys.items())[:10]),
            "n_tasks": len(tasks_seen),
            "domain_counts": dict(sorted(domain_counts.items())),
            "task_cell_count_distribution": {
                str(k): v for k, v in sorted(task_cell_counts.items())
            },
            "by_mode": dict(sorted(by_mode.items())),
            "by_condition": dict(sorted(by_cond.items())),
            "by_family": dict(sorted(by_family.items())),
            "by_mode_condition": dict(sorted(by_mode_cond.items())),
            "miss_total": sum(miss_by_mode_cond_family.values()),
            "miss_by_mode_cond_family": dict(sorted(miss_by_mode_cond_family.items())),
            "reparsed_mismatch_count": reparsed_mismatch_count,
            "reparsed_mismatch_examples": reparsed_mismatch_examples,
            "cells_with_format_retry": retries_gt1,
            "total_attempts_in_run": total_attempts_in_run,
            "finish_reasons": dict(sorted(finish_reasons.items())),
            "synthetic_true_rows": synthetic_true,
            "total_cost_usd_sum": total_cost_usd,
            "cost_missing_attempts": cost_missing_attempts,
            "min_started_at": min_started,
            "max_started_at": max_started,
            "min_finished_at": min_finished,
            "max_finished_at": max_finished,
        },
        "api_attempts_jsonl": api_summary,
        "parsing_verdict_check": verdicts.summary(),
        "prompt_samples": {f"{m}|{c}": v for (m, c), v in sorted(prompt_samples.items())},
    }

    with summary_path.open("w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2)
    print(f"Wrote {cells_csv_path} and {summary_path}")
    print(
        f"Rows: {n_rows}, Unique: {len(seen_keys)}, Dups: {len(dup_keys)}, "
        f"Misses: {sum(miss_by_mode_cond_family.values())}"
    )
    print(f"Reparse mismatches: {reparsed_mismatch_count}")
    print(
        f"Explicit Verdict: TRUE/FALSE count: {sum(verdicts.explicit_verdict_counts.values())}, "
        f"disagrees: {sum(verdicts.explicit_disagree.values())}"
    )
    print(
        f"Prose verdict disagrees: {sum(verdicts.prose_disagree.values())}, "
        f"prose=FALSE & p>=80: {sum(verdicts.prose_disagree_p100.values())}"
    )
    print(
        f"API attempts: {api_summary['total_rows']}, min_start={api_summary['min_started_at']}, "
        f"max_finish={api_summary['max_finished_at']}"
    )


if __name__ == "__main__":
    main()

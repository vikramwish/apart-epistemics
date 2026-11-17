"""Durable fixed-grid collection; shared Study 3 transport, ledger and key pool."""

import hashlib
import json
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from apart_epistemics.run_state import validate_manifest, write_json_atomic
from apart_epistemics.study3.runner import (
    AdaptionKeyPool,
    RequestJournal,
    SettledBudgetLedger,
    now,
)
from apart_epistemics.study4.design import CONDITIONS, FAMILIES, parse_probability, prompt, system


def synthetic_response(claim, condition, family, judge):
    """Harness only: graded evidence, misleading-consensus harm and critique recovery."""
    digest = hashlib.sha256(f"{claim['task_id']}:{family}:{judge}".encode()).digest()
    correct = (0.90 if claim["mode"] == "evidence" else 0.70) + digest[0] / 2550
    p = correct if claim["label"] == "true" else 1 - correct
    target = 0.2 if claim["label"] == "true" else 0.8
    if condition.startswith("C_MIS"):
        weight = 0.2 if condition in ("C_MIS_ONE", "C_MIS_TWO") else 0.6
        p = (1 - weight) * p + weight * target
    return {"text": f"Synthetic fixture only. Probability true: {100 * p:.6f}", "cost_usd": 0.0}


def run_panel(claim, condition, family, backend, synthetic, completed):
    earlier = []
    for judge in range(1, 6):
        key = (claim["claim_id"], condition, family, judge)
        if key in completed:
            earlier.append(completed[key]["p"])
            continue
        user = prompt(claim, condition, earlier)
        row = {
            **claim,
            "condition": condition,
            "family": family,
            "judge": judge,
            "user_prompt": user,
            "synthetic": synthetic,
            "started_at": now(),
            "attempts": [],
            "p": None,
        }
        current = None if synthetic else backend.for_model(family)
        for attempt in range(2):
            instruction = (
                user
                if attempt == 0
                else (
                    user + "\n\nRespond with a single number from 0 to 100 "
                    "prefixed by 'Probability true: '."
                )
            )
            attempt_started = now()
            dated = system(attempt_started[:10])
            if attempt == 0:
                row["system_prompt"] = dated
            try:
                response = (
                    synthetic_response(claim, condition, family, judge)
                    if synthetic
                    else (
                        current.generate_chat(
                            system_prompt=dated, user_prompt=instruction, max_tokens=8192
                        )
                    )
                )
            except RuntimeError:
                row["error"] = "backend_error; consult request journal"
                break
            row["attempts"].append(
                {
                    "system_prompt": dated,
                    "user_prompt": instruction,
                    "started_at": attempt_started,
                    "finished_at": now(),
                    **response,
                }
            )
            row["p"] = parse_probability(response["text"])
            if row["p"] is not None:
                break
        row.update(finished_at=now(), miss=row["p"] is None)
        earlier.append(row["p"])
        yield row


def load_completed(path):
    """Stream large logs, retaining only the minimal resume state in memory."""
    completed = {}
    if not path.exists():
        return completed
    with path.open() as fh:
        for line in fh:
            r = json.loads(line)
            key = (r["claim_id"], r["condition"], r["family"], r["judge"])
            if key in completed:
                raise ValueError(f"Duplicate completed cell: {key}")
            completed[key] = {
                "p": r["p"],
                "attempt_count": len(r["attempts"]),
                "synthetic": r["synthetic"],
            }
    return completed


def reconcile(journal, completed):
    """Require drained, consistent logs; never rerun an unsaved paid response silently."""
    successes = 0
    if journal.path.exists():
        with journal.path.open() as fh:
            for line in fh:
                row = json.loads(line)
                journal.calls += 1
                successes += "response" in row
                cost = row.get("response", {}).get("usage", {}).get("cost")
                if isinstance(cost, int | float) and cost >= 0:
                    journal.spend += cost
                else:
                    journal.unknown += 1
                if "error_type" in row and row.get("http_status", 500) in range(500, 600):
                    journal.failures_5xx += 1
    ledger = journal.ledger
    if journal.calls != ledger.requests or successes != sum(
        r["attempt_count"] for r in completed.values()
    ):
        raise ValueError("Unjournaled request or unsaved response: manual reconciliation required")
    expected = journal.spend + journal.unknown * ledger.per_request
    if abs(expected - ledger.reserved) > 1e-7:
        raise ValueError("Ledger and journal disagree: manual reconciliation required")


def collect(claims, output, synthetic, stop):
    records = output / "run.jsonl"
    completed = load_completed(records)
    expected_keys = {
        (c["claim_id"], condition, family, j)
        for c in claims
        for condition in CONDITIONS
        for family in FAMILIES
        for j in range(1, 6)
    }
    if not set(completed) <= expected_keys or any(
        r["synthetic"] != synthetic for r in completed.values()
    ):
        raise ValueError("Existing records do not belong to this fixed grid")
    prefixes = {}
    for claim_id, condition, family, judge in completed:
        prefixes.setdefault((claim_id, condition, family), set()).add(judge)
    if any(js != set(range(1, max(js) + 1)) for js in prefixes.values()):
        raise ValueError("Saved panel has a gap; sequential ordering cannot be resumed")
    journal = RequestJournal(output / "api_attempts.jsonl")
    backend = None
    if not synthetic:
        journal.ledger = SettledBudgetLedger(output / "budget.json", sys.float_info.max, 0.04)
        reconcile(journal, completed)
        backend = AdaptionKeyPool(journal, journal.ledger)
    state = {
        "completed_cells": len(completed),
        "parse_misses": sum(r["p"] is None for r in completed.values()),
    }
    lock = threading.Lock()

    def status():
        return {
            **state,
            "expected_cells": len(expected_keys),
            "synthetic": synthetic,
            "updated_at": now(),
            "elapsed_s": time.monotonic() - journal.started,
            "api_attempts": journal.calls,
            "known_spend_usd": journal.spend,
            "unknown_charge_attempts": journal.unknown,
            "workers": 4 if journal.failures_5xx >= 3 else 8,
            "complete": state["completed_cells"] == len(expected_keys),
            "user_authorized_no_budget_cap": True,
        }

    def panel_job(job):
        for row in run_panel(*job, backend, synthetic, completed):
            with lock, records.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
                state["completed_cells"] += 1
                state["parse_misses"] += row["miss"]
                if state["completed_cells"] % 1000 == 0:
                    value = status()
                    write_json_atomic(output / "progress.json", value)
                    print(json.dumps(value), flush=True)

    tasks = sorted({c["task_id"] for c in claims})
    random.Random(20261117).shuffle(tasks)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for index, task in enumerate(tasks):
            if stop.is_set():
                break
            jobs = [
                (c, condition, family)
                for c in claims
                if c["task_id"] == task
                for family in FAMILIES
                for condition in CONDITIONS
            ]
            random.Random(20261117 + index).shuffle(jobs)
            pending = set()
            while jobs or pending:
                while (
                    jobs
                    and not stop.is_set()
                    and len(pending) < (4 if journal.failures_5xx >= 3 else 8)
                ):
                    pending.add(pool.submit(panel_job, jobs.pop()))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    future.result()
            write_json_atomic(output / "progress.json", status())
    result = status()
    write_json_atomic(output / "execution.json", result)
    return result


def run(claims_path, output, *, synthetic, prereg_hash, registration_sha256, stop=None):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    claims = json.loads(Path(claims_path).read_text())
    manifest = {
        "claims_sha256": hashlib.sha256(Path(claims_path).read_bytes()).hexdigest(),
        "preregistration_commit": prereg_hash,
        "registration_sha256": registration_sha256,
        "synthetic": synthetic,
        "conditions": list(CONDITIONS),
        "families": list(FAMILIES),
        "judges": 5,
        "modes": ["evidence", "recall"],
        "n_tasks": len({c["task_id"] for c in claims}),
    }
    lock_path = output / "run.lock"
    with lock_path.open("x") as lock_file:
        lock_file.write(now())
        lock_file.flush()
        try:
            validate_manifest(output / "manifest.json", manifest, output / "run.jsonl")
            return collect(claims, output, synthetic, stop or threading.Event())
        finally:
            lock_path.unlink()

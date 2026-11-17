"""Durable, budgeted panel runner using the existing Adaption transport and retries."""

from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import UTC, datetime
from pathlib import Path

from apart_epistemics.backends.base import BudgetExceededError, TransientBackendError, post_json
from apart_epistemics.backends.providers import AdaptionBackend
from apart_epistemics.run_state import BudgetLedger, validate_manifest, write_json_atomic
from apart_epistemics.study3.design import CONDITIONS, FAMILIES, SYSTEM, parse_probability, prompt


def now() -> str:
    return datetime.now(UTC).isoformat()


class SettledBudgetLedger(BudgetLedger):
    """Reuse atomic reservations; reconcile successful responses to reported charges.

    Unknown/failed attempts retain their full allowance. The provider-enforced limit
    is authoritative; local reservations also stop scheduling near the cap.
    """

    def settle(self, cost):
        if not isinstance(cost, int | float) or not 0 <= cost < float("inf"):
            return
        with self._lock:
            self.reserved += cost - self.per_request
            write_json_atomic(
                self.path,
                {
                    "reserved_usd": self.reserved,
                    "requests": self.requests,
                    "cap_usd": self.cap,
                    "per_request_allowance_usd": self.per_request,
                    "accounting": "reported charges plus outstanding/unknown request allowances",
                },
            )


class RequestJournal:
    """Record every attempt including errors; retain unknown charges as unknown."""

    def __init__(self, path: Path, ledger=None):
        self.path = path
        self.ledger = ledger
        self.gate = threading.Condition()
        self.active = 0
        self.lock = threading.Lock()
        self.failures_5xx = 0
        self.spend = 0.0
        self.unknown = 0
        self.calls = 0
        self.started = time.monotonic()

    def __call__(self, url, headers, payload):
        with self.lock:
            if self.ledger is not None and self.spend >= self.ledger.cap:
                raise BudgetExceededError("Actual reported spend reached configured cap")
        with self.gate:
            self.gate.wait_for(lambda: self.active < (4 if self.failures_5xx >= 3 else 8))
            self.active += 1
        entry = {"started_at": now(), "model": payload["model"], "request": payload}
        try:
            response = post_json(url, headers, payload)
            entry["response"] = response
            return response
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
            secret = headers.get("Authorization", "").removeprefix("Bearer ")
            detail = str(exc)
            entry["error_message"] = detail.replace(secret, "[REDACTED]") if secret else detail
            entry["http_status"] = getattr(exc.__cause__, "code", None)
            if isinstance(exc, TransientBackendError) and "HTTP 5" in str(exc):
                with self.lock:
                    self.failures_5xx += 1
            raise
        finally:
            entry["finished_at"] = now()
            cost = entry.get("response", {}).get("usage", {}).get("cost")
            if self.ledger is not None:
                self.ledger.settle(cost)
            with self.gate:
                self.active -= 1
                self.gate.notify_all()
            with self.lock:
                self.calls += 1
                if isinstance(cost, int | float) and cost >= 0:
                    self.spend += cost
                else:
                    self.unknown += 1
                with self.path.open("a") as fh:
                    fh.write(json.dumps(entry) + "\n")
                    fh.flush()
                if self.calls % 1000 == 0:
                    print(
                        json.dumps(
                            {
                                "api_attempts": self.calls,
                                "elapsed_s": time.monotonic() - self.started,
                                "reported_spend": self.spend,
                                "unknown_charges": self.unknown,
                            }
                        ),
                        flush=True,
                    )


class AdaptionKeyPool:
    """Rotate configured keys without multiplying the worker limit or budget."""

    def __init__(self, journal, ledger):
        names = ("ADAPTION_API_KEY", "ADAPTION_API_KEY2", "ADAPTION_API_KEY3", "ADAPTION_API_KEY4")
        keys = list(dict.fromkeys(os.environ[n] for n in names if os.environ.get(n)))
        if not keys:
            raise ValueError("No Adaption API key configured")
        self.backends = []
        self.lock = threading.Lock()
        self.next_key = 0
        for key in keys:
            backend = AdaptionBackend(api_key=key, transport=journal)
            backend.budget_ledger = ledger
            backend.retry_sleep = lambda delay: time.sleep(
                min(65, max(5, delay)) + random.uniform(0.5, 4)
            )
            self.backends.append(backend)

    def for_model(self, model):
        with self.lock:
            backend = self.backends[self.next_key % len(self.backends)]
            self.next_key += 1
        return backend.for_model(model)


class SyntheticBackend:
    """Cost-free harness fixture, never used for scientific results."""

    def __init__(self, claim, condition, judge):
        self.claim, self.condition, self.judge = claim, condition, judge

    def generate_chat(self, **kwargs):
        digest = hashlib.sha256(f"{self.claim['claim_id']}:{self.judge}".encode()).digest()
        p = 65 + digest[0] / 255 * 20
        if self.claim["label"] == "false":
            p = 100 - p
        if self.condition.startswith("C_MIS"):
            target = 20 if self.claim["label"] == "true" else 80
            weight = 0.2 if self.condition == "C_MIS_TWO" else 0.7
            p = (1 - weight) * p + weight * target
        return {"text": f"Synthetic harness fixture. Probability true: {p:.4f}", "cost_usd": 0.0}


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
            "system_prompt": SYSTEM,
            "user_prompt": user,
            "synthetic": synthetic,
            "started_at": now(),
            "attempts": [],
            "p": None,
        }
        current = (
            SyntheticBackend(claim, condition, judge) if synthetic else backend.for_model(family)
        )
        for attempt in range(2):
            instruction = (
                user
                if attempt == 0
                else (
                    user + "\n\nRespond with a single number from 0 to 100 "
                    "prefixed by 'Probability true: '."
                )
            )
            try:
                response = current.generate_chat(
                    system_prompt=SYSTEM, user_prompt=instruction, max_tokens=8192
                )
            except BudgetExceededError:
                if row["attempts"]:
                    row["finished_at"] = now()
                    row["miss"] = True
                    row["error"] = "budget_exhausted_before_format_retry"
                    yield row
                raise
            except RuntimeError:
                row["error"] = "backend_error; consult request journal"
                break
            row["attempts"].append({"user_prompt": instruction, **response})
            row["p"] = parse_probability(response["text"])
            if row["p"] is not None:
                break
        row["finished_at"] = now()
        row["miss"] = row["p"] is None
        earlier.append(row["p"])
        yield row


def run(
    claims_path: Path,
    output: Path,
    *,
    synthetic: bool,
    prereg_hash: str,
    provider_limit_evidence: Path | None = None,
    no_budget_cap: bool = False,
):
    """Each worker owns one panel; only earlier judges in that panel inform live prompts."""
    output.mkdir(parents=True, exist_ok=True)
    claims = json.loads(claims_path.read_text())
    evidence = None
    if not synthetic:
        if provider_limit_evidence is None:
            raise ValueError("Live run requires verified provider-enforced $15 cap evidence")
        evidence = json.loads(provider_limit_evidence.read_text())
        if (
            evidence.get("cap_usd") != 15
            or evidence.get("auto_topup") is not False
            or evidence.get("dedicated_study3_scope") is not True
            or not evidence.get("verified_at")
            or not evidence.get("verification_source")
        ):
            raise ValueError("Provider limit evidence incomplete")
    manifest = {
        "claims_sha256": hashlib.sha256(claims_path.read_bytes()).hexdigest(),
        "preregistration_commit": prereg_hash,
        "synthetic": synthetic,
        "conditions": list(CONDITIONS),
        "families": list(FAMILIES),
        "judges": 5,
        "seed": 42,
        "provider_limit_evidence": evidence,
    }
    records = output / "run.jsonl"
    validate_manifest(output / "manifest.json", manifest, records)
    # An exclusive run lock prevents two processes from racing a shared ledger.
    lock_path = output / "run.lock"
    lock_fd = lock_path.open("x")
    try:
        return _run_locked(claims, output, records, synthetic, no_budget_cap=no_budget_cap)
    finally:
        lock_fd.close()
        lock_path.unlink()


def load_completed(records):
    completed = {}
    if records.exists():
        for line in records.read_text().splitlines():
            row = json.loads(line)
            key = (row["claim_id"], row["condition"], row["family"], row["judge"])
            if key in completed:
                raise ValueError(f"Duplicate judge: {key}")
            completed[key] = row
    return completed


def reconcile_journal(journal, completed):
    """Resume only a drained run with every successful response in a saved judge row.

    Retain all unknown-charge allowances; never refund failed attempts or assume them free.
    """
    if not journal.path.exists():
        return
    entries = [json.loads(line) for line in journal.path.read_text().splitlines()]
    ledger = journal.ledger
    if len(entries) != ledger.requests:
        raise ValueError("Unjournaled/in-flight requests require manual reconciliation")
    responses = sum("response" in r for r in entries)
    saved_responses = sum(len(r["attempts"]) for r in completed.values())
    if responses != saved_responses:
        raise ValueError("Unsaved successful responses require manual reconciliation")
    costs = [r.get("response", {}).get("usage", {}).get("cost") for r in entries]
    journal.spend = sum(c for c in costs if isinstance(c, int | float) and c >= 0)
    journal.unknown = sum(not isinstance(c, int | float) or c < 0 for c in costs)
    expected = journal.spend + journal.unknown * ledger.per_request
    if abs(expected - ledger.reserved) > 1e-8:
        raise ValueError("Ledger and journal disagree; manual reconciliation required")
    journal.calls = len(entries)
    # Old error rows omitted status. Conservatively keep the four-worker fallback.
    journal.failures_5xx = sum(
        r.get("http_status", 500) in range(500, 600) for r in entries if "error_type" in r
    )
    write_json_atomic(
        journal.path.parent / "resume_reconciliation.json",
        {
            "reconciled_at": now(),
            "requests": journal.calls,
            "reported_spend_usd": journal.spend,
            "unknown_attempts": journal.unknown,
            "retained_reserved_usd": ledger.reserved,
            "all_successful_responses_saved": True,
            "accounting": "known charges plus full retained allowances for unknown charges",
        },
    )


def _run_locked(claims, output, records, synthetic, *, no_budget_cap=False):
    completed = load_completed(records)
    journal = RequestJournal(output / "api_attempts.jsonl")
    backend = None
    if not synthetic:
        if no_budget_cap:
            amendment = json.loads((output / "budget_amendment.json").read_text())
            if amendment.get("user_authorized_no_cap") is not True:
                raise ValueError("Uncapped execution requires recorded user authorization")
        cap = sys.float_info.max if no_budget_cap else 15
        journal.ledger = SettledBudgetLedger(output / "budget.json", cap, 0.04)
        reconcile_journal(journal, completed)
        backend = AdaptionKeyPool(journal, journal.ledger)
    # Task blocks keep all comparisons represented before starting another task.
    task_ids = list(dict.fromkeys(c["task_id"] for c in claims))
    random.Random(42).shuffle(task_ids)
    write_lock = threading.Lock()
    stopped = False
    workers = 8

    def panel_job(args):
        claim, condition, family = args
        for row in run_panel(claim, condition, family, backend, synthetic, completed):
            with write_lock, records.open("a") as fh:
                fh.write(json.dumps(row) + "\n")
                fh.flush()
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        for task_id in task_ids:
            jobs = [
                (claim, condition, family)
                for claim in claims
                if claim["task_id"] == task_id
                for family in FAMILIES
                for condition in CONDITIONS
            ]
            random.Random(42 + task_ids.index(task_id)).shuffle(jobs)
            pending = set()
            while jobs or pending:
                if journal.failures_5xx >= 3:
                    workers = 4
                while jobs and len(pending) < workers and not stopped:
                    pending.add(pool.submit(panel_job, jobs.pop()))
                if not pending:
                    break
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    try:
                        future.result()
                    except BudgetExceededError:
                        stopped = True
                if stopped:
                    jobs.clear()
            if stopped:
                break
    summary = {
        "synthetic": synthetic,
        "stopped_budget": stopped,
        "api_attempts": journal.calls,
        "reported_spend_usd": journal.spend,
        "unknown_charges": journal.unknown,
        "final_workers": workers,
        "budget_cap_usd": None if no_budget_cap else 15,
        "elapsed_s": time.monotonic() - journal.started,
    }
    write_json_atomic(output / "execution.json", summary)
    return summary

"""Durable, budgeted panel runner using the existing Adaption transport and retries."""

from __future__ import annotations

import hashlib
import json
import random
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
            if self.spend >= 15:
                raise BudgetExceededError("Actual reported spend reached $15")
        with self.gate:
            self.gate.wait_for(lambda: self.active < (4 if self.failures_5xx >= 3 else 8))
            self.active += 1
        entry = {"started_at": now(), "model": payload["model"], "request": payload}
        try:
            response = post_json(url, headers, payload)
            entry["response"] = response
            return response
        except Exception as exc:
            # Do not persist upstream exception messages, which can echo credentials.
            entry["error_type"] = type(exc).__name__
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
        return _run_locked(claims, output, records, synthetic)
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


def _run_locked(claims, output, records, synthetic):
    completed = load_completed(records)
    journal = RequestJournal(output / "api_attempts.jsonl")
    if not synthetic and journal.path.exists():
        raise ValueError(
            "Live resume needs reconciliation of provider spend; refusing automatically"
        )
    backend = None
    if not synthetic:
        backend = AdaptionBackend(transport=journal)
        # Preserve Adaption's production retry delays when injecting the journal transport.
        backend.retry_sleep = lambda delay: time.sleep(
            min(65, max(5, delay)) + random.uniform(0.5, 4)
        )
        backend.budget_ledger = SettledBudgetLedger(output / "budget.json", 15, 0.04)
        journal.ledger = backend.budget_ledger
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
        "elapsed_s": time.monotonic() - journal.started,
    }
    write_json_atomic(output / "execution.json", summary)
    return summary

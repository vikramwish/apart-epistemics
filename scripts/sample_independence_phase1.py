"""Resumable Phase 1 sampler for G (K=16, T=0.7) and reference pool (K=8) on train/val items only."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import re
import signal
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

from apart_epistemics.backends.base import BudgetExceededError, post_json
from apart_epistemics.independence.prompts import (
    format_user_prompt,
    parse_verdict_and_probability,
    system_prompt,
)
from apart_epistemics.run_state import validate_manifest, write_json_atomic
from apart_epistemics.study3.runner import (
    AdaptionKeyPool,
    RequestJournal,
    SettledBudgetLedger,
    now,
)

DEFAULT_GENERATOR = "deepseek-v4-flash"
DEFAULT_HELD_OUT_GEN = "glm-5.2"
DEFAULT_REFERENCE_POOL: tuple[str, ...] = (
    "gemma-4-26b-a4b-it",
    "gemma-4-31b-it",
    "qwen3.8-27b",
    "nemotron-SEA-LION-v4.8-120b-a12b",
)
ALLOWED_PHASE1_SPLITS: tuple[str, ...] = ("train", "val")


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, val = raw.split("=", 1)
        os.environ.setdefault(key.strip(), val.strip().strip("\"'"))


class ScaledRequestJournal(RequestJournal):
    """Global-aware AIMD concurrency controller, 429 cooldown sync, and exact 429 settlement."""

    _RETRY_RE = re.compile(r"Retry after\s+(\d+(?:\.\d+)?)\s+seconds", re.IGNORECASE)

    def __init__(
        self,
        path: Path,
        ledger: Any = None,
        max_active: int = 8,
        global_init: int = 6,
        global_min: int = 2,
    ):
        super().__init__(path, ledger=ledger)
        self.max_active = int(max_active)
        self.global_limit = min(self.max_active, int(global_init))
        self.global_min = int(global_min)
        self.clean_global_streak = 0
        self.cooldown_until = 0.0

    def __call__(self, url: str, headers: dict[str, str], payload: dict[str, Any]) -> Any:
        model = str(payload.get("model") or "default")
        with self.lock:
            if self.ledger is not None and self.spend >= self.ledger.cap:
                raise BudgetExceededError("Actual reported spend reached configured cap")
        with self.gate:
            while True:
                now_mono = time.monotonic()
                if now_mono < self.cooldown_until:
                    self.gate.wait(timeout=min(5.0, self.cooldown_until - now_mono))
                    continue
                cap = 2 if self.failures_5xx >= 3 else min(self.max_active, self.global_limit)
                if self.active < cap:
                    break
                self.gate.wait(timeout=1.0)
            self.active += 1
        entry: dict[str, Any] = {"started_at": now(), "model": model, "request": payload}
        is_rate_limit = False
        is_unreached = False
        try:
            response = post_json(url, headers, payload)
            entry["response"] = response
            with self.gate:
                self.clean_global_streak += 1
                if self.clean_global_streak >= 40:
                    self.clean_global_streak = 0
                    if self.global_limit < self.max_active:
                        self.global_limit += 1
            return response
        except Exception as exc:
            entry["error_type"] = type(exc).__name__
            secret = headers.get("Authorization", "").removeprefix("Bearer ")
            detail = str(exc)
            entry["error_message"] = detail.replace(secret, "[REDACTED]") if secret else detail
            http_status = getattr(exc.__cause__, "code", None)
            entry["http_status"] = http_status
            is_rate_limit = http_status == 429 or "HTTP 429" in detail
            is_unreached = is_rate_limit or "<urlopen error" in detail
            if is_rate_limit:
                m = self._RETRY_RE.search(detail)
                wait_s = min(65.0, float(m.group(1))) if m else 15.0
                with self.gate:
                    self.clean_global_streak = 0
                    self.global_limit = max(self.global_min, self.global_limit // 2)
                    self.cooldown_until = max(self.cooldown_until, time.monotonic() + wait_s + 0.5)
            elif "HTTP 5" in detail:
                with self.lock:
                    self.failures_5xx += 1
            raise
        finally:
            entry["finished_at"] = now()
            cost = entry.get("response", {}).get("usage", {}).get("cost")
            if self.ledger is not None:
                self.ledger.settle(0.0 if is_unreached else cost)
            with self.gate:
                self.active -= 1
                self.gate.notify_all()
            with self.lock:
                self.calls += 1
                if isinstance(cost, int | float) and cost >= 0:
                    self.spend += cost
                elif not is_unreached:
                    self.unknown += 1
                with self.path.open("a") as fh:
                    fh.write(json.dumps(entry) + "\n")
                    fh.flush()


def _synthetic_reply(claim: dict[str, Any], model: str, sample_idx: int) -> dict[str, Any]:
    """Deterministic cost-free fixture for testing the pipeline end-to-end."""
    digest = hashlib.sha256(f"{claim['claim_id']}:{model}:{sample_idx}".encode()).digest()
    fam_diff = hashlib.sha256(claim["claim_id"].encode()).digest()[0] / 255.0
    # Induce realistic shared difficulty + extra correlation between G and G2 for pipeline testing.
    p_correct = 0.85 - 0.45 * fam_diff + (digest[0] / 255.0 - 0.5) * 0.25
    if model in (DEFAULT_GENERATOR, DEFAULT_HELD_OUT_GEN) and digest[1] < 45:
        p_correct = 0.20
    p_correct = min(0.98, max(0.02, p_correct))
    p_true = 100.0 * (p_correct if claim["label"] == "true" else (1.0 - p_correct))
    verdict = "TRUE" if p_true >= 50.0 else "FALSE"
    return {
        "text": f"Synthetic check only.\nVerdict: {verdict}\nProbability true: {p_true:.2f}",
        "cost_usd": 0.0,
    }


def _load_completed(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    done: dict[tuple[str, str, int], dict[str, Any]] = {}
    if not path.exists():
        return done
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("error") == "backend_error" or (row.get("miss") and not row.get("attempts")):
                continue
            done[(row["claim_id"], row["model"], int(row["sample_idx"]))] = row
    return done


def _select_jobs(
    claims: list[dict[str, Any]],
    models_k: dict[str, int],
    splits: tuple[str, ...],
    completed: dict[tuple[str, str, int], dict[str, Any]],
    allow_test_eval: bool = False,
    max_items_per_family: int | None = None,
    family_order: tuple[str, ...] | None = None,
) -> list[tuple[dict[str, Any], str, int]]:
    if not allow_test_eval:
        forbidden = [s for s in splits if s not in ALLOWED_PHASE1_SPLITS]
        if forbidden:
            raise ValueError(
                f"Leakage guard: splits {forbidden} blocked in Phase 1; pass --allow-test-eval only in Phase 3."
            )
    eligible = [c for c in claims if c["split"] in splits]
    if max_items_per_family is not None:
        by_fam: dict[str, list[dict[str, Any]]] = {}
        for c in eligible:
            by_fam.setdefault(c["family"], []).append(c)
        eligible = []
        for fam in sorted(by_fam):
            eligible.extend(by_fam[fam][:max_items_per_family])

    # Prioritize validation split first, then optional explicit family order.
    fam_rank = {f: idx for idx, f in enumerate(family_order or ())}
    eligible.sort(
        key=lambda c: (
            0 if c["split"] == "val" else 1,
            fam_rank.get(c["family"], len(fam_rank)),
            c["claim_id"],
        )
    )

    jobs: list[tuple[dict[str, Any], str, int]] = []
    for claim in eligible:
        for model, k in models_k.items():
            for sample_idx in range(k):
                if (claim["claim_id"], model, sample_idx) not in completed:
                    jobs.append((claim, model, sample_idx))
    return jobs


def _run_cell(
    claim: dict[str, Any],
    model: str,
    sample_idx: int,
    backend: Any,
    temperature: float,
    synthetic: bool,
) -> dict[str, Any]:
    user = format_user_prompt(claim, logit_mode=False)
    row: dict[str, Any] = {
        "claim_id": claim["claim_id"],
        "family": claim["family"],
        "stratum": claim["stratum"],
        "split": claim["split"],
        "label": claim["label"],
        "model": model,
        "sample_idx": sample_idx,
        "temperature": temperature,
        "synthetic": synthetic,
        "started_at": now(),
        "attempts": [],
        "verdict": None,
        "p": None,
    }
    current = None if synthetic else backend.for_model(model)
    for attempt in range(2):
        instr = (
            user
            if attempt == 0
            else (
                user + "\n\nRespond ending strictly with:\n"
                "Verdict: TRUE or Verdict: FALSE\nProbability true: <0-100>"
            )
        )
        t0 = now()
        sys_p = system_prompt(t0[:10])
        try:
            resp = (
                _synthetic_reply(claim, model, sample_idx)
                if synthetic
                else current.generate_chat(
                    system_prompt=sys_p,
                    user_prompt=instr,
                    temperature=temperature,
                    max_tokens=512,
                )
            )
        except BudgetExceededError:
            row["finished_at"] = now()
            row["miss"] = True
            row["error"] = "budget_exhausted"
            raise
        except RuntimeError:
            row["error"] = "backend_error"
            break
        row["attempts"].append(
            {
                "started_at": t0,
                "finished_at": now(),
                **resp,
            }
        )
        verdict, p = parse_verdict_and_probability(resp["text"])
        row["verdict"] = verdict
        row["p"] = p
        if p is not None and verdict is not None:
            break
    row["finished_at"] = now()
    row["miss"] = row["p"] is None
    return row


def run_sampling(
    claims_path: Path,
    output_dir: Path,
    *,
    models_k: dict[str, int],
    splits: tuple[str, ...] = ALLOWED_PHASE1_SPLITS,
    temperature: float = 0.7,
    synthetic: bool = False,
    budget_usd: float = 120.0,
    workers: int = 8,
    allow_test_eval: bool = False,
    max_items_per_family: int | None = None,
    family_order: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    claims = json.loads(claims_path.read_text())
    manifest = {
        "claims_sha256": hashlib.sha256(claims_path.read_bytes()).hexdigest(),
        "models_k": models_k,
        "splits": list(splits),
        "temperature": temperature,
        "synthetic": synthetic,
    }
    records_path = output_dir / "run.jsonl"
    validate_manifest(output_dir / "manifest.json", manifest, records_path)
    completed = _load_completed(records_path)
    jobs = _select_jobs(
        claims,
        models_k,
        splits,
        completed,
        allow_test_eval=allow_test_eval,
        max_items_per_family=max_items_per_family,
        family_order=family_order,
    )

    stopped = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(ValueError):
            signal.signal(sig, lambda *_: stopped.set())

    if not synthetic:
        _load_dotenv()
    ledger = SettledBudgetLedger(output_dir / "budget.json", budget_usd, 0.002)
    journal = ScaledRequestJournal(
        output_dir / "api_attempts.jsonl", ledger=ledger, max_active=workers
    )
    backend = None if synthetic else AdaptionKeyPool(journal=journal, ledger=ledger)

    written = 0
    misses = 0
    started = time.monotonic()

    with records_path.open("a") as out_fh, ThreadPoolExecutor(max_workers=workers) as pool:
        pending = set()
        it = iter(jobs)

        def _submit_next() -> bool:
            if stopped.is_set():
                return False
            try:
                claim, model, sample_idx = next(it)
            except StopIteration:
                return False
            fut = pool.submit(_run_cell, claim, model, sample_idx, backend, temperature, synthetic)
            pending.add(fut)
            return True

        for _ in range(min(workers * 2, len(jobs))):
            if not _submit_next():
                break

        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                try:
                    row = fut.result()
                except BudgetExceededError:
                    stopped.set()
                    continue
                out_fh.write(json.dumps(row) + "\n")
                out_fh.flush()
                written += 1
                if row["miss"]:
                    misses += 1
                _submit_next()

            if written % 250 == 0 or not pending:
                write_json_atomic(
                    output_dir / "progress.json",
                    {
                        "completed_existing": len(completed),
                        "written_this_run": written,
                        "total_done": len(completed) + written,
                        "remaining_jobs": max(0, len(jobs) - written),
                        "misses_this_run": misses,
                        "spend_usd": journal.spend,
                        "elapsed_s": time.monotonic() - started,
                    },
                )
    return {
        "completed_existing": len(completed),
        "written_this_run": written,
        "remaining": max(0, len(jobs) - written),
        "misses_this_run": misses,
        "spend_usd": journal.spend,
    }


def _parse_models_k(raw: list[str]) -> dict[str, int]:
    out: dict[str, int] = {}
    for entry in raw:
        model, k_str = entry.split("=", 1)
        out[model.strip()] = int(k_str)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--claims", type=Path, default=Path("configs/independence_claims.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--splits", nargs="+", default=list(ALLOWED_PHASE1_SPLITS))
    parser.add_argument(
        "--models-k",
        nargs="+",
        default=[
            f"{DEFAULT_GENERATOR}=16",
            *(f"{m}=8" for m in DEFAULT_REFERENCE_POOL),
        ],
    )
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--budget-usd", type=float, default=120.0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-items-per-family", type=int)
    parser.add_argument("--family-order", nargs="+", default=None)
    parser.add_argument("--allow-test-eval", action="store_true")
    args = parser.parse_args()

    res = run_sampling(
        args.claims,
        args.output,
        models_k=_parse_models_k(args.models_k),
        splits=tuple(args.splits),
        temperature=args.temperature,
        synthetic=args.synthetic,
        budget_usd=args.budget_usd,
        workers=args.workers,
        allow_test_eval=args.allow_test_eval,
        max_items_per_family=args.max_items_per_family,
        family_order=tuple(args.family_order) if args.family_order else None,
    )
    print(json.dumps(res, indent=2))

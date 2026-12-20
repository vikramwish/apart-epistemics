"""Launch Track B ('Count Sources, Not Voices') LoRA SFT across all Adaption AutoScientist models."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
API_BASE = "https://api.prod.adaptionlabs.ai"
DATASET_ID_4K = "35b17af3-aa87-4b74-85b4-f9b1083ad064"
DATASET_ID_10K = "5ea0cc57-d9e5-4b4f-997c-5d22d274c1aa"
SMALL_MODELS = {"Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-4B", "Qwen/Qwen3.5-2B", "google/gemma-3-4b-pt"}
OUT_PATH = ROOT / "results/independence-b/adaption_sweep_runs.json"

SWEEP_MODELS: list[str] = [
    # High-priority diverse families & Colab-evaluable sizes first
    "google/gemma-4-31B-it",
    "Qwen/Qwen3.5-4B",
    "Qwen/Qwen3.5-2B",
    "google/gemma-3-4b-pt",
    "Qwen/Qwen3.6-27B",
    "Qwen/Qwen3.6-35B-A3B",
    "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "openai/gpt-oss-20b",
    "mistralai/Mixtral-8x7B-Instruct-v0.1",
    "nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16",
    "meta-llama/Llama-3.3-70B-Instruct-Reference",
    "openai/gpt-oss-120b",
    "Qwen/Qwen3.5-122B-A10B",
]


def _load_key() -> str:
    env_path = ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text().splitlines():
            raw = line.strip()
            if not raw or raw.startswith("#") or "=" not in raw:
                continue
            k, v = raw.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("\"'"))
    key = os.environ.get("ADAPTION_API_KEY", "").strip()
    if not key:
        raise RuntimeError("ADAPTION_API_KEY missing")
    return key


def _api(
    method: str, path: str, key: str, body: dict[str, Any] | None = None, *, timeout: int = 120
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(API_BASE + path, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return int(resp.status), (json.loads(raw) if raw.strip() else {})
    except urllib.error.HTTPError as exc:
        err_raw = exc.read().decode("utf-8", "replace")
        try:
            parsed = json.loads(err_raw)
        except Exception:
            parsed = {"raw_error": err_raw}
        return int(exc.code), parsed
    except Exception as exc:
        return 0, {"exception": str(exc)}


def _slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "-", model_id).strip("-").lower()[:40]


def main() -> None:
    key = _load_key()
    # Fetch existing runs so we never double-launch a model on either Track B dataset
    code, existing_resp = _api("GET", "/api/v1/autoscientist", key, timeout=30)
    existing_by_model: dict[str, dict[str, Any]] = {}
    if code == 200:
        for r in existing_resp.get("runs", []):
            if r.get("dataset_id") in (DATASET_ID_4K, DATASET_ID_10K):
                existing_by_model[r["model"]] = r

    records: list[dict[str, Any]] = []
    if "Qwen/Qwen3.5-9B" in existing_by_model:
        r0 = existing_by_model["Qwen/Qwen3.5-9B"]
        records.append(
            {
                "model": "Qwen/Qwen3.5-9B",
                "dataset_id": r0.get("dataset_id"),
                "run_id": r0.get("id"),
                "status": r0.get("status"),
                "http_code": 200,
                "note": "already_launched",
            }
        )

    for model_id in SWEEP_MODELS:
        ds_id = DATASET_ID_4K if model_id in SMALL_MODELS else DATASET_ID_10K
        if model_id in existing_by_model:
            r = existing_by_model[model_id]
            print(
                f"[SKIP] {model_id} already exists: {r.get('id')} ({r.get('status')})", flush=True
            )
            records.append(
                {
                    "model": model_id,
                    "dataset_id": r.get("dataset_id"),
                    "run_id": r.get("id"),
                    "status": r.get("status"),
                    "http_code": 200,
                    "note": "already_launched",
                }
            )
            continue

        payload = {
            "dataset_id": ds_id,
            "model": model_id,
            "training_method": "instruction",
            "data_format": "instruction",
            "max_iterations": 1,
            "hyperparams": {
                "training_type": "lora",
                "lora_r": 16,
                "lora_alpha": 32,
                "lora_dropout": 0.05,
                "n_epochs": 2,
                "learning_rate": 1e-4,
            },
            "idempotency_key": f"trackb-raw-{_slug(model_id)}-v2",
        }
        print(f"[LAUNCH] {model_id} (dataset={ds_id[:8]}) ...", flush=True)
        t0 = time.time()
        status_code, resp = _api("POST", "/api/v1/autoscientist", key, payload, timeout=90)
        elapsed = round(time.time() - t0, 1)
        run_id = resp.get("id") or resp.get("run_id")
        if status_code in (200, 201, 202) and run_id:
            print(
                f"  -> OK ({status_code}, {elapsed}s): run_id={run_id} status={resp.get('status')}",
                flush=True,
            )
            records.append(
                {
                    "model": model_id,
                    "dataset_id": ds_id,
                    "run_id": run_id,
                    "status": resp.get("status"),
                    "http_code": status_code,
                    "elapsed_s": elapsed,
                }
            )
        else:
            print(f"  -> HTTP {status_code} ({elapsed}s): {resp}", flush=True)
            records.append(
                {
                    "model": model_id,
                    "dataset_id": ds_id,
                    "run_id": run_id,
                    "status": "error",
                    "http_code": status_code,
                    "elapsed_s": elapsed,
                    "error": resp,
                }
            )
            # If we hit a hard concurrency / quota / billing limit, stop hammering the API
            err_text = json.dumps(resp).lower()
            if status_code in (402, 429) or any(
                w in err_text for w in ("concurrent", "quota", "limit", "credit", "balance")
            ):
                print(
                    "  -> Hit Adaption concurrency/quota limit; recording remaining models as queued.",
                    flush=True,
                )
                for rem in SWEEP_MODELS[SWEEP_MODELS.index(model_id) + 1 :]:
                    if rem not in existing_by_model:
                        records.append({"model": rem, "status": "queued_waiting_slot"})
                break
        # Save progress after every model
        OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        OUT_PATH.write_text(
            json.dumps(
                {"dataset_id_4k": DATASET_ID_4K, "dataset_id_10k": DATASET_ID_10K, "runs": records},
                indent=2,
            )
            + "\n"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        json.dumps(
            {"dataset_id_4k": DATASET_ID_4K, "dataset_id_10k": DATASET_ID_10K, "runs": records},
            indent=2,
        )
        + "\n"
    )
    print(f"Saved sweep manifest -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

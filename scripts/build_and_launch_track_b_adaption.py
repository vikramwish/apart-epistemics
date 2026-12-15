"""Build Track B synthetic provenance dataset and launch Qwen/Qwen3.5-9B LoRA on Adaption Labs."""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from apart_epistemics.independence.track_b import generate_track_b_worlds

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/independence-b"
API_BASE = "https://api.prod.adaptionlabs.ai"


def _load_api_key() -> str:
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
        raise RuntimeError("ADAPTION_API_KEY missing in environment/.env")
    return key


def _api_json(
    method: str, path: str, key: str, body: dict[str, Any] | None = None
) -> dict[str, Any]:
    url = API_BASE + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {key}",
        "Accept": "application/json",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"{method} {path} -> HTTP {exc.code}: {err_body}") from exc


def build_datasets() -> tuple[Path, dict[str, Any]]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    splits = {
        "train": generate_track_b_worlds("train", 4000, seed=20261215),
        "val": generate_track_b_worlds("val", 600, seed=20261216),
        "test": generate_track_b_worlds("test", 1000, seed=20261217),
    }

    manifest: dict[str, Any] = {"splits": {}}
    for name, worlds in splits.items():
        p = OUT_DIR / f"track_b_{name}.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for w in worlds:
                fh.write(json.dumps(w.to_dict()) + "\n")
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
        manifest["splits"][name] = {"n": len(worlds), "path": str(p), "sha256": sha}

    # Build Adaption instruction SFT JSONL (exact proper log-score against sampled truth)
    sft_path = OUT_DIR / "track_b_train_sft.jsonl"
    with sft_path.open("w", encoding="utf-8") as fh:
        for w in splits["train"]:
            prompt = f"{w.system_prompt}\n\n{w.user_prompt}"
            completion = "Verdict: TRUE" if w.sampled_truth == 1 else "Verdict: FALSE"
            fh.write(json.dumps({"prompt": prompt, "completion": completion}) + "\n")

    sft_bytes = sft_path.read_bytes()
    manifest["sft_train"] = {
        "n": len(splits["train"]),
        "path": str(sft_path),
        "bytes": len(sft_bytes),
        "sha256": hashlib.sha256(sft_bytes).hexdigest(),
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        f"Built Track B datasets: train=4000, val=600, test=1000; SFT={len(sft_bytes) / 1024:.1f} KB"
    )
    return sft_path, manifest


def upload_and_launch(sft_path: Path) -> dict[str, Any]:
    key = _load_api_key()
    raw_bytes = sft_path.read_bytes()
    sha = hashlib.sha256(raw_bytes).hexdigest()
    dataset_name = "independence-track-b-provenance-4000"

    # 1. Initiate presigned upload
    init_resp = _api_json(
        "POST",
        "/api/v1/datasets/upload/initiate",
        key,
        {"name": dataset_name, "file_format": "jsonl"},
    )
    print("Initiate upload keys:", sorted(init_resp.keys()))
    upload_url = (
        init_resp.get("upload_url") or init_resp.get("presigned_url") or init_resp.get("url")
    )
    s3_key = init_resp.get("s3_key") or init_resp.get("key")
    dataset_id = init_resp.get("dataset_id") or init_resp.get("id")
    if not upload_url:
        raise RuntimeError(f"No upload_url in initiate response: {init_resp}")

    # 2. PUT bytes to presigned URL
    put_req = urllib.request.Request(
        upload_url,
        data=raw_bytes,
        headers={"Content-Type": "application/octet-stream"},
        method="PUT",
    )
    with urllib.request.urlopen(put_req, timeout=60) as put_resp:
        print(f"S3 PUT status: {put_resp.status}")

    # 3. Complete upload
    if dataset_id:
        comp_resp = _api_json(
            "POST",
            f"/api/v1/datasets/{dataset_id}/upload/complete",
            key,
            {"file_size_bytes": len(raw_bytes), "sha256": sha},
        )
    else:
        comp_resp = _api_json(
            "POST",
            "/api/v1/datasets/upload/complete",
            key,
            {
                "s3_key": s3_key,
                "name": dataset_name,
                "file_format": "jsonl",
                "file_size_bytes": len(raw_bytes),
                "sha256": sha,
            },
        )
        dataset_id = comp_resp.get("dataset_id") or comp_resp.get("id")
    print("Upload complete:", comp_resp)

    # 4. Wait for dataset ingestion to succeed
    for _ in range(30):
        st = _api_json("GET", f"/api/v1/datasets/{dataset_id}/status", key)
        status = str(st.get("status", "")).lower()
        print(f"Dataset {dataset_id} status: {status}")
        if status in ("succeeded", "ready", "completed"):
            break
        if status in ("failed", "error"):
            raise RuntimeError(f"Dataset processing failed: {st}")
        time.sleep(5)

    # 5. Launch AutoScientist LoRA SFT on Qwen/Qwen3.5-9B
    run_payload = {
        "dataset_id": dataset_id,
        "model": "Qwen/Qwen3.5-9B",
        "training_method": "instruction",
        "data_format": "instruction",
        "column_mapping": {"prompt": "prompt", "completion": "completion"},
        "max_iterations": 1,
        "hyperparams": {
            "training_type": "lora",
            "lora_r": 16,
            "lora_alpha": 32,
            "lora_dropout": 0.05,
            "n_epochs": 2,
            "learning_rate": 1e-4,
        },
        "idempotency_key": f"trackb-qwen35-9b-{sha[:12]}",
    }
    run_resp = _api_json("POST", "/api/v1/autoscientist", key, run_payload)
    print("Launched Adaption AutoScientist run:", json.dumps(run_resp, indent=2))
    out_meta = {
        "dataset_id": dataset_id,
        "dataset_name": dataset_name,
        "upload_complete": comp_resp,
        "autoscientist_run": run_resp,
    }
    (OUT_DIR / "adaption_run.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    return out_meta


if __name__ == "__main__":
    sft_file, _ = build_datasets()
    upload_and_launch(sft_file)

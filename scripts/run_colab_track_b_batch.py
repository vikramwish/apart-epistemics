"""Batch-evaluate all completed Track B Adaption LoRA adapters on Colab A100."""

from __future__ import annotations

import gc
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

OUT_DIR = Path("/content/trackb_eval_outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPTER_DIR = Path("/content/trackb_adapters")
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
TOKEN_FILE = Path("/content/.adaption_token")

MODELS: list[tuple[str, str, str, bool, int]] = [
    # (slug, hf_model_id, adaption_run_id, load_4bit, batch_size)
    ("qwen35_9b", "Qwen/Qwen3.5-9B", "157b6e8c-b11e-4de0-a809-d395b9ccdc5c", False, 12),
    ("qwen35_4b", "Qwen/Qwen3.5-4B", "1d66f1fa-92b8-4f9d-8c9c-d8ca9b83e9ec", False, 16),
    ("qwen35_2b", "Qwen/Qwen3.5-2B", "0033fdd2-2bd8-443a-8263-422457be8102", False, 24),
    ("gemma3_4b_pt", "google/gemma-3-4b-pt", "9e4c0ec9-8b59-4be2-84d2-92e81db80d6d", False, 16),
    ("gemma4_31b_it", "google/gemma-4-31B-it", "5a048f72-3ee1-417b-b149-da3c52968894", True, 6),
    ("qwen36_27b", "Qwen/Qwen3.6-27B", "ddfa6ef4-2a95-4637-bd16-38b5abf25801", True, 6),
]


def download_adapters(token: str) -> None:
    for slug, _hf_id, run_id, _q4, _bs in MODELS:
        dst = ADAPTER_DIR / f"{slug}.tar.gz"
        if dst.exists() and dst.stat().st_size > 1000:
            print(
                f"[SKIP DL] {slug} already downloaded ({dst.stat().st_size / 1e6:.1f} MB)",
                flush=True,
            )
            continue
        print(f"[DL] {slug} ({run_id[:8]}) ...", flush=True)
        req = urllib.request.Request(
            f"https://api.prod.adaptionlabs.ai/api/v1/autoscientist/{run_id}/download",
            headers={"Authorization": f"Bearer {token}"},
        )
        n = 0
        with urllib.request.urlopen(req, timeout=300) as r, dst.open("wb") as fh:
            while chunk := r.read(1 << 20):
                fh.write(chunk)
                n += len(chunk)
        print(f"  -> {n / 1e6:.1f} MB", flush=True)


def main() -> None:
    if TOKEN_FILE.exists():
        token = TOKEN_FILE.read_text().strip()
        try:
            download_adapters(token)
        finally:
            TOKEN_FILE.unlink(missing_ok=True)
            print("Removed ephemeral token file.", flush=True)

    summary = []
    for slug, hf_id, _run_id, load_4bit, bs in MODELS:
        out_path = OUT_DIR / f"track_b_eval_{slug}.json.gz"
        if out_path.exists():
            print(f"[SKIP EVAL] {slug} already scored.", flush=True)
            continue
        adapter_tar = ADAPTER_DIR / f"{slug}.tar.gz"
        if not adapter_tar.exists():
            print(f"[MISSING ADAPTER] {slug}", flush=True)
            continue
        cmd = [
            sys.executable,
            "/content/run_colab_track_b_eval.py",
            "--payload",
            "/content/track_b_eval_payload.json.gz",
            "--model-id",
            hf_id,
            "--adapter",
            str(adapter_tar),
            "--out",
            str(out_path),
            "--batch-size",
            str(bs),
        ]
        if load_4bit:
            cmd.append("--load-4bit")
        print(f"\n=== Evaluating Track B: {slug} ({hf_id}, 4bit={load_4bit}) ===", flush=True)
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        ok = rc == 0 and out_path.exists()
        print(f"=== Result {slug}: ok={ok} (rc={rc}) ===", flush=True)
        summary.append({"slug": slug, "model_id": hf_id, "ok": ok, "rc": rc})
        gc.collect()

    (OUT_DIR / "batch_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nBatch Track B evaluation complete:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()

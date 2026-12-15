"""Colab GPU evaluator for Track B (base Qwen/Qwen3.5-9B vs Adaption LoRA adapter)."""

from __future__ import annotations

import gzip
import json
import tarfile
import time
import zipfile
from pathlib import Path

import torch
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoTokenizer,
)

PAYLOAD_PATH = Path("/content/track_b_eval_payload.json.gz")
ADAPTER_ARCHIVE_CANDIDATES = [
    Path("/content/track_b_adapter.zip"),
    Path("/content/track_b_adapter.tar.gz"),
    Path("/content/track_b_adapter"),
]
OUT_PATH = Path("/content/track_b_eval_outputs.json.gz")


def resolve_adapter_dir() -> Path:
    extract_root = Path("/content/track_b_adapter_extracted")
    for cand in ADAPTER_ARCHIVE_CANDIDATES:
        if not cand.exists():
            continue
        if cand.is_dir():
            extract_root = cand
            break
        extract_root.mkdir(parents=True, exist_ok=True)
        if cand.suffix == ".zip":
            with zipfile.ZipFile(cand, "r") as zf:
                zf.extractall(extract_root)
        else:
            with tarfile.open(cand, "r:*") as tf:
                tf.extractall(extract_root)
        break
    # Locate directory containing adapter_config.json
    for cfg in extract_root.rglob("adapter_config.json"):
        return cfg.parent
    raise FileNotFoundError(f"Could not find adapter_config.json under {extract_root}")


def format_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    try:
        rendered = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    return rendered + "Verdict:"


def verdict_token_ids(tokenizer) -> tuple[int, int]:
    t_ids = tokenizer.encode(" TRUE", add_special_tokens=False)
    f_ids = tokenizer.encode(" FALSE", add_special_tokens=False)
    return int(t_ids[0]), int(f_ids[0])


def score_prompts(model, tokenizer, prompts: list[str], batch_size: int = 8) -> list[float]:
    model.eval()
    tid, fid = verdict_token_ids(tokenizer)
    formatted = [format_prompt(tokenizer, p) for p in prompts]
    out: list[float] = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(formatted), batch_size):
            batch = formatted[start : start + batch_size]
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            probs = torch.softmax(pair, dim=-1)[:, 0].cpu().tolist()
            out.extend(round(float(p), 6) for p in probs)
            if (start // batch_size) % 25 == 0:
                print(
                    f"  Scored {min(start + batch_size, len(formatted))}/{len(formatted)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return out


def main() -> None:
    print(f"CUDA: {torch.cuda.get_device_name(0)}", flush=True)
    with gzip.open(PAYLOAD_PATH, "rt", encoding="utf-8") as gz:
        payload = json.load(gz)

    model_id = payload["model_id"]
    adapter_dir = resolve_adapter_dir()
    print(f"Loading base model {model_id} and adapter from {adapter_dir}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(adapter_dir))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    cfg = AutoConfig.from_pretrained(model_id)
    archs = getattr(cfg, "architectures", None) or []
    if any("ConditionalGeneration" in a for a in archs):
        base_model = AutoModelForImageTextToText.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )

    sections = {
        "test_worlds": [x["prompt"] for x in payload["test_worlds"]],
        "study4_recall": [x["prompt"] for x in payload["study4_recall"]],
        "copy_probes": [x["prompt"] for x in payload["copy_probes"]],
    }

    results: dict[str, dict[str, list[float]]] = {"base": {}, "track_b": {}}
    print("=== Scoring BASE model ===", flush=True)
    for sec, prompts in sections.items():
        print(f"[base] {sec} (n={len(prompts)})", flush=True)
        results["base"][sec] = score_prompts(base_model, tokenizer, prompts)

    print("=== Attaching Track B LoRA adapter ===", flush=True)
    tuned_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    for sec, prompts in sections.items():
        print(f"[track_b] {sec} (n={len(prompts)})", flush=True)
        results["track_b"][sec] = score_prompts(tuned_model, tokenizer, prompts)

    with gzip.open(OUT_PATH, "wt", encoding="utf-8") as gz:
        json.dump({"model_id": model_id, "scores": results}, gz)
    print(f"Saved Track B evaluation outputs -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()

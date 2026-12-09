"""Colab Pro A100 lambda sweep for Phase 2 (O*_w at lam=1, 4, 8 and O_hard at lam=4).

Strictly train+val only (zero test items). Reuses helper logic from run_colab_independence.py.
"""

from __future__ import annotations

import gc
import gzip
import itertools
import json
import random
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

PAYLOAD_CANDIDATES = [
    Path("/content/colab_train_val_payload.json.gz"),
    Path("/colab_train_val_payload.json.gz"),
    Path("colab_train_val_payload.json.gz"),
]
OUT_DIR = Path("/content/outputs_sweep")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_gpu_config() -> tuple[int, int, bool, int]:
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
    if vram_gb >= 60.0:
        return 8, 4, False, 16
    if vram_gb >= 35.0:
        return 8, 4, True, 16
    return 4, 8, True, 16


def format_prompt(tokenizer, system_text: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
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


def recompute_histogram_weights(rows: list[dict], lam: float) -> list[dict]:
    copied = [dict(r) for r in rows]
    w_sorted = sorted(1.0 + lam * float(r["e_G"]) for r in copied)
    for r, w_val in zip(
        sorted(copied, key=lambda x: (x["d"], x["claim_id"])), w_sorted, strict=True
    ):
        r["w_hard"] = w_val
    return copied


def score_logits(
    model, tokenizer, rows: list[dict], model_id: str, batch_size: int = 16
) -> list[dict]:
    model.eval()
    tid, fid = verdict_token_ids(tokenizer)
    prompts = [format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in rows]
    out = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            batch_r = rows[start : start + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            probs = torch.softmax(pair, dim=-1)[:, 0].cpu().tolist()
            for r, p_true in zip(batch_r, probs, strict=True):
                out.append(
                    {
                        "claim_id": r["claim_id"],
                        "family": r["family"],
                        "model": model_id,
                        "split": r["split"],
                        "label": r["label"],
                        "p_true": float(p_true),
                        "p": float(100.0 * p_true),
                        "sample_idx": 0,
                    }
                )
    return out


def eval_preds(preds: list[dict], item_stats: dict, family_filter: str | None = None) -> dict:
    valid = [
        p
        for p in preds
        if p["claim_id"] in item_stats
        and (family_filter is None or p.get("family") == family_filter)
    ]
    probs = np.array([float(p["p_true"]) for p in valid], dtype=float)
    targets = np.array([1.0 if p["label"] == "true" else 0.0 for p in valid], dtype=float)
    correct = ((probs >= 0.5) == (targets == 1.0)).astype(float)
    brier = float(np.mean((probs - targets) ** 2))
    acc = float(np.mean(correct))

    ece = 0.0
    conf = np.maximum(probs, 1.0 - probs)
    bins = np.linspace(0.5, 1.0, 11)
    for lo, hi in itertools.pairwise(bins):
        mask = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
        if np.any(mask):
            ece += float(np.mean(mask) * abs(np.mean(correct[mask]) - np.mean(conf[mask])))

    e_g = np.array([float(item_stats[p["claim_id"]]["e_G"]) for p in valid], dtype=float)
    blind_mask = e_g >= 0.75
    right_g_mask = e_g < 0.25
    err_o = 1.0 - correct
    err_g = (e_g >= 0.5).astype(float)
    phi = (
        float(np.corrcoef(err_o, err_g)[0, 1]) if np.std(err_o) > 0 and np.std(err_g) > 0 else None
    )
    return {
        "n": len(valid),
        "acc": acc,
        "brier": brier,
        "ece": float(ece),
        "bs_catch": float(np.mean(correct[blind_mask])) if np.any(blind_mask) else None,
        "acc_when_g_right": float(np.mean(correct[right_g_mask])) if np.any(right_g_mask) else None,
        "phi_with_g": phi,
    }


def train_arm(
    model_id: str,
    arm: str,
    seed: int,
    lam: float,
    train_rows: list[dict],
    val_rows: list[dict],
    val_item_stats: dict,
    *,
    batch_size: int,
    grad_accum: int,
    use_grad_ckpt: bool,
    eval_batch_size: int,
    epochs: int = 2,
    lr: float = 1e-4,
) -> dict:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    if use_grad_ckpt:
        base.gradient_checkpointing_enable()
        base.enable_input_require_grads()
        base.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    tid, fid = verdict_token_ids(tokenizer)
    rows_w = recompute_histogram_weights(train_rows, lam=lam)
    rng = random.Random(seed)
    order = list(range(len(rows_w)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    step = 0
    for ep in range(epochs):
        rng.shuffle(order)
        opt.zero_grad()
        ep_losses = []
        for start in range(0, len(order), batch_size):
            batch = [rows_w[i] for i in order[start : start + batch_size]]
            prompts = [
                format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            targets = torch.tensor(
                [0 if r["label"] == "true" else 1 for r in batch], device=model.device
            )
            ce_vec = F.cross_entropy(pair, targets, reduction="none")
            if arm == "O*_w":
                w = torch.tensor(
                    [1.0 + lam * r["e_G"] for r in batch], device=model.device, dtype=torch.float
                )
            elif arm == "O_hard":
                w = torch.tensor(
                    [r["w_hard"] for r in batch], device=model.device, dtype=torch.float
                )
            else:
                raise ValueError(arm)
            loss = (ce_vec * w).mean() / w.mean().detach()
            ep_losses.append(float(loss.detach().cpu()))
            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 60 == 0:
                print(
                    f"  [{arm} lam={lam}] ep {ep + 1}/{epochs} step {step} "
                    f"loss={np.mean(ep_losses[-60:]):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

    val_preds = score_logits(model, tokenizer, val_rows, model_id, batch_size=eval_batch_size)
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "seed": seed,
        "lam": lam,
        "epochs": epochs,
        "lr": lr,
        "model_id": model_id,
        "elapsed_s": time.time() - t0,
        "val_metrics_overall": eval_preds(val_preds, val_item_stats),
        "val_metrics_wdi": eval_preds(val_preds, val_item_stats, family_filter="wdi"),
        "val_metrics_logic": eval_preds(val_preds, val_item_stats, family_filter="logic"),
        "val_preds": val_preds,
    }


def main() -> None:
    train_bs, grad_accum, use_grad_ckpt, eval_bs = detect_gpu_config()
    payload_path = next((p for p in PAYLOAD_CANDIDATES if p.exists()), None)
    assert payload_path is not None
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    train_rows = payload["train_rows"]
    val_rows = payload["val_rows"]
    val_item_stats = payload["val_item_stats"]
    model_id = payload.get("default_model", "Qwen/Qwen3-8B")
    assert {r["split"] for r in train_rows + val_rows} == {"train", "val"}

    sweep_runs = [
        ("O*_w", 42, 1.0),
        ("O*_w", 42, 4.0),
        ("O*_w", 42, 8.0),
        ("O_hard", 42, 4.0),
    ]
    results = []
    for arm, seed, lam in sweep_runs:
        safe = arm.replace("*", "star")
        out_file = OUT_DIR / f"sweep_{safe}_s{seed}_lam{lam}.json"
        if out_file.exists():
            res = json.loads(out_file.read_text())
        else:
            print(f"\n=== Sweep: {arm} (seed={seed}, lam={lam}) ===", flush=True)
            res = train_arm(
                model_id,
                arm,
                seed,
                lam,
                train_rows,
                val_rows,
                val_item_stats,
                batch_size=train_bs,
                grad_accum=grad_accum,
                use_grad_ckpt=use_grad_ckpt,
                eval_batch_size=eval_bs,
            )
            out_file.write_text(json.dumps(res, indent=2))
            print(f"Saved {out_file}", flush=True)
        results.append(res)

    print("\n=== LAMBDA SWEEP SUMMARY (VAL) ===", flush=True)
    for res in results:
        a = res["val_metrics_overall"]
        w = res["val_metrics_wdi"]
        print(
            f"{res['arm']:8s} lam={res['lam']:4.1f} | Acc={a['acc'] * 100:5.2f}% | "
            f"Brier={a['brier']:.4f} | BS={a['bs_catch'] * 100:5.2f}% | "
            f"G-Right={a['acc_when_g_right'] * 100:5.2f}% | phi={a['phi_with_g']:+.3f} | "
            f"WDI Acc={w['acc'] * 100:5.2f}% | WDI phi={w['phi_with_g']:+.3f}",
            flush=True,
        )

    zip_path = OUT_DIR / "independence_lambda_sweep.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.glob("sweep_*.json")):
            zf.write(p, arcname=p.name)
    print(f"Packaged {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()

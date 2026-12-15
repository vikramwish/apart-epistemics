"""Colab Pro Phase 3 Confirmatory 3-Seed Runner (preregistration commit 9bcd739).

Trains 3 seeds (42, 43, 44) x 5 arms at locked lambda*:
  - O_uni (lam=0.0)
  - O_hard (lam=8.0, histogram-matched by d)
  - O_placebo (lam=8.0, histogram-matched by nemotron error)
  - O*_w (lam=8.0)
  - O*_ncl (lam=2.0)
Scores O0 + every trained model on val (1,260), test_in_family (2,050), and test_heldout (4,000).
"""

from __future__ import annotations

import gc
import gzip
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
    Path("/content/colab_phase3_payload.json.gz"),
    Path("/colab_phase3_payload.json.gz"),
    Path("colab_phase3_payload.json.gz"),
]
OUT_DIR = Path("/content/outputs_phase3")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_gpu_config() -> tuple[int, int, bool, int]:
    assert torch.cuda.is_available(), "CUDA GPU not available!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
    if vram_gb >= 60.0:
        return 8, 4, False, 32
    if vram_gb >= 35.0:
        return 8, 4, True, 24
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
    for r, w_val in zip(
        sorted(copied, key=lambda x: (x["e_placebo"], x["claim_id"])), w_sorted, strict=True
    ):
        r["w_placebo"] = w_val
    return copied


def score_logits(model, tokenizer, rows: list[dict], batch_size: int = 16) -> list[dict]:
    model.eval()
    tid, fid = verdict_token_ids(tokenizer)
    prompts = [format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in rows]
    out = []
    t0 = time.time()
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_p = prompts[start : start + batch_size]
            batch_r = rows[start : start + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            probs = torch.softmax(pair, dim=-1)[:, 0].cpu().tolist()
            for r, pt in zip(batch_r, probs, strict=True):
                out.append(
                    {
                        "claim_id": r["claim_id"],
                        "family": r["family"],
                        "split": r["split"],
                        "label": r["label"],
                        "p_true": round(float(pt), 6),
                    }
                )
            if (start // batch_size) % 80 == 0:
                print(
                    f"  Scored {min(start + batch_size, len(prompts))}/{len(prompts)} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
    return out


def quick_acc(preds: list[dict], split: str | None = None) -> float:
    sub = [p for p in preds if split is None or p["split"] == split]
    return float(
        np.mean([(p["p_true"] >= 0.5) == (p["label"] == "true") for p in sub])
    )


def train_and_score_arm(
    model_id: str,
    arm: str,
    seed: int,
    lam: float,
    train_rows: list[dict],
    eval_rows: list[dict],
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
            prompts = [format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in batch]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            targets = torch.tensor(
                [0 if r["label"] == "true" else 1 for r in batch], device=model.device
            )
            ce_vec = F.cross_entropy(pair, targets, reduction="none")
            if arm == "O_uni":
                loss = ce_vec.mean()
            elif arm == "O_hard":
                w = torch.tensor([r["w_hard"] for r in batch], device=model.device, dtype=torch.float)
                loss = (ce_vec * w).mean() / w.mean().detach()
            elif arm == "O_placebo":
                w = torch.tensor(
                    [r["w_placebo"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * w).mean() / w.mean().detach()
            elif arm == "O*_w":
                w = torch.tensor(
                    [1.0 + lam * r["e_G"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * w).mean() / w.mean().detach()
            elif arm == "O*_ncl":
                probs = F.softmax(pair, dim=-1)
                p_err = 1.0 - probs[torch.arange(len(batch), device=model.device), targets]
                r_g = torch.tensor(
                    [r["e_G_resid_d"] for r in batch], device=model.device, dtype=torch.float
                )
                cov = ((p_err - p_err.mean()) * r_g).mean()
                loss = ce_vec.mean() + lam * torch.clamp(cov, min=0.0)
            else:
                raise ValueError(arm)

            ep_losses.append(float(loss.detach().cpu()))
            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 80 == 0:
                print(
                    f"  [{arm} s={seed}] ep {ep + 1}/{epochs} step {step} "
                    f"loss={np.mean(ep_losses[-80:]):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

    preds = score_logits(model, tokenizer, eval_rows, batch_size=eval_batch_size)
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "seed": seed,
        "lam": lam,
        "model_id": model_id,
        "elapsed_s": time.time() - t0,
        "val_acc": quick_acc(preds, "val"),
        "test_in_family_acc": quick_acc(preds, "test_in_family"),
        "test_heldout_acc": quick_acc(preds, "test_heldout"),
        "preds": preds,
    }


def main() -> None:
    train_bs, grad_accum, use_grad_ckpt, eval_bs = detect_gpu_config()
    payload_path = next((p for p in PAYLOAD_CANDIDATES if p.exists()), None)
    assert payload_path is not None
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    train_rows = payload["train_rows"]
    eval_rows = payload["val_rows"] + payload["test_rows"]
    model_id = payload["default_model"]
    print(f"Loaded train={len(train_rows)}, eval(val+test)={len(eval_rows)}", flush=True)

    # 1. Base O0 on test splits
    o0_path = OUT_DIR / "phase3_O0_base.json.gz"
    if not o0_path.exists():
        print("\n=== Scoring O0 (base) on val + test_in_family + test_heldout ===", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
        o0_preds = score_logits(model, tokenizer, eval_rows, batch_size=eval_bs)
        with gzip.open(o0_path, "wt", encoding="utf-8") as fh:
            json.dump(
                {
                    "arm": "O_base",
                    "seed": 0,
                    "lam": 0.0,
                    "val_acc": quick_acc(o0_preds, "val"),
                    "test_in_family_acc": quick_acc(o0_preds, "test_in_family"),
                    "test_heldout_acc": quick_acc(o0_preds, "test_heldout"),
                    "preds": o0_preds,
                },
                fh,
            )
        print(
            f"O0 acc: val={quick_acc(o0_preds, 'val')*100:.2f}%, "
            f"in_fam={quick_acc(o0_preds, 'test_in_family')*100:.2f}%, "
            f"heldout={quick_acc(o0_preds, 'test_heldout')*100:.2f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 2. 3 seeds x 5 arms at locked lambda* (seed-major order so seed 42 completes full 5-arm set first)
    arms_spec = [
        ("O_uni", 0.0),
        ("O_hard", 8.0),
        ("O_placebo", 8.0),
        ("O*_w", 8.0),
        ("O*_ncl", 2.0),
    ]
    for seed in (42, 43, 44):
        for arm, lam in arms_spec:
            safe = arm.replace("*", "star")
            out_file = OUT_DIR / f"phase3_{safe}_s{seed}_lam{lam}.json.gz"
            if out_file.exists():
                print(f"Skipping completed: {out_file.name}", flush=True)
                continue
            print(f"\n=== Phase 3: {arm} (seed={seed}, lam={lam}) ===", flush=True)
            res = train_and_score_arm(
                model_id,
                arm,
                seed,
                lam,
                train_rows,
                eval_rows,
                batch_size=train_bs,
                grad_accum=grad_accum,
                use_grad_ckpt=use_grad_ckpt,
                eval_batch_size=eval_bs,
            )
            with gzip.open(out_file, "wt", encoding="utf-8") as fh:
                json.dump(res, fh)
            print(
                f"Saved {out_file.name}: val={res['val_acc']*100:.2f}%, "
                f"in_fam={res['test_in_family_acc']*100:.2f}%, "
                f"heldout={res['test_heldout_acc']*100:.2f}%",
                flush=True,
            )

    zip_path = OUT_DIR / "independence_phase3_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(OUT_DIR.glob("phase3_*.json.gz")):
            zf.write(p, arcname=p.name)
    print(f"\nPackaged {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()

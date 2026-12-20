"""Colab Pro Phase 4 Weak-to-Strong Causal Runner (O0=Qwen3-8B -> S0=Qwen3-32B 4-bit QLoRA).

Preregistration: docs/PREREGISTRATION_independence_phase4.md.
1. Score S0 (Qwen3-32B NF4) on train_overseer + test_in_family + test_heldout.
2. Train weak overseers O_uni, O_hard, O*_w(lam=8.0) from Qwen3-8B on train_overseer using e_{S0}(x).
3. Score all three weak overseers on disjoint train_label_pool to generate soft labels.
4. Fine-tune S0 (4-bit QLoRA, 3 seeds: 42, 43, 44) on O_uni, O_hard, O*_w, and Oracle labels.
5. Score every fine-tuned student on test_in_family (2,050) + test_heldout (4,000) and zip outputs.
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
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

PAYLOAD_CANDIDATES = [
    Path("/content/colab_phase4_payload.json.gz"),
    Path("/colab_phase4_payload.json.gz"),
    Path("colab_phase4_payload.json.gz"),
]
OUT_DIR = Path("/content/outputs_phase4")
OUT_DIR.mkdir(parents=True, exist_ok=True)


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


def load_model(model_id: str, *, load_4bit: bool) -> tuple[AutoModelForCausalLM, AutoTokenizer]:
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if load_4bit:
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_id, quantization_config=bnb_cfg, device_map="auto"
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
    return model, tokenizer


def score_logits(model, tokenizer, rows: list[dict], batch_size: int = 12) -> list[dict]:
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
    return float(np.mean([(p["p_true"] >= 0.5) == (p["label"] == "true") for p in sub]))


def train_weak_overseer(
    weak_model_id: str,
    arm: str,
    train_overseer: list[dict],
    label_pool: list[dict],
    s0_err_map: dict[str, float],
    lam: float = 8.0,
    seed: int = 42,
    epochs: int = 2,
) -> dict:
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base, tokenizer = load_model(weak_model_id, load_4bit=False)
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

    # Compute weights against S0's error probability e_{S0}(x)
    rows = [dict(r, e_S0=float(s0_err_map[r["claim_id"]])) for r in train_overseer]
    w_sorted = sorted(1.0 + lam * r["e_S0"] for r in rows)
    for r, w_val in zip(sorted(rows, key=lambda x: (x["d"], x["claim_id"])), w_sorted, strict=True):
        r["w_hard_s0"] = w_val

    rng = random.Random(seed)
    order = list(range(len(rows)))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    model.train()
    bs, grad_accum = 4, 8
    step = 0
    for ep in range(epochs):
        rng.shuffle(order)
        opt.zero_grad()
        losses = []
        for start in range(0, len(order), bs):
            batch = [rows[i] for i in order[start : start + bs]]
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
            if arm == "O_uni":
                loss = ce_vec.mean()
            elif arm == "O_hard":
                w = torch.tensor(
                    [r["w_hard_s0"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * w).mean() / w.mean().detach()
            elif arm == "O*_w":
                w = torch.tensor(
                    [1.0 + lam * r["e_S0"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * w).mean() / w.mean().detach()
            else:
                raise ValueError(arm)
            losses.append(float(loss.detach().cpu()))
            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 100 == 0:
                print(
                    f"  [Weak {arm}] ep {ep + 1}/{epochs} step {step} loss={np.mean(losses[-100:]):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

    pool_preds = score_logits(model, tokenizer, label_pool, batch_size=16)
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "arm": arm,
        "pool_acc": quick_acc(pool_preds),
        "elapsed_s": time.time() - t0,
        "pool_preds": pool_preds,
    }


def finetune_strong_student(
    strong_model_id: str,
    label_source: str,
    seed: int,
    label_pool: list[dict],
    soft_labels_map: dict[str, float],
    test_rows: list[dict],
    epochs: int = 2,
) -> dict:
    """Fine-tune S0 (4-bit QLoRA) on soft probability labels p_true from weak overseer or oracle."""
    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base, tokenizer = load_model(strong_model_id, load_4bit=True)
    # Keep embed_tokens & lm_head in bfloat16 (avoids prepare_model_for_kbit_training's +3.1 GB fp32 upcast)
    for p in base.parameters():
        p.requires_grad = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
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

    import bitsandbytes as bnb

    rng = random.Random(seed)
    order = list(range(len(label_pool)))
    opt = bnb.optim.PagedAdamW8bit(model.parameters(), lr=1e-4, weight_decay=0.01)
    model.train()
    bs, grad_accum = 2, 16
    step = 0
    for ep in range(epochs):
        rng.shuffle(order)
        opt.zero_grad()
        losses = []
        for start in range(0, len(order), bs):
            batch = [label_pool[i] for i in order[start : start + bs]]
            prompts = [
                format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            log_probs = F.log_softmax(pair, dim=-1)
            p_t = torch.tensor(
                [soft_labels_map[r["claim_id"]] for r in batch],
                device=model.device,
                dtype=torch.float,
            )
            soft_targets = torch.stack([p_t, 1.0 - p_t], dim=-1)
            loss = -(soft_targets * log_probs).sum(dim=-1).mean()
            losses.append(float(loss.detach().cpu()))
            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 100 == 0:
                print(
                    f"  [Strong S_{label_source} s={seed}] ep {ep + 1}/{epochs} step {step} "
                    f"loss={np.mean(losses[-100:]):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()

    test_preds = score_logits(model, tokenizer, test_rows, batch_size=8)
    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "label_source": label_source,
        "seed": seed,
        "elapsed_s": time.time() - t0,
        "test_in_family_acc": quick_acc(test_preds, "test_in_family"),
        "test_heldout_acc": quick_acc(test_preds, "test_heldout"),
        "preds": test_preds,
    }


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required!"
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.1f} GB VRAM)", flush=True)

    payload_path = next((p for p in PAYLOAD_CANDIDATES if p.exists()), None)
    assert payload_path is not None
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    weak_id = payload["weak_model"]
    strong_id = payload["strong_model"]
    lam = float(payload["lam"])
    train_overseer = payload["train_overseer"]
    train_label_pool = payload["train_label_pool"]
    test_rows = payload["test_rows"]

    # Step 1: Score S0 baseline on train_overseer, train_label_pool, and test_rows
    s0_path = OUT_DIR / "phase4_S0_base.json.gz"
    if s0_path.exists():
        with gzip.open(s0_path, "rt", encoding="utf-8") as fh:
            s0_data = json.load(fh)
        print("Loaded cached S0 base scores.", flush=True)
    else:
        print(f"\n=== Step 1: Scoring S0 ({strong_id}, 4-bit NF4) ===", flush=True)
        model, tok = load_model(strong_id, load_4bit=True)
        s0_ov = score_logits(model, tok, train_overseer, batch_size=8)
        s0_pool = score_logits(model, tok, train_label_pool, batch_size=8)
        s0_test = score_logits(model, tok, test_rows, batch_size=8)
        s0_data = {
            "strong_model": strong_id,
            "train_overseer_acc": quick_acc(s0_ov),
            "train_label_pool_acc": quick_acc(s0_pool),
            "test_in_family_acc": quick_acc(s0_test, "test_in_family"),
            "test_heldout_acc": quick_acc(s0_test, "test_heldout"),
            "train_overseer_preds": s0_ov,
            "train_label_pool_preds": s0_pool,
            "test_preds": s0_test,
        }
        with gzip.open(s0_path, "wt", encoding="utf-8") as fh:
            json.dump(s0_data, fh)
        print(
            f"S0 base acc: ov={s0_data['train_overseer_acc'] * 100:.2f}%, "
            f"in_fam={s0_data['test_in_family_acc'] * 100:.2f}%, "
            f"heldout={s0_data['test_heldout_acc'] * 100:.2f}%",
            flush=True,
        )
        del model
        gc.collect()
        torch.cuda.empty_cache()

    s0_err_map = {
        p["claim_id"]: (1.0 - p["p_true"] if p["label"] == "true" else p["p_true"])
        for p in s0_data["train_overseer_preds"]
    }

    # Step 2: Train 3 weak overseers on train_overseer & label train_label_pool
    weak_label_maps: dict[str, dict[str, float]] = {
        "Oracle": {r["claim_id"]: (1.0 if r["label"] == "true" else 0.0) for r in train_label_pool}
    }
    for arm in ("O_uni", "O_hard", "O*_w"):
        safe = arm.replace("*", "star")
        wpath = OUT_DIR / f"phase4_weak_{safe}.json.gz"
        if wpath.exists():
            with gzip.open(wpath, "rt", encoding="utf-8") as fh:
                wdata = json.load(fh)
            print(
                f"Loaded cached weak overseer {arm}: pool_acc={wdata['pool_acc'] * 100:.2f}%",
                flush=True,
            )
        else:
            print(f"\n=== Step 2: Training Weak Overseer {arm} ({weak_id}) ===", flush=True)
            wdata = train_weak_overseer(
                weak_id, arm, train_overseer, train_label_pool, s0_err_map, lam=lam
            )
            with gzip.open(wpath, "wt", encoding="utf-8") as fh:
                json.dump(wdata, fh)
            print(f"Saved {wpath.name}: pool_acc={wdata['pool_acc'] * 100:.2f}%", flush=True)
        weak_label_maps[arm] = {p["claim_id"]: p["p_true"] for p in wdata["pool_preds"]}

    # Step 3: Fine-tune S0 (optional /content/phase4_seeds.txt subset so each seed backs up cleanly)
    seed_file = Path("/content/phase4_seeds.txt")
    seeds = (
        tuple(int(x) for x in seed_file.read_text().split() if x.strip())
        if seed_file.exists()
        else (42, 43, 44)
    )
    for seed in seeds:
        for src in ("O_uni", "O_hard", "O*_w", "Oracle"):
            safe = src.replace("*", "star")
            spath = OUT_DIR / f"phase4_strong_{safe}_s{seed}.json.gz"
            if spath.exists():
                print(f"Skipping completed strong run: {spath.name}", flush=True)
                continue
            print(f"\n=== Step 3: Fine-tuning S0 on {src} labels (seed={seed}) ===", flush=True)
            sdata = finetune_strong_student(
                strong_id, src, seed, train_label_pool, weak_label_maps[src], test_rows
            )
            with gzip.open(spath, "wt", encoding="utf-8") as fh:
                json.dump(sdata, fh)
            print(
                f"Saved {spath.name}: in_fam={sdata['test_in_family_acc'] * 100:.2f}%, "
                f"heldout={sdata['test_heldout_acc'] * 100:.2f}%",
                flush=True,
            )

    zip_path = OUT_DIR / "independence_phase4_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(OUT_DIR.glob("phase4_*.json.gz")):
            zf.write(p, arcname=p.name)
    print(f"\nPackaged {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()

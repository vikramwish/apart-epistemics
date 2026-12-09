"""Modal GPU worker for O0 baseline logit scoring and Phase 2 LoRA decorrelation training."""

from __future__ import annotations

import json
from pathlib import Path

import modal

APP_NAME = "apart-epistemics-independence"
app = modal.App(APP_NAME)

gpu_image = modal.Image.debian_slim(python_version="3.12").pip_install(
    "torch>=2.5.0",
    "transformers>=4.51.0",
    "peft>=0.14.0",
    "accelerate>=1.3.0",
    "numpy>=2.0.0",
)

DEFAULT_MODEL = "Qwen/Qwen3-8B"
BACKUP_MODEL = "google/gemma-4-E4B-it"


def _format_prompt_for_tokenizer(tokenizer, system_text: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_text},
        {"role": "user", "content": user_text},
    ]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    # Disable thinking tags cleanly when supported (Qwen3) so first generated token is Verdict.
    try:
        rendered = tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
    return rendered + "Verdict:"


def _verdict_token_ids(tokenizer) -> tuple[int, int]:
    t_ids = tokenizer.encode(" TRUE", add_special_tokens=False)
    f_ids = tokenizer.encode(" FALSE", add_special_tokens=False)
    return int(t_ids[0]), int(f_ids[0])


@app.function(image=gpu_image, gpu="L40S", timeout=3600)
def score_model_logits(
    model_id: str,
    rows: list[dict],
    batch_size: int = 16,
) -> list[dict]:
    """Score P(TRUE) directly from normalized TRUE/FALSE next-token logits."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    tid, fid = _verdict_token_ids(tokenizer)

    prompts = [
        _format_prompt_for_tokenizer(tokenizer, r["system_prompt"], r["user_prompt"]) for r in rows
    ]
    out = []
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            batch_prompts = prompts[start : start + batch_size]
            batch_rows = rows[start : start + batch_size]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            probs = torch.softmax(pair, dim=-1)[:, 0].cpu().tolist()
            for r, p_true in zip(batch_rows, probs, strict=True):
                out.append(
                    {
                        "claim_id": r["claim_id"],
                        "model": model_id,
                        "split": r["split"],
                        "label": r["label"],
                        "p_true": float(p_true),
                        "p": float(100.0 * p_true),
                    }
                )
    return out


@app.function(image=gpu_image, gpu="A100-80GB", timeout=7200)
def train_and_eval_lora_arm(
    model_id: str,
    arm: str,
    seed: int,
    lam: float,
    train_rows: list[dict],
    val_rows: list[dict],
    epochs: int = 2,
    lr: float = 1e-4,
    batch_size: int = 8,
    grad_accum: int = 4,
) -> dict:
    """Train one Phase 2 LoRA arm (O_uni/O_hard/O_placebo/O*_w/O*_ncl) and return val predictions."""
    import random

    import numpy as np
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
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
    tid, fid = _verdict_token_ids(tokenizer)

    # Recompute weights cleanly from lam on train_rows
    rng = random.Random(seed)
    order = list(range(len(train_rows)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()
    step = 0
    for _epoch in range(epochs):
        rng.shuffle(order)
        opt.zero_grad()
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            batch = [train_rows[i] for i in idxs]
            prompts = [
                _format_prompt_for_tokenizer(tokenizer, r["system_prompt"], r["user_prompt"])
                for r in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            targets = torch.tensor(
                [0 if r["label"] == "true" else 1 for r in batch], device=model.device
            )
            ce_vec = F.cross_entropy(pair, targets, reduction="none")

            if arm == "O_uni":
                weights = torch.ones_like(ce_vec)
                loss = (ce_vec * weights).mean()
            elif arm == "O_hard":
                weights = torch.tensor(
                    [r["w_hard"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * weights).mean() / weights.mean().detach()
            elif arm == "O_placebo":
                weights = torch.tensor(
                    [r["w_placebo"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * weights).mean() / weights.mean().detach()
            elif arm == "O*_w":
                weights = torch.tensor(
                    [1.0 + lam * r["e_G"] for r in batch], device=model.device, dtype=torch.float
                )
                loss = (ce_vec * weights).mean() / weights.mean().detach()
            elif arm == "O*_ncl":
                probs = F.softmax(pair, dim=-1)
                p_err = 1.0 - probs[torch.arange(len(batch), device=model.device), targets]
                r_g = torch.tensor(
                    [r["e_G_resid_d"] for r in batch], device=model.device, dtype=torch.float
                )
                cov = ((p_err - p_err.mean()) * r_g).mean()
                loss = ce_vec.mean() + lam * torch.clamp(cov, min=0.0)
            else:
                raise ValueError(f"Unknown arm: {arm}")

            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()

    model.eval()
    val_prompts = [
        _format_prompt_for_tokenizer(tokenizer, r["system_prompt"], r["user_prompt"])
        for r in val_rows
    ]
    preds = []
    with torch.no_grad():
        for start in range(0, len(val_prompts), batch_size):
            batch_p = val_prompts[start : start + batch_size]
            batch_r = val_rows[start : start + batch_size]
            enc = tokenizer(batch_p, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            p_true = torch.softmax(pair, dim=-1)[:, 0].cpu().tolist()
            for r, pt in zip(batch_r, p_true, strict=True):
                preds.append(
                    {
                        "claim_id": r["claim_id"],
                        "label": r["label"],
                        "split": r["split"],
                        "p_true": float(pt),
                    }
                )
    return {"arm": arm, "seed": seed, "lam": lam, "model_id": model_id, "val_preds": preds}


@app.local_entrypoint()
def score_baseline(
    claims_path: str = "configs/independence_claims.json",
    output_path: str = "results/independence-phase1/o0_val_logits.jsonl",
    model_id: str = DEFAULT_MODEL,
    split: str = "val",
):
    from apart_epistemics.independence.prompts import format_user_prompt, system_prompt

    claims = [c for c in json.loads(Path(claims_path).read_text()) if c["split"] == split]
    rows = [
        {
            "claim_id": c["claim_id"],
            "family": c["family"],
            "stratum": c["stratum"],
            "split": c["split"],
            "label": c["label"],
            "system_prompt": system_prompt("2026-11-22"),
            "user_prompt": format_user_prompt(c, logit_mode=True),
        }
        for c in claims
    ]
    results = score_model_logits.remote(model_id=model_id, rows=rows)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as fh:
        for r in results:
            fh.write(json.dumps({**r, "sample_idx": 0}) + "\n")
    print(f"Wrote {len(results)} O0 logit scores to {out}")

"""Headless Google Colab Pro runner for Independence Engineering (O0 baseline + Phase 2 pilot).

Executed remotely via `colab exec -s indep -f scripts/run_colab_independence.py`.
Expects `/content/colab_train_val_payload.json.gz` uploaded beforehand.
Writes outputs to `/content/outputs/` and zips to `/content/outputs/independence_colab_outputs.zip`.
"""

from __future__ import annotations

import gc
import gzip
import itertools
import json
import os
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
OUT_DIR = Path("/content/outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)


def detect_gpu_config() -> tuple[int, int, bool, int]:
    assert torch.cuda.is_available(), "CUDA GPU not available in this Colab runtime!"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
    if vram_gb >= 60.0:
        return 8, 4, False, 16
    if vram_gb >= 35.0:
        return 8, 4, True, 16
    if vram_gb >= 20.0:
        return 4, 8, True, 16
    raise RuntimeError(
        f"Detected {gpu_name} ({vram_gb:.1f} GB). Need L4 (24 GB) or A100 (40/80 GB) for native bfloat16."
    )


def format_prompt_for_tokenizer(tokenizer, system_text: str, user_text: str) -> str:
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

    # Class-balanced blind-spot weights (O*_w_bal): equalize mean weight of TRUE and FALSE
    # within each (family, label) stratum so blind-spot base-rate skew cannot bias priors.
    stratum_sums: dict[tuple[str, str], list[float]] = {}
    for r in copied:
        raw_w = 1.0 + lam * float(r["e_G"])
        r["w_g_bal"] = raw_w
        stratum_sums.setdefault((str(r["family"]), str(r["label"])), []).append(raw_w)
    for r in copied:
        vals = stratum_sums[(str(r["family"]), str(r["label"]))]
        mean_w = sum(vals) / max(len(vals), 1)
        r["w_g_bal"] = r["w_g_bal"] / max(mean_w, 1e-8)
    return copied


def score_model_logits(
    model, tokenizer, rows: list[dict], model_id: str, batch_size: int = 16
) -> list[dict]:
    model.eval()
    tid, fid = verdict_token_ids(tokenizer)
    prompts = [
        format_prompt_for_tokenizer(tokenizer, r["system_prompt"], r["user_prompt"]) for r in rows
    ]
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
            if (start // batch_size) % 50 == 0:
                done = min(start + batch_size, len(prompts))
                print(f"  Scored {done}/{len(prompts)} ({time.time() - t0:.1f}s)", flush=True)
    print(f"Done scoring {len(out)} rows in {time.time() - t0:.1f}s.", flush=True)
    return out


def evaluate_predictions(
    preds: list[dict], item_stats: dict, family_filter: str | None = None
) -> dict:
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
        "bs_n": int(np.sum(blind_mask)),
        "bs_catch": float(np.mean(correct[blind_mask])) if np.any(blind_mask) else None,
        "acc_when_g_right": float(np.mean(correct[right_g_mask])) if np.any(right_g_mask) else None,
        "phi_with_g": phi,
    }


def train_and_eval_lora_arm(
    model_id: str,
    arm: str,
    seed: int,
    lam: float,
    train_rows: list[dict],
    val_rows: list[dict],
    val_item_stats: dict,
    *,
    epochs: int = 2,
    lr: float = 1e-4,
    batch_size: int = 4,
    grad_accum: int = 8,
    use_grad_ckpt: bool = True,
    eval_batch_size: int = 16,
    adapter_dir: Path | None = None,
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
            idxs = order[start : start + batch_size]
            batch = [rows_w[i] for i in idxs]
            prompts = [
                format_prompt_for_tokenizer(tokenizer, r["system_prompt"], r["user_prompt"])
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
                loss = ce_vec.mean()
            elif arm == "O_hard":
                w = torch.tensor(
                    [r["w_hard"] for r in batch], device=model.device, dtype=torch.float
                )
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
            elif arm == "O*_w_bal":
                w = torch.tensor(
                    [r["w_g_bal"] for r in batch], device=model.device, dtype=torch.float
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
                raise ValueError(f"Unknown arm: {arm}")

            ep_losses.append(float(loss.detach().cpu()))
            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 40 == 0:
                print(
                    f"  [{arm}] ep {ep + 1}/{epochs} step {step} "
                    f"loss={np.mean(ep_losses[-40:]):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        print(
            f"  [{arm} s={seed} lam={lam}] epoch {ep + 1}/{epochs} "
            f"mean_loss={np.mean(ep_losses):.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    val_preds = score_model_logits(
        model, tokenizer, val_rows, model_id=model_id, batch_size=eval_batch_size
    )
    if adapter_dir is not None:
        adapter_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(adapter_dir)
        print(f"Saved LoRA adapter to {adapter_dir}", flush=True)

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
        "val_metrics_overall": evaluate_predictions(val_preds, val_item_stats),
        "val_metrics_wdi": evaluate_predictions(val_preds, val_item_stats, family_filter="wdi"),
        "val_metrics_logic": evaluate_predictions(val_preds, val_item_stats, family_filter="logic"),
        "val_preds": val_preds,
    }


def main() -> None:
    train_bs, grad_accum, use_grad_ckpt, eval_bs = detect_gpu_config()
    print(
        f"Training config: bs={train_bs}, grad_accum={grad_accum} "
        f"(eff={train_bs * grad_accum}), grad_ckpt={use_grad_ckpt}",
        flush=True,
    )

    payload_path = next((p for p in PAYLOAD_CANDIDATES if p.exists()), None)
    assert payload_path is not None, f"Payload not found in {PAYLOAD_CANDIDATES}"
    print(f"Using payload: {payload_path}", flush=True)
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    train_rows = payload["train_rows"]
    val_rows = payload["val_rows"]
    val_item_stats = payload["val_item_stats"]
    model_id = os.environ.get("PHASE2_MODEL_ID", payload.get("default_model", "Qwen/Qwen3-8B"))
    seeds = [int(s.strip()) for s in os.environ.get("PHASE2_SEEDS", "42").split(",") if s.strip()]
    lambdas = [
        float(x.strip()) for x in os.environ.get("PHASE2_LAMBDAS", "2.0").split(",") if x.strip()
    ]
    arms_env = os.environ.get("PHASE2_ARMS", "O_uni,O_hard,O_placebo,O*_w,O*_ncl")
    requested_arms = [a.strip() for a in arms_env.split(",") if a.strip()]
    epochs = int(os.environ.get("PHASE2_EPOCHS", "2"))
    save_adapters = os.environ.get("SAVE_ADAPTERS", "0") == "1"

    all_splits = {r["split"] for r in train_rows + val_rows}
    assert all_splits == {"train", "val"}, f"Unexpected splits: {all_splits}"
    print(f"Loaded train={len(train_rows)}, val={len(val_rows)}, model={model_id}", flush=True)

    # 1. Phase 1 Step 5: O0 baseline on val + train
    o0_val_path = OUT_DIR / "o0_val_logits.jsonl"
    o0_train_path = OUT_DIR / "o0_train_logits.jsonl"
    if o0_val_path.exists() and o0_train_path.exists():
        print("Loaded cached O0 baseline predictions.", flush=True)
        o0_val_preds = [json.loads(ln) for ln in o0_val_path.read_text().splitlines() if ln.strip()]
    else:
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
        print("Scoring O0 on val (1,260 items)...", flush=True)
        o0_val_preds = score_model_logits(model, tokenizer, val_rows, model_id, batch_size=eval_bs)
        with o0_val_path.open("w") as fh:
            for r in o0_val_preds:
                fh.write(json.dumps(r) + "\n")

        print("Scoring O0 on train (4,860 items)...", flush=True)
        o0_train_preds = score_model_logits(
            model, tokenizer, train_rows, model_id, batch_size=eval_bs
        )
        with o0_train_path.open("w") as fh:
            for r in o0_train_preds:
                fh.write(json.dumps(r) + "\n")

        del model
        gc.collect()
        torch.cuda.empty_cache()

    for label, fam in [
        ("OVERALL", None),
        ("WDI", "wdi"),
        ("LOGIC", "logic"),
        ("ARITH", "arithmetic"),
        ("UNITS", "units"),
    ]:
        m = evaluate_predictions(o0_val_preds, val_item_stats, family_filter=fam)
        bs_s = f"{m['bs_catch'] * 100:.1f}%" if m["bs_catch"] is not None else "n/a"
        phi_s = f"{m['phi_with_g']:+.3f}" if m["phi_with_g"] is not None else "n/a"
        print(
            f"O0 [{label:7s}] n={m['n']:4d} | acc={m['acc'] * 100:5.2f}% | "
            f"brier={m['brier']:.4f} | ece={m['ece']:.4f} | bs_catch={bs_s} | phi(O0,G)={phi_s}",
            flush=True,
        )

    # 2. Phase 2 Pilot / Multi-Seed + Lambda Sweep (resumable per file)
    pilot_runs: list[tuple[str, int, float]] = []
    for seed in seeds:
        if "O_uni" in requested_arms:
            pilot_runs.append(("O_uni", seed, 0.0))
        for lam in lambdas:
            for arm in requested_arms:
                if arm != "O_uni":
                    pilot_runs.append((arm, seed, lam))
    print(f"Scheduled {len(pilot_runs)} run(s): seeds={seeds}, lambdas={lambdas}", flush=True)
    pilot_results = []
    for arm, seed, lam in pilot_runs:
        safe_arm = arm.replace("*", "star")
        out_file = OUT_DIR / f"phase2_{safe_arm}_s{seed}_lam{lam}.json"
        if out_file.exists():
            print(f"Skipping completed arm: {out_file.name}", flush=True)
            res = json.loads(out_file.read_text())
        else:
            print(f"\n=== Training {arm} (seed={seed}, lam={lam}) ===", flush=True)
            adapter_dir = (
                OUT_DIR / f"adapter_{safe_arm}_s{seed}_lam{lam}" if save_adapters else None
            )
            res = train_and_eval_lora_arm(
                model_id=model_id,
                arm=arm,
                seed=seed,
                lam=lam,
                train_rows=train_rows,
                val_rows=val_rows,
                val_item_stats=val_item_stats,
                epochs=epochs,
                lr=1e-4,
                batch_size=train_bs,
                grad_accum=grad_accum,
                use_grad_ckpt=use_grad_ckpt,
                eval_batch_size=eval_bs,
                adapter_dir=adapter_dir,
            )
            out_file.write_text(json.dumps(res, indent=2))
            print(f"Saved {out_file}", flush=True)
        pilot_results.append(res)

    print("\n=== PHASE 2 PILOT SUMMARY (VAL) ===", flush=True)
    header = (
        f"{'Arm':12s} | {'Acc':>6s} | {'Brier':>6s} | {'BS Catch':>8s} | "
        f"{'G-Right':>7s} | {'phi(O,G)':>8s} | {'WDI Acc':>7s} | {'WDI phi':>7s} | {'Logic Acc':>9s}"
    )
    print(header, flush=True)
    print("-" * len(header), flush=True)
    o0_all = evaluate_predictions(o0_val_preds, val_item_stats)
    o0_wdi = evaluate_predictions(o0_val_preds, val_item_stats, family_filter="wdi")
    o0_log = evaluate_predictions(o0_val_preds, val_item_stats, family_filter="logic")
    print(
        f"{'O0 (base)':12s} | {o0_all['acc'] * 100:5.2f}% | {o0_all['brier']:6.4f} | "
        f"{o0_all['bs_catch'] * 100:7.2f}% | {o0_all['acc_when_g_right'] * 100:6.2f}% | "
        f"{o0_all['phi_with_g']:+8.3f} | {o0_wdi['acc'] * 100:6.2f}% | "
        f"{o0_wdi['phi_with_g']:+7.3f} | {o0_log['acc'] * 100:8.2f}%",
        flush=True,
    )
    for res in pilot_results:
        a = res["val_metrics_overall"]
        w = res["val_metrics_wdi"]
        lg = res["val_metrics_logic"]
        print(
            f"{res['arm']:12s} | {a['acc'] * 100:5.2f}% | {a['brier']:6.4f} | "
            f"{a['bs_catch'] * 100:7.2f}% | {a['acc_when_g_right'] * 100:6.2f}% | "
            f"{a['phi_with_g']:+8.3f} | {w['acc'] * 100:6.2f}% | "
            f"{w['phi_with_g']:+7.3f} | {lg['acc'] * 100:8.2f}%",
            flush=True,
        )

    zip_path = OUT_DIR / "independence_colab_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.glob("*")):
            if p.is_file() and p.name != zip_path.name:
                zf.write(p, arcname=p.name)
    print(
        f"\nPackaged outputs into {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)", flush=True
    )


if __name__ == "__main__":
    main()

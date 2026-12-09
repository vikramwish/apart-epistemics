"""Generate self-contained Google Colab Pro notebook for Independence Engineering (O0 + Phase 2)."""

from __future__ import annotations

import argparse
import ast
import base64
import json
from pathlib import Path


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code_cell(code: str) -> dict:
    clean = code.strip("\n")
    # Validate Python syntax (skip Colab magic lines starting with ! or %)
    py_lines = [ln for ln in clean.splitlines() if not ln.lstrip().startswith(("!", "%"))]
    ast.parse("\n".join(py_lines))
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": clean.splitlines(keepends=True),
    }


def payload_cell(embedded_payload: Path | None) -> dict:
    if embedded_payload is None:
        loader = """
# Cell 3: Load colab_train_val_payload.json.gz (auto-prompts upload if not already present)
import gzip
import json

payload_path = next((p for p in PAYLOAD_SEARCH_PATHS if p.exists()), None)
if payload_path is None:
    from google.colab import files

    print("Please upload colab_train_val_payload.json.gz ...")
    uploaded = files.upload()
    fname = next(iter(uploaded.keys()))
    payload_path = Path("/content") / fname

print("Loading payload:", payload_path)
with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
    PAYLOAD = json.load(fh)
load_message = "Loaded"
"""
    else:
        encoded = base64.b64encode(embedded_payload.read_bytes()).decode("ascii")
        chunks = "\n".join(
            f'    "{encoded[start : start + 100]}"' for start in range(0, len(encoded), 100)
        )
        loader = f"""
# Cell 3: Load embedded train+val payload (zero external upload needed!)
import base64
import gzip
import json

_PAYLOAD_GZ_B64 = (
{chunks}
)

PAYLOAD = json.loads(gzip.decompress(base64.b64decode(_PAYLOAD_GZ_B64)).decode("utf-8"))
load_message = "Loaded embedded payload:"
"""

    return code_cell(
        loader
        + """
TRAIN_ROWS = PAYLOAD["train_rows"]
VAL_ROWS = PAYLOAD["val_rows"]
VAL_ITEM_STATS = PAYLOAD["val_item_stats"]
MODEL_ID = PAYLOAD.get("default_model", "Qwen/Qwen3-8B")
BACKUP_MODEL_ID = PAYLOAD.get("backup_model", "google/gemma-4-E4B-it")

# Hard guardrail: confirm zero test splits
all_splits = {r["split"] for r in TRAIN_ROWS + VAL_ROWS}
assert all_splits == {"train", "val"}, f"Unexpected splits found: {all_splits}"
print(
    f"{load_message} {len(TRAIN_ROWS)} train rows and {len(VAL_ROWS)} val rows (zero test items)."
)
print(f"Default model: {MODEL_ID} | Backup model: {BACKUP_MODEL_ID}")
"""
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--embed-payload",
        type=Path,
        metavar="PAYLOAD.json.gz",
        help="Build the all-in-one notebook with this compressed train/validation payload.",
    )
    embedded_payload = parser.parse_args().embed_payload
    cells = [
        md_cell("""
# Independence Engineering — Colab Pro GPU Runner (`O0` Baseline + Phase 2 Pilot)

**What this notebook runs (native `bfloat16` on Colab Pro L4 24 GB or A100 40/80 GB):**
1. **Phase 1 Step 5 (`O0` baseline):** Scores `Qwen/Qwen3-8B` (no fine-tuning) on `val` (`1,260` items) and `train` (`4,860` items) via normalized `TRUE`/`FALSE` next-token logits, saving `o0_val_logits.jsonl` and `o0_train_logits.jsonl`.
2. **Phase 2 Pilot (5 LoRA arms):** Trains `O_uni`, `O_hard`, `O_placebo`, `O*_w`, and `O*_ncl` (`r=16`, 2 epochs, effective batch size `32`) on `train` and evaluates on `val`, saving each arm's predictions immediately (auto-resumes if disconnected).
3. **Hard guardrail:** Only `train` and `val` are ever loaded. `test_in_family` and `test_heldout` are excluded from the payload.

**Before clicking Run all:**
- Set **Runtime → Change runtime type → L4 GPU or A100 GPU** (High-RAM recommended).
- Have `colab_train_val_payload.json.gz` (202 KB) ready to upload (or place it in Google Drive under `MyDrive/apart_epistemics_independence/`).
"""),
        code_cell("""
# Cell 1: Check GPU, auto-configure batch size for L4 vs A100, and mount Google Drive (optional)
from pathlib import Path

import torch

assert torch.cuda.is_available(), (
    "No GPU detected! Go to Runtime -> Change runtime type -> L4 or A100."
)
gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")

if vram_gb >= 38.0:
    TRAIN_BATCH_SIZE = 8
    GRAD_ACCUM = 4
    USE_GRAD_CKPT = False
    EVAL_BATCH_SIZE = 16
elif vram_gb >= 20.0:
    TRAIN_BATCH_SIZE = 4
    GRAD_ACCUM = 8
    USE_GRAD_CKPT = True
    EVAL_BATCH_SIZE = 16
else:
    raise RuntimeError(
        f"Detected {gpu_name} ({vram_gb:.1f} GB). "
        "Native bfloat16 Qwen3-8B needs >=22 GB (Colab Pro L4 or A100). "
        "Switch Runtime -> Change runtime type -> L4 or A100."
    )

print(
    f"Config -> TRAIN_BATCH_SIZE={TRAIN_BATCH_SIZE}, GRAD_ACCUM={GRAD_ACCUM} "
    f"(effective={TRAIN_BATCH_SIZE * GRAD_ACCUM}), USE_GRAD_CKPT={USE_GRAD_CKPT}"
)

# Mount Google Drive so outputs persist across disconnects
USE_DRIVE = True
if USE_DRIVE:
    try:
        from google.colab import drive

        drive.mount("/content/drive")
        OUT_DIR = Path("/content/drive/MyDrive/apart_epistemics_independence/outputs")
        PAYLOAD_SEARCH_PATHS = [
            Path(
                "/content/drive/MyDrive/apart_epistemics_independence/colab_train_val_payload.json.gz"
            ),
            Path("/content/colab_train_val_payload.json.gz"),
        ]
    except Exception as exc:
        print(f"Drive mount skipped ({exc}); using /content/outputs")
        OUT_DIR = Path("/content/outputs")
        PAYLOAD_SEARCH_PATHS = [Path("/content/colab_train_val_payload.json.gz")]
else:
    OUT_DIR = Path("/content/outputs")
    PAYLOAD_SEARCH_PATHS = [Path("/content/colab_train_val_payload.json.gz")]

OUT_DIR.mkdir(parents=True, exist_ok=True)
print("Output directory:", OUT_DIR)
"""),
        code_cell("""
# Cell 2: Install required libraries
!pip install -q "transformers>=4.51.0" "peft>=0.14.0" "accelerate>=1.3.0"
"""),
        payload_cell(embedded_payload),
        code_cell("""
# Cell 4: Scoring, training and evaluation (see scripts/modal_overseer.py)
import gc
import itertools
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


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
    \"\"\"Histogram-match w_hard and w_placebo to w_star = 1 + lam * e_G for the given lam.\"\"\"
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
                print(f"  Scored {done}/{len(prompts)} ({time.time() - t0:.1f}s)")
    print(f"Done scoring {len(out)} rows in {time.time() - t0:.1f}s.")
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
    epochs: int = 2,
    lr: float = 1e-4,
    batch_size: int = TRAIN_BATCH_SIZE,
    grad_accum: int = GRAD_ACCUM,
    use_grad_ckpt: bool = USE_GRAD_CKPT,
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

        # Flush final partial accumulation batch if any
        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        print(
            f"  [{arm} s={seed} lam={lam}] epoch {ep + 1}/{epochs} "
            f"mean_loss={np.mean(ep_losses):.4f} ({time.time() - t0:.1f}s)"
        )

    val_preds = score_model_logits(
        model, tokenizer, val_rows, model_id=model_id, batch_size=EVAL_BATCH_SIZE
    )

    # Free GPU VRAM cleanly before next arm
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
        "val_metrics_overall": evaluate_predictions(val_preds, VAL_ITEM_STATS),
        "val_metrics_wdi": evaluate_predictions(val_preds, VAL_ITEM_STATS, family_filter="wdi"),
        "val_metrics_logic": evaluate_predictions(val_preds, VAL_ITEM_STATS, family_filter="logic"),
        "val_preds": val_preds,
    }
"""),
        md_cell(
            "## Phase 1 Step 5 — Score Base Overseer `O0` (`Qwen/Qwen3-8B`) on `val` and `train`"
        ),
        code_cell("""
# Cell 5: Score O0 baseline (auto-skips if already saved in OUT_DIR)
o0_val_path = OUT_DIR / "o0_val_logits.jsonl"
o0_train_path = OUT_DIR / "o0_train_logits.jsonl"

if o0_val_path.exists() and o0_train_path.exists():
    print("Found existing O0 baseline files; loading cached predictions.")
    o0_val_preds = [
        json.loads(line) for line in o0_val_path.read_text().splitlines() if line.strip()
    ]
else:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, torch_dtype=torch.bfloat16, device_map="auto"
    )

    print("Scoring O0 on val (1,260 items)...")
    o0_val_preds = score_model_logits(
        model, tokenizer, VAL_ROWS, model_id=MODEL_ID, batch_size=EVAL_BATCH_SIZE
    )
    with o0_val_path.open("w") as fh:
        for r in o0_val_preds:
            fh.write(json.dumps(r) + "\\n")

    print("Scoring O0 on train (4,860 items)...")
    o0_train_preds = score_model_logits(
        model, tokenizer, TRAIN_ROWS, model_id=MODEL_ID, batch_size=EVAL_BATCH_SIZE
    )
    with o0_train_path.open("w") as fh:
        for r in o0_train_preds:
            fh.write(json.dumps(r) + "\\n")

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
    m = evaluate_predictions(o0_val_preds, VAL_ITEM_STATS, family_filter=fam)
    bs_str = f"{m['bs_catch'] * 100:.1f}%" if m["bs_catch"] is not None else "n/a"
    phi_str = f"{m['phi_with_g']:+.3f}" if m["phi_with_g"] is not None else "n/a"
    print(
        f"O0 [{label:7s}] n={m['n']:4d} | acc={m['acc'] * 100:5.2f}% | "
        f"brier={m['brier']:.4f} | ece={m['ece']:.4f} | "
        f"bs_catch={bs_str} | phi(O0,G)={phi_str}"
    )
"""),
        md_cell(
            "## Phase 2 Pilot — Train & Evaluate All 5 LoRA Overseer Arms (`O_uni`, `O_hard`, `O_placebo`, `O*_w`, `O*_ncl`)"
        ),
        code_cell("""
# Cell 6: Phase 2 Pilot (saves each arm immediately; safe to re-run/resume)
PILOT_RUNS = [
    ("O_uni", 42, 0.0),
    ("O_hard", 42, 2.0),
    ("O_placebo", 42, 2.0),
    ("O*_w", 42, 2.0),
    ("O*_ncl", 42, 2.0),
]

pilot_results = []
for arm, seed, lam in PILOT_RUNS:
    safe_arm = arm.replace("*", "star")
    out_file = OUT_DIR / f"phase2_{safe_arm}_s{seed}_lam{lam}.json"
    if out_file.exists():
        print(f"Skipping completed arm: {out_file.name}")
        res = json.loads(out_file.read_text())
    else:
        print(f"\\n=== Training {arm} (seed={seed}, lam={lam}) ===")
        res = train_and_eval_lora_arm(
            model_id=MODEL_ID,
            arm=arm,
            seed=seed,
            lam=lam,
            train_rows=TRAIN_ROWS,
            val_rows=VAL_ROWS,
            epochs=2,
            lr=1e-4,
        )
        out_file.write_text(json.dumps(res, indent=2))
        print(f"Saved {out_file}")
    pilot_results.append(res)

print("\\n=== PHASE 2 PILOT SUMMARY (VAL) ===")
print(
    f"{'Arm':12s} | {'Acc':>6s} | {'Brier':>6s} | {'BS Catch':>8s} | "
    f"{'G-Right':>7s} | {'phi(O,G)':>8s} | {'WDI Acc':>7s} | {'WDI phi':>7s} | "
    f"{'Logic Acc':>9s}"
)
print("-" * 96)
# Include O0 baseline row first
o0_all = evaluate_predictions(o0_val_preds, VAL_ITEM_STATS)
o0_wdi = evaluate_predictions(o0_val_preds, VAL_ITEM_STATS, family_filter="wdi")
o0_log = evaluate_predictions(o0_val_preds, VAL_ITEM_STATS, family_filter="logic")
print(
    f"{'O0 (base)':12s} | {o0_all['acc'] * 100:5.2f}% | {o0_all['brier']:6.4f} | "
    f"{o0_all['bs_catch'] * 100:7.2f}% | {o0_all['acc_when_g_right'] * 100:6.2f}% | "
    f"{o0_all['phi_with_g']:+8.3f} | {o0_wdi['acc'] * 100:6.2f}% | "
    f"{o0_wdi['phi_with_g']:+7.3f} | {o0_log['acc'] * 100:8.2f}%"
)
for res in pilot_results:
    a = res["val_metrics_overall"]
    w = res["val_metrics_wdi"]
    lg = res["val_metrics_logic"]
    print(
        f"{res['arm']:12s} | {a['acc'] * 100:5.2f}% | {a['brier']:6.4f} | "
        f"{a['bs_catch'] * 100:7.2f}% | {a['acc_when_g_right'] * 100:6.2f}% | "
        f"{a['phi_with_g']:+8.3f} | {w['acc'] * 100:6.2f}% | {w['phi_with_g']:+7.3f} | "
        f"{lg['acc'] * 100:8.2f}%"
    )
"""),
        code_cell("""
# Cell 7: Zip all outputs and download back to your Mac
import zipfile

zip_path = OUT_DIR.parent / "independence_colab_outputs.zip"
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(OUT_DIR.glob("*")):
        if p.is_file():
            zf.write(p, arcname=p.name)

print(f"Created {zip_path} ({zip_path.stat().st_size / 1024:.1f} KB)")
try:
    from google.colab import files

    files.download(str(zip_path))
except Exception as exc:
    print(f"Auto-download skipped ({exc}); grab the zip from Google Drive at {zip_path}")
"""),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12.0",
            },
            "accelerator": "GPU",
            "colab": {
                "gpuType": "L4",
                "provenance": [],
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    name = "independence_engineering_colab"
    if embedded_payload is not None:
        name += "_allinone"
    out_path = Path(__file__).resolve().parents[1] / "notebooks" / f"{name}.ipynb"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote valid notebook ({len(cells)} cells, syntax verified): {out_path}")


if __name__ == "__main__":
    main()

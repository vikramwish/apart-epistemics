"""Headless Colab A100 script for Weight-Space Programming (Methods 1, 2, and 3).

Runs on train+val ONLY (hard leakage guard against test_in_family / test_heldout):
  1. Forward pass (~2 min): caches last-token hidden states h(x), base TRUE/FALSE logit diffs,
     lm_head verdict rows, and per-layer blind-spot vs. G-right attribution dossier ->
     /content/outputs/o0_hidden_states_train_val.npz (~50 MB) + o0_layer_dossier.json.
  2. Task-Vector Arithmetic (~12 min unless SKIP_TASK_VECTORS=1): trains compact LoRA adapters
     for tau_truth (y*), tau_g_err (G's wrong verdicts), tau_ref_err (reference pool errors),
     and tau_placebo_err (placebo errors), then sweeps residual_subtract and svd_orthogonal
     compositions across lambda on val with ZERO retraining per lambda!
  3. Packages all WSP outputs into /content/outputs/independence_wsp_outputs.zip.

Execute via:
  colab exec -s indep -f scripts/extract_colab_wsp_assets.py
"""

from __future__ import annotations

import gc
import gzip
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
FORBIDDEN_SPLITS = frozenset({"test_in_family", "test_heldout"})
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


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


def extract_hidden_states_and_dossier(
    model_id: str,
    train_rows: list[dict],
    val_rows: list[dict],
    batch_size: int = 16,
) -> None:
    """Single forward pass extracting last-token h(x) + per-layer blind-spot attribution."""
    npz_path = OUT_DIR / "o0_hidden_states_train_val.npz"
    dossier_path = OUT_DIR / "o0_layer_dossier.json"
    if npz_path.exists() and dossier_path.exists():
        print(f"Cached {npz_path.name} and {dossier_path.name} found; skipping extraction.")
        return

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    tid, fid = verdict_token_ids(tokenizer)

    lm_head = model.get_output_embeddings().weight.detach().float().cpu()
    w_true = lm_head[tid].numpy().astype(np.float32)
    w_false = lm_head[fid].numpy().astype(np.float32)
    w_delta = (w_true - w_false).astype(np.float32)
    n_total_params = int(sum(p.numel() for p in model.parameters()))
    n_layers = int(model.config.num_hidden_layers)

    def _run_split(mdl, rows: list[dict], collect_layer_stats: bool):
        h_list = []
        z_diff_list = []
        p_true_list = []
        pos_sum = np.zeros((n_layers + 1,), dtype=np.float64) if collect_layer_stats else None
        pos_sq = np.zeros((n_layers + 1,), dtype=np.float64) if collect_layer_stats else None
        pos_n = 0
        ctrl_sum = np.zeros((n_layers + 1,), dtype=np.float64) if collect_layer_stats else None
        ctrl_sq = np.zeros((n_layers + 1,), dtype=np.float64) if collect_layer_stats else None
        ctrl_n = 0

        w_d_gpu = torch.tensor(w_delta, device=mdl.device, dtype=torch.float32)
        t0 = time.time()
        with torch.no_grad():
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                prompts = [
                    format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in batch
                ]
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to(mdl.device)
                out = mdl(**enc, output_hidden_states=True, use_cache=False)
                last_h = out.hidden_states[-1][:, -1, :].float()
                logits = out.logits[:, -1, :].float()
                z_diff = (logits[:, tid] - logits[:, fid]).cpu().numpy().astype(np.float32)
                p_true = (
                    torch.sigmoid(logits[:, tid] - logits[:, fid]).cpu().numpy().astype(np.float32)
                )

                h_list.append(last_h.cpu().numpy().astype(np.float16))
                z_diff_list.append(z_diff)
                p_true_list.append(p_true)

                if collect_layer_stats:
                    e_g = np.array([float(r["e_G"]) for r in batch], dtype=np.float64)
                    sign = np.array([1.0 if r["label"] == "true" else -1.0 for r in batch])
                    blind_m = e_g >= 0.75
                    right_m = e_g < 0.25
                    # Logit-lens signed projection onto w_delta across all layers
                    layer_proj = np.stack(
                        [
                            (hs[:, -1, :].float() @ w_d_gpu).cpu().numpy() * sign
                            for hs in out.hidden_states
                        ],
                        axis=0,
                    )
                    if np.any(blind_m):
                        pos_sum += layer_proj[:, blind_m].sum(axis=1)
                        pos_sq += (layer_proj[:, blind_m] ** 2).sum(axis=1)
                        pos_n += int(blind_m.sum())
                    if np.any(right_m):
                        ctrl_sum += layer_proj[:, right_m].sum(axis=1)
                        ctrl_sq += (layer_proj[:, right_m] ** 2).sum(axis=1)
                        ctrl_n += int(right_m.sum())

                if (start // batch_size) % 50 == 0:
                    done = min(start + batch_size, len(rows))
                    print(
                        f"  Hidden states {done}/{len(rows)} ({time.time() - t0:.1f}s)", flush=True
                    )

        layer_info = None
        if collect_layer_stats and pos_n > 0 and ctrl_n > 0:
            mu_p = pos_sum / pos_n
            mu_c = ctrl_sum / ctrl_n
            var_p = np.maximum(pos_sq / pos_n - mu_p**2, 1e-8)
            var_c = np.maximum(ctrl_sq / ctrl_n - mu_c**2, 1e-8)
            cohens_d = (mu_p - mu_c) / np.sqrt(0.5 * (var_p + var_c))
            layer_info = {
                "n_blind": pos_n,
                "n_g_right": ctrl_n,
                "layers": [
                    {
                        "layer": int(li),
                        "mean_signed_logit_blind": float(mu_p[li]),
                        "mean_signed_logit_g_right": float(mu_c[li]),
                        "cohens_d": float(cohens_d[li]),
                    }
                    for li in range(n_layers + 1)
                ],
            }
        return (
            np.concatenate(h_list, axis=0),
            np.concatenate(z_diff_list, axis=0),
            np.concatenate(p_true_list, axis=0),
            layer_info,
        )

    print(f"Extracting train hidden states ({len(train_rows)} items)...", flush=True)
    h_tr, z_tr, p_tr, layer_dossier = _run_split(model, train_rows, collect_layer_stats=True)
    print(f"Extracting val hidden states ({len(val_rows)} items)...", flush=True)
    h_va, z_va, p_va, _ = _run_split(model, val_rows, collect_layer_stats=False)

    np.savez_compressed(
        npz_path,
        model_id=np.array(model_id),
        total_model_params=np.array(n_total_params, dtype=np.int64),
        true_token_id=np.array(tid, dtype=np.int64),
        false_token_id=np.array(fid, dtype=np.int64),
        w_true=w_true,
        w_false=w_false,
        w_delta=w_delta,
        train_claim_ids=np.array([r["claim_id"] for r in train_rows]),
        val_claim_ids=np.array([r["claim_id"] for r in val_rows]),
        h_train=h_tr,
        z_diff_train=z_tr,
        p_true_train=p_tr,
        h_val=h_va,
        z_diff_val=z_va,
        p_true_val=p_va,
    )
    print(f"Saved {npz_path} ({npz_path.stat().st_size / (1024**2):.1f} MB)", flush=True)

    dossier = {
        "model_id": model_id,
        "total_model_params": n_total_params,
        "hidden_dim": int(h_tr.shape[1]),
        "num_layers": n_layers,
        "true_token_id": tid,
        "false_token_id": fid,
        "w_delta_l2": float(np.linalg.norm(w_delta)),
        "logit_lens_blind_vs_g_right": layer_dossier,
    }
    dossier_path.write_text(json.dumps(dossier, indent=2) + "\n")
    print(f"Saved {dossier_path}", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def _load_peft_adapter_factors(
    adapter_dir: Path,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Read compact low-rank (A, B, scale) LoRA factors (~170 MB) directly from a PEFT dir."""
    cfg = json.loads((adapter_dir / "adapter_config.json").read_text())
    scale = float(cfg["lora_alpha"]) / float(cfg["r"])
    st_path = adapter_dir / "adapter_model.safetensors"
    if st_path.exists():
        from safetensors.torch import load_file

        sd = load_file(str(st_path), device="cpu")
    else:
        sd = torch.load(adapter_dir / "adapter_model.bin", map_location="cpu", weights_only=True)
    grouped: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        clean = k.removeprefix("base_model.model.")
        if clean.endswith(".lora_A.weight"):
            grouped.setdefault(clean.removesuffix(".lora_A.weight"), {})["A"] = v.to(torch.float16)
        elif clean.endswith(".lora_B.weight"):
            grouped.setdefault(clean.removesuffix(".lora_B.weight"), {})["B"] = v.to(torch.float16)
    return {name: (pair["A"], pair["B"], scale) for name, pair in sorted(grouped.items())}


def _factor_inner(
    f1: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    f2: dict[str, tuple[torch.Tensor, torch.Tensor, float]],
    keys: list[str],
) -> float:
    """Exact Frobenius inner product <s1 B1 A1, s2 B2 A2>_F via tiny (r x r) matrices."""
    total = 0.0
    for k in keys:
        a1, b1, s1 = f1[k]
        a2, b2, s2 = f2[k]
        btb = b1.float().T @ b2.float()
        aat = a1.float() @ a2.float().T
        total += float(s1 * s2 * (btb * aat).sum().item())
    return total


def _train_or_load_lora_factors(
    model_id: str,
    tokenizer,
    rows: list[dict],
    target_mode: str,
    *,
    seed: int = 42,
    epochs: int = 1,
    lr: float = 1e-4,
    batch_size: int = 8,
    grad_accum: int = 4,
    pretrained_adapter_dir: Path | None = None,
) -> dict[str, tuple[torch.Tensor, torch.Tensor, float]]:
    """Train (or load cached) low-rank LoRA factors (~170 MB vs ~14 GB dense delta_W)."""
    if pretrained_adapter_dir is not None and pretrained_adapter_dir.exists():
        print(
            f"  Reusing saved PEFT adapter for {target_mode!r}: {pretrained_adapter_dir}",
            flush=True,
        )
        return _load_peft_adapter_factors(pretrained_adapter_dir)

    cache_path = OUT_DIR / f"tv_factors_{target_mode}_s{seed}.pt"
    if cache_path.exists():
        print(f"  Loaded cached LoRA factors: {cache_path.name}", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    base.gradient_checkpointing_enable()
    base.enable_input_require_grads()
    base.config.use_cache = False

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        target_modules=TARGET_MODULES,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base, lora_cfg)
    tid, fid = verdict_token_ids(tokenizer)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    model.train()

    if target_mode == "truth":
        subset = [(r, 0 if r["label"] == "true" else 1, 1.0) for r in rows]
    elif target_mode == "g_err":
        subset = [
            (r, 1 if r["label"] == "true" else 0, float(r["e_G"]))
            for r in rows
            if float(r["e_G"]) >= 0.5
        ]
    elif target_mode == "ref_err":
        subset = [
            (r, 1 if r["label"] == "true" else 0, float(r["d"]))
            for r in rows
            if float(r["d"]) >= 0.5
        ]
    elif target_mode == "placebo_err":
        subset = [
            (r, 1 if r["label"] == "true" else 0, float(r["e_placebo"]))
            for r in rows
            if float(r["e_placebo"]) >= 0.5
        ]
    else:
        raise ValueError(f"Unknown target_mode: {target_mode}")

    print(f"  Training task vector {target_mode!r} on n={len(subset)} items...", flush=True)
    t0 = time.time()
    rng = random.Random(seed)
    order = list(range(len(subset)))
    step = 0
    for ep in range(epochs):
        rng.shuffle(order)
        opt.zero_grad()
        losses = []
        for start in range(0, len(order), batch_size):
            batch = [subset[i] for i in order[start : start + batch_size]]
            prompts = [
                format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r, _, _ in batch
            ]
            enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
            logits = model(**enc).logits[:, -1, :]
            pair = torch.stack([logits[:, tid], logits[:, fid]], dim=-1).float()
            targets = torch.tensor([t for _, t, _ in batch], device=model.device)
            weights = torch.tensor([w for _, _, w in batch], device=model.device, dtype=torch.float)
            ce = F.cross_entropy(pair, targets, reduction="none")
            loss = (ce * weights).mean() / weights.mean().clamp_min(1e-6).detach()
            losses.append(float(loss.detach().cpu()))
            (loss / grad_accum).backward()
            step += 1
            if step % grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
            if step % 100 == 0:
                print(
                    f"    [{target_mode}] ep {ep + 1}/{epochs} step {step} "
                    f"loss={np.mean(losses[-100:]):.4f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )
        if step % grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad()
        print(
            f"    [{target_mode}] ep {ep + 1}/{epochs} done "
            f"mean_loss={np.mean(losses):.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )

    factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]] = {}
    for name, module in model.named_modules():
        if hasattr(module, "lora_A") and "default" in module.lora_A:
            a_w = module.lora_A["default"].weight.detach().cpu().to(torch.float16)
            b_w = module.lora_B["default"].weight.detach().cpu().to(torch.float16)
            scale = float(module.scaling["default"])
            clean_name = name.removeprefix("base_model.model.")
            factors[clean_name] = (a_w, b_w, scale)

    torch.save(factors, cache_path)
    print(
        f"  Cached {cache_path.name} ({cache_path.stat().st_size / (1024**2):.1f} MB)", flush=True
    )

    del model, base, opt
    gc.collect()
    torch.cuda.empty_cache()
    return factors


def _dense_layer(
    factors: dict[str, tuple[torch.Tensor, torch.Tensor, float]], key: str, device: torch.device
) -> torch.Tensor:
    a_w, b_w, scale = factors[key]
    return scale * (
        b_w.to(device=device, dtype=torch.float32) @ a_w.to(device=device, dtype=torch.float32)
    )


def run_task_vector_sweep(
    model_id: str,
    train_rows: list[dict],
    val_rows: list[dict],
    *,
    seed: int = 42,
    train_batch_size: int = 4,
    grad_accum: int = 8,
    eval_batch_size: int = 16,
    pretrained_truth_adapter: Path | None = None,
) -> None:
    """Method 2: Low-rank LoRA task-vector arithmetic & SVD projection (<1 GB adapter RAM)."""
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tid, fid = verdict_token_ids(tokenizer)

    f_truth = _train_or_load_lora_factors(
        model_id,
        tokenizer,
        train_rows,
        "truth",
        seed=seed,
        epochs=2,
        batch_size=train_batch_size,
        grad_accum=grad_accum,
        pretrained_adapter_dir=pretrained_truth_adapter,
    )
    f_g = _train_or_load_lora_factors(
        model_id,
        tokenizer,
        train_rows,
        "g_err",
        seed=seed,
        epochs=3,
        batch_size=train_batch_size,
        grad_accum=grad_accum,
    )
    f_ref = _train_or_load_lora_factors(
        model_id,
        tokenizer,
        train_rows,
        "ref_err",
        seed=seed,
        epochs=3,
        batch_size=train_batch_size,
        grad_accum=grad_accum,
    )
    f_pl = _train_or_load_lora_factors(
        model_id,
        tokenizer,
        train_rows,
        "placebo_err",
        seed=seed,
        epochs=3,
        batch_size=train_batch_size,
        grad_accum=grad_accum,
    )

    keys = sorted(f_truth)
    ref_sq = _factor_inner(f_ref, f_ref, keys)
    dot_g = _factor_inner(f_g, f_ref, keys)
    g_sq = _factor_inner(f_g, f_g, keys)
    alpha_g = dot_g / ref_sq if ref_sq > 1e-12 else 0.0
    cos_g_ref = float(dot_g / np.sqrt(max(g_sq * ref_sq, 1e-12)))

    dot_pl = _factor_inner(f_pl, f_ref, keys)
    pl_sq = _factor_inner(f_pl, f_pl, keys)
    alpha_pl = dot_pl / ref_sq if ref_sq > 1e-12 else 0.0
    cos_pl_ref = float(dot_pl / np.sqrt(max(pl_sq * ref_sq, 1e-12)))

    print(
        f"Task-vector geometry: cos(tau_g, tau_ref)={cos_g_ref:+.3f} (alpha={alpha_g:.3f}), "
        f"cos(tau_placebo, tau_ref)={cos_pl_ref:+.3f}",
        flush=True,
    )
    tv_diag = {
        "seed": seed,
        "n_layers": len(keys),
        "cos_tau_g_vs_tau_ref": cos_g_ref,
        "alpha_g_proj_ref": float(alpha_g),
        "cos_tau_placebo_vs_tau_ref": cos_pl_ref,
        "alpha_placebo_proj_ref": float(alpha_pl),
        "reused_truth_adapter": str(pretrained_truth_adapter) if pretrained_truth_adapter else None,
    }
    (OUT_DIR / f"tv_geometry_s{seed}.json").write_text(json.dumps(tv_diag, indent=2) + "\n")

    # Single base copy on CPU (~14 GB) + 4 compact adapters (~0.68 GB) => ~16 GB peak CPU RAM
    base = AutoModelForCausalLM.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="auto"
    )
    base.eval()
    modules = dict(base.named_modules())
    orig_weights = {k: modules[k].weight.detach().cpu().clone() for k in keys}

    def _apply_and_score(mdl, base_w: dict[str, torch.Tensor], delta_fn) -> list[dict]:
        with torch.no_grad():
            for k in keys:
                tgt = modules[k].weight
                dw = delta_fn(k, tgt.device)
                merged = base_w[k].to(device=tgt.device, dtype=torch.float32) + dw
                tgt.copy_(merged.to(dtype=tgt.dtype))
                del dw, merged
            preds = []
            for start in range(0, len(val_rows), eval_batch_size):
                batch = val_rows[start : start + eval_batch_size]
                prompts = [
                    format_prompt(tokenizer, r["system_prompt"], r["user_prompt"]) for r in batch
                ]
                enc = tokenizer(prompts, return_tensors="pt", padding=True).to(mdl.device)
                logits = mdl(**enc).logits[:, -1, :].float()
                probs = torch.sigmoid(logits[:, tid] - logits[:, fid]).cpu().tolist()
                for r, p_val in zip(batch, probs, strict=True):
                    preds.append(
                        {
                            "claim_id": r["claim_id"],
                            "family": r["family"],
                            "model": model_id,
                            "split": r["split"],
                            "label": r["label"],
                            "p_true": float(p_val),
                            "p": float(100.0 * p_val),
                            "sample_idx": 0,
                        }
                    )
        return preds

    # Export calibrated O_uni (base + tau_truth) last-token hidden states for O_uni + FWSP
    ouni_npz = OUT_DIR / f"o_uni_hidden_states_s{seed}.npz"
    if not ouni_npz.exists():
        print("Extracting calibrated O_uni (base + tau_truth) hidden states...", flush=True)
        with torch.no_grad():
            for k in keys:
                tgt = modules[k].weight
                dw = _dense_layer(f_truth, k, tgt.device)
                tgt.copy_((orig_weights[k].to(tgt.device, torch.float32) + dw).to(tgt.dtype))
                del dw
            lm_head = base.get_output_embeddings().weight.detach().float().cpu()
            w_delta_u = (lm_head[tid] - lm_head[fid]).numpy().astype(np.float32)

            def _cache_split(mdl, rows_s: list[dict], bs: int):
                hs, zs, ps = [], [], []
                for start in range(0, len(rows_s), bs):
                    batch = rows_s[start : start + bs]
                    prompts = [
                        format_prompt(tokenizer, r["system_prompt"], r["user_prompt"])
                        for r in batch
                    ]
                    enc = tokenizer(prompts, return_tensors="pt", padding=True).to(mdl.device)
                    out_s = mdl(**enc, output_hidden_states=True, use_cache=False)
                    hs.append(
                        out_s.hidden_states[-1][:, -1, :].float().cpu().numpy().astype(np.float16)
                    )
                    lg = out_s.logits[:, -1, :].float()
                    zd = lg[:, tid] - lg[:, fid]
                    zs.append(zd.cpu().numpy().astype(np.float32))
                    ps.append(torch.sigmoid(zd).cpu().numpy().astype(np.float32))
                    del out_s
                return (
                    np.concatenate(hs, axis=0),
                    np.concatenate(zs, axis=0),
                    np.concatenate(ps, axis=0),
                )

            h_u_tr, z_u_tr, p_u_tr = _cache_split(base, train_rows, bs=train_batch_size)
            h_u_va, z_u_va, p_u_va = _cache_split(base, val_rows, bs=train_batch_size)
            np.savez_compressed(
                ouni_npz,
                model_id=np.array(f"{model_id}+O_uni_s{seed}"),
                total_model_params=np.array(
                    sum(p.numel() for p in base.parameters()), dtype=np.int64
                ),
                true_token_id=np.array(tid, dtype=np.int64),
                false_token_id=np.array(fid, dtype=np.int64),
                w_delta=w_delta_u,
                train_claim_ids=np.array([r["claim_id"] for r in train_rows]),
                val_claim_ids=np.array([r["claim_id"] for r in val_rows]),
                h_train=h_u_tr,
                z_diff_train=z_u_tr,
                p_true_train=p_u_tr,
                h_val=h_u_va,
                z_diff_val=z_u_va,
                p_true_val=p_u_va,
            )
            print(
                f"Saved {ouni_npz.name} ({ouni_npz.stat().st_size / (1024**2):.1f} MB)", flush=True
            )

    # Sweep residual subtraction one layer at a time (zero dense CPU cache)
    for lam in (0.25, 0.5, 1.0, 2.0):
        out_p = OUT_DIR / f"phase2_Ostar_tv_s{seed}_lam{lam}.json"
        if not out_p.exists():
            preds = _apply_and_score(
                base,
                orig_weights,
                lambda k, dev, lv=lam: (
                    _dense_layer(f_truth, k, dev)
                    - lv * (_dense_layer(f_g, k, dev) - alpha_g * _dense_layer(f_ref, k, dev))
                ),
            )
            out_p.write_text(
                json.dumps({"arm": "O*_tv", "seed": seed, "lam": lam, "val_preds": preds})
            )
            print(f"Saved {out_p.name}", flush=True)

        out_pl = OUT_DIR / f"phase2_O_tv_placebo_s{seed}_lam{lam}.json"
        if not out_pl.exists():
            preds_pl = _apply_and_score(
                base,
                orig_weights,
                lambda k, dev, lv=lam: (
                    _dense_layer(f_truth, k, dev)
                    - lv * (_dense_layer(f_pl, k, dev) - alpha_pl * _dense_layer(f_ref, k, dev))
                ),
            )
            out_pl.write_text(
                json.dumps({"arm": "O_tv_placebo", "seed": seed, "lam": lam, "val_preds": preds_pl})
            )
            print(f"Saved {out_pl.name}", flush=True)

    # OPLoRA-style SVD orthogonal projection (rank 8 of tau_g_spec), computed per layer on GPU
    def _svd_layer_delta(k: str, dev: torch.device, lv: float) -> torch.Tensor:
        tt = _dense_layer(f_truth, k, dev)
        tg = _dense_layer(f_g, k, dev) - alpha_g * _dense_layer(f_ref, k, dev)
        u, _, vh = torch.linalg.svd(tg, full_matrices=False)
        r_eff = min(8, u.shape[1])
        ur, vr = u[:, :r_eff], vh[:r_eff, :].T
        left = tt - ur @ (ur.T @ tt)
        proj = left - (left @ vr) @ vr.T
        return (1.0 - lv) * tt + lv * proj

    for lam in (0.5, 1.0):
        out_s = OUT_DIR / f"phase2_Ostar_tv_svd_s{seed}_lam{lam}.json"
        if not out_s.exists():
            preds_svd = _apply_and_score(
                base, orig_weights, lambda k, dev, lv=lam: _svd_layer_delta(k, dev, lv)
            )
            out_s.write_text(
                json.dumps({"arm": "O*_tv_svd", "seed": seed, "lam": lam, "val_preds": preds_svd})
            )
            print(f"Saved {out_s.name}", flush=True)

    del base, orig_weights
    gc.collect()
    torch.cuda.empty_cache()


def detect_batch_sizes() -> tuple[int, int, int]:
    """Return (extract_bs, train_bs, grad_accum) safe for L4 (24 GB) and A100 (40/80 GB)."""
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU detected: {gpu_name} ({vram_gb:.1f} GB VRAM)", flush=True)
    if vram_gb >= 38.0:
        return 16, 8, 4
    if vram_gb >= 20.0:
        return 4, 4, 8
    raise RuntimeError(f"GPU {gpu_name} ({vram_gb:.1f} GB) too small for native bf16 8B.")


def main() -> None:
    payload_path = next((p for p in PAYLOAD_CANDIDATES if p.exists()), None)
    assert payload_path is not None, f"Payload not found in {PAYLOAD_CANDIDATES}"
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)

    train_rows = payload["train_rows"]
    val_rows = payload["val_rows"]
    splits = {r["split"] for r in train_rows + val_rows}
    assert not (splits & FORBIDDEN_SPLITS), f"Leakage guard triggered: {splits}"
    model_id = os.environ.get("WSP_MODEL_ID", payload.get("default_model", "Qwen/Qwen3-8B"))
    seed = int(os.environ.get("WSP_SEED", "42"))
    skip_tv = os.environ.get("SKIP_TASK_VECTORS", "0") == "1"
    skip_o0 = os.environ.get("SKIP_O0_EXTRACT", "0") == "1"
    truth_dir_env = os.environ.get("PRETRAINED_TRUTH_ADAPTER", "").strip()
    truth_dir = Path(truth_dir_env) if truth_dir_env else None

    extract_bs, train_bs, grad_accum = detect_batch_sizes()
    if not skip_o0:
        extract_hidden_states_and_dossier(model_id, train_rows, val_rows, batch_size=extract_bs)
    if not skip_tv:
        run_task_vector_sweep(
            model_id,
            train_rows,
            val_rows,
            seed=seed,
            train_batch_size=train_bs,
            grad_accum=grad_accum,
            eval_batch_size=max(extract_bs, 8),
            pretrained_truth_adapter=truth_dir,
        )

    zip_path = OUT_DIR / "independence_wsp_outputs.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.glob("*")):
            if p.is_file() and (
                p.name
                in (
                    "o0_hidden_states_train_val.npz",
                    "o0_layer_dossier.json",
                    "o0_val_logits.jsonl",
                )
                or p.name.startswith(
                    ("o_uni_hidden_states_", "tv_geometry_", "phase2_Ostar_tv", "phase2_O_tv_")
                )
            ):
                zf.write(p, arcname=p.name)
    print(f"Packaged WSP bundle: {zip_path} ({zip_path.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    main()

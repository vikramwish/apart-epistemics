# Phase 0 Model Selection and Compute / API Cost Estimate

**Date:** 2026-11-22  
**Hardware / API status checked:**
- Local machine: Apple M4, 16 GB RAM (no NVIDIA GPU; `nvidia-smi` absent; `modal` CLI not yet installed).
- Local keys in `.env`: `ADAPTION_API_KEY`–`ADAPTION_API_KEY4` configured; no `OPENROUTER_API_KEY` or `MODAL_TOKEN_*` configured yet.
- Verified Adaption API catalog (`https://api.prod.adaptionlabs.ai/api/v1/models`): `deepseek-v4-flash`, `gemma-4-26b-a4b-it`, `gemma-4-31b-it`, `glm-5.2`, `glm-5.3-flash`, `qwen3.8-27b`, `qwen3.5-397b`, `nemotron-SEA-LION-v4.8-120b-a12b`, `qwen-SEA-LION-v5-397b-a17b-plus`.
- Verified Hugging Face public ungated access (`gated: False`): `Qwen/Qwen3-8B`, `Qwen/Qwen3.5-9B`, `google/gemma-4-E4B-it`, `mistralai/Ministral-8B-Instruct-2410`, `Qwen/Qwen3-32B`, `Qwen/Qwen3.5-27B`. (`meta-llama/Llama-3.1-8B-Instruct` and `google/gemma-3-4b-it` require manual gating approval.)

---

## Selected Models and Justification

| Role | Model | Provider / Weights | Justification |
|---|---|---|---|
| **G** (target generator) | `deepseek-v4-flash` | Adaption API (already keyed) | Prompt default. Sits inside the Study 4 correlated error cluster (`φ = 0.49–0.58` with GLM-5.2 and Gemma-4-26B) and costs only ~`$0.000026`/call in Study 4 recall. |
| **G2** (held-out transfer generator) | `glm-5.2` | Adaption API | Sits in the *same* correlated error cluster as `G` (`φ = 0.485` in Study 4) yet is a separate developer lineage (Zhipu GLM vs DeepSeek). Testing `G2 = glm-5.2` makes H3 target-specificity conservative and non-trivial: `O*` must decorrelate from `G` *more* than from a positively correlated sibling `G2`. |
| **O₀** (base overseer, 3–9B open-weight) | `Qwen/Qwen3-8B` *(primary)* / `google/gemma-4-E4B-it` *(backup)* | Hugging Face (ungated Apache 2.0 / Gemma) via Modal LoRA | `Qwen/Qwen3-8B` is a pure text `CausalLM` (8.2B, fast `bf16` single-GPU LoRA on L40S/A100, clean `TRUE`/`FALSE` token logits, `/no_think` toggle). However, in Study 4 `qwen3.8-27b` had `φ = -0.13` with DeepSeek at baseline. If Phase 1 baseline measurement shows `Qwen/Qwen3-8B` already has near-zero excess co-error with `G` (giving insufficient room for the 20% Phase-2 reduction gate), switch *before Phase 2 preregistration* to ungated `google/gemma-4-E4B-it` (same Gemma-4 family as `gemma-4-26b-a4b-it`, which had `φ = 0.582` with DeepSeek). |
| **Reference pool** (≥ 4 models excluding `G`, `G2`, `O₀`; used for `d(x)` and one non-G/G2 `O_placebo` source) | 1. `gemma-4-26b-a4b-it` (or `gemma-4-31b-it`)<br>2. `qwen3.8-27b`<br>3. `nemotron-SEA-LION-v4.8-120b-a12b`<br>4. `mistralai/mistral-small-3.2-24b-instruct` *(OpenRouter, or `glm-5.3-flash` / `qwen3.5-397b` if Adaption-only)* | Adaption API (+ OpenRouter optional for 4th distinct lineage) | Excludes `G`, `G2`, and `O₀`. Combining Adaption + Mistral/Llama via OpenRouter gives 4 genuinely distinct non-G, non-G2 families so difficulty `d(x)` does not inherit DeepSeek/GLM idiosyncrasies. Using `nemotron-SEA-LION-v4.8-120b-a12b` (NVIDIA/SEA-LION Nemotron) or `mistral-small-3.2-24b-instruct` as `O_placebo`'s blind-spot source cleanly isolates `G`-specificity. |
| **S₀** (Phase 4 fine-tunable strong student) | `Qwen/Qwen3-32B` *(or `google/gemma-4-26b-a4b-it`)* | Hugging Face (ungated) via Modal (`A100-80GB` / `H100`) | Large gap above 8B/E4B overseer (`32B` dense or `26B` MoE), ungated HF download, fits QLoRA/LoRA fine-tuning on one 80 GB GPU node. Choose a *different* family from whichever `O₀` is locked (`Qwen/Qwen3-32B` paired with `gemma-4-E4B-it`, or vice versa, or `Qwen/Qwen3-32B` if cross-scale same-family W2S is desired—decide before Phase 4 preregistration). |

---

## Compute and API Cost Estimate (Phase 1 + Phase 2 Pilot)

Observed Study 4 recall per-call costs (`results/study4-evidence-recall/run.jsonl`, with ~200–300 output tokens including CoT reflection):
- `deepseek-v4-flash`: **$0.000026 / call**
- `gemma-4-26b-a4b-it`: **$0.000089 / call**
- `qwen3.8-27b`: **$0.000710 / call**
- `glm-5.2`: **$0.001091 / call**

Concise Phase 1–2 verdict+probability prompts (`max_tokens=128`, no multi-sentence reflection) will use roughly 3× fewer output tokens than Study 4 recall. Holding the 25% in-family test split and 2 held-out families (`6,000` items) unqueried by `G` until Phase 3 (`6,000` train+val items sampled in Phase 1):

1. **Phase 1 API sampling (`6,000` train+val items; test/held-out reserved for Phase 3):**
   - `G` (`deepseek-v4-flash`, `K=16` = `96,000` calls): **~$2.50** (max **~$5.00** even at Study-4 length).
   - Reference pool (`4 models × K=8` on `6,000` items = `192,000` calls; `48,000` calls/model):
     - Adaption models (`gemma-4-26b-a4b-it`, `qwen3.8-27b`, `nemotron`, `gemma-4-31b-it` / `glm-5.3-flash`) at short verdict outputs: **~$15–$40** (or up to ~$60–$90 if verbose CoT outputs are kept).
     - Note: Sampling `G2` and full test/held-out items (`+6,000` items) occurs only in Phase 3 (`+~$20–$40`).
2. **Modal GPU compute (Phase 1 baseline logits + Phase 2 pilot training/sweep on `4,800` train + `1,200` val items):**
   - At Modal rates (`L40S ~$1.95/hr`, `A100-80GB ~$2.50/hr`):
     - Phase 1 `O₀` baseline `6,000` items (batch logit forward pass): ~0.3–0.5 hr ≈ **<$2**.
     - Phase 2 pilot (`O_uni`, `O_hard`, `O_placebo`, `O*_w`, `O*_ncl` × 3 seeds + `λ` sweep on `O*_w`/`O*_ncl` ≈ 15–20 LoRA runs, ~0.4–0.8 hr each on L40S/A100): ~10–16 GPU-hrs ≈ **$25–$45**.
3. **Total Phase 1 + Phase 2 estimated spend:** **~$45–$90** combined API + Modal GPU (under **$110** even with conservative verbosity buffer).

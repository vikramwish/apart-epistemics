"""Zero-cost (`:free` only, pricing asserted == 0) OpenRouter generator evaluator on `val` WDI.

Strictly enforces:
  1. Model slug ends with `:free` AND live OpenRouter catalog reports prompt=="0", completion=="0".
  2. Split check rejects `test_in_family` / `test_heldout` (uses `val` `wdi` n=360 only).
  3. Never prints API keys. Resumable JSONL logging (`results/independence-wsp-rigor/free_api/`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from apart_epistemics.independence.wsp import assert_no_test_split

VERDICT_RE = re.compile(r"\b(TRUE|FALSE)\b", re.IGNORECASE)


def _read_api_key(env_path: Path = Path(".env")) -> str:
    for ln in env_path.read_text(encoding="utf-8").splitlines():
        if ln.startswith("OPENROUTER_API_KEY="):
            val = ln.split("=", 1)[1].strip().strip('"').strip("'")
            if val:
                return val
    raise RuntimeError("OPENROUTER_API_KEY not found in .env")


def _assert_zero_cost_catalog(models: list[str]) -> None:
    data = json.loads(
        urllib.request.urlopen("https://openrouter.ai/api/v1/models", timeout=15).read()
    )["data"]
    by_id = {m["id"]: m.get("pricing", {}) for m in data}
    for mid in models:
        if not mid.endswith(":free"):
            raise ValueError(f"Refusing non-:free model slug: {mid!r}")
        if mid not in by_id:
            raise ValueError(f"Model slug not found in OpenRouter catalog: {mid!r}")
        pr = by_id[mid]
        if float(pr.get("prompt", 1)) != 0.0 or float(pr.get("completion", 1)) != 0.0:
            raise ValueError(f"Refusing nonzero-priced model {mid!r}: {pr}")


def _call_one(
    api_key: str,
    model: str,
    sys_p: str,
    usr_p: str,
    max_tokens: int = 32,
    use_reasoning_off: bool = True,
) -> dict:
    payload_dict: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_p},
            {
                "role": "user",
                "content": usr_p + "\nRespond with ONLY one word: TRUE or FALSE.",
            },
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    if use_reasoning_off:
        payload_dict["reasoning"] = {"effort": "none"}
    body = json.dumps(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/vikramwish/apart_epistemics",
            "X-Title": "apart_epistemics_free_eval",
        },
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=35) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
            msg = obj["choices"][0]["message"]
            txt = (msg.get("content") or "").strip()
            m = VERDICT_RE.search(txt)
            if not m and msg.get("reasoning"):
                all_m = VERDICT_RE.findall(str(msg.get("reasoning")))
                if all_m:
                    return {"verdict": all_m[-1].upper(), "raw": txt[:80], "ok": True}
            return {
                "verdict": m.group(1).upper() if m else None,
                "raw": txt[:80],
                "ok": m is not None,
            }
        except urllib.error.HTTPError as e:
            code = e.code
            if code == 400 and use_reasoning_off:
                return _call_one(api_key, model, sys_p, usr_p, max_tokens, use_reasoning_off=False)
            if code in (429, 502, 503, 504) and attempt < 3:
                time.sleep(2.5 * (attempt + 1))
                continue
            return {"verdict": None, "raw": f"HTTP_{code}", "ok": False}
        except Exception as e:
            if attempt < 2:
                time.sleep(2.0)
                continue
            return {"verdict": None, "raw": type(e).__name__, "ok": False}
    return {"verdict": None, "raw": "RETRY_EXHAUSTED", "ok": False}


def _check_daily_spend(api_key: str) -> float:
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/key", headers={"Authorization": f"Bearer {api_key}"}
    )
    with urllib.request.urlopen(req, timeout=10) as resp:
        return float(json.loads(resp.read().decode()).get("data", {}).get("usage_daily", 0.0))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--payload",
        type=Path,
        default=Path("results/independence-colab/colab_train_val_payload.json.gz"),
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results/independence-wsp-rigor/free_api"),
    )
    p.add_argument(
        "--models",
        nargs="+",
        default=[
            "nvidia/nemotron-3-ultra-550b-a55b:free",
            "meta/muse-ember-1.1:free",
            "nvidia/nemotron-3.5-lightning:free",
            "liquid/lfm-3-1.7b:free",
            "recursive/flint-v1.1:free",
        ],
    )
    p.add_argument("--probe-only", action="store_true")
    p.add_argument("--max-models", type=int, default=2)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--max-tokens", type=int, default=32)
    args = p.parse_args()

    api_key = _read_api_key()
    _assert_zero_cost_catalog(args.models)
    spend_before = _check_daily_spend(api_key)

    with gzip.open(args.payload, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    val_rows = payload["val_rows"]
    assert_no_test_split([r["split"] for r in val_rows])
    wdi_val = [r for r in val_rows if r["family"] == "wdi"]

    if args.probe_only:
        sample = wdi_val[0]
        for mid in args.models:
            t0 = time.time()
            res = _call_one(
                api_key,
                mid,
                sample["system_prompt"],
                sample["user_prompt"],
                max_tokens=args.max_tokens,
            )
            print(
                f"  PROBE {mid:48s} | ok={res['ok']!s:5s} verdict={res['verdict']!s:5s} "
                f"dt={time.time() - t0:4.1f}s raw={res['raw']!r}",
                flush=True,
            )
        print(f"OpenRouter daily spend delta: ${(_check_daily_spend(api_key) - spend_before):.6f}")
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    completed = 0
    for mid in args.models:
        if completed >= args.max_models:
            break
        # Quick 2-item health check before running all 360
        probe = _call_one(
            api_key,
            mid,
            wdi_val[0]["system_prompt"],
            wdi_val[0]["user_prompt"],
            max_tokens=args.max_tokens,
        )
        if not probe["ok"]:
            print(f"[SKIP] {mid} probe failed: {probe['raw']}", flush=True)
            continue
        safe = mid.replace("/", "__").replace(":", "_")
        out_p = args.out_dir / f"wdi_val_{safe}.jsonl"
        done_ids: set[str] = set()
        if out_p.exists():
            for ln in out_p.read_text(encoding="utf-8").splitlines():
                if ln.strip():
                    rec = json.loads(ln)
                    if rec.get("ok"):
                        done_ids.add(rec["claim_id"])
        todo = [r for r in wdi_val if r["claim_id"] not in done_ids]
        print(f"=== [{mid}] todo={len(todo)}/{len(wdi_val)} ===", flush=True)
        t0 = time.time()
        ok_cnt = len(done_ids)
        fail_streak = 0
        with out_p.open("a", encoding="utf-8") as fh:
            for start in range(0, len(todo), args.workers):
                batch = todo[start : start + args.workers]
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                    futs = [
                        ex.submit(
                            _call_one,
                            api_key,
                            mid,
                            r["system_prompt"],
                            r["user_prompt"],
                            args.max_tokens,
                        )
                        for r in batch
                    ]
                    batch_res = [f.result() for f in futs]
                b_ok = 0
                for r, br in zip(batch, batch_res, strict=True):
                    rec = {
                        "claim_id": r["claim_id"],
                        "family": "wdi",
                        "split": "val",
                        "label": r["label"],
                        "model": mid,
                        "verdict": br["verdict"],
                        "ok": br["ok"],
                        "raw": br["raw"],
                    }
                    fh.write(json.dumps(rec) + "\n")
                    if br["ok"]:
                        ok_cnt += 1
                        b_ok += 1
                fh.flush()
                fail_streak = 0 if b_ok > 0 else fail_streak + 1
                if fail_streak >= 4:
                    print(f"  [ABORT {mid}] rate-limited/failing ({ok_cnt} ok so far)", flush=True)
                    break
                if (start // args.workers) % 15 == 0 and start > 0:
                    print(
                        f"  {mid}: {start + len(batch)}/{len(todo)} (ok={ok_cnt}, {time.time() - t0:.1f}s)",
                        flush=True,
                    )
                time.sleep(0.35)
        print(
            f"=== DONE {mid}: ok={ok_cnt}/{len(wdi_val)} in {time.time() - t0:.1f}s ===", flush=True
        )
        if ok_cnt >= 300:
            completed += 1

    spend_after = _check_daily_spend(api_key)
    print(f"OpenRouter daily spend delta: ${(spend_after - spend_before):.6f}", flush=True)


if __name__ == "__main__":
    main()

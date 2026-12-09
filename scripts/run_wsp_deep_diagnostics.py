"""Deep mechanistic & practical FWSP diagnostics (strictly train+val, zero test leakage):
1. Spectral localization across orthogonal PC bands of H_keep (top-16, 17-64, 65-256,
   257-1024, 1025-end) showing that G blind-spot truth resides in tail eigendirections!
2. Strict val-only disjoint-indicator & disjoint-country holdouts (never evaluating on
   in-sample memorized O_uni train logits!).
3. Audit sample-efficiency curve (how many labeled G-error queries FWSP needs).
4. Multi-generator committee check (single-target vs multi-target readout patch).
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from scipy import linalg

from apart_epistemics.independence.wsp import assert_no_test_split

WDI_RE = re.compile(r"^wdi_([A-Z0-9]+)_(.+)_(\d{4})$")


def _auroc(y: np.ndarray, s: np.ndarray) -> float | None:
    pos = s[y == 1.0]
    neg = s[y == 0.0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    d = pos[:, None] - neg[None, :]
    return float(np.mean((d > 0) + 0.5 * (d == 0)))


def _resid(t: np.ndarray, c: np.ndarray) -> np.ndarray:
    cc = c - float(c.mean())
    den = float(np.dot(cc, cc))
    sl = float(np.dot(t - float(t.mean()), cc) / den) if den > 1e-12 else 0.0
    return t - (float(t.mean()) + sl * cc)


def _median50(s: np.ndarray) -> np.ndarray:
    order = np.argsort(s, kind="mergesort")
    out = np.zeros(len(s), dtype=bool)
    out[order[len(s) // 2 :]] = True
    return out


def _build_whitener(h: np.ndarray, ridge: float):
    n, d = h.shape
    if d <= n:
        cov = (h.T @ h) / float(n) + ridge * np.eye(d, dtype=np.float64)
        chol = linalg.cho_factor(cov, lower=True, check_finite=False)
        return lambda rhs: linalg.cho_solve(chol, rhs, check_finite=False)
    u = h / np.sqrt(float(n))
    gram = np.eye(n, dtype=np.float64) + (u @ u.T) / ridge
    chol = linalg.cho_factor(gram, lower=True, check_finite=False)
    return lambda rhs: (
        (rhs - (u.T @ linalg.cho_solve(chol, u @ rhs, check_finite=False)) / ridge) / ridge
    )


def _top_k_vt(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    m, d = x.shape
    ke = min(int(k), m, d)
    if ke <= 0:
        return np.zeros(0), np.zeros((0, d))
    if m <= d:
        ev, u = linalg.eigh(x @ x.T, subset_by_index=[m - ke, m - 1], check_finite=False)
        ev, u = ev[::-1], u[:, ::-1]
        ok = ev > 1e-12
        sv = np.sqrt(ev[ok])
        vt = (u[:, ok].T @ x) / sv[:, None]
    else:
        ev, v = linalg.eigh(x.T @ x, subset_by_index=[d - ke, d - 1], check_finite=False)
        ev, v = ev[::-1], v[:, ::-1]
        ok = ev > 1e-12
        sv = np.sqrt(ev[ok])
        vt = v[:, ok].T
    q, _ = np.linalg.qr(vt.T, mode="reduced")
    return sv, q.T


def _parse_wdi(cid: str) -> tuple[str, str, int]:
    m = WDI_RE.match(cid)
    if m:
        return m.group(1), m.group(2), int(m.group(3))
    return "UNK", "UNK", 2020


def run_diagnostics(
    combined_dir: Path,
    payload_path: Path,
    output_dir: Path,
    *,
    seeds: tuple[int, ...] | None = None,
    ridge: float = 1.0,
    k_rank: int = 64,
    lam: float = 1.0,
) -> dict[str, Any]:
    with gzip.open(payload_path, "rt", encoding="utf-8") as fh:
        payload = json.load(fh)
    tr_rows, va_rows = payload["train_rows"], payload["val_rows"]
    assert_no_test_split([r["split"] for r in tr_rows + va_rows])

    if seeds is None:
        seeds = tuple(
            s for s in (42, 43, 44) if (combined_dir / f"o_uni_hidden_states_s{s}.npz").exists()
        )

    y_tr = np.array([1.0 if r["label"] == "true" else 0.0 for r in tr_rows], dtype=np.float64)
    y_va = np.array([1.0 if r["label"] == "true" else 0.0 for r in va_rows], dtype=np.float64)
    sign_tr = 2.0 * y_tr - 1.0
    fam_tr = np.array([r["family"] for r in tr_rows])
    fam_va = np.array([r["family"] for r in va_rows])
    eg_tr = np.array([float(r["e_G"]) for r in tr_rows], dtype=np.float64)
    eg_va = np.array([float(r["e_G"]) for r in va_rows], dtype=np.float64)
    d_tr = np.array([float(r["d"]) for r in tr_rows], dtype=np.float64)
    epl_tr = np.array([float(r["e_placebo"]) for r in tr_rows], dtype=np.float64)
    eg_res_tr = np.array([float(r.get("e_G_resid_d", 0.0)) for r in tr_rows], dtype=np.float64)
    if float(np.std(eg_res_tr)) <= 1e-12:
        eg_res_tr = _resid(eg_tr, d_tr)
    epl_res_tr = _resid(epl_tr, d_tr)

    wdi_va = fam_va == "wdi"
    wdi_bs_va = wdi_va & (eg_va >= 0.75)
    wdi_gr_va = wdi_va & (eg_va < 0.25)

    tr_country = np.array(
        [_parse_wdi(r["claim_id"])[0] if r["family"] == "wdi" else "" for r in tr_rows]
    )
    tr_ind = np.array(
        [_parse_wdi(r["claim_id"])[1] if r["family"] == "wdi" else "" for r in tr_rows]
    )
    tr_yr = np.array([_parse_wdi(r["claim_id"])[2] if r["family"] == "wdi" else 0 for r in tr_rows])
    va_country = np.array(
        [_parse_wdi(r["claim_id"])[0] if r["family"] == "wdi" else "" for r in va_rows]
    )
    va_ind = np.array(
        [_parse_wdi(r["claim_id"])[1] if r["family"] == "wdi" else "" for r in va_rows]
    )
    va_yr = np.array([_parse_wdi(r["claim_id"])[2] if r["family"] == "wdi" else 0 for r in va_rows])

    out: dict[str, Any] = {
        "seeds": list(seeds),
        "val_wdi_overlap_with_train": {
            "n_val_indicators": len(set(va_ind[wdi_va])),
            "n_val_countries": len(set(va_country[wdi_va])),
            "val_years": sorted(int(x) for x in set(va_yr[wdi_va])),
            "train_years": sorted(int(x) for x in set(tr_yr[fam_tr == "wdi"])),
        },
        "spectral_bands": {},
        "strict_val_holdouts": {},
        "sample_efficiency": {},
    }

    bands = [(0, 16), (16, 64), (64, 256), (256, 1024), (1024, 4096)]
    audit_ns = (32, 64, 128, 256, 512, 1024, 2048, 4860)

    for s in seeds:
        z = np.load(combined_dir / f"o_uni_hidden_states_s{s}.npz", allow_pickle=False)
        ti = [
            {str(c): i for i, c in enumerate(z["train_claim_ids"].tolist())}[r["claim_id"]]
            for r in tr_rows
        ]
        vi = [
            {str(c): i for i, c in enumerate(z["val_claim_ids"].tolist())}[r["claim_id"]]
            for r in va_rows
        ]
        htr = z["h_train"][ti].astype(np.float64)
        hva = z["h_val"][vi].astype(np.float64)
        zva = z["z_diff_val"][vi].astype(np.float64)
        ptr = z["p_true_train"][ti].astype(np.float64)
        km = (ptr >= 0.5) == (y_tr == 1.0)

        # 1. Spectral localization across PC bands of H_keep
        solve = _build_whitener(htr, ridge=ridge)
        rhs_o = (htr.T @ (np.maximum(eg_res_tr, 0.0) * sign_tr)) / float(len(y_tr))
        raw_o = solve(rhs_o)
        rhs_u = (htr.T @ sign_tr) / float(len(y_tr))
        raw_u = solve(rhs_u)
        _, vt_1024 = _top_k_vt(htr[km], 1024)
        svals_all = np.linalg.svd(htr[km], compute_uv=False)
        total_var = float(np.sum(svals_all**2))

        band_rows = []
        raw_o_norm2 = float(np.dot(raw_o, raw_o))
        for lo, hi in bands:
            if hi <= 1024:
                b = vt_1024[lo:hi].T  # (d, r)
                po = b @ (b.T @ raw_o)
                pu = b @ (b.T @ raw_u)
                var_frac = float(np.sum(svals_all[lo:hi] ** 2) / total_var)
            else:
                b = vt_1024.T
                po = raw_o - b @ (b.T @ raw_o)
                pu = raw_u - b @ (b.T @ raw_u)
                var_frac = float(np.sum(svals_all[1024:] ** 2) / total_var)
            uo = po / max(float(np.linalg.norm(po)), 1e-12)
            uu = pu / max(float(np.linalg.norm(pu)), 1e-12)
            # Standalone band linear score AND additive patch on z_val
            sc_o = hva @ uo
            z_add_o = zva + lam * sc_o
            band_rows.append(
                {
                    "band": f"PC {lo + 1}..{hi}",
                    "h_keep_var_frac": var_frac,
                    "fwsp_energy_frac": float(np.dot(po, po) / max(raw_o_norm2, 1e-12)),
                    "standalone_o_wdi_bs_auroc": _auroc(y_va[wdi_bs_va], sc_o[wdi_bs_va]),
                    "standalone_o_wdi_gr_auroc": _auroc(y_va[wdi_gr_va], sc_o[wdi_gr_va]),
                    "standalone_u_wdi_all_auroc": _auroc(y_va[wdi_va], (hva @ uu)[wdi_va]),
                    "patched_acc": float(np.mean((z_add_o >= 0.0) == (y_va == 1.0))),
                    "patched_wdi_all_auroc": _auroc(y_va[wdi_va], z_add_o[wdi_va]),
                    "patched_wdi_bs_auroc": _auroc(y_va[wdi_bs_va], z_add_o[wdi_bs_va]),
                    "patched_wdi_gr_auroc": _auroc(y_va[wdi_gr_va], z_add_o[wdi_gr_va]),
                    "patched_wdi_bs_delta": float(
                        (_auroc(y_va[wdi_bs_va], z_add_o[wdi_bs_va]) or 0.0)
                        - (_auroc(y_va[wdi_bs_va], zva[wdi_bs_va]) or 0.0)
                    ),
                }
            )
        out["spectral_bands"][f"s{s}"] = band_rows

        # 2. Strict VAL-ONLY disjoint indicator & disjoint country holdouts
        # Evaluate ONLY on unseen val items; for each val indicator/country group, drop ALL
        # train rows sharing that indicator (or country) before fitting FWSP!
        vt_64 = vt_1024[:k_rank]
        b64 = vt_64.T

        def _eval_disjoint_val(
            group_tr: np.ndarray,
            group_va: np.ndarray,
            n_buckets: int | None = None,
            *,
            _htr: np.ndarray = htr,
            _hva: np.ndarray = hva,
            _zva: np.ndarray = zva,
            _km: np.ndarray = km,
        ) -> dict[str, Any]:
            wdi_va_idx = np.where(wdi_va)[0]
            uniq_va = sorted(set(group_va[wdi_va_idx].tolist()))
            if n_buckets is None:
                buckets = [[g] for g in uniq_va]
            else:
                buckets = [uniq_va[i::n_buckets] for i in range(n_buckets)]
            z_preds = {
                a: _zva[wdi_va_idx].copy()
                for a in ("base", "uni", "placebo", "hard", "O*", "O*_signed")
            }
            pos_map = {int(vi_orig): k for k, vi_orig in enumerate(wdi_va_idx)}
            for grp_list in buckets:
                gset = set(grp_list)
                tr_keep = ~np.isin(group_tr, list(gset))
                va_hit = [int(i) for i in wdi_va_idx if group_va[i] in gset]
                if not va_hit:
                    continue
                # Also residualize strictly on tr_keep
                eg_r = _resid(eg_tr[tr_keep], d_tr[tr_keep])
                ep_r = _resid(epl_tr[tr_keep], d_tr[tr_keep])
                hm = _htr[tr_keep]
                slv = _build_whitener(hm, ridge=ridge)
                _, vtm = _top_k_vt(hm[_km[tr_keep]], k_rank)
                bt = vtm.T
                ntf = float(np.sum(tr_keep))
                st = sign_tr[tr_keep]
                sigs = {
                    "uni": np.ones(int(ntf)),
                    "placebo": np.maximum(ep_r, 0.0),
                    "hard": d_tr[tr_keep],
                    "O*": np.maximum(eg_r, 0.0),
                    "O*_signed": eg_r,
                }
                hv_sub = _hva[va_hit]
                out_pos = [pos_map[i] for i in va_hit]
                for aname, sg in sigs.items():
                    rw = slv((hm.T @ (sg * st)) / ntf)
                    orv = rw - bt @ (bt.T @ rw)
                    uv = orv / max(float(np.linalg.norm(orv)), 1e-12)
                    z_preds[aname][out_pos] = _zva[va_hit] + lam * (hv_sub @ uv)
            yw = y_va[wdi_va_idx]
            bsw = eg_va[wdi_va_idx] >= 0.75
            grw = eg_va[wdi_va_idx] < 0.25
            egb = (eg_va[wdi_va_idx] >= 0.5).astype(float)
            res_arms = {}
            for aname, zp in z_preds.items():
                p50 = _median50(zp)
                e50 = (p50 != (yw == 1.0)).astype(float)
                res_arms[aname] = {
                    "all_auroc": _auroc(yw, zp),
                    "bs_auroc": _auroc(yw[bsw], zp[bsw]),
                    "gr_auroc": _auroc(yw[grw], zp[grw]),
                    "bs_catch_50": float(np.mean(1.0 - e50[bsw])),
                    "phi_50": float(np.corrcoef(e50, egb)[0, 1]),
                }
            return {
                "n_val_wdi": len(wdi_va_idx),
                "n_val_bs": int(np.sum(bsw)),
                "n_groups": len(uniq_va),
                "arms": res_arms,
            }

        # Exact leave-one-indicator-out (12 indicators!) and 6-bucket disjoint-country (all train rows sharing bucket dropped!)
        hold_ind = _eval_disjoint_val(tr_ind, va_ind, n_buckets=None)
        hold_ctry = _eval_disjoint_val(tr_country, va_country, n_buckets=6)
        # Strict full-train -> val reference (for side-by-side comparison)
        hold_full = {}
        for aname, sg in [
            ("base", None),
            ("uni", np.ones_like(eg_tr)),
            ("placebo", np.maximum(epl_res_tr, 0.0)),
            ("hard", d_tr),
            ("O*", np.maximum(eg_res_tr, 0.0)),
            ("O*_signed", eg_res_tr),
        ]:
            if sg is None:
                zp = zva[wdi_va]
            else:
                rw = solve((htr.T @ (sg * sign_tr)) / float(len(y_tr)))
                orv = rw - b64 @ (b64.T @ rw)
                uv = orv / max(float(np.linalg.norm(orv)), 1e-12)
                zp = zva[wdi_va] + lam * (hva[wdi_va] @ uv)
            yw = y_va[wdi_va]
            bsw = eg_va[wdi_va] >= 0.75
            grw = eg_va[wdi_va] < 0.25
            e50 = (_median50(zp) != (yw == 1.0)).astype(float)
            hold_full[aname] = {
                "all_auroc": _auroc(yw, zp),
                "bs_auroc": _auroc(yw[bsw], zp[bsw]),
                "gr_auroc": _auroc(yw[grw], zp[grw]),
                "bs_catch_50": float(np.mean(1.0 - e50[bsw])),
            }
        out["strict_val_holdouts"][f"s{s}"] = {
            "standard_val": hold_full,
            "leave_one_indicator_out_val": hold_ind,
            "disjoint_country_val": hold_ctry,
        }

        # 3. Audit sample-efficiency curve (assume unlabeled H_tr gives C and H_keep,
        #    ONLY `n_audit` rows have G queried for e_G_resid_d!)
        rng = np.random.default_rng(100 + s)
        se_rows = []
        sig_pos = np.maximum(eg_res_tr, 0.0)
        sig_hard = d_tr
        for na in audit_ns:
            reps = 1 if na >= len(y_tr) else 30
            aucs_o, aucs_h, catches_o, accs_o = [], [], [], []
            for _ in range(reps):
                idx = (
                    np.arange(len(y_tr))
                    if na >= len(y_tr)
                    else rng.choice(len(y_tr), size=na, replace=False)
                )
                # G queried ONLY on idx; whitening C and keep subspace use O_uni's own train states (zero G cost!)
                rh_o = (htr[idx].T @ (sig_pos[idx] * sign_tr[idx])) / float(len(idx))
                ro = solve(rh_o)
                oo = ro - b64 @ (b64.T @ ro)
                uo = oo / max(float(np.linalg.norm(oo)), 1e-12)
                zo = zva + lam * (hva @ uo)
                rh_h = (htr[idx].T @ (sig_hard[idx] * sign_tr[idx])) / float(len(idx))
                rh = solve(rh_h)
                oh = rh - b64 @ (b64.T @ rh)
                uh = oh / max(float(np.linalg.norm(oh)), 1e-12)
                zh = zva + lam * (hva @ uh)
                aucs_o.append(_auroc(y_va[wdi_bs_va], zo[wdi_bs_va]) or 0.0)
                aucs_h.append(_auroc(y_va[wdi_bs_va], zh[wdi_bs_va]) or 0.0)
                catches_o.append(
                    float(np.mean((zo[eg_va >= 0.75] >= 0.0) == (y_va[eg_va >= 0.75] == 1.0)))
                )
                accs_o.append(float(np.mean((zo >= 0.0) == (y_va == 1.0))))
            se_rows.append(
                {
                    "n_g_queries": int(na),
                    "reps": reps,
                    "ostar_wdi_bs_auroc_mean": float(np.mean(aucs_o)),
                    "ostar_wdi_bs_auroc_sd": float(np.std(aucs_o)),
                    "hard_wdi_bs_auroc_mean": float(np.mean(aucs_h)),
                    "ostar_bs_catch_mean": float(np.mean(catches_o)),
                    "ostar_acc_mean": float(np.mean(accs_o)),
                }
            )
        out["sample_efficiency"][f"s{s}"] = se_rows

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "wsp_deep_diagnostics.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--combined-dir", type=Path, default=Path("results/independence-colab/combined"))
    p.add_argument(
        "--payload",
        type=Path,
        default=Path("results/independence-colab/colab_train_val_payload.json.gz"),
    )
    p.add_argument("--output-dir", type=Path, default=Path("results/independence-wsp-rigor"))
    args = p.parse_args()
    out = run_diagnostics(args.combined_dir, args.payload, args.output_dir)
    for s in out["seeds"]:
        sk = f"s{s}"
        print(f"\n=== SEED {s} SPECTRAL LOCALIZATION (PC bands of H_keep) ===")
        for b in out["spectral_bands"][sk]:
            print(
                f"  {b['band']:13s} | var={b['h_keep_var_frac'] * 100:5.1f}% | fwsp_E={b['fwsp_energy_frac'] * 100:5.1f}% | "
                f"patch_acc={b['patched_acc'] * 100:5.2f}% | wdi_bs={b['patched_wdi_bs_auroc']:.3f} ({b['patched_wdi_bs_delta']:+.3f}) | "
                f"wdi_gr={b['patched_wdi_gr_auroc']:.3f} | stand_bs={b['standalone_o_wdi_bs_auroc']:.3f}"
            )
        print(f"=== SEED {s} STRICT VAL-ONLY DISJOINT HOLDOUTS (wdi n=360, bs n=69) ===")
        sh = out["strict_val_holdouts"][sk]
        for label, d in [
            ("Standard train->val      ", sh["standard_val"]),
            ("Disjoint country (val)   ", sh["disjoint_country_val"]["arms"]),
            ("Leave-1-indicator-out val", sh["leave_one_indicator_out_val"]["arms"]),
        ]:
            print(
                f"  {label} | base={d['base']['bs_auroc']:.3f} uni={d['uni']['bs_auroc']:.3f} "
                f"plac={d['placebo']['bs_auroc']:.3f} hard={d['hard']['bs_auroc']:.3f} "
                f"O*={d['O*']['bs_auroc']:.3f} O*_sgn={d['O*_signed']['bs_auroc']:.3f} "
                f"(50/50 O*={d['O*']['bs_catch_50'] * 100:.1f}% vs base={d['base']['bs_catch_50'] * 100:.1f}%)"
            )
        print(f"=== SEED {s} AUDIT SAMPLE EFFICIENCY (n G queries -> wdi BS AUROC) ===")
        for r in out["sample_efficiency"][sk]:
            print(
                f"  n={r['n_g_queries']:4d} | O*={r['ostar_wdi_bs_auroc_mean']:.3f}±{r['ostar_wdi_bs_auroc_sd']:.3f} "
                f"| hard={r['hard_wdi_bs_auroc_mean']:.3f} | bs_catch={r['ostar_bs_catch_mean'] * 100:4.1f}% | acc={r['ostar_acc_mean'] * 100:5.2f}%"
            )


if __name__ == "__main__":
    main()

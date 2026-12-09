# Paper C Release & Submission Pack — *Mad in Herds*

**Frozen & verified:** 2026-12-09 (zero new live model calls; reporting corrections and offline verification)  
**Compliance check:** preprint `23` pages (`10` main content + `1` References page + `12` Appendices A–J); anonymous PDF `22` pages with the same `10`-page main text. US Letter (`612 × 792 pt`), `23/23` embedded fonts, `0` Type 3 fonts, `0` LaTeX warnings/overfull/underfull boxes, `36/36` references, `0` secret hits.

---

## 1. Release Artifacts (`reports/manuscript/release/`)

| File | Purpose | Size | SHA-256 |
|---|---|---|---|
| `mad-in-herds-arxiv.tar.gz` | **Upload to arXiv** (clean LaTeX source + `00README.json` (`compiler: xelatex`) + `fig0–fig5.pdf` + `OldStandard` OFL fonts & notices; zero `.aux`/`.log`/`.pdf` artifacts) | 1.4 MB | `918c69d12506096b7d0b742336763192250aa0fd1cc46ca049c7c0c23689827f` |
| `mad-in-herds-preprint.pdf` | **Upload to Apart Research / personal site / Zenodo** (camera-ready preprint, byte-identical to `reports/manuscript/main.pdf`) | 274 KB | `3559c3bc641b35ffd0b3e1a6daa2c5ff40b291c6f37beffb70ad307a5ca84133` |
| `mad-in-herds-workshop-anon.pdf` | **Upload to double-blind workshops** (strictly anonymised; verified 0 identity leaks across PDF text, metadata, and source, including git commit and branch identifiers) | 271 KB | `44b7be9ea64c5b303fe0242a0cdf38f45c5ace42b99a48a30390e4aad42909f5` |
| `mad-in-herds-workshop-anon.tar.gz` | Clean anonymised LaTeX source bundle (verified isolated XeLaTeX compile) | 1.4 MB | `8fc489019a652c098fbd7b02cfbacc435f7ff9e6e9cc9de90c6eb9aa9530893f` |
| `compliance_preprint.json` | Preflight report (`passed: true`) | — | `8918312f32e7282af6cad0b5d73571bd0b22980ab386ec02053af376bacafac7` |
| `compliance_workshop_anon.json` | Strict anonymous preflight report (`passed: true`) | — | `cf3d6553033a28d1b1ebeb8bd194f8ae71139866828a5659bb46a16587beebf1` |

Verify locally with:
```sh
cd reports/manuscript/release && shasum -a 256 -c SHA256SUMS.txt
```

---

## 2. Ready-to-Paste arXiv Submission Metadata

*(Checked against arXiv Submission System 1.5 instructions on 2026-12-09: `00README.json` selects `xelatex` and `main.tex` as toplevel. arXiv builds that file itself and does not require authors to upload one. The abstract is **1,291 characters**, below arXiv's **1,920-character** metadata cap. Confirm XeLaTeX and TeX Live 2025 at the Review Files step, and read the PDF arXiv generates before completing the submission.)*

- **Upload file:** `reports/manuscript/release/mad-in-herds-arxiv.tar.gz`
- **Compiler:** Confirm at the *Review Files* step that arXiv reads `00README.json` and selects **XeLaTeX** (`TeX Live 2025`).
- **License (recommended):** `CC BY 4.0` (Creative Commons Attribution 4.0 International)
- **Primary category:** `cs.AI` (Artificial Intelligence)
- **Secondary / cross-list categories:** `cs.MA` (Multiagent Systems), `cs.CL` (Computation and Language)
- **Title:**
  ```text
  Mad in Herds: AI Assistants Amplify a Biased Crowd
  ```
- **Authors:**
  ```text
  Vikram Viswanath
  ```
  *(Sole author. Affiliation in the PDF: University of Sydney; with Apart Research. Kevin O'Shaughnessy is named only in Acknowledgments, for harness code, and is not an author.)*
- **Comments:**
  ```text
  23 pages (10 pages main text, 1 page references, 12 pages appendices), 4 figures, 15 tables. Code, task banks, audits, and Study 1 raw logs: https://github.com/vikramwish/apart-epistemics
  ```
- **Plain-text Abstract (1,291 chars — paste directly into arXiv web form):**
  ```text
  Can a consensus signal make AI advice less accurate? Eight simulated agents sharing a misconception each consult an LLM assistant about quantities with known answers. In a discovery study (16 tasks) and a replication under a committed analysis plan (40 new tasks, three replicates), showing the assistant the crowd's median and interquartile range increased final crowd error relative to the same model without peer statistics. Final crowd error more than doubled with Gemma-4-26B (+115%, worse on 36 of 40 tasks) and rose with DeepSeek (+106%), Qwen (+29%), GLM (+24%) and a four-model panel (+64%; all p_Holm <= 0.003), though the assistants still improved on the crowd's starting point. An exact accounting identity places 56-69% of the added error in the product of the crowd's and assistants' signed errors. A 53-token critique of both the user's estimate and the crowd consensus beat length-matched generic reflection (p_Holm = 0.0005) but recovered only about half of Gemma's added error; the discovery study's near-full recovery did not replicate. Finally, an elementary variance identity shows why pooled single-model baselines conflate static averaging with interaction. Against a seat-matched virtual panel that preserves the aggregation rule, mixing reduced error modestly (-8%).
  ```

---

## 3. Apart Research Posting Packet

- **PDF upload:** `reports/manuscript/release/mad-in-herds-preprint.pdf`
- **Subtitle:** *Biased consensus amplifies error. A short critique partially offsets the harm.*
- **One-sentence TL;DR:** Showing LLM assistants a biased crowd's median and IQR raises final squared log crowd error across all four tested model families (`+24%` to `+115%`, all `p_Holm <= 0.003`), while a 53-token two-sided critique recovers roughly half of Gemma's added error (`49.8%`, 95% CI `[36.9%, 66.9%]`) and never beats withholding the peer summary.
- **Repository:** `https://github.com/vikramwish/apart-epistemics`
- **Epistemic status:** Replicated across 40 post-cutoff tasks × 3 replicates (`24,960` cells, `$17.28` spend) under a timestamped pre-run git commitment (`9ccd457`); harm is measured against silent assistants, not the crowd's starting estimate; agents are simulated scalar updaters (`alpha = 0.4`); Appendix J grades all 16 claims.

---

## 4. Double-Blind Workshop Checklist

- **Upload PDF:** `reports/manuscript/release/mad-in-herds-workshop-anon.pdf`
- **Note on page limit:** If the target workshop caps main content at 4, 8, or 9 pages (rather than 10), convert via the official workshop `.sty` file and inline `fig0.pdf` into Section 1 to drop from 10 pages to `<= 9` pages (see `reports/manuscript/neurips/NEURIPS_CHECKLIST_DRAFT.md`).
- **Note on prior arXiv posting:** Most ML workshops (NeurIPS/ICML/ICLR/COLM) allow non-anonymous arXiv preprints before submission; verify the specific workshop CfP's dual-submission / arXiv rule before submitting.

---

## 5. Citing Paper C Inside Paper A (*Independence Engineering*) & Paper B (*Study 5*)

Fill in the arXiv identifier once assigned:

```bibtex
@misc{viswanath2026madinherds,
  title         = {Mad in Herds: AI Assistants Amplify a Biased Crowd},
  author        = {Vikram Viswanath},
  year          = {2026},
  month         = dec,
  eprint        = {2612.XXXXX},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  note          = {Code and data: https://github.com/vikramwish/apart-epistemics}
}
```

**Third-person double-blind citation template (safe for NeurIPS 2027 review):**
> Prior work shows that exposing LLM assistants to peer summary statistics under biased priors increases final squared log crowd error by 24--115\% across four model families, while two-sided counter-anchoring prompts recover only roughly half of the penalty and mixing lowers total error by 8\% relative to a seat-matched virtual panel \citep{viswanath2026madinherds}.

---

## 6. Optional Permanent Archival Deposit (Zenodo / OSF)

GitHub rejects the two large Study 2 raw logs (>100 MB). Uploading them to Zenodo or OSF turns "available on request" into a permanent DOI:

- `results/polyphony-replication-2025/numeric_runs.jsonl` (`637 MB`)  
  SHA-256: `041a8170379b3be671de2aa6a1e1017b8cc64c950f8511b5e71c59968fef272a`
- `results/polyphony-replication-2025/provider_requests.jsonl` (`166 MB`)  
  SHA-256: `78aa027773e3fbd52a26b7752809206a72ee89007dbc1ac031997e419008460a`
- `results/polyphony-replication-2025/cold_probe/cold_probe_records.jsonl`  
  SHA-256: `e60d5f2cbbeabf212ebf214730e89a4b350ac1a9d77aa02e0c98904cd5c8e40e`

Tip: compress locally with `gzip -k` before uploading to save ~85% bandwidth while preserving raw checksum verification after decompression.

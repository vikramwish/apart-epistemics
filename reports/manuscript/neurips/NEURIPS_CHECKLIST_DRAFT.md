# NeurIPS Paper Checklist Draft — Paper C (*Mad in Herds*)

> **Currency notice (checked 2026-12-08):** Mapped against the verified NeurIPS 2026 Main Track Paper Checklist structure. Re-verify exact wording and question numbering against the official **NeurIPS 2027** author kit (`neurips_2027.sty`) once released in Spring 2027.

1. **Claims:** `[Yes]` — Abstract and §1 contributions strictly match the verified experimental results in Tables 2–3 and the explicit claim-by-claim grade ledger in Appendix J (`\ref{sec:cruxes}`). Discovery vs. replication disagreements (near-full vs. ~50% critique recovery) and non-significant contrasts (`P4 vs P0`, `p_holm = 0.64`) are stated directly.
2. **Limitations:** `[Yes]` — Dedicated Limitations subsection (§7.3) and Appendix B (`\ref{app:ethics}`) explicitly cover the biased-prior comparator, accounting-vs-mechanism scope, simulated fixed-$\alpha=0.4$ agents, `reasoning_effort=none`, omitted temperature/top-p, unisolated two-sidedness, and unresolved Study 1 vs. Study 2 recovery gap. *(Upgrade before submission: add accurate-consensus and one-sided critique ablation rows.)*
3. **Theory assumptions and proofs:** `[Yes]` — Propositions 1 and 2 (§6) state exact finite-panel, balanced-group, and matched-family-mean assumptions alongside complete proofs, supplemented by Appendix G (`\ref{app:math}`) and exact rational-arithmetic executable verification (`audit_math.py`, 3,780 partition checks).
4. **Experimental result reproducibility:** `[Yes]` — One-command offline reproduction (`make reproduce`, `make paper-audit`, `make paper`), exact prompts (Appendix I), SHA-256 input digests (`VERIFICATION.json`), and task-level full-precision dataset (`task_metrics.json`). **Action before upload:** deposit the 637 MB Study 2 raw JSONL + cold-probe log on an anonymized archival host (OSF/Zenodo) rather than listing "available on request."
5. **Open access to data and code:** `[Yes]` — Provide anonymized code/data repository link (strip the non-anonymous GitHub handle/URL during double-blind review).
6. **Experimental setting/details:** `[Yes]` — Models, request parameter omissions (`temperature`/`top_p`), `reasoning_effort`, retry rules, parse-miss handling (5/24,960 cells unresampled), and Study 1 resampling disclosure (28 cells) are documented in §3, §5, and Appendix F.
7. **Experiment statistical significance:** `[Yes]` — Task-level unit of analysis ($n=16$ Study 1; $n=40 \times 3$ replicates Study 2), exact paired two-sided Wilcoxon tests, Holm–Bonferroni multiplicity adjustment (within-family and global $m=14$), 10,000-draw paired task-bootstrap CIs, sign-flip permutation checks, domain-clustered bootstraps, LOTO/LODO, and primary-source audit exclusions (`n=39`, `n=36`).
8. **Experiments compute resources:** `[Yes]` — API-only inference; document exact model slugs, call counts (`1,318` Study 1; `25,108` main + `172` probe Study 2), token totals (`4.11M` in / `13.56M` out), and spend (\$0.50 Study 1; \$17.28 Study 2).
9. **Code of ethics:** `[Yes]` — No human subjects, private data, or harmful dual-use release; publicly sourced scientific quantities only.
10. **Broader impacts:** `[Yes]` — Discusses dual-use risks of consensus manipulation in multi-agent AI oversight and safeguards (withholding running consensus, monitoring cross-round signed-error terms) in §7.2 and Appendix B.
11. **Safeguards:** `[N/A]` — No high-risk model weights or hazardous datasets are released.
12. **Licenses for existing assets:** `[Yes]` — Code under MIT license; Old Standard / DejaVu / STIX fonts properly attributed; benchmark quantities cite primary institutional reports with publication vintage.
13. **New assets:** `[Yes]` — Include dataset card / schema notes for the 40-task 2025–2026 numeric bank and cross-referenced source-audit statuses (`docs/study3_source_review.json`).
14. **Crowdsourcing and research with human subjects:** `[N/A]` — All agents are simulated; no human participants were recruited.
15. **IRB approvals:** `[N/A]` — No human subjects research.
16. **Declaration of LLM usage:** `[Yes]` — Explicit LLM usage statement included in Appendix (`\section*{LLM Usage Statement}`).

---

## Pre-Submission Conversion Tasks (Paper C → 9 Content Pages)
- [ ] Download official `neurips_2027.sty` upon CfP release (do not reuse prior-year `.sty` unchanged).
- [ ] Trim main text from `10` pages to `≤ 9` pages: move cover-page `fig0.pdf` inline at top of page 1 (saves ~0.7 page) and tighten Study 1 prose (§4) by ~0.5 page while preserving all Study 2 (§5) and Baseline Trap (§6) tables/proofs.
- [ ] Verify zero identifying strings, zero Type 3 fonts, and anonymous PDF metadata via:
  ```bash
  .venv/bin/python scripts/check_submission_compliance.py \
    --pdf reports/manuscript/neurips/main_anon.pdf \
    --source-dir reports/manuscript/neurips \
    --max-content-pages 9 \
    --content-pages 9
  ```

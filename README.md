# Dialectical Counter-Anchoring and Social Herding in LLM Crowds

[![CI](https://github.com/vikramwish/apart-epistemics/actions/workflows/ci.yml/badge.svg)](https://github.com/vikramwish/apart-epistemics/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-245A7A.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/license-MIT-2F6F4E.svg)](LICENSE)

Code, data, and audit trail for **"Dialectical Counter-Anchoring Eliminates Social Herding
That Nearly Doubles Homogeneous LLM Crowd Error"** (Vikram Viswanath), written at the
[AI × Epistemics Research Sprint](https://apartresearch.com/sprints/ai-x-epistemics-research-sprint-2026-11-13-to-2026-11-15),
Apart Research, November 2026.

**Paper:** [`reports/submission/main.pdf`](reports/submission/main.pdf) ·
**Detailed report:** [`reports/POLYPHONY_EXPERIMENT_REPORT.md`](reports/POLYPHONY_EXPERIMENT_REPORT.md) ·
**Post-sprint replication:** [`results/polyphony-replication-2025/REPORT.md`](results/polyphony-replication-2025/REPORT.md)

---

## Study

Eight LLM-assisted agents estimate 16 scientific quantities over two rounds, updating
their `log10` belief toward their assistant's answer (`alpha = 0.4`). Five conditions vary
what the assistant sees and which models fill the panel:

| Condition | Panel | Peer telemetry (median + IQR) | Counter-anchoring prompt |
|---|---|---|---|
| `P0` | 8 × `gemma-4-26b-a4b-it` | — | — |
| `P1` | 8 × `gemma-4-26b-a4b-it` | ✓ | — |
| `P2` | 8 × `gemma-4-26b-a4b-it` | ✓ | ✓ |
| `P3` | 2 each: Gemma, `deepseek-v4-flash`, `qwen3.8-27b`, `glm-5.2` | ✓ | — |
| `P4` | same 4-model mix | ✓ | ✓ |

Inference uses the task as the unit (`n = 16`), with exact paired Wilcoxon tests,
Holm–Bonferroni correction, bootstrap CIs, and leave-one-task-out checks. Crowd error is
decomposed with the exact two-level Page / Krogh–Vedelsby identity
(residual ≤ `1.4e-16`).

## Results (16 tasks, 1,280 agent-rounds, $0.50)

- **Herding:** peer telemetry nearly doubles Round-2 crowd error with the model held fixed
  (`P0 0.011944 → P1 0.022899`, `+91.7%`, Holm `p = 0.032`).
- **Counter-anchoring:** a 53-word prompt rebutting both overshoot and undershoot cuts that
  error by `48.4%` (`P2 0.011818`, Holm `p = 0.0011`), surviving all 16 leave-one-task-out drops.
- **Interaction:** mixing four architectures and counter-anchoring are sub-additive
  (`DiD = +0.008715`, Holm `p = 0.00092`); `P4` reaches the lowest error (`0.007692`).
- **Boundaries in the paper:** `P4 vs P3` is not significant after correction
  (`p = 0.128`), and `P3`/`P4` confound model diversity with stronger constituent models.

### Controls and out-of-sample replication (after the sprint)

The control arms the paper lists as future work (`P0_POLY` silent 4-model panel,
`P1_REFLECT` length-matched neutral reflection, homogeneous DeepSeek/Qwen/GLM panels) were
run on the 16 tasks, then replicated under a
[pre-registration](docs/PREREGISTRATION_replication_2025.md) on 40 post-cutoff tasks ×
3 replicates (`24,960` cells, `$17.28`):

- Herding and the counter-anchoring rescue both replicate; herding appears in all four
  model families.
- Two-sided critique beats length-matched reflection (Holm `p = 0.00048`), and `P4 < P3`
  becomes significant (Holm `p = 0.0009`).
- Silent `P0_POLY` beats both social mixed panels (`P3 +64.0%`, `P4 +40.6%` error), and
  `P4` does not beat silent single-model `P0` (Holm `p = 0.64`).

---

## Repository layout

Each row gives paths on the named local branch. Use `git worktree list` to locate a
checkout, or read a file directly with `git show branch:path`.

| Study | Branch | Code and offline checks | Evidence |
| --- | --- | --- | --- |
| 1 · Original 16-task experiment | `numeric-question-bank` | `src/apart_epistemics/engine/`, `scripts/audit_and_reproduce_p0_p4.py`, `tests/test_engine_numeric.py` | `results/polyphony-p0-p4/`, `docs/PREREGISTRATION_controls.md` |
| 2 · 40-task replication | `replication-2025` | `scripts/audit_replication_2025.py`, `tests/test_probe_replication_tasks.py` | `docs/PREREGISTRATION_replication_2025.md`, `results/polyphony-replication-2025/` |
| 3 · Judge panels | `study3-judge-panels` | `src/apart_epistemics/study3/`, `scripts/analyze_study3.py`, `tests/test_study3_*.py` | `results/study3-judge-panels/REPORT.md`, `results/study3-audit/REPORT.md` |
| 4 · Evidence and recall | `study4-audit` | `src/apart_epistemics/study4/`, `audit/study4/`, `tests/test_study4_*.py` | `configs/study4_registration.json`, `results/study4-evidence-recall/DEVIATIONS.md`, `audit/study4/REPORT.md` |
| 5 · Consensus calibration design | `codex/study5-consensus-calibration` | `src/apart_epistemics/study5/`, `tests/test_study5_design.py` | `reports/LLM judge consensus calibration.md`, `research_notes/LLM judge consensus calibration/` |
| Independence engineering | `independence-engineering` | [Analysis, gate and WSP](src/apart_epistemics/independence/), [Colab notebooks](notebooks/), `tests/test_independence_*.py`, `tests/test_phase2_gate.py`, `tests/test_wsp.py` | [Baseline](results/independence-phase1-analysis/PHASE1_BASELINE_REPORT.md), [validation gate](results/independence-phase2-gate/PHASE2_GATE_REPORT.md), [weight-space diagnostics](results/independence-wsp-rigor/WSP_RIGOR_REPORT.md), [Phase 3 draft](results/independence-a/preregistered_analysis.draft.json) |

The Phase 2 command is `python scripts/evaluate_phase2_gate.py --help`. Its
[evaluation module](src/apart_epistemics/independence/phase2_gate.py) reads a validation
export and Phase 1 logs and writes `phase2_gate_report.json` and `PHASE2_GATE_REPORT.md`.
Run `make install` followed by `.venv/bin/python -m pytest tests/test_phase2_gate.py` for
an offline fixture. The frozen claim bank and split manifest live in `configs/independence_claims*.json`.
Raw API logs and model tensors stay local. The historical Phase 3 draft records an earlier
provisional gate report and earlier versions of the gate evaluator and FWSP runner. Its
hashes refer to that draft, while the archived validation report records a later pass.

For the revised discovery and replication manuscript, use `codex/manuscript-release`
(`reports/manuscript/`, `make paper-audit`). The later arXiv revision and claim audit
are under `research/manuscript/` on `revision/arxiv-v1`. The supplied submission PDF is
`reports/Mad_in_Herds.pdf` on `submission/ready`. Slide sources and figure provenance
live in `research/presentations/` on `codex/study2-presentations`.

The original discovery and replication files in this checkout are arranged as follows.

```text
reports/submission/     Paper source (main.tex), PDF, bibliography, figure script
reports/                Experiment report, claim-evidence table, revision changelog, SVG figures
results/                Recorded live runs (see results/README.md)
  polyphony-p0-p4/                  Paper's primary 16-task study + audit outputs
  polyphony-p0-p4-12task-alpha03/   Superseded 12-task run, disclosed in the paper
  polyphony-controls/               Control arms on the 16 tasks
  polyphony-replication-2025/       Pre-registered 40-task replication
configs/                Run configs and task banks (polyphony_*.yaml / *.json)
docs/                   Pre-registrations for the controls and the replication
scripts/                Audit, reproduction, cold-probe, and pre-registered analysis scripts
src/apart_epistemics/   Simulation harness: numeric core, provider backends, metrics, CLI
tests/                  Offline test suite (no API calls)
LITERATURE_REVIEW.md    Background literature, including the control-arm rationale
```

## Reproduce the paper

Everything below runs offline from the committed results, with no API keys or model calls.

```bash
make install     # .venv with the package, test tools, NumPy, SciPy and Matplotlib (Python 3.11+)
make reproduce   # Re-derive P0-P4 statistics, Holm families, LOTO, cross-terms (~20s)
make paper       # Regenerate figures and build the PDF (needs latexmk)

# Pre-registered controls analysis; matches results/polyphony-controls/preregistered_analysis.json
.venv/bin/python scripts/analyze_controls_preregistered.py \
  results/polyphony-p0-p4/numeric_runs.jsonl results/polyphony-controls/numeric_runs.jsonl
```

The replication audit (`scripts/audit_replication_2025.py`) needs the replication's raw
JSONL (637 MB + 166 MB), which is too large for git. Its outputs and the raw files' SHA-256
checksums are committed in [`results/polyphony-replication-2025/`](results/polyphony-replication-2025/).

## Running new experiments

Live runs call the Adaption API and cost money. Export `ADAPTION_API_KEY` (see
[`.env.example`](.env.example); `.env` is not loaded automatically), then run, for example:

```bash
.venv/bin/apart-epistemics run --config configs/polyphony_p0_p4.yaml \
  --backend adaption --model gemma-4-26b-a4b-it --current-date 2026-11-15 \
  --numeric-only --out tmp/my-run --budget 5
```

Runs are crash-resumable: completed cells are skipped on restart after the saved manifest
is validated. `--budget` reserves an allowance before every HTTP attempt; it is a
conservative guard, not a billing cap. The `synthetic` backend runs the same pipeline
offline with no keys.

## Development

```bash
make check       # Ruff lint + format check, test suite, small synthetic harness run
make test        # Test suite only (~25s)
make cov         # Tests with branch coverage
```

Tests never make live API calls; they use mocked transports, `ReplayBackend`, or
`SyntheticEpistemicBackend`.

## License

[MIT](LICENSE)

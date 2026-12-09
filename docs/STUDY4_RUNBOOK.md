# Study 4 execution runbook

The approved design is evidence plus recall, 216 tasks and 138,240 judge cells.
The worthwhile Brier target is 0.02. See PREREGISTRATION_study4_evidence_recall.md.
`configs/study4_registration.json` freezes 71 source, data, analysis and test artifacts;
`configs/study4_validation.json` records full-grid synthetic verification and tests.
The synthetic outputs are not scientific findings and are not committed.

## Required launch sequence

1. Review the staged changes and run the exact user-required secret scan. A match
   blocks committing under the user's hard rule, even if it is a suspected false
   positive, until the user explicitly resolves that exception. Do not edit the
   protected results/polyphony-* files to make the scan pass.
2. Commit the preregistration and all registered artifacts; record its hash and UTC
   timestamp. No provider call is permitted before that commit.
3. Supply the existing ADAPTION_API_KEY through ADAPTION_API_KEY4 environment values
   from local credentials without printing them. No keys enter version control.
4. Launch from the repository root, retaining the process and its console log:

```sh
.venv/bin/python scripts/study4_network.py --output results/study4-evidence-recall --prereg-commit COMMIT_HASH
```

The wrapper changes DNS resolution only for the provider on normal DNS failure;
TLS verification remains enabled. The launcher verifies registered files against
both working bytes and the specified ancestor commit. It refuses runtime package
version changes. Eight workers share quota, keys and budget accounting; repeated
5xx failures reduce active concurrency to four. No temperature is supplied.

The run logs count/missingness/spend progress only. On fixed-grid completion it
runs the registered analysis and report automatically, producing
`preregistered_analysis.json`, `REPORT.md`, `study4_main.png`, `study4_main.pdf` and
`PROVENANCE.json`. The report records known spend separately from unknown charges.
The analysis refuses an incomplete grid. Do not inspect treatment effects mid-run.

## Resume or interruption

SIGINT/SIGTERM stops new panels and drains active panels. Resume with exactly the
same command after the process exits. A stale lock, partial JSON line, saved panel
gap, unsaved successful response or ledger discrepancy requires manual audit;
never delete records or blindly rerun paid cells. All misses remain unresampled.
The registered stopping rule is completion, with documented user/provider/technical
exceptions; there is no significance-based extension.

## Validation and retained history

Full synthetic run: `results/study4-evidence-recall/dry_run_final/` (138,240 cells,
27,648 panels, 216 tasks; zero model calls). All source values, prompts, parser
outputs and sequential order verified. `sampled_prompts.json` contains five seeded
random prompts per condition per mode. Known-effect and null analysis tests pass.
An earlier synthetic run is retained in `dry_run/`; both are excluded from Git.
Full pytest: 305 passed, 2 skipped. Scoped repository lint passes. An additional
root-wide lint scan finds unrelated existing slide-script errors under output/.

Append operational departures to `results/study4-evidence-recall/DEVIATIONS.md`.
Raw logs above 100 MB are retained locally and excluded from commits with their
SHA-256 values recorded. Do not rewrite history or modify results/polyphony-*.

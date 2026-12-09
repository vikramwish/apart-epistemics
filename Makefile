.PHONY: help install lint format test check cov smoke reproduce paper paper-figures paper-reanalyze paper-audit paper-original clean

PYTHON := .venv/bin/python
BOOTSTRAP_PYTHON ?= python3
PYTEST := .venv/bin/pytest
RUFF := .venv/bin/ruff
CLI := .venv/bin/apart-epistemics

help: ## Show available developer targets
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-12s\033[0m %s\n", $$1, $$2}'

install: ## Create/reuse .venv and install package, test tools, and figure deps (Python 3.11+)
	$(BOOTSTRAP_PYTHON) -m venv .venv
	$(PYTHON) -m pip install -e ".[dev,paper]"

lint: ## Run Ruff static analysis and format check
	$(RUFF) check .
	$(RUFF) format --check .

format: ## Format source and test files with Ruff
	$(RUFF) format .

test: ## Run the test suite (~25s, offline)
	$(PYTEST) -v

check: lint test smoke ## Run all offline checks

smoke: ## Run a small synthetic harness check in ignored tmp/
	@mkdir -p tmp
	@smoke_dir=$$(mktemp -d tmp/smoke-XXXXXX); \
	$(CLI) setup --out "$$smoke_dir/suite.yaml" --agents 8 --rounds 2 --tasks 2 && \
	$(CLI) demo --config "$$smoke_dir/suite.yaml" --out "$$smoke_dir/results" --site "$$smoke_dir/site" && \
	$(CLI) analyze --input "$$smoke_dir/results"

reproduce: ## Re-derive the paper's P0-P4 statistics from committed results (offline)
	$(PYTHON) scripts/audit_and_reproduce_p0_p4.py

paper: paper-figures ## Build the revised manuscript (XeLaTeX + latexmk)
	cd reports/manuscript && latexmk -xelatex -interaction=nonstopmode -halt-on-error main.tex

paper-figures: ## Regenerate revised manuscript figures from frozen records/summaries
	cd reports/manuscript && $(abspath $(PYTHON)) fig0.py
	cd reports/manuscript && $(abspath $(PYTHON)) figs.py
	cd reports/manuscript && $(abspath $(PYTHON)) fig_main_v3.py
	cd reports/manuscript && $(abspath $(PYTHON)) fig_replication.py

paper-reanalyze: ## Recompute revised Study 2 supplements (requires local raw replication logs)
	$(PYTHON) reports/manuscript/s2_analysis.py
	$(PYTHON) reports/manuscript/s2_extra.py

paper-audit: ## Check manuscript algebra and task-level sensitivity offline
	$(PYTHON) reports/manuscript/verify.py
	$(PYTHON) reports/manuscript/audit_math.py
	$(PYTHON) reports/manuscript/audit_statistics.py

paper-original: ## Build the preserved original 16-task submission
	cd reports/submission && $(abspath $(PYTHON)) make_figures.py && latexmk -pdf -interaction=nonstopmode main.tex

cov: ## Run the test suite with statement + branch coverage
	$(PYTEST) --cov=apart_epistemics --cov-report=term-missing -v

clean: ## Remove local caches and temporary artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov tmp build dist
	find src tests -type d -name "__pycache__" -exec rm -rf {} +

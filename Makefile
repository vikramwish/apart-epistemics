.PHONY: help install lint format test check cov smoke reproduce reproduce-study3 reproduce-study4 reproduce-study4-audit paper clean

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

reproduce-study3: ## Re-derive Study 3 judge-panel analysis, report, and audit (offline)
	$(PYTHON) scripts/analyze_study3.py --input results/study3-judge-panels/run.jsonl --output results/study3-judge-panels/preregistered_analysis.json
	$(PYTHON) scripts/report_study3.py --analysis results/study3-judge-panels/preregistered_analysis.json --output-dir results/study3-judge-panels
	$(PYTHON) scripts/audit_study3.py --input results/study3-judge-panels/run.jsonl --output results/study3-audit/audit.json

reproduce-study4: ## Re-derive Study 4 evidence/recall analysis and report (offline)
	$(PYTHON) scripts/analyze_study4.py --input results/study4-evidence-recall/run.jsonl --output results/study4-evidence-recall/preregistered_analysis.json
	$(PYTHON) scripts/report_study4.py --analysis results/study4-evidence-recall/preregistered_analysis.json --output-dir results/study4-evidence-recall

reproduce-study4-audit: ## Run the independent Study 4 audit (Part A + B1-B7 + figures, offline)
	$(PYTHON) audit/study4/run_audit.py

paper: ## Regenerate paper figures and build reports/submission/main.pdf (needs latexmk)
	cd reports/submission && ../../$(PYTHON) make_figures.py && latexmk -pdf -interaction=nonstopmode main.tex

cov: ## Run the test suite with statement + branch coverage
	$(PYTEST) --cov=apart_epistemics --cov-report=term-missing -v

clean: ## Remove local caches and temporary artifacts
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov tmp build dist
	find src tests -type d -name "__pycache__" -exec rm -rf {} +

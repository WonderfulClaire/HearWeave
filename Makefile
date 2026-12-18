.PHONY: help setup test lint demo beambench clean

PYTHON ?= python3

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install editable package with dev dependencies
	$(PYTHON) -m pip install --upgrade pip
	$(PYTHON) -m pip install -e ".[dev]"

test: ## Run unit test suite
	$(PYTHON) -m unittest discover -s tests -v

lint: ## Run ruff linter
	ruff check .

demo: ## Run smart-glasses spatial audio demo
	hearweave-demo --output demo-output

beambench: ## Regenerate reproducible DAS vs MVDR benchmark artifacts
	$(PYTHON) scripts/beambench.py

clean: ## Remove temporary build and demo outputs
	rm -rf build dist demo-output *.egg-info

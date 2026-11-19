# Common commands. Run `make help` to list them.
PY ?= python

.PHONY: help install install-models test test-network test-all lint format check smoke stats clean

help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-16s %s\n", $$1, $$2}'

install:  ## Install the package with dev tools and git hooks (CPU is enough)
	$(PY) -m pip install -e ".[dev]"
	pre-commit install

install-models:  ## Also install the real retrievers (colpali-engine, sentence-transformers, peft)
	$(PY) -m pip install -e ".[dev,models]"

test:  ## Fast offline unit tests (what CI runs)
	$(PY) -m pytest

test-network:  ## Tests that download a few rows from the Hugging Face Hub
	$(PY) -m pytest -m network

test-all:  ## Every test except GPU ones
	$(PY) -m pytest -m "not gpu"

lint:  ## Lint + format check (what CI runs)
	ruff check src tests
	ruff format --check src tests

format:  ## Auto-format and auto-fix lint
	ruff format src tests
	ruff check --fix src tests

check: lint test  ## Everything CI checks; run before you push

smoke:  ## End-to-end pipeline on a synthetic corpus (offline, CPU, ~10 s)
	vdrloc smoke

stats:  ## Print dataset statistics for the core corpora (downloads metadata)
	vdrloc stats --corpora core

clean:  ## Remove caches (not your workspace)
	rm -rf .pytest_cache .ruff_cache htmlcov .coverage build dist src/*.egg-info

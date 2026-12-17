# NeuralBridge — developer convenience targets
#
# Run `make check` before every commit to mirror exactly what the
# pre-commit hooks and CI validate.  Every target runs through `uv run`,
# so it uses the locked Python 3.14 environment in .venv (create it with
# `uv sync`).
#
#   make check        — full pre-commit checklist (lint → format-check → type → test)
#   make lint         — ruff check only (fast, run frequently while developing)
#   make format       — ruff format + ruff check --fix (auto-format in place)
#   make format-check — ruff format --check (no changes)
#   make type         — mypy strict
#   make test         — pytest with 100% coverage gate
#   make precommit    — every pre-commit hook over every file (what CI lints)
#   make clean        — remove build/coverage artefacts

.DEFAULT_GOAL := check

# ── Tools ─────────────────────────────────────────────────────────────────────
UV         ?= uv
RUN        := $(UV) run

SRC        := custom_components tests

# ── Targets ───────────────────────────────────────────────────────────────────

.PHONY: check
check: lint format-check type test  ## Run the full pre-commit checklist

.PHONY: lint
lint:  ## Ruff static analysis (no auto-fix)
	$(RUN) ruff check $(SRC)

.PHONY: format
format:  ## Auto-format: ruff format + ruff check --fix
	$(RUN) ruff format .
	$(RUN) ruff check --fix $(SRC)

.PHONY: format-check
format-check:  ## Check formatting without modifying files
	$(RUN) ruff format --check .

.PHONY: type
type:  ## Mypy strict type checking
	$(RUN) mypy custom_components

.PHONY: test
test:  ## Run pytest with 100% coverage gate
	$(RUN) pytest

.PHONY: precommit
precommit:  ## Run every pre-commit hook over every file
	$(RUN) pre-commit run --all-files

.PHONY: clean
clean:  ## Remove coverage and cache artefacts
	rm -rf htmlcov .coverage .mypy_cache .ruff_cache __pycache__
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete

.PHONY: help
help:  ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*##"}; {printf "  \033[36m%-15s\033[0m %s\n", $$1, $$2}'

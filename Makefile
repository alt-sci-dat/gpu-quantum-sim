# Phase 0 targets. ghz, vqe, plots, readme and all arrive with Phases 1-5.
PY ?= python

.PHONY: install test test-gpu lint typecheck check hardware clean

install:
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest -m "not slow"

test-gpu:
	$(PY) -m pytest -m gpu

lint:
	ruff check .

typecheck:
	mypy src

check: lint typecheck test

hardware:
	$(PY) -m gpu_quantum_sim.common.hardware

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist src/*.egg-info results/_scratch

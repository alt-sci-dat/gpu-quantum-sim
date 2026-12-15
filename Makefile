# One command per job. `make all` reproduces every published result and plot
# (GPU parts skip cleanly on a machine without one, ADR-7).
#
#   make install   pinned dependencies + this package
#   make test      fast tests (~10 s); `make test-slow` adds the full sweeps
#   make quick     every experiment, reduced, in about a minute on CPU
#   make all       checks + full experiments + plots   (GPU: the Colab notebook)
#   make plots     rebuild every plot from the CSVs, no experiments rerun
#   make readme    rebuild README.md from docs/README.template.md and results/
PY ?= python
RESULTS ?= results
GHZ_ARGS ?=
VQE_ARGS ?=

.PHONY: install test test-slow test-gpu lint typecheck check quick ghz vqe precision \
	plots readme all hardware clean

install:
	$(PY) -m pip install -r requirements-dev.txt
	$(PY) -m pip install -e . --no-deps

test:
	$(PY) -m pytest -m "not slow"

test-slow:
	$(PY) -m pytest -m slow

test-gpu:
	$(PY) -m pytest -m gpu

lint:
	ruff check .

typecheck:
	mypy src

check: lint typecheck test

quick:
	$(PY) -m gpu_quantum_sim.ghz_benchmark --quick
	$(PY) -m gpu_quantum_sim.h2_vqe --quick
	$(PY) -m gpu_quantum_sim.precision_study --quick

ghz:
	$(PY) -m gpu_quantum_sim.ghz_benchmark --out $(RESULTS) $(GHZ_ARGS)

vqe:
	$(PY) -m gpu_quantum_sim.h2_vqe --out $(RESULTS) $(VQE_ARGS)

precision:
	$(PY) -m gpu_quantum_sim.precision_study --out $(RESULTS)

plots:
	$(PY) -m gpu_quantum_sim.replot --results $(RESULTS)

readme:
	$(PY) -m gpu_quantum_sim.readme --results $(RESULTS)

all: check ghz vqe precision plots readme

hardware:
	$(PY) -m gpu_quantum_sim.common.hardware

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build dist src/*.egg-info results/_scratch

# ADR-1: Pin CUDA-Q 0.17.0 and isolate it behind one adapter

Status: Accepted, 2026-12-15

## Context
CUDA-Q renames APIs between releases: by 0.17, `SpinOperator.get_term_count()` no longer exists (it is the `term_count` property). 0.17 also warns that `sample` and `observe` will change. The cudaq 0.17.0 wheels require Python 3.11 or newer.

## Decision
Pin `cudaq==0.17.0` exactly and require Python >= 3.11. Every call into CUDA-Q goes through `src/gpu_quantum_sim/common/cudaq_compat.py`.

## Consequences
The next breaking release touches one file. Code elsewhere never imports `cudaq` for anything but kernel definitions.

## Evidence
API spike on 2026-12-15 (CPU) and the Colab T4 smoke test (Python 3.13.18). PyPI lists cp311 to cp314 wheels for `cuda-quantum-cu12` and `cuda-quantum-cu13` 0.17.0.

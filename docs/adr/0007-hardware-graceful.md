# ADR-7: Run everywhere; skip GPU work cleanly without a GPU

Status: Accepted, 2026-12-15

## Context
Contributors and CI runners have no GPU; Colab has one.

## Decision
`common/hardware.py` reports GPUs (via `nvidia-smi`), CPU and free memory. `cudaq_compat.available_targets()` says whether CUDA-Q can use the GPU. GPU parts are skipped with one clear log line; `@pytest.mark.gpu` tests skip automatically. `make all` must succeed on a CPU-only machine.

## Consequences
CI covers everything except the GPU path, which the Colab smoke test and full run cover.

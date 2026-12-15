# ADR-8: Published chemistry runs only in double precision

Status: Accepted, 2026-12-15

## Context
A 2026 preprint (arXiv:2611.18676) reports fp32 VQE with L-BFGS-B stalling near 3 mHa, above the 1.6 mHa chemical-accuracy threshold. Our Colab smoke test found fp32 with COBYLA at 0.0047 mHa at R = 0.735 Å, so the failure may depend on the optimiser. That is one geometry and one run.

## Decision
`h2_vqe.py` calls `cudaq_compat.require_fp64()`, which checks the precision the runtime reports and refuses fp32. Default target `qpp-cpu` (fp64); on GPU, `nvidia` with `option="fp64"`. Only the T2.5 precision study bypasses the guard, through a test-only flag.

## Consequences
Published chemistry is never at risk from precision. T2.5 measures whether fp32 failure comes from the precision or the optimiser; this ADR is revisited only through a superseding ADR (ADR-10).

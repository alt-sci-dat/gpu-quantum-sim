# ADR-11: One reference machine, and one result of our own

Status: Accepted, 2026-12-15

## Context
A 2026 preprint (arXiv:2611.18676) ran a near-identical CPU/GPU GHZ and UCCSD-VQE study on larger hardware, with data but no code. This repo cannot claim novelty for the benchmark itself.

## Decision
Every published number, CPU and GPU, comes from a free Colab T4 runtime, recorded in `run_metadata.json`, so anyone can reproduce the README for free. The repo's own result is an fp32-versus-fp64 VQE error curve over all 45 bond lengths, comparing COBYLA and L-BFGS-B (T2.5).

## Consequences
Colab's CPU is slow (9.9 s for GHZ at n = 20), so the headline speedup is measured at a smaller shared qubit count, expected near 22 to 26. The README cites the preprint and states this trade-off.

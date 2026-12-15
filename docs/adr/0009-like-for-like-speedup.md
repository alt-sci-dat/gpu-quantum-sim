# ADR-9: The headline speedup compares fp64 with fp64

Status: Accepted, 2026-12-15. Supersedes the brief's fp32-only GPU series.

## Context
Comparing 32-bit results against 64-bit ones is a classic way to inflate performance figures (Bailey, "Twelve Ways to Fool the Masses", 1991). `qpp-cpu` runs in fp64. A 2026 preprint (arXiv:2611.01176) also found CUDA-Q's CPU backend far slower than other CPU simulators on its circuit, and advises normalising to the best CPU.

## Decision
Benchmark three series: `qpp-cpu` (fp64), `nvidia` fp64 and `nvidia` fp32. The headline speedup is `qpp-cpu` time / `nvidia` fp64 time at the largest n both reached, labelled "vs CUDA-Q qpp-cpu", printed beside both absolute times. fp32 is its own series. An optional Qiskit Aer CPU baseline (T1.5) may be added later.

## Consequences
The headline number is smaller than an fp32-vs-fp64 ratio, and defensible.

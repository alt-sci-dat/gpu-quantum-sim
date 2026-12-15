# ADR-4: Precision-aware memory estimator

Status: Accepted, 2026-12-15

## Context
A statevector holds 2^n complex amplitudes: 8 bytes each in fp32 (complex64), 16 bytes in fp64 (complex128). Running past available memory crashes the process or the Colab runtime.

## Decision
Estimate 2^n x 8 B (fp32) or 2^n x 16 B (fp64), times a 1.25 safety factor, against free RAM (psutil) or free VRAM (`nvidia-smi`). Skip and log any n that does not fit. The estimator is a pure function with unit tests.

## Consequences
On a Colab T4 (15,360 MiB, about 14.5 GiB free): fp32 fits to n = 30 (8 GiB); fp64 fits to n = 29 (8 GiB), and n = 30 (16 GiB) is skipped.

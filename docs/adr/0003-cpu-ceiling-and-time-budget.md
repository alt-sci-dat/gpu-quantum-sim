# ADR-3: A time budget, not a fixed qubit count, sets each target's ceiling

Status: Accepted, 2026-12-15

## Context
The brief asks for n = 20 to 30 on CPU and GPU. CPU statevector time grows about 5x per 2 qubits: on the 2-core spike box `qpp-cpu` took 85 s per run at n = 24; Colab's CPU took 9.9 s at n = 20 against 3.4 s on the spike box. A 16-core desktop reached 31 qubits at 941 s per run in a 2026 preprint (arXiv:2611.18676).

## Decision
Flags: `--max-qubits` (default 30, GPU), `--cpu-max-qubits` (default 26, a safety limit only) and `--time-budget-s` (default 900 per target). The harness stops a target when projected time (last median x growth factor x 11 runs) would exceed the budget, and logs `skipped: time budget` in the CSV. Speedup is reported only where both targets have data.

## Consequences
The CPU ceiling depends on the machine; the README names the machine (ADR-11). This is a stated deviation from the brief.

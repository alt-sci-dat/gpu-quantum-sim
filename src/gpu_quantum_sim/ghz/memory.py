"""Statevector memory estimate (T1.2, ADR-4).

An n-qubit statevector holds 2**n complex amplitudes: 8 bytes each in fp32
(complex64) and 16 bytes in fp64 (complex128). A run is allowed only when the
estimate times a safety factor fits in the memory free right now.
"""

from __future__ import annotations

from typing import Literal

Precision = Literal["fp32", "fp64"]
GIB = 1024**3
BYTES_PER_AMPLITUDE: dict[str, int] = {"fp32": 8, "fp64": 16}
SAFETY_FACTOR = 1.25


def estimate_mem_gb(n_qubits: int, precision: Precision) -> float:
    """Statevector size in GiB for ``n_qubits`` at ``precision``."""
    if n_qubits < 1:
        raise ValueError("n_qubits must be >= 1")
    return float(2**n_qubits * BYTES_PER_AMPLITUDE[precision]) / GIB


def fits(
    n_qubits: int, precision: Precision, available_gb: float, safety: float = SAFETY_FACTOR
) -> bool:
    """True if the statevector, times ``safety``, fits in ``available_gb``."""
    return estimate_mem_gb(n_qubits, precision) * safety <= available_gb


def max_qubits(precision: Precision, available_gb: float, safety: float = SAFETY_FACTOR) -> int:
    """Largest n that ``fits`` (0 if even one qubit does not)."""
    n = 0
    while fits(n + 1, precision, available_gb, safety):
        n += 1
    return n

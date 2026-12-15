"""The GHZ kernel and its correctness check (T1.1).

GHZ on n qubits: H on qubit 0, then a CNOT chain 0->1->...->n-1, then measure
all. The ideal outcome is |00...0> or |11...1>, each with probability 1/2.
"""

from __future__ import annotations

import cudaq

from gpu_quantum_sim.common import cudaq_compat


@cudaq.kernel
def ghz(n: int) -> None:
    """Prepare and measure an n-qubit GHZ state."""
    q = cudaq.qvector(n)
    h(q[0])  # noqa: F821  (CUDA-Q kernel builtin)
    for i in range(n - 1):
        x.ctrl(q[i], q[i + 1])  # noqa: F821
    mz(q)  # noqa: F821


def ghz_counts(n: int, shots: int) -> dict[str, int]:
    """Sample the n-qubit GHZ kernel on the active target."""
    return cudaq_compat.sample_counts(ghz, n, shots=shots)


def is_ghz_distribution(counts: dict[str, int], n: int, tol: float = 0.05) -> bool:
    """True if only all-0/all-1 appear and each is within ``tol`` of 50%.

    With 4,000 shots the standard deviation of a fraction near 0.5 is about
    0.008, so the default tolerance is about 6 sigma: it fails for a wrong
    circuit, not for an unlucky sample.
    """
    total = sum(counts.values())
    if total == 0 or not set(counts) <= {"0" * n, "1" * n}:
        return False
    return all(abs(c / total - 0.5) < tol for c in counts.values())

"""The VQE loop: SciPy optimiser over exact expectation values (T2.2).

Every energy evaluation goes through ``cudaq_compat.expectation`` and is
recorded, so the convergence plot shows exactly what the optimiser saw.
Before the first evaluation the active target must report fp64 (ADR-8);
``allow_fp32=True`` exists only for the T2.5 precision study.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from scipy.optimize import minimize

from gpu_quantum_sim.common import cudaq_compat
from gpu_quantum_sim.vqe.ansatz import n_parameters, uccsd_h2

Method = Literal["COBYLA", "L-BFGS-B"]
DEFAULT_MAXITER = 500


@dataclass
class VQEResult:
    """Outcome of one VQE optimisation."""

    energy: float
    thetas: list[float]
    history: list[float] = field(default_factory=list)
    method: str = "COBYLA"
    converged: bool = True

    @property
    def n_evals(self) -> int:
        """Number of energy evaluations (one expectation value each)."""
        return len(self.history)


def energy(hamiltonian: Any, thetas: Sequence[float] | np.ndarray) -> float:
    """<psi(thetas)|H|psi(thetas)> on the active target."""
    return cudaq_compat.expectation(uccsd_h2, hamiltonian, [float(t) for t in thetas])


def run_vqe(
    hamiltonian: Any,
    initial: Sequence[float] | np.ndarray | None = None,
    method: Method = "COBYLA",
    maxiter: int = DEFAULT_MAXITER,
    allow_fp32: bool = False,
) -> VQEResult:
    """Minimise the UCCSD energy from ``initial`` (zeros = Hartree-Fock)."""
    if not allow_fp32:
        cudaq_compat.require_fp64()
    x0 = np.zeros(n_parameters()) if initial is None else np.asarray(initial, dtype=float)
    history: list[float] = []

    def objective(thetas: np.ndarray) -> float:
        e = energy(hamiltonian, thetas)
        history.append(e)
        return e

    options: dict[str, Any] = {"maxiter": maxiter}
    if method == "COBYLA":
        options["rhobeg"] = 0.2
    res = minimize(objective, x0, method=method, options=options)
    best = int(np.argmin(history))
    return VQEResult(
        energy=float(history[best]),
        thetas=[float(t) for t in res.x],
        history=history,
        method=method,
        converged=bool(res.success),
    )

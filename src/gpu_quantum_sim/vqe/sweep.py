"""Bond-length sweep with warm starts (T2.3).

The grid is built from integers and rounded, so 0.30 to 2.50 in steps of 0.05
gives exactly 45 points with no floating-point drift. Each point starts from
the previous point's optimum. If a point misses chemical accuracy, it is
retried from zeros (Hartree-Fock) and from +/- pi/4 and the best result kept.
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from gpu_quantum_sim.chem.hamiltonian import Backend, build_h2
from gpu_quantum_sim.vqe.ansatz import n_parameters
from gpu_quantum_sim.vqe.optimize import Method, VQEResult, run_vqe

CHEMICAL_ACCURACY_MHA = 1.6
FIELDS = (
    "R",
    "E_vqe",
    "E_fci",
    "E_hf",
    "abs_error_mHa",
    "n_evals",
    "n_terms",
    "method",
    "retried",
    "wall_s",
)


def bond_grid(start: float = 0.30, stop: float = 2.50, step: float = 0.05) -> list[float]:
    """Inclusive grid in angstrom, built from integer steps (no float drift)."""
    n = round((stop - start) / step)
    return [round(start + i * step, 10) for i in range(n + 1)]


def _retry_starts(k: int) -> list[np.ndarray]:
    return [np.zeros(k), np.full(k, math.pi / 4), np.full(k, -math.pi / 4)]


def sweep(
    bond_lengths: Sequence[float],
    method: Method = "COBYLA",
    backend: Backend = "cudaq",
    allow_fp32: bool = False,
    log: Callable[[str], None] = print,
    warm_start: bool = True,
    retry: bool = True,
) -> tuple[list[dict[str, Any]], dict[float, VQEResult]]:
    """Run VQE at each bond length, warm-starting from the previous optimum.

    Returns the CSV rows and the full ``VQEResult`` per bond length (for
    convergence plots). The T2.5 precision study turns ``warm_start`` and
    ``retry`` off, so each point measures one cold optimisation as it is.
    """
    rows: list[dict[str, Any]] = []
    results: dict[float, VQEResult] = {}
    warm: list[float] | None = None
    for r in bond_lengths:
        t0 = time.perf_counter()
        system = build_h2(r, backend)
        res = run_vqe(system.hamiltonian, warm, method, allow_fp32=allow_fp32)
        retried = False
        if retry and abs(res.energy - system.e_fci) * 1e3 >= CHEMICAL_ACCURACY_MHA:
            retried = True
            for start in _retry_starts(n_parameters()):
                alt = run_vqe(system.hamiltonian, start, method, allow_fp32=allow_fp32)
                if alt.energy < res.energy:
                    res = alt
        err = abs(res.energy - system.e_fci) * 1e3
        wall = time.perf_counter() - t0
        rows.append(
            {
                "R": r,
                "E_vqe": res.energy,
                "E_fci": system.e_fci,
                "E_hf": system.e_hf,
                "abs_error_mHa": err,
                "n_evals": res.n_evals,
                "n_terms": system.n_terms,
                "method": method,
                "retried": retried,
                "wall_s": round(wall, 3),
            }
        )
        results[r] = res
        warm = res.thetas if warm_start else None
        log(
            f"R={r:.2f} A  E_vqe={res.energy:.8f}  E_fci={system.e_fci:.8f}"
            f"  |err|={err:.2e} mHa  evals={res.n_evals}{'  (retried)' if retried else ''}"
        )
    return rows, results


def equilibrium(rows: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """(R, E) of the lowest VQE energy on the grid."""
    best = min(rows, key=lambda row: float(row["E_vqe"]))
    return float(best["R"]), float(best["E_vqe"])


MAX_FIT_SPACING_A = 0.1


def can_fit_equilibrium(rows: Sequence[dict[str, Any]]) -> bool:
    """A parabola fit is meaningful only on a fine grid (spacing <= 0.1 angstrom)."""
    rs = sorted(float(r["R"]) for r in rows)
    return (
        len(rs) >= 3 and max(b - a for a, b in itertools.pairwise(rs)) <= MAX_FIT_SPACING_A + 1e-9
    )


def fitted_equilibrium(rows: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """(R, E) at the vertex of a parabola through the grid minimum and its two neighbours.

    The 0.05 angstrom grid need not contain the true minimum (0.735 is not a
    grid point), so this interpolates it. Falls back to the grid minimum when
    the minimum sits at either end of the grid, or when the grid is too
    coarse for a parabola to mean anything (see ``can_fit_equilibrium``).
    """
    rs = [float(r["R"]) for r in rows]
    es = [float(r["E_vqe"]) for r in rows]
    i = min(range(len(es)), key=es.__getitem__)
    if i == 0 or i == len(es) - 1 or not can_fit_equilibrium(rows):
        return rs[i], es[i]
    a, b, c = np.polyfit(rs[i - 1 : i + 2], es[i - 1 : i + 2], 2)
    if a <= 0:
        return rs[i], es[i]
    r_star = -b / (2 * a)
    return float(r_star), float(np.polyval([a, b, c], r_star))

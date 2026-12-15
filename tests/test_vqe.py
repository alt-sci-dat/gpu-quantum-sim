"""H2 Hamiltonian (T2.1), VQE (T2.2), sweep (T2.3) and ADR-8's fp64 guard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from gpu_quantum_sim.chem import hamiltonian as ham
from gpu_quantum_sim.common import cudaq_compat as cq
from gpu_quantum_sim.common.io import read_csv
from gpu_quantum_sim.vqe import sweep as sw
from gpu_quantum_sim.vqe.ansatz import n_parameters
from gpu_quantum_sim.vqe.optimize import run_vqe

R_EQ = 0.735


@pytest.fixture(scope="module")
def h2_eq() -> ham.H2System:
    return ham.build_h2(R_EQ)


def test_hamiltonian_has_15_pauli_terms(h2_eq: ham.H2System) -> None:
    assert h2_eq.n_terms == 15


def test_backends_agree_on_ground_energy(h2_eq: ham.H2System) -> None:
    of = ham.build_h2(R_EQ, "openfermion")
    assert of.n_terms == 15
    assert ham.exact_ground_energy(of.hamiltonian) == pytest.approx(
        ham.exact_ground_energy(h2_eq.hamiltonian), abs=1e-8
    )


def test_exact_diagonalisation_equals_fci(h2_eq: ham.H2System) -> None:
    assert ham.exact_ground_energy(h2_eq.hamiltonian) == pytest.approx(h2_eq.e_fci, abs=1e-8)


def test_known_reference_values(h2_eq: ham.H2System) -> None:
    # Literature values for H2/STO-3G near equilibrium, to 0.1 mHa.
    assert h2_eq.e_fci == pytest.approx(-1.1373, abs=1e-4)
    assert h2_eq.e_hf == pytest.approx(-1.1170, abs=1e-4)
    assert ham.dissociation_limit() == pytest.approx(2 * -0.46658, abs=1e-4)


def test_uccsd_has_three_parameters() -> None:
    assert n_parameters() == 3


@pytest.mark.parametrize("method", ["COBYLA", "L-BFGS-B"])
def test_vqe_within_chemical_accuracy_at_equilibrium(h2_eq: ham.H2System, method: str) -> None:
    res = run_vqe(h2_eq.hamiltonian, method=method)  # type: ignore[arg-type]
    assert abs(res.energy - h2_eq.e_fci) * 1e3 < sw.CHEMICAL_ACCURACY_MHA
    assert res.n_evals == len(res.history) > 0


@pytest.mark.parametrize("r", [0.5, 1.2, 2.2])
def test_vqe_is_variational(r: float) -> None:
    # The variational principle: VQE can never go below the exact ground energy.
    system = ham.build_h2(r)
    res = run_vqe(system.hamiltonian)
    assert res.energy >= system.e_fci - 1e-9
    assert min(res.history) >= system.e_fci - 1e-9


def test_grid_has_45_points_without_drift() -> None:
    grid = sw.bond_grid()
    assert len(grid) == 45
    assert grid[0] == 0.30 and grid[-1] == 2.50
    assert grid[9] == 0.75  # 0.30 + 9 * 0.05, exactly


def test_rejects_nonpositive_bond_length() -> None:
    with pytest.raises(ValueError):
        ham.geometry(0.0)


@pytest.mark.slow
def test_full_sweep_within_chemical_accuracy() -> None:
    rows, _ = sw.sweep(sw.bond_grid(), log=lambda _: None)
    assert len(rows) == 45
    assert max(r["abs_error_mHa"] for r in rows) < sw.CHEMICAL_ACCURACY_MHA
    r_grid, _ = sw.equilibrium(rows)
    assert r_grid == pytest.approx(0.735, abs=0.026)  # grid spacing is 0.05
    r_fit, e_fit = sw.fitted_equilibrium(rows)
    assert r_fit == pytest.approx(0.735, abs=0.005)
    assert e_fit == pytest.approx(-1.1373, abs=2e-4)


def test_coarse_grid_is_not_fitted() -> None:
    rows = [{"R": r, "E_vqe": 2.0 * (r - 0.737) ** 2 - 1.0} for r in (0.30, 0.85, 1.40, 1.95)]
    assert not sw.can_fit_equilibrium(rows)
    assert sw.fitted_equilibrium(rows) == (0.85, rows[1]["E_vqe"])


def test_fitted_equilibrium_recovers_parabola_vertex() -> None:
    rows = [{"R": r, "E_vqe": 2.0 * (r - 0.737) ** 2 - 1.0} for r in (0.65, 0.70, 0.75, 0.80)]
    r_fit, e_fit = sw.fitted_equilibrium(rows)
    assert r_fit == pytest.approx(0.737, abs=1e-9)
    assert e_fit == pytest.approx(-1.0, abs=1e-9)


@pytest.mark.slow
def test_quick_cli_writes_all_outputs(tmp_path: Path) -> None:
    from gpu_quantum_sim.h2_vqe import main

    assert main(["--quick", "--out", str(tmp_path)]) == 0
    rows = read_csv(tmp_path / "h2_pes.csv")
    assert list(rows[0]) == list(sw.FIELDS)
    assert len(rows) == 5
    for name in ("h2_pes.png", "h2_error.png", "vqe_convergence.png", "h2_convergence.csv"):
        assert (tmp_path / name).stat().st_size > 0
    meta = json.loads((tmp_path / "h2_run_metadata.json").read_text(encoding="utf-8"))
    assert meta["precision"] == "fp64"


@pytest.mark.gpu
def test_vqe_refuses_fp32() -> None:
    cq.set_target(cq.NVIDIA_FP32)
    with pytest.raises(cq.PrecisionError, match="ADR-8"):
        run_vqe(ham.build_h2(R_EQ).hamiltonian)


@pytest.mark.gpu
def test_cli_refuses_fp32_without_study_flag(tmp_path: Path) -> None:
    from gpu_quantum_sim.h2_vqe import main

    with pytest.raises(cq.PrecisionError):
        main(["--quick", "--target", "nvidia-fp32", "--out", str(tmp_path)])

"""H2 / STO-3G qubit Hamiltonian under Jordan-Wigner, plus reference energies (T2.1, ADR-2).

Two backends build the same 4-qubit Hamiltonian:

* ``cudaq`` (primary): ``cudaq.chemistry.create_molecular_hamiltonian``.
* ``openfermion`` (cross-check): OpenFermion + PySCF, then a term-by-term
  conversion of the ``QubitOperator`` into a CUDA-Q ``SpinOperator``.

Both run PySCF underneath, so the cross-check tests the fermion-to-qubit
mapping and conversion, not the integrals. FCI and HF energies come from the
same PySCF run; the dissociation limit 2 x E(H atom) comes from a separate
PySCF calculation on one hydrogen atom (exact for one electron).
"""

from __future__ import annotations

import contextlib
import functools
import tempfile
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from cudaq import spin

from gpu_quantum_sim.common import cudaq_compat

Backend = Literal["cudaq", "openfermion"]
BASIS = "sto-3g"
N_QUBITS = 4
N_ELECTRONS = 2


@dataclass(frozen=True)
class H2System:
    """Everything one bond length needs: the qubit Hamiltonian and its references."""

    bond_length: float
    hamiltonian: Any  # cudaq.SpinOperator
    n_terms: int
    e_fci: float
    e_hf: float
    backend: Backend


def geometry(bond_length: float) -> list[tuple[str, tuple[float, float, float]]]:
    """H2 along z with the given bond length in angstrom."""
    if bond_length <= 0:
        raise ValueError("bond length must be positive")
    return [("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, float(bond_length)))]


def qubit_operator_to_spin(qop: Any) -> Any:
    """Convert an OpenFermion ``QubitOperator`` into a CUDA-Q ``SpinOperator``."""
    paulis = {"X": spin.x, "Y": spin.y, "Z": spin.z}
    total: Any = None
    for term, coeff in qop.terms.items():
        c = complex(coeff)
        if abs(c.imag) > 1e-12:
            raise ValueError(f"non-Hermitian coefficient {c} on term {term}")
        op: Any = spin.i(0)
        for qubit, pauli in term:
            op = op * paulis[pauli](qubit)
        piece = c.real * op
        total = piece if total is None else total + piece
    if total is None:
        raise ValueError("empty QubitOperator")
    return total


def _build_cudaq(r: float) -> H2System:
    import cudaq

    # cudaq.chemistry writes a PySCF/OpenFermion .hdf5 cache into the working
    # directory; build in a temporary one so runs leave no files behind.
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        h, data = cudaq.chemistry.create_molecular_hamiltonian(geometry(r), BASIS, 1, 0)
    return H2System(
        r, h, cudaq_compat.term_count(h), float(data.fci_energy), float(data.hf_energy), "cudaq"
    )


def _build_openfermion(r: float) -> H2System:
    import openfermion as of
    import openfermionpyscf as ofp

    with tempfile.TemporaryDirectory() as tmp:
        mol = of.MolecularData(geometry(r), BASIS, 1, 0, data_directory=tmp)
        mol = ofp.run_pyscf(mol, run_scf=True, run_fci=True)
        qop = of.jordan_wigner(of.get_fermion_operator(mol.get_molecular_hamiltonian()))
    qop.compress()
    h = qubit_operator_to_spin(qop)
    return H2System(
        r, h, cudaq_compat.term_count(h), float(mol.fci_energy), float(mol.hf_energy), "openfermion"
    )


def build_h2(bond_length: float, backend: Backend = "cudaq") -> H2System:
    """Build the H2/STO-3G Jordan-Wigner Hamiltonian at ``bond_length`` angstrom."""
    if backend == "cudaq":
        return _build_cudaq(bond_length)
    if backend == "openfermion":
        return _build_openfermion(bond_length)
    raise ValueError(f"unknown backend {backend!r}")


def exact_ground_energy(hamiltonian: Any) -> float:
    """Lowest eigenvalue of the 16x16 Hamiltonian matrix (exact diagonalisation)."""
    matrix = np.asarray(hamiltonian.to_matrix())
    return float(np.linalg.eigvalsh(matrix)[0])


@functools.cache
def hydrogen_atom_energy() -> float:
    """E(H atom) in STO-3G from PySCF (UHF is exact for one electron)."""
    from pyscf import gto, scf

    atom = gto.M(atom="H 0 0 0", basis=BASIS, spin=1, verbose=0)
    return float(scf.UHF(atom).kernel())


def dissociation_limit() -> float:
    """2 x E(H atom): the energy two separated hydrogen atoms tend to."""
    return 2.0 * hydrogen_atom_energy()

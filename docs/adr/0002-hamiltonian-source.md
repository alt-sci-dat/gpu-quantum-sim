# ADR-2: Build the Hamiltonian with cudaq.chemistry, cross-check with OpenFermion

Status: Accepted, 2026-12-15

## Context
CUDA-Q 0.17 ships `cudaq.chemistry.create_molecular_hamiltonian`, which returns the qubit Hamiltonian plus FCI and HF energies (it needs `openfermionpyscf` installed). NVIDIA has deprecated the separate CUDA-Q Solvers library at its final 0.6.0 release in favour of CUDA-Q Algorithms.

## Decision
Use `cudaq.chemistry` as the primary path. Keep an OpenFermion + PySCF path (`--hamiltonian-backend openfermion`) and one test asserting both give the same ground energy to 1e-8 Ha. Do not adopt CUDA-Q Solvers or Algorithms before v1.0.0.

## Consequences
If `cudaq.chemistry` is removed upstream, the OpenFermion path is already tested.

## Evidence
Spike: 15 Pauli terms from both paths at R = 0.735 Å; Colab smoke test passed after adding `openfermionpyscf`.

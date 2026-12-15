"""UCCSD ansatz from the Hartree-Fock reference, 2 electrons in 4 spin-orbitals (T2.2).

Jordan-Wigner with CUDA-Q's orbital ordering puts the two occupied spin-orbitals
on qubits 0 and 1, so the Hartree-Fock state is |1100>. CUDA-Q's built-in
``cudaq.kernels.uccsd`` then applies the singles and doubles excitations; for
2 electrons in 4 qubits that is 3 parameters.
"""

from __future__ import annotations

import cudaq

N_QUBITS = 4
N_ELECTRONS = 2


@cudaq.kernel
def uccsd_h2(thetas: list[float]) -> None:
    """Hartree-Fock reference |1100> followed by UCCSD(thetas)."""
    q = cudaq.qvector(4)
    x(q[0])  # noqa: F821  (CUDA-Q kernel builtin)
    x(q[1])  # noqa: F821
    cudaq.kernels.uccsd(q, thetas, 2, 4)


def n_parameters() -> int:
    """Number of UCCSD amplitudes for 2 electrons in 4 spin-orbitals (3)."""
    return int(cudaq.kernels.uccsd_num_parameters(N_ELECTRONS, N_QUBITS))

<!-- GENERATED from README.template.md and results/ by `make readme`. Edit the template, not this file. -->
# gpu-quantum-sim

[![ci](https://github.com/alt-sci-dat/gpu-quantum-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alt-sci-dat/gpu-quantum-sim/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alt-sci-dat/gpu-quantum-sim/blob/main/notebooks/colab_quickstart.ipynb)

**GPU-accelerated quantum circuit simulation and quantum chemistry with NVIDIA CUDA-Q, reproducible end to end on a free Colab T4.** On a Tesla T4, the GPU runs a 22-qubit GHZ circuit 4,106× faster than CUDA-Q's CPU simulator at the same (double) precision, and simulates up to 30 qubits. A UCCSD variational quantum eigensolver reproduces the H₂ potential energy curve at all 45 bond lengths within 4.2e-05 mHa of exact FCI. In single precision, VQE with COBYLA stays within chemical accuracy at every point and with L-BFGS-B misses it at 30 of 45 points.

| Result | Value |
| --- | --- |
| Largest statevector simulated on the GPU | 30 qubits (fp32); 29 qubits (fp64) |
| GPU speedup over CUDA-Q's CPU simulator, fp64 vs fp64 | 4,106× at n = 22 (47.3 s vs 0.0115 s) |
| Worst VQE error against FCI over 45 bond lengths | 4.2e-05 mHa (chemical accuracy: 1.6 mHa) |
| H₂ equilibrium from VQE | R = 0.737 Å, E = -1.137303 Ha (FCI -1.137303 Ha) |
| fp32 VQE with COBYLA, worst error | 0.12 mHa (0 of 45 points outside chemical accuracy) |
| fp32 VQE with L-BFGS-B, worst error | 49 mHa (30 of 45 points outside chemical accuracy) |

Every number on this page is generated from the CSVs in [`results/`](results/) by `make readme`, and a test fails if they disagree.

## GPU vs CPU: GHZ statevector benchmark

![GHZ runtime by qubit count](results/ghz_benchmark.png)
![GPU speedup over the CUDA-Q CPU simulator](results/ghz_speedup.png)

The headline compares like with like: CUDA-Q's `qpp-cpu` (fp64) against the `nvidia` target in fp64, at the largest qubit count both reached, n = 22: 47.3 s against 0.0115 s per run, a 4,106× speedup. In fp32 the GPU is 13,621× faster at the same n, but comparing fp32 against fp64 would overstate the gain, so it is not the headline. The CPU stopped at n = 22 because the next point would have passed its time budget (ADR-3); the GPU continued to 29 qubits in fp64 and 30 in fp32, the T4's memory limits (16 and 8 bytes per amplitude). Each point is the median of the timed runs after one warm-up, with a 95% interval (ADR-5).

## H₂ with VQE: potential energy curve against exact FCI

![H2 potential energy curve](results/h2_pes.png)
![VQE error against FCI](results/h2_error.png)
![VQE convergence at 0.735 Å](results/vqe_convergence.png)

The Jordan–Wigner Hamiltonian has 15 Pauli terms. Over 45 bond lengths from 0.30 to 2.50 Å, the worst VQE error against FCI is 4.2e-05 mHa, far inside the 1.6 mHa chemical-accuracy threshold. Hartree-Fock, by contrast, rises far above the true curve as the bond stretches. A parabola through the three lowest grid points puts the equilibrium at R = 0.737 Å, where VQE gives -1.137303 Ha (FCI -1.137303 Ha). The lowest grid point is R = 0.75 Å, because the 0.05 Å grid does not contain the true minimum. At R = 0.735 Å, COBYLA reaches FCI in 42 energy evaluations from the Hartree-Fock start.

## Our own result: does fp32 break VQE, or does the optimiser?

![VQE error by precision and optimiser](results/h2_precision_error.png)

A 2026 preprint reports fp32 VQE with L-BFGS-B stalling near 3 mHa, above chemical accuracy, at one geometry ([Anurag K. S. V. 2026](https://doi.org/10.48550/arXiv.2611.18676), preprint). This study runs all four combinations of precision and optimiser on the GPU, one cold optimisation per bond length with no retries:

| Precision | Optimiser | Worst error | Points outside chemical accuracy |
| --- | --- | --- | --- |
| fp64 | COBYLA | 0.00012 mHa | 0 of 45 |
| fp64 | L-BFGS-B | 1.3e-07 mHa | 0 of 45 |
| fp32 | COBYLA | 0.12 mHa | 0 of 45 |
| fp32 | L-BFGS-B | 49 mHa | 30 of 45 |

Published chemistry results above use fp64 only (ADR-8).

## Why this is hard

A statevector simulator stores one complex amplitude for every basis state, so memory doubles with each qubit: 30 qubits is 2³⁰ amplitudes, 8 GiB in single precision and 16 GiB in double. Every gate touches every amplitude, so each one is a full pass over that memory. That makes simulation memory-bandwidth bound, which is exactly what a GPU has more of (cuStateVec sustains about 1.6 TB/s on an A100; [Bayraktar 2023](https://doi.org/10.48550/arXiv.2308.01999)).

## How VQE works

1. **Molecule → Hamiltonian.** PySCF computes the electronic integrals for H₂ in the STO-3G basis; the Jordan–Wigner transformation turns them into a 4-qubit Hamiltonian, a weighted sum of 15 Pauli terms.
2. **Hamiltonian → circuit.** A UCCSD ansatz starts from the Hartree-Fock state |1100⟩ and applies parameterised single and double excitations (3 parameters).
3. **Circuit → energy.** CUDA-Q evaluates ⟨ψ(θ)|H|ψ(θ)⟩ exactly on the statevector.
4. **Optimiser loop.** A classical optimiser (COBYLA) adjusts θ to minimise the energy ([Peruzzo 2014](https://doi.org/10.1038/ncomms5213)). For H₂ in this basis the ansatz contains the exact ground state ([O'Malley 2016](https://doi.org/10.1103/PhysRevX.6.031007)), so VQE should reach FCI: a correctness test, not a research claim.

## Hardware and software

- GPU: Tesla T4, 15 GiB, driver 580.82.07
- CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads), 13 GiB RAM
- Python 3.13.18, CUDA-Q 0.17.0; exact versions of everything in `results/*_metadata.json`

## Reproduce

- **Free GPU:** open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) in Colab (badge above), choose a T4 runtime, run the cells. About 40 minutes.
- **Locally:** `make install`, then `make quick` (about a minute on CPU) or `make all` (GPU parts skip without a GPU). `make plots` and `make readme` rebuild the figures and this page from `results/` alone.

Design decisions, each with its evidence, are in [`docs/adr/`](docs/adr/).

## Limitations

- This is classical simulation of quantum circuits, not a quantum computer. Nothing here shows quantum advantage.
- H₂ in STO-3G is small enough to solve exactly; it validates the pipeline, not the method's reach.
- The speedup is measured against CUDA-Q's own CPU simulator, which other CPU simulators can beat on some circuits ([Yeo 2026](https://doi.org/10.48550/arXiv.2611.01176), preprint). The CPU ran on Colab's 2 cores, so a stronger CPU would narrow the gap.
- Benchmarks depend on hardware: these are one free T4 and one Colab CPU. A near-identical study on larger hardware is [Anurag K. S. V. 2026](https://doi.org/10.48550/arXiv.2611.18676) (preprint, data but no code); this repository is a reproducible, tested replication on free hardware, plus the precision study above.

## Résumé bullet

> Built a reproducible GPU quantum-simulation benchmark with NVIDIA CUDA-Q/cuStateVec: statevectors up to 30 qubits on a free T4, 4,106× faster than CUDA-Q's CPU simulator at equal (fp64) precision; a UCCSD VQE reproduces the H₂ potential energy curve within 4.2e-05 mHa of FCI (chemical accuracy: 1.6 mHa), with CI, typed tests and a generated README.

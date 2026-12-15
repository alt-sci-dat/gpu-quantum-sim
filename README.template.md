<!-- GENERATED from README.template.md and results/ by `make readme`. Edit the template, not this file. -->
# gpu-quantum-sim

[![ci](https://github.com/alt-sci-dat/gpu-quantum-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alt-sci-dat/gpu-quantum-sim/actions/workflows/ci.yml)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alt-sci-dat/gpu-quantum-sim/blob/main/notebooks/colab_quickstart.ipynb)

**GPU-accelerated quantum circuit simulation and quantum chemistry with NVIDIA CUDA-Q, reproducible end to end on a free Colab T4.** $summary

| Result | Value |
| --- | --- |
$results_table

Every number on this page is generated from the CSVs in [`results/`](results/) by `make readme`, and a test fails if they disagree.

## GPU vs CPU: GHZ statevector benchmark

![GHZ runtime by qubit count](results/ghz_benchmark.png)
![GPU speedup over the CUDA-Q CPU simulator](results/ghz_speedup.png)

$ghz_text

## H₂ with VQE: potential energy curve against exact FCI

![H2 potential energy curve](results/h2_pes.png)
![VQE error against FCI](results/h2_error.png)
![VQE convergence at 0.735 Å](results/vqe_convergence.png)

$vqe_text

## Our own result: does fp32 break VQE, or does the optimiser?

![VQE error by precision and optimiser](results/h2_precision_error.png)

$precision_text

## Why this is hard

A statevector simulator stores one complex amplitude for every basis state, so memory doubles with each qubit: 30 qubits is 2³⁰ amplitudes, 8 GiB in single precision and 16 GiB in double. Every gate touches every amplitude, so each one is a full pass over that memory. That makes simulation memory-bandwidth bound, which is exactly what a GPU has more of (cuStateVec sustains about 1.6 TB/s on an A100; [Bayraktar 2023](https://doi.org/10.48550/arXiv.2308.01999)).

## How VQE works

1. **Molecule → Hamiltonian.** PySCF computes the electronic integrals for H₂ in the STO-3G basis; the Jordan–Wigner transformation turns them into a 4-qubit Hamiltonian, a weighted sum of $n_terms Pauli terms.
2. **Hamiltonian → circuit.** A UCCSD ansatz starts from the Hartree-Fock state |1100⟩ and applies parameterised single and double excitations (3 parameters).
3. **Circuit → energy.** CUDA-Q evaluates ⟨ψ(θ)|H|ψ(θ)⟩ exactly on the statevector.
4. **Optimiser loop.** A classical optimiser (COBYLA) adjusts θ to minimise the energy ([Peruzzo 2014](https://doi.org/10.1038/ncomms5213)). For H₂ in this basis the ansatz contains the exact ground state ([O'Malley 2016](https://doi.org/10.1103/PhysRevX.6.031007)), so VQE should reach FCI: a correctness test, not a research claim.

## Hardware and software

$hardware_text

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

> $resume_bullet

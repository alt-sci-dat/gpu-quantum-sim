<!-- GENERATED from docs/README.template.md and results/ by `make readme`. Edit the template, not this file. -->
# gpu-quantum-sim

[![CI](https://github.com/alt-sci-dat/gpu-quantum-sim/actions/workflows/ci.yml/badge.svg)](https://github.com/alt-sci-dat/gpu-quantum-sim/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/alt-sci-dat/gpu-quantum-sim)](https://github.com/alt-sci-dat/gpu-quantum-sim/releases)
[![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/alt-sci-dat/gpu-quantum-sim/blob/main/notebooks/colab_quickstart.ipynb)

Benchmarks of GPU statevector simulation and a variational quantum eigensolver (VQE) for H₂, built on [NVIDIA CUDA-Q](https://nvidia.github.io/cuda-quantum/) and reproducible end to end on a free Colab T4.

- **GHZ benchmark:** times GHZ-state circuits on CUDA-Q's CPU simulator (`qpp-cpu`) and its GPU target (`nvidia`, cuStateVec) in fp32 and fp64, from 20 qubits up to the GPU's memory limit.
- **H₂ VQE:** computes the H₂ potential energy curve in the STO-3G basis with a UCCSD ansatz and checks it against exact diagonalisation (FCI) at 45 bond lengths.
- **Precision study:** measures how single precision and the choice of optimiser affect VQE accuracy.

## Results

On a Tesla T4, the GPU runs a 22-qubit GHZ circuit 4,106× faster than CUDA-Q's CPU simulator at the same (double) precision, and simulates up to 30 qubits. A UCCSD variational quantum eigensolver reproduces the H₂ potential energy curve at all 45 bond lengths within 4.2e-05 mHa of exact FCI. In single precision, VQE with COBYLA stays within chemical accuracy at every point and with L-BFGS-B misses it at 30 of 45 points.

| Result | Value |
| --- | --- |
| Largest statevector simulated on the GPU | 30 qubits (fp32); 29 qubits (fp64) |
| GPU speedup over CUDA-Q's CPU simulator, fp64 vs fp64 | 4,106× at n = 22 (47.3 s vs 0.0115 s) |
| Worst VQE error against FCI over 45 bond lengths | 4.2e-05 mHa (chemical accuracy: 1.6 mHa) |
| H₂ equilibrium from VQE | R = 0.737 Å, E = -1.137303 Ha (FCI -1.137303 Ha) |
| fp32 VQE with COBYLA, worst error | 0.12 mHa (0 of 45 points outside chemical accuracy) |
| fp32 VQE with L-BFGS-B, worst error | 49 mHa (30 of 45 points outside chemical accuracy) |

All numbers and plots on this page are generated from the CSVs in [`results/`](results/) by `make readme`. A test fails if the two disagree.

### GHZ statevector benchmark

![GHZ runtime by qubit count](results/ghz_benchmark.png)
![GPU speedup over the CUDA-Q CPU simulator](results/ghz_speedup.png)

The headline compares like with like: CUDA-Q's `qpp-cpu` (fp64) against the `nvidia` target in fp64, at the largest qubit count both reached, n = 22: 47.3 s against 0.0115 s per run, a 4,106× speedup. In fp32 the GPU is 13,621× faster at the same n, but comparing fp32 against fp64 would overstate the gain, so it is not the headline. The CPU stopped at n = 22 because the next point would have passed its time budget (ADR-3); the GPU continued to 29 qubits in fp64 and 30 in fp32, the T4's memory limits (16 and 8 bytes per amplitude). Each point is the median of the timed runs after one warm-up, with a 95% interval (ADR-5).

### H₂ potential energy curve

![H2 potential energy curve](results/h2_pes.png)
![VQE error against FCI](results/h2_error.png)
![VQE convergence at 0.735 Å](results/vqe_convergence.png)

The Jordan–Wigner Hamiltonian has 15 Pauli terms. Over 45 bond lengths from 0.30 to 2.50 Å, the worst VQE error against FCI is 4.2e-05 mHa, far inside the 1.6 mHa chemical-accuracy threshold. Hartree-Fock, by contrast, rises far above the true curve as the bond stretches. A parabola through the three lowest grid points puts the equilibrium at R = 0.737 Å, where VQE gives -1.137303 Ha (FCI -1.137303 Ha). The lowest grid point is R = 0.75 Å, because the 0.05 Å grid does not contain the true minimum. At R = 0.735 Å, COBYLA reaches FCI in 42 energy evaluations from the Hartree-Fock start.

### Precision and optimiser study

![VQE error by precision and optimiser](results/h2_precision_error.png)

A 2026 preprint reports fp32 VQE with L-BFGS-B stalling near 3 mHa, above chemical accuracy, at one geometry [3]. This study runs all four combinations of precision and optimiser on the GPU, one cold optimisation per bond length with no retries:

| Precision | Optimiser | Worst error | Points outside chemical accuracy |
| --- | --- | --- | --- |
| fp64 | COBYLA | 0.00012 mHa | 0 of 45 |
| fp64 | L-BFGS-B | 1.3e-07 mHa | 0 of 45 |
| fp32 | COBYLA | 0.12 mHa | 0 of 45 |
| fp32 | L-BFGS-B | 49 mHa | 30 of 45 |

Published chemistry results above use fp64 only (ADR-8).

## Installation

Requirements:

- Python 3.12 or 3.13
- An NVIDIA GPU with a CUDA driver for the GPU targets (optional; without one, GPU parts are skipped and logged)

```bash
git clone https://github.com/alt-sci-dat/gpu-quantum-sim.git
cd gpu-quantum-sim
python -m venv .venv && source .venv/bin/activate
make install          # pinned dependencies + the package in editable mode
```

Tested on Ubuntu with Python 3.12 and 3.13 (GitHub Actions) and on Google Colab with Python 3.13 and a Tesla T4.

## Usage

The Makefile runs every experiment and rebuilds every artefact:

| Command | What it does | Time |
| --- | --- | --- |
| `make quick` | Reduced run of all experiments into `results/_scratch/quick` | ~1 min on CPU |
| `make ghz` | GHZ benchmark, n = 20–30 | ~15 min CPU, < 1 min GPU |
| `make vqe` | H₂ VQE sweep over 45 bond lengths | ~1 min |
| `make precision` | fp32/fp64 × COBYLA/L-BFGS-B study (GPU only) | ~6 min on a T4 |
| `make plots` | Rebuild every plot from the CSVs | seconds |
| `make readme` | Rebuild this README from the template and the CSVs | seconds |
| `make all` | Checks, all experiments, plots and README | ~25 min on a T4 |

Each experiment is also a command-line tool; `--help` lists every option:

```bash
python -m gpu_quantum_sim.ghz_benchmark --targets qpp-cpu nvidia-fp64 --max-qubits 28
python -m gpu_quantum_sim.h2_vqe --start 0.5 --stop 1.5 --step 0.1 --method L-BFGS-B
python -m gpu_quantum_sim.precision_study --quick
```

To reproduce the published results on a free GPU, open [`notebooks/colab_quickstart.ipynb`](notebooks/colab_quickstart.ipynb) in Colab, select a T4 runtime and run the cells (about 40 minutes).

## Project structure

```text
src/gpu_quantum_sim/
├── common/            # CUDA-Q adapter (only module that calls CUDA-Q directly), hardware detection, I/O
├── ghz/               # GHZ kernel, memory estimator, timing harness, statistics, plots
├── chem/              # H₂ Hamiltonian (CUDA-Q chemistry, OpenFermion cross-check)
├── vqe/               # UCCSD ansatz, optimisers, bond-length sweep, plots
├── ghz_benchmark.py   # CLI: GHZ benchmark
├── h2_vqe.py          # CLI: H₂ VQE sweep
├── precision_study.py # CLI: precision and optimiser study
├── replot.py          # CLI: rebuild plots from CSVs
└── readme.py          # CLI: generate README.md
tests/                 # unit, integration and GPU tests (pytest)
results/               # published CSVs, plots and run metadata
notebooks/             # Colab quickstart and smoke test
docs/adr/              # architecture decision records
```

## Testing

```bash
make check      # ruff, mypy and the test suite
make test-gpu   # GPU-only tests (needs an NVIDIA GPU)
```

CI runs lint, type checks and tests on Python 3.12 and 3.13, a dependency vulnerability scan (`pip-audit`), and a quick run of every experiment on CPU.

## Methodology

**Statevector simulation.** A statevector simulator stores one complex amplitude per basis state, so memory doubles with each qubit: 30 qubits are 2³⁰ amplitudes, 8 GiB in fp32 and 16 GiB in fp64. Every gate is a full pass over that memory, which makes simulation memory-bandwidth bound and well suited to GPUs (cuStateVec sustains about 1.6 TB/s on an A100 [4]).

**Timing.** Each point is the median of 10 timed runs after one warm-up, with a 95% confidence interval from order statistics [5]. The headline speedup compares fp64 with fp64; comparing fp32 against fp64 would overstate it [6]. A per-target time budget sets the CPU's largest qubit count.

**VQE.**

1. PySCF computes the electronic integrals for H₂ in STO-3G; the Jordan–Wigner transformation maps them to a 4-qubit Hamiltonian of 15 Pauli terms.
2. A UCCSD ansatz with 3 parameters starts from the Hartree–Fock state |1100⟩.
3. CUDA-Q evaluates ⟨ψ(θ)|H|ψ(θ)⟩ exactly on the statevector.
4. A classical optimiser (COBYLA by default) minimises the energy [1]. For H₂ in this basis the ansatz contains the exact ground state [2], so VQE should reach FCI; this is a correctness check of the pipeline.

Design decisions and the evidence behind them are recorded in [`docs/adr/`](docs/adr/).

## Reference environment

- GPU: Tesla T4, 15 GiB, driver 580.82.07
- CPU: Intel(R) Xeon(R) CPU @ 2.00GHz (2 threads), 13 GiB RAM
- Python 3.13.18, CUDA-Q 0.17.0; exact versions of everything in `results/*_metadata.json`

## Limitations

- This is classical simulation of quantum circuits. It makes no claim of quantum advantage.
- H₂ in STO-3G is small enough to solve exactly; it validates the pipeline, not the method's reach.
- The speedup is measured against CUDA-Q's own CPU simulator, which other CPU simulators can outperform on some circuits [7]. The CPU baseline ran on 2 Colab cores; a larger CPU would narrow the gap.
- Results come from one free T4 and one Colab CPU. A similar study on larger hardware is [3], which publishes data but no code.

## References

1. A. Peruzzo et al., "A variational eigenvalue solver on a photonic quantum processor," *Nature Communications* 5, 4213 (2014). [doi:10.1038/ncomms5213](https://doi.org/10.1038/ncomms5213)
2. P. J. J. O'Malley et al., "Scalable quantum simulation of molecular energies," *Physical Review X* 6, 031007 (2016). [doi:10.1103/PhysRevX.6.031007](https://doi.org/10.1103/PhysRevX.6.031007)
3. Anurag K. S. V., A. K. Patra and A. Navas, "Application-Oriented Evaluation of CPU/GPU Quantum Simulators: From Foundational Circuits to Quantum Chemistry," preprint (2026). [arXiv:2611.18676](https://doi.org/10.48550/arXiv.2611.18676)
4. H. Bayraktar et al., "cuQuantum SDK: A high-performance library for accelerating quantum science" (2023). [arXiv:2308.01999](https://doi.org/10.48550/arXiv.2308.01999)
5. T. Hoefler and R. Belli, "Scientific benchmarking of parallel computing systems," SC '15 (2015). [doi:10.1145/2807591.2807644](https://doi.org/10.1145/2807591.2807644)
6. D. H. Bailey, "Twelve ways to fool the masses when giving performance results on parallel computers," *Supercomputing Review* (1991).
7. T. M. Yeo and R. W. Lessard, "Benchmark Study for Quantum Statevector Simulators for Scientific Computing," preprint (2026). [arXiv:2611.01176](https://doi.org/10.48550/arXiv.2611.01176)

## License

[MIT](LICENSE) © 2026 Hemanth Palagani

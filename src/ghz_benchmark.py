"""Shim at the path the brief names; the code lives in gpu_quantum_sim.ghz_benchmark."""

from gpu_quantum_sim.ghz_benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())

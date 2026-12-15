"""Shim at the path the brief names; the code lives in gpu_quantum_sim.h2_vqe."""

from gpu_quantum_sim.h2_vqe import main

if __name__ == "__main__":
    raise SystemExit(main())

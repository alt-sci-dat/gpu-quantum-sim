"""Part 1 CLI: GHZ statevector benchmark on CPU and GPU (T1.4).

Examples::

    python -m gpu_quantum_sim.ghz_benchmark --quick  # < 1 min on CPU, to results/_scratch/quick
    python -m gpu_quantum_sim.ghz_benchmark          # full run, n = 20..30, to results/

Outputs (in ``--out``): ghz_benchmark.csv, ghz_benchmark.png, ghz_speedup.png
and ghz_run_metadata.json. GPU targets are skipped with one log line when
CUDA-Q has no ``nvidia`` target (ADR-7).

Each target runs in its own child process. CUDA-Q keeps the GPU memory it
allocated until the process exits, so in one process the fp64 runs left the
fp32 target 6.4 of 15 GiB free on a T4 and skipped n = 30, which fits on its
own. A fresh process per target gives every target the whole device.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

from gpu_quantum_sim.common import cudaq_compat as cq
from gpu_quantum_sim.common.hardware import detect_hardware
from gpu_quantum_sim.common.io import ensure_dir, read_csv, write_csv, write_metadata
from gpu_quantum_sim.ghz.harness import FIELDS, BenchConfig, benchmark_target, headline
from gpu_quantum_sim.ghz.kernel import ghz_counts, is_ghz_distribution
from gpu_quantum_sim.ghz.plots import plot_runtime, plot_speedup

ALL_TARGETS = {"qpp-cpu": cq.QPP_CPU, "nvidia-fp64": cq.NVIDIA_FP64, "nvidia-fp32": cq.NVIDIA_FP32}
CHECK_QUBITS, CHECK_SHOTS = 8, 4000


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--min-qubits", type=int, default=20)
    p.add_argument("--max-qubits", type=int, default=30, help="ceiling for GPU targets")
    p.add_argument(
        "--cpu-max-qubits", type=int, default=26, help="safety ceiling for qpp-cpu (ADR-3)"
    )
    p.add_argument("--step", type=int, default=1)
    p.add_argument("--runs", type=int, default=10, help="timed runs per point (ADR-5; >= 6)")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--shots", type=int, default=1000)
    p.add_argument("--time-budget-s", type=float, default=900.0, help="per target (ADR-3)")
    p.add_argument("--targets", nargs="+", choices=sorted(ALL_TARGETS), default=list(ALL_TARGETS))
    p.add_argument(
        "--out", type=Path, default=None, help="default results/ (quick: results/_scratch/quick)"
    )
    p.add_argument(
        "--quick",
        action="store_true",
        help="reduced run for CI and laptops: n = 10..16 step 2, 6 runs, 60 s budget",
    )
    p.add_argument("--no-plots", action="store_true")
    p.add_argument(
        "--in-process",
        action="store_true",
        help="run every target in this process (default: one child process per target)",
    )
    return p


def apply_quick(args: argparse.Namespace) -> argparse.Namespace:
    """``--quick`` overrides the sweep so the whole run takes well under 2 minutes on CPU."""
    if args.quick:
        args.min_qubits, args.max_qubits, args.cpu_max_qubits, args.step = 10, 16, 16, 2
        args.runs, args.time_budget_s = 6, 60.0
        if args.out is None:
            args.out = Path("results/_scratch/quick")
    if args.out is None:
        args.out = Path("results")
    if args.runs < 6:
        raise SystemExit("--runs must be >= 6: a 95% median interval needs it (ADR-5)")
    return args


def run_in_process(args: argparse.Namespace) -> list[dict[str, object]] | None:
    """Benchmark ``args.targets`` one after another in this process; None if a check fails."""
    available = set(cq.available_targets())
    rows: list[dict[str, object]] = []
    for key in args.targets:
        spec = ALL_TARGETS[key]
        if spec.name not in available:
            print(f"{spec.label}: skipped, CUDA-Q target {spec.name!r} not available (no GPU?)")
            continue
        cq.set_target(spec)
        counts = ghz_counts(CHECK_QUBITS, CHECK_SHOTS)
        if not is_ghz_distribution(counts, CHECK_QUBITS):
            print(f"{spec.label}: GHZ correctness check FAILED: {counts}", file=sys.stderr)
            return None
        print(f"{spec.label}: GHZ n={CHECK_QUBITS} correct ({counts})")
        ceiling = args.cpu_max_qubits if spec.name == "qpp-cpu" else args.max_qubits
        ns = range(args.min_qubits, ceiling + 1, args.step)
        free_gb = (
            detect_hardware().ram_free_gb
            if spec.name == "qpp-cpu"
            else detect_hardware().vram_free_gb
        )
        cfg = BenchConfig(
            runs=args.runs, warmup=args.warmup, shots=args.shots, budget_s=args.time_budget_s
        )
        rows += benchmark_target(spec, ns, lambda n: ghz_counts(n, args.shots), free_gb, cfg)
    cq.set_target(cq.QPP_CPU)
    return rows


def child_argv(args: argparse.Namespace, key: str, out: Path) -> list[str]:
    """The command that benchmarks one target in a fresh process, with this run's settings."""
    return [
        sys.executable, "-m", "gpu_quantum_sim.ghz_benchmark", "--in-process", "--no-plots",
        "--targets", key, "--out", str(out),
        "--min-qubits", str(args.min_qubits), "--max-qubits", str(args.max_qubits),
        "--cpu-max-qubits", str(args.cpu_max_qubits), "--step", str(args.step),
        "--runs", str(args.runs), "--warmup", str(args.warmup), "--shots", str(args.shots),
        "--time-budget-s", str(args.time_budget_s),
    ]  # fmt: skip


Runner = Callable[[list[str]], "subprocess.CompletedProcess[bytes]"]


def _run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(cmd, check=False)


def run_isolated(
    args: argparse.Namespace, out: Path, run: Runner = _run
) -> list[dict[str, object]] | None:
    """Benchmark each target in its own child process and merge the rows in target order."""
    rows: list[dict[str, object]] = []
    for key in args.targets:
        part = out / "_scratch" / "targets" / key
        if run(child_argv(args, key, part)).returncode != 0:
            print(f"{key}: child process failed", file=sys.stderr)
            return None
        rows += [dict(r) for r in read_csv(part / "ghz_benchmark.csv")]
    return rows


def main(argv: Sequence[str] | None = None) -> int:
    args = apply_quick(build_parser().parse_args(argv))
    out = ensure_dir(args.out)
    hw = detect_hardware()
    print(
        f"CUDA-Q {cq.version()} | CPU {hw.cpu_model} ({hw.cpu_count_logical} threads),"
        f" {hw.ram_free_gb:.1f} GiB RAM free | GPU {hw.gpu_name or 'none'}"
    )
    rows = (
        run_in_process(args)
        if args.in_process or len(args.targets) == 1
        else run_isolated(args, out)
    )
    if rows is None:
        return 1

    csv_path = write_csv(out / "ghz_benchmark.csv", rows, FIELDS)
    write_metadata(
        out / "ghz_run_metadata.json",
        {"experiment": "ghz_benchmark", "args": {k: str(v) for k, v in vars(args).items()}},
    )
    print(f"wrote {csv_path}")
    if not args.no_plots:
        print(f"wrote {plot_runtime(csv_path, out / 'ghz_benchmark.png')}")
        print(f"wrote {plot_speedup(csv_path, out / 'ghz_speedup.png')}")
    h = headline(rows)
    if h:
        print(
            f"HEADLINE: {h.speedup:.1f}x GPU fp64 over qpp-cpu at n={h.n}"
            f" (CPU {h.cpu_s:.4g}s vs GPU {h.gpu_s:.4g}s)"
        )
    elif len(args.targets) > 1:  # one target alone (as in a child process) never has one
        print("HEADLINE: none (needs qpp-cpu and nvidia-fp64 rows at the same n)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""GHZ correctness (T1.1) and the timing harness's control flow (T1.3)."""

from __future__ import annotations

import itertools
from pathlib import Path

import pytest

from gpu_quantum_sim.common import cudaq_compat as cq
from gpu_quantum_sim.common.io import read_csv
from gpu_quantum_sim.ghz import harness
from gpu_quantum_sim.ghz.kernel import ghz_counts, is_ghz_distribution


class FakeClock:
    """A clock where each simulated run of n qubits costs ``base * 2**(n - n0)`` seconds."""

    def __init__(self, base: float = 0.01, n0: int = 10) -> None:
        self.t, self.base, self.n0 = 0.0, base, n0

    def __call__(self) -> float:
        return self.t

    def run(self, n: int) -> None:
        self.t += self.base * 2 ** (n - self.n0)


def test_ghz_n8_only_all_zeros_and_all_ones() -> None:
    counts = ghz_counts(8, 4000)
    assert set(counts) <= {"00000000", "11111111"}
    assert is_ghz_distribution(counts, 8)


def test_distribution_check_rejects_wrong_states() -> None:
    assert not is_ghz_distribution({"0000": 500, "0101": 500}, 4)
    assert not is_ghz_distribution({"0000": 900, "1111": 100}, 4)
    assert not is_ghz_distribution({}, 4)


def test_harness_times_every_point_within_budget() -> None:
    clock = FakeClock()
    cfg = harness.BenchConfig(runs=10, warmup=1, budget_s=1e9)
    rows = harness.benchmark_target(
        cq.QPP_CPU, [10, 11, 12], clock.run, 100.0, cfg, clock, log=lambda _: None
    )
    assert [r["status"] for r in rows] == ["ok"] * 3
    assert rows[1]["median_s"] == pytest.approx(0.02)
    for r in rows:
        assert r["ci_low_s"] <= r["median_s"] <= r["ci_high_s"]
        assert r["runs"] == 10
        assert r["precision"] == "fp64"


def test_memory_skip_does_not_stop_the_sweep() -> None:
    clock = FakeClock()
    free = 1.25 * 2**20 * 16 / 1024**3  # exactly enough for n=20 in fp64
    rows = harness.benchmark_target(
        cq.QPP_CPU, [20, 21], clock.run, free, clock=clock, log=lambda _: None
    )
    assert [r["status"] for r in rows] == ["ok", harness.STATUS_MEMORY]


def test_budget_stops_this_and_every_larger_n() -> None:
    clock = FakeClock(base=1.0)  # n=10: 1 s, n=11: 2 s, n=12: 4 s ...
    cfg = harness.BenchConfig(runs=10, warmup=1, budget_s=60.0)
    rows = harness.benchmark_target(
        cq.QPP_CPU, [10, 11, 12, 13], clock.run, 100.0, cfg, clock, log=lambda _: None
    )
    # n=10 costs 11 s; n=11 projected 22 s (33 s total); n=12 projected 44 s > 60 s
    assert [r["status"] for r in rows] == ["ok", "ok", harness.STATUS_BUDGET, harness.STATUS_BUDGET]
    assert clock.t <= 60.0


def test_projection_uses_measured_growth() -> None:
    assert harness.projected_seconds([], 20, 11) is None
    assert harness.projected_seconds([(20, 1.0), (21, 3.0)], 22, 1) == pytest.approx(9.0)
    assert harness.projected_seconds([(20, 1.0)], 21, 1) == pytest.approx(
        harness.DEFAULT_GROWTH_PER_QUBIT
    )


def test_speedup_and_headline_pick_largest_shared_n() -> None:
    def row(target: str, n: int, med: float, status: str = "ok") -> dict[str, object]:
        return {"target": target, "n": n, "median_s": med, "status": status}

    rows = [
        row("qpp-cpu", 20, 10.0),
        row("qpp-cpu", 21, 20.0),
        row("qpp-cpu", 22, 0, "skipped: time budget"),
        row("nvidia-fp64", 20, 0.1),
        row("nvidia-fp64", 21, 0.1),
        row("nvidia-fp64", 22, 0.2),
        row("nvidia-fp32", 21, 0.05),
    ]
    h = harness.headline(rows)
    assert h is not None and (h.n, h.speedup, h.cpu_s, h.gpu_s) == (21, 200.0, 20.0, 0.1)
    assert [p.n for p in harness.speedups(rows, "nvidia-fp32")] == [21]


@pytest.mark.slow
def test_quick_cli_writes_all_outputs(tmp_path: Path) -> None:
    from gpu_quantum_sim.ghz_benchmark import main

    assert main(["--quick", "--out", str(tmp_path), "--targets", "qpp-cpu"]) == 0
    rows = read_csv(tmp_path / "ghz_benchmark.csv")
    assert {r["status"] for r in rows} == {"ok"}
    assert list(rows[0]) == list(harness.FIELDS)
    for name in ("ghz_benchmark.png", "ghz_speedup.png", "ghz_run_metadata.json"):
        assert (tmp_path / name).stat().st_size > 0


@pytest.mark.gpu
def test_three_series_on_gpu(tmp_path: Path) -> None:
    from gpu_quantum_sim.ghz_benchmark import main

    assert main(["--quick", "--out", str(tmp_path), "--no-plots"]) == 0
    targets = {(r["target"], r["precision"]) for r in read_csv(tmp_path / "ghz_benchmark.csv")}
    assert targets == {("qpp-cpu", "fp64"), ("nvidia-fp64", "fp64"), ("nvidia-fp32", "fp32")}


def _args(*extra: str) -> object:
    from gpu_quantum_sim import ghz_benchmark as gb

    return gb.apply_quick(gb.build_parser().parse_args(["--quick", *extra]))


def test_child_argv_carries_the_run_settings(tmp_path: Path) -> None:
    from gpu_quantum_sim import ghz_benchmark as gb

    args = gb.apply_quick(gb.build_parser().parse_args(["--time-budget-s", "77", "--runs", "8"]))
    cmd = gb.child_argv(args, "nvidia-fp32", tmp_path)  # type: ignore[arg-type]
    assert cmd[1:3] == ["-m", "gpu_quantum_sim.ghz_benchmark"]
    assert {"--in-process", "--no-plots"} <= set(cmd)
    pairs = dict(itertools.pairwise(cmd))
    assert pairs["--targets"] == "nvidia-fp32"
    assert pairs["--time-budget-s"] == "77.0"
    assert pairs["--max-qubits"] == "30" and pairs["--runs"] == "8"
    assert "--quick" not in cmd  # the child gets explicit values, not the preset


def test_run_isolated_merges_children_in_target_order(tmp_path: Path) -> None:
    from gpu_quantum_sim import ghz_benchmark as gb
    from gpu_quantum_sim.common.io import write_csv

    seen: list[str] = []

    def fake_run(cmd: list[str]) -> object:
        key, out = cmd[cmd.index("--targets") + 1], Path(cmd[cmd.index("--out") + 1])
        seen.append(key)
        row = dict.fromkeys(harness.FIELDS, "")
        row.update(target=key, n=10, status="ok")
        write_csv(out / "ghz_benchmark.csv", [row], harness.FIELDS)
        return type("Done", (), {"returncode": 0})()

    args = _args("--targets", "qpp-cpu", "nvidia-fp64", "nvidia-fp32")
    rows = gb.run_isolated(args, tmp_path, run=fake_run)  # type: ignore[arg-type]
    assert seen == ["qpp-cpu", "nvidia-fp64", "nvidia-fp32"]
    assert rows is not None and [r["target"] for r in rows] == seen


def test_run_isolated_stops_when_a_child_fails(tmp_path: Path) -> None:
    from gpu_quantum_sim import ghz_benchmark as gb

    def failing(cmd: list[str]) -> object:
        return type("Done", (), {"returncode": 1})()

    rows = gb.run_isolated(_args(), tmp_path, run=failing)  # type: ignore[arg-type]
    assert rows is None


def test_quick_run_in_child_processes_end_to_end(tmp_path: Path) -> None:
    """Real child processes: CPU rows come back; a GPU target with no GPU adds none."""
    from gpu_quantum_sim import ghz_benchmark as gb

    code = gb.main(["--quick", "--no-plots", "--out", str(tmp_path),
                    "--targets", "qpp-cpu", "nvidia-fp64"])  # fmt: skip
    assert code == 0
    rows = read_csv(tmp_path / "ghz_benchmark.csv")
    assert {r["target"] for r in rows} >= {"qpp-cpu"}
    assert all(r["status"] == "ok" for r in rows if r["target"] == "qpp-cpu")

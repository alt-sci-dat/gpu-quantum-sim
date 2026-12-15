"""Order-statistic median interval (ADR-5)."""

from __future__ import annotations

import random

import pytest

from gpu_quantum_sim.ghz import stats


def test_ten_runs_use_ranks_2_and_9() -> None:
    lo, hi, coverage = stats.median_ci_ranks(10)
    assert (lo, hi) == (2, 9)
    assert coverage == pytest.approx(1 - 2 * 11 / 1024)  # 0.9785


def test_six_runs_is_the_minimum_for_95() -> None:
    lo, hi, coverage = stats.median_ci_ranks(6)
    assert (lo, hi) == (1, 6)
    assert coverage >= 0.95
    with pytest.raises(ValueError):
        stats.median_ci_ranks(5)


def test_summary_on_known_times() -> None:
    s = stats.summarize([5, 1, 4, 2, 3, 10, 6, 9, 7, 8])
    assert s.median_s == 5.5
    assert (s.ci_low_s, s.ci_high_s) == (2.0, 9.0)
    assert s.ci_low_s <= s.median_s <= s.ci_high_s
    assert s.runs == 10


def test_interval_covers_true_median_about_as_promised() -> None:
    rng = random.Random(1234)
    hits = 0
    trials = 4000
    for _ in range(trials):
        xs = [rng.lognormvariate(0, 1) for _ in range(10)]  # skewed, true median = 1
        s = stats.summarize(xs)
        hits += s.ci_low_s <= 1.0 <= s.ci_high_s
    assert 0.965 < hits / trials < 0.99  # promised 97.85%

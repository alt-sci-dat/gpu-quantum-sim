"""Timing statistics (ADR-5): median with a distribution-free confidence interval.

Run times are skewed (OS noise only ever adds time), so a normal-theory
interval is not trustworthy. The interval for the median used here comes from
order statistics: with sorted times x(1) <= ... <= x(m), the interval
[x(k), x(m+1-k)] covers the true median with probability
1 - 2 * P(Binomial(m, 1/2) <= k - 1), whatever the distribution. With m = 10
runs and 95% asked for, k = 2, giving [x(2), x(9)] at 97.9% coverage. Fewer
than 6 runs cannot reach 95%, which is why ADR-5 asks for 10.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

MIN_RUNS_FOR_CI95 = 6


@dataclass(frozen=True)
class TimingSummary:
    """Summary of one benchmark point's timed runs, in seconds."""

    median_s: float
    std_s: float
    ci_low_s: float
    ci_high_s: float
    coverage: float
    runs: int


def _binom_cdf_half(k: int, m: int) -> float:
    """P(Binomial(m, 1/2) <= k)."""
    return float(sum(math.comb(m, i) for i in range(k + 1))) / float(2**m)


def median_ci_ranks(m: int, level: float = 0.95) -> tuple[int, int, float]:
    """1-based ranks (lo, hi) and actual coverage of the median interval for ``m`` runs.

    Picks the narrowest symmetric interval whose coverage is at least ``level``.
    """
    if m < MIN_RUNS_FOR_CI95 and level >= 0.95:
        raise ValueError(f"a {level:.0%} median interval needs at least {MIN_RUNS_FOR_CI95} runs")
    best: tuple[int, int, float] | None = None
    for k in range(1, m // 2 + 1):
        coverage = 1 - 2 * _binom_cdf_half(k - 1, m)
        if coverage >= level:
            best = (k, m + 1 - k, coverage)
        else:
            break
    if best is None:
        raise ValueError(f"no interval reaches {level:.0%} with {m} runs")
    return best


def summarize(times_s: Sequence[float], level: float = 0.95) -> TimingSummary:
    """Median, sample std (ddof=1) and the order-statistic interval of ``times_s``."""
    xs = sorted(float(t) for t in times_s)
    lo, hi, coverage = median_ci_ranks(len(xs), level)
    return TimingSummary(
        median_s=statistics.median(xs),
        std_s=statistics.stdev(xs),
        ci_low_s=xs[lo - 1],
        ci_high_s=xs[hi - 1],
        coverage=coverage,
        runs=len(xs),
    )

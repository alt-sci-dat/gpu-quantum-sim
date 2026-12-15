# ADR-5: Timing: 1 warm-up plus 10 timed runs, median with a nonparametric 95% interval

Status: Accepted, 2026-12-15

## Context
CUDA-Q compiles kernels lazily on first call, so a first run measures compilation. Hoefler and Belli (SC15, doi:10.1145/2807591.2807644) recommend absolute base-case times beside every speedup, and a median with a nonparametric confidence interval when normality is doubtful; such intervals need more than 5 measurements.

## Decision
`time.perf_counter`, 1 untimed warm-up, 10 timed runs, `shots_count=1000` recorded in the CSV. Each point reports the median with a nonparametric 95% interval. The CSV keeps the brief's columns (target, n, median_s, std_s, est_mem_gb) and adds precision, ci_low_s and ci_high_s.

## Consequences
More runs per point, so the time budget (ADR-3) reaches its limit sooner.

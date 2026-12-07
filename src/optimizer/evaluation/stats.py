"""Statistical utilities and objective scoring for reproducible benchmarks."""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Sequence


@dataclass
class MetricSummary:
    mean: float
    median: float
    stdev: float
    min_val: float
    max_val: float
    ci95_half_width: float
    n: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarize(values: Sequence[float]) -> MetricSummary:
    """Compute robust summary statistics and approximate 95% confidence interval."""
    if not values:
        raise ValueError("Cannot summarize an empty sequence")
    nums = [float(v) for v in values]
    n = len(nums)
    mean = statistics.fmean(nums)
    median = statistics.median(nums)
    stdev = statistics.stdev(nums) if n > 1 else 0.0
    # Student-t 95% critical values for small n; normal approx (1.96) for n >= 30.
    t_crit_table = {
        2: 12.706,
        3: 4.303,
        4: 3.182,
        5: 2.776,
        6: 2.571,
        7: 2.447,
        8: 2.365,
        9: 2.306,
        10: 2.262,
        15: 2.145,
        20: 2.093,
    }
    if n == 1:
        ci95 = 0.0
    else:
        t_val = t_crit_table.get(n, 1.96 if n >= 30 else 2.262)
        ci95 = t_val * (stdev / math.sqrt(n))

    return MetricSummary(
        mean=round(mean, 4),
        median=round(median, 4),
        stdev=round(stdev, 4),
        min_val=round(min(nums), 4),
        max_val=round(max(nums), 4),
        ci95_half_width=round(ci95, 4),
        n=n,
    )


def weighted_geometric_speedup(
    baseline_times: dict[str, float],
    candidate_times: dict[str, float],
    weights: dict[str, float],
) -> float:
    """Compute S(E) = prod_i (T_i(E0) / T_i(E))^(w_i) with normalized weights."""
    common = [k for k in weights if k in baseline_times and k in candidate_times]
    if not common:
        raise ValueError("No overlapping workloads between baseline and candidate")

    total_w = sum(weights[k] for k in common)
    if total_w <= 0:
        raise ValueError("Total workload weight must be positive")

    log_sum = 0.0
    for k in common:
        t0 = baseline_times[k]
        te = candidate_times[k]
        if t0 <= 0 or te <= 0:
            raise ValueError(f"Execution times must be positive for workload '{k}'")
        w_norm = weights[k] / total_w
        log_sum += w_norm * math.log(t0 / te)

    return round(math.exp(log_sum), 4)

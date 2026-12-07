"""Paired comparison and accept/reject decision logic against a baseline run."""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any

from optimizer.evaluation.stats import weighted_geometric_speedup
from optimizer.storage.db import ExperimentStore


@dataclass
class PairedComparisonResult:
    baseline_run_id: int
    candidate_run_id: int
    score_s: float
    threshold_used: float
    noise_floor_rel: float | None
    accepted: bool
    decision_reason: str
    per_workload: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _extract_time_samples(row: dict[str, Any]) -> list[float]:
    raw = row.get("raw_samples") or []
    vals: list[float] = []
    for sample in raw:
        if isinstance(sample, dict) and isinstance(sample.get("total_time_s"), (int, float)):
            t = float(sample["total_time_s"])
            if t > 0:
                vals.append(t)
    return vals


def compute_adaptive_threshold(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    z_sigma: float = 2.5,
    min_floor: float = 1.002,
    fallback_threshold: float = 1.01,
) -> tuple[float, float | None]:
    """Compute a statistically grounded speedup threshold from measured sample variance.

    Uses the weighted pooled relative standard error of total_time_s across baseline and
    candidate repetitions: threshold = max(min_floor, 1.0 + z_sigma * combined_rel_se).
    """
    base_map = {r["workload_name"]: r for r in base_rows}
    cand_map = {r["workload_name"]: r for r in cand_rows}

    weighted_var_sum = 0.0
    total_w = 0.0
    measured_any = False

    for name, b in base_map.items():
        if name not in cand_map:
            continue
        c = cand_map[name]
        w = float(b.get("weight", 1.0))
        b_samples = _extract_time_samples(b)
        c_samples = _extract_time_samples(c)

        rel_se_sq = 0.0
        has_var = False
        if len(b_samples) >= 2:
            b_mean = statistics.fmean(b_samples)
            if b_mean > 0:
                b_se = statistics.stdev(b_samples) / math.sqrt(len(b_samples))
                rel_se_sq += (b_se / b_mean) ** 2
                has_var = True
        if len(c_samples) >= 2:
            c_mean = statistics.fmean(c_samples)
            if c_mean > 0:
                c_se = statistics.stdev(c_samples) / math.sqrt(len(c_samples))
                rel_se_sq += (c_se / c_mean) ** 2
                has_var = True

        # Fallback to decode_tps relative stdev if raw total_time_s samples weren't stored
        if not has_var:
            b_tg = b.get("decode_tps_mean")
            b_sd = b.get("decode_tps_stdev")
            if b_tg and b_sd and float(b_tg) > 0:
                rel_se_sq += (float(b_sd) / (float(b_tg) * math.sqrt(3.0))) ** 2
                has_var = True

        if has_var:
            measured_any = True
            weighted_var_sum += (w**2) * rel_se_sq
            total_w += w

    if not measured_any or total_w <= 0:
        return fallback_threshold, None

    combined_rel_se = math.sqrt(weighted_var_sum) / total_w
    threshold = max(min_floor, 1.0 + z_sigma * combined_rel_se)
    return round(threshold, 4), round(combined_rel_se, 5)


def compare_runs(
    store: ExperimentStore,
    baseline_run_id: int,
    candidate_run_id: int,
    correctness_passed: bool,
    min_speedup: float | str | None = "auto",
) -> PairedComparisonResult:
    """Compare candidate benchmark run against baseline using S(E) and acceptance gates.

    Pass `min_speedup="auto"` (or None) for a statistically adaptive threshold derived
    from the measured sample variance, or a fixed float (e.g. 1.01).
    """
    base_rows = store.get_workload_results(baseline_run_id)
    cand_rows = store.get_workload_results(candidate_run_id)
    if not base_rows:
        raise ValueError(f"Baseline run #{baseline_run_id} has no workload results")
    if not cand_rows:
        raise ValueError(f"Candidate run #{candidate_run_id} has no workload results")

    base_map = {r["workload_name"]: r for r in base_rows}
    cand_map = {r["workload_name"]: r for r in cand_rows}

    base_times: dict[str, float] = {}
    cand_times: dict[str, float] = {}
    weights: dict[str, float] = {}
    per_workload: list[dict[str, Any]] = []

    for name, b in base_map.items():
        if name not in cand_map:
            continue
        c = cand_map[name]
        bt = b.get("total_time_s_mean")
        ct = c.get("total_time_s_mean")
        if bt and ct and bt > 0 and ct > 0:
            base_times[name] = float(bt)
            cand_times[name] = float(ct)
            weights[name] = float(b.get("weight", 1.0))

        pp_ratio = (
            round(c["prefill_tps_mean"] / b["prefill_tps_mean"], 4)
            if (b.get("prefill_tps_mean") and c.get("prefill_tps_mean"))
            else None
        )
        tg_ratio = (
            round(c["decode_tps_mean"] / b["decode_tps_mean"], 4)
            if (b.get("decode_tps_mean") and c.get("decode_tps_mean"))
            else None
        )
        time_speedup = round(bt / ct, 4) if (bt and ct and ct > 0) else None
        per_workload.append(
            {
                "workload": name,
                "baseline_pp_tps": b.get("prefill_tps_mean"),
                "candidate_pp_tps": c.get("prefill_tps_mean"),
                "pp_speedup": pp_ratio,
                "baseline_tg_tps": b.get("decode_tps_mean"),
                "candidate_tg_tps": c.get("decode_tps_mean"),
                "tg_speedup": tg_ratio,
                "time_speedup": time_speedup,
            }
        )

    score_s = weighted_geometric_speedup(base_times, cand_times, weights)

    noise_floor: float | None = None
    if min_speedup is None or min_speedup == "auto":
        threshold, noise_floor = compute_adaptive_threshold(base_rows, cand_rows)
        thresh_label = (
            f"adaptive {threshold:.4f} (SE={noise_floor * 100:.3f}%)"
            if noise_floor is not None
            else f"adaptive-fallback {threshold:.4f}"
        )
    else:
        threshold = float(min_speedup)
        thresh_label = f"{threshold:.4f}"

    if not correctness_passed:
        accepted = False
        reason = f"Rejected: correctness validation failed (S(E)={score_s:.4f})."
    elif score_s >= threshold:
        accepted = True
        pct = (score_s - 1.0) * 100.0
        reason = f"Accepted: correctness passed and S(E)={score_s:.4f} (+{pct:.2f}% >= {thresh_label})."
    else:
        accepted = False
        pct = (score_s - 1.0) * 100.0
        reason = f"Rejected: S(E)={score_s:.4f} ({pct:+.2f}%) below acceptance threshold {thresh_label}."

    return PairedComparisonResult(
        baseline_run_id=baseline_run_id,
        candidate_run_id=candidate_run_id,
        score_s=score_s,
        threshold_used=threshold,
        noise_floor_rel=noise_floor,
        accepted=accepted,
        decision_reason=reason,
        per_workload=per_workload,
    )

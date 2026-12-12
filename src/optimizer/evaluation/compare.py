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


def _is_openai_session_row(row: dict[str, Any]) -> bool:
    raw = row.get("raw_samples") or []
    return bool(
        raw
        and isinstance(raw[0], dict)
        and "overall_decode_tps" in raw[0]
        and "overall_prefill_tps" in raw[0]
    )


def _normalized_session_time(
    pp_tokens: float,
    tg_tokens: float,
    pp_tps: float | None,
    tg_tps: float | None,
) -> float | None:
    """Equivalent time to process fixed (pp_tokens, tg_tokens) at measured pure rates."""
    total = 0.0
    if pp_tokens > 0:
        if not pp_tps or pp_tps <= 0:
            return None
        total += pp_tokens / pp_tps
    if tg_tokens > 0:
        if not tg_tps or tg_tps <= 0:
            return None
        total += tg_tokens / tg_tps
    return total if total > 0 else None


def _extract_time_samples(
    row: dict[str, Any],
    ref_pp_tokens: float | None = None,
    ref_tg_tokens: float | None = None,
) -> list[float]:
    raw = row.get("raw_samples") or []
    vals: list[float] = []
    for sample in raw:
        if not isinstance(sample, dict):
            continue
        if (
            ref_pp_tokens is not None
            and ref_tg_tokens is not None
            and "overall_decode_tps" in sample
            and "overall_prefill_tps" in sample
        ):
            t = _normalized_session_time(
                ref_pp_tokens,
                ref_tg_tokens,
                float(sample["overall_prefill_tps"]),
                float(sample["overall_decode_tps"]),
            )
            if t and t > 0:
                vals.append(t)
                continue
        raw_t = sample.get("total_time_s")
        if raw_t is None:
            raw_t = sample.get("wall_s")
        if isinstance(raw_t, (int, float)) and float(raw_t) > 0:
            vals.append(float(raw_t))
    return vals


def compute_adaptive_threshold(
    base_rows: list[dict[str, Any]],
    cand_rows: list[dict[str, Any]],
    z_sigma: float = 2.5,
    min_floor: float = 1.002,
    fallback_threshold: float = 1.01,
) -> tuple[float, float | None]:
    """Compute a statistically grounded speedup threshold from measured sample variance.

    Uses the weighted pooled relative standard error of repetition times (pure
    rate-normalized time for interactive OpenAI sessions, or total_time_s for
    fixed-token benchmarks): threshold = max(min_floor, 1.0 + z_sigma * combined_rel_se).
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
        use_norm = _is_openai_session_row(b) or _is_openai_session_row(c)
        ref_pp = float(b.get("prompt_tokens") or 0) if use_norm else None
        ref_tg = float(b.get("output_tokens") or 0) if use_norm else None
        b_samples = _extract_time_samples(b, ref_pp, ref_tg)
        c_samples = _extract_time_samples(c, ref_pp, ref_tg)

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

        # For interactive multi-turn OpenAI sessions (or when generated/prompt token
        # counts diverge due to normal model trajectory variation), compute S(E)
        # strictly from pure prefill_tps and decode_tps weighted by the baseline's
        # phase mix, eliminating token-count / verbosity bias.
        use_rate_norm = (
            _is_openai_session_row(b)
            or _is_openai_session_row(c)
            or b.get("prompt_tokens") != c.get("prompt_tokens")
            or b.get("output_tokens") != c.get("output_tokens")
        )
        if use_rate_norm:
            b_pp_tok = float(b.get("prompt_tokens") or 0)
            b_tg_tok = float(b.get("output_tokens") or 0)
            b_norm = _normalized_session_time(
                b_pp_tok, b_tg_tok, b.get("prefill_tps_mean"), b.get("decode_tps_mean")
            )
            c_norm = _normalized_session_time(
                b_pp_tok, b_tg_tok, c.get("prefill_tps_mean"), c.get("decode_tps_mean")
            )
            if b_norm and c_norm:
                bt = b_norm
                ct = c_norm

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

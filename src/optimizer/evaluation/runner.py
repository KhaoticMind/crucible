"""Reproducible benchmark & baseline execution runner."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from optimizer.adapters.base import BuildArtifact, EngineAdapter
from optimizer.config import WorkloadSuite
from optimizer.evaluation.stats import summarize
from optimizer.hardware.schema import HardwareProfile
from optimizer.hardware.telemetry import TelemetryMonitor, capture_telemetry
from optimizer.storage.db import ExperimentStore


def run_baseline_suite(
    adapter: EngineAdapter,
    artifact: BuildArtifact,
    model_path: Path,
    suite: WorkloadSuite,
    hardware: HardwareProfile,
    store: ExperimentStore,
    build_id: int | None = None,
    run_kind: str = "baseline",
) -> dict[str, Any]:
    """Execute a full workload suite reproducibly and persist results to SQLite."""
    telemetry_before = capture_telemetry().to_dict()
    run_id = store.create_benchmark_run(
        run_kind=run_kind,
        engine_name=artifact.engine_name,
        build_id=build_id,
        hardware_fingerprint=hardware.fingerprint(),
        suite_name=suite.name,
        model_path=model_path,
        telemetry_before=telemetry_before,
    )

    workload_summaries: list[dict[str, Any]] = []
    try:
        with TelemetryMonitor(interval_s=0.5) as monitor:
            for idx, wl in enumerate(suite.workloads):
                if idx > 0 and suite.cooldown_seconds > 0:
                    time.sleep(suite.cooldown_seconds)

                samples = adapter.benchmark_workload(
                    artifact=artifact,
                    model_path=model_path,
                    workload=wl,
                    hardware=hardware,
                    repetitions=suite.repetitions,
                    warmup_runs=suite.warmup_runs,
                )

                pp_vals = [s.prefill_tps for s in samples if s.prefill_tps is not None]
                tg_vals = [s.decode_tps for s in samples if s.decode_tps is not None]
                tot_vals = [s.total_time_s for s in samples if s.total_time_s is not None]

                pp_stats = summarize(pp_vals) if pp_vals else None
                tg_stats = summarize(tg_vals) if tg_vals else None
                tot_stats = summarize(tot_vals) if tot_vals else None

                store.save_workload_result(
                    run_id=run_id,
                    workload_name=wl.name,
                    weight=wl.weight,
                    prompt_tokens=wl.prompt_tokens,
                    output_tokens=wl.output_tokens,
                    prefill_tps_mean=pp_stats.mean if pp_stats else None,
                    prefill_tps_stdev=pp_stats.stdev if pp_stats else None,
                    decode_tps_mean=tg_stats.mean if tg_stats else None,
                    decode_tps_stdev=tg_stats.stdev if tg_stats else None,
                    total_time_s_mean=tot_stats.mean if tot_stats else None,
                    raw_samples=[s.to_dict() for s in samples],
                )

                workload_summaries.append(
                    {
                        "workload": wl.name,
                        "weight": wl.weight,
                        "prompt_tokens": wl.prompt_tokens,
                        "output_tokens": wl.output_tokens,
                        "prefill_tps": pp_stats.to_dict() if pp_stats else None,
                        "decode_tps": tg_stats.to_dict() if tg_stats else None,
                        "total_time_s": tot_stats.to_dict() if tot_stats else None,
                    }
                )

        # Aggregate weighted averages for quick leaderboard overview
        total_w = sum(w["weight"] for w in workload_summaries) or 1.0
        weighted_decode = sum(
            (w["decode_tps"]["mean"] * w["weight"])
            for w in workload_summaries
            if w["decode_tps"] is not None
        ) / total_w
        weighted_prefill = sum(
            (w["prefill_tps"]["mean"] * w["weight"])
            for w in workload_summaries
            if w["prefill_tps"] is not None
        ) / total_w
        total_weighted_time = sum(
            (w["total_time_s"]["mean"] * w["weight"])
            for w in workload_summaries
            if w["total_time_s"] is not None
        ) / total_w

        summary = {
            "run_id": run_id,
            "suite_name": suite.name,
            "weighted_decode_tps": round(weighted_decode, 2),
            "weighted_prefill_tps": round(weighted_prefill, 2),
            "weighted_total_time_s": round(total_weighted_time, 4),
            "runtime_telemetry": monitor.summary,
            "workloads": workload_summaries,
        }
        telemetry_after = capture_telemetry().to_dict()
        store.finish_benchmark_run(
            run_id=run_id,
            status="completed",
            summary=summary,
            telemetry_after=telemetry_after,
        )
        return summary
    except Exception as exc:
        telemetry_after = capture_telemetry().to_dict()
        store.finish_benchmark_run(
            run_id=run_id,
            status="failed",
            summary={"error": str(exc), "completed_workloads": workload_summaries},
            telemetry_after=telemetry_after,
        )
        raise

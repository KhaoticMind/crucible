"""Isolated multi-turn agentic benchmark runner via localhost llama-server (stdlib only)."""
from __future__ import annotations

import json
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from optimizer.adapters.base import BuildArtifact
from optimizer.config import load_structured_file
from optimizer.evaluation.stats import summarize
from optimizer.hardware.schema import HardwareProfile
from optimizer.hardware.telemetry import TelemetryMonitor, capture_telemetry
from optimizer.storage.db import ExperimentStore


@dataclass
class AgenticScenario:
    name: str
    system_prompt: str
    turns: list[str]
    weight: float = 1.0
    n_predict: int = 96
    reset_between_turns: bool = False


@dataclass
class AgenticSuite:
    name: str
    scenarios: list[AgenticScenario]
    repetitions: int = 3
    warmup_runs: int = 1
    cooldown_seconds: float = 1.0
    ctx_size: int = 8192
    cache_reuse: int = 256

    @classmethod
    def from_file(cls, path: str | Path) -> "AgenticSuite":
        data = load_structured_file(path)
        suite_cfg = data.get("suite", {})
        raw_scenarios = data.get("scenarios", [])
        if not raw_scenarios:
            raise ValueError(f"No [[scenarios]] defined in {path}")
        scenarios = [
            AgenticScenario(
                name=str(s["name"]),
                system_prompt=str(s.get("system_prompt", "")),
                turns=[str(t) for t in s.get("turns", [])],
                weight=float(s.get("weight", 1.0)),
                n_predict=int(s.get("n_predict", 96)),
                reset_between_turns=bool(s.get("reset_between_turns", False)),
            )
            for s in raw_scenarios
        ]
        return cls(
            name=str(suite_cfg.get("name", Path(path).stem)),
            scenarios=scenarios,
            repetitions=int(suite_cfg.get("repetitions", 3)),
            warmup_runs=int(suite_cfg.get("warmup_runs", 1)),
            cooldown_seconds=float(suite_cfg.get("cooldown_seconds", 1.0)),
            ctx_size=int(suite_cfg.get("ctx_size", 8192)),
            cache_reuse=int(suite_cfg.get("cache_reuse", 256)),
        )


def is_agentic_config(path: str | Path) -> bool:
    """Detect whether a workload config file defines an agentic multi-turn suite."""
    data = load_structured_file(path)
    return bool(data.get("scenarios")) or data.get("suite", {}).get("mode") == "agentic"


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _estimate_model_size_gib(model_path: Path) -> float:
    """Estimate total model size in GiB, accounting for split GGUF files (-00001-of-NNNNN)."""
    name = model_path.name
    if "-00001-of-" in name:
        prefix = name.split("-00001-of-")[0]
        total = sum(p.stat().st_size for p in model_path.parent.glob(f"{prefix}-*-of-*.gguf") if p.is_file())
        if total > 0:
            return total / (1024.0**3)
    return model_path.stat().st_size / (1024.0**3) if model_path.exists() else 0.0


def _auto_gpu_layers(backend: str, model_path: Path, hardware: HardwareProfile) -> int | None:
    """Return 0 for CPU, 99 if model fits comfortably in VRAM, or None to let llama-server --fit auto-offload."""
    if backend == "cpu":
        return 0
    primary = hardware.primary_gpu()
    if primary and primary.vram_gib and _estimate_model_size_gib(model_path) > (primary.vram_gib * 0.85):
        return None  # Let llama-server --fit on auto-fit MoE / large models into VRAM + RAM
    return 99


class ManagedLlamaServer:
    """Context manager running an isolated localhost llama-server process."""

    def __init__(
        self,
        server_bin: Path,
        model_path: Path,
        n_gpu_layers: int | None = 99,
        threads: int = 8,
        ctx_size: int = 8192,
        cache_reuse: int = 256,
        extra_server_args: list[str] | None = None,
        startup_timeout_s: float = 180.0,
    ) -> None:
        self.server_bin = Path(server_bin)
        self.model_path = Path(model_path)
        self.n_gpu_layers = n_gpu_layers
        self.threads = threads
        self.ctx_size = ctx_size
        self.cache_reuse = cache_reuse
        self.extra_server_args = list(extra_server_args or [])
        self.startup_timeout_s = startup_timeout_s
        self.port = _find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "ManagedLlamaServer":
        if not self.server_bin.exists():
            raise FileNotFoundError(f"llama-server binary not found: {self.server_bin}")
        cmd = [
            str(self.server_bin),
            "-m",
            str(self.model_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(self.port),
            "-t",
            str(self.threads),
            "-c",
            str(self.ctx_size),
            "--parallel",
            "1",
            "--no-webui",
        ]
        if self.n_gpu_layers is not None:
            cmd.extend(["-ngl", str(self.n_gpu_layers)])
        if self.cache_reuse > 0:
            cmd.extend(["--cache-reuse", str(self.cache_reuse)])
        if self.extra_server_args:
            cmd.extend(self.extra_server_args)

        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
        )
        self._wait_ready()
        return self

    def _wait_ready(self) -> None:
        deadline = time.monotonic() + self.startup_timeout_s
        while time.monotonic() < deadline:
            if self._proc and self._proc.poll() is not None:
                err = (self._proc.stderr.read() if self._proc.stderr else "")[-1200:]
                raise RuntimeError(
                    f"llama-server exited prematurely (code {self._proc.returncode}): {err}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.25)
        self._stop()
        raise TimeoutError(f"llama-server failed to become ready within {self.startup_timeout_s}s")

    def complete(
        self,
        prompt: str,
        n_predict: int = 96,
        cache_prompt: bool = True,
        timeout_s: float = 180.0,
    ) -> dict[str, Any]:
        payload = json.dumps(
            {
                "prompt": prompt,
                "n_predict": n_predict,
                "temperature": 0.0,
                "top_k": 1,
                "seed": 42,
                "cache_prompt": cache_prompt,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/completion",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        wall_s = time.perf_counter() - t0
        body["_wall_time_s"] = wall_s
        return body

    def erase_slot(self, slot_id: int = 0) -> None:
        """Best-effort KV cache reset between repetitions for cold-start isolation."""
        req = urllib.request.Request(
            f"{self.base_url}/slots/{slot_id}?action=erase",
            data=b"",
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0):
                pass
        except (urllib.error.URLError, TimeoutError, OSError):
            # Fallback: send a tiny uncached dummy prompt to overwrite the slot prefix
            try:
                self.complete("Reset.", n_predict=1, cache_prompt=False, timeout_s=30.0)
            except Exception:
                pass

    def _stop(self) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=10.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
        if self._proc.stderr:
            self._proc.stderr.close()
        self._proc = None

    def __exit__(self, *args: Any) -> None:
        self._stop()


def execute_scenario_once(
    server: ManagedLlamaServer,
    scenario: AgenticScenario,
) -> dict[str, Any]:
    """Replay one isolated multi-turn scenario deterministically and return metrics."""
    server.erase_slot(0)
    transcript = scenario.system_prompt.strip()
    total_wall_s = 0.0
    total_prompt_n = 0
    total_cache_n = 0
    total_pred_n = 0
    total_prompt_ms = 0.0
    total_pred_ms = 0.0
    turn_prompt_ms: list[float] = []
    outputs: list[str] = []

    for turn in scenario.turns:
        if scenario.reset_between_turns:
            prompt = f"{scenario.system_prompt.strip()}\n\n{turn}\nAssistant:"
        else:
            transcript = f"{transcript}\n\n{turn}\nAssistant:"
            prompt = transcript

        resp = server.complete(prompt, n_predict=scenario.n_predict, cache_prompt=True)
        content = str(resp.get("content", ""))
        outputs.append(content)
        if not scenario.reset_between_turns:
            transcript = f"{transcript} {content.strip()}"

        wall_s = float(resp.get("_wall_time_s", 0.0))
        timings = resp.get("timings") or {}
        cache_n = int(timings.get("cache_n", resp.get("tokens_cached", 0)) or 0)
        prompt_n = int(timings.get("prompt_n", 0) or 0)
        prompt_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
        pred_n = int(timings.get("predicted_n", resp.get("tokens_predicted", 0)) or 0)
        pred_ms = float(timings.get("predicted_ms", 0.0) or 0.0)

        total_wall_s += wall_s
        total_cache_n += cache_n
        total_prompt_n += prompt_n
        total_prompt_ms += prompt_ms
        total_pred_n += pred_n
        total_pred_ms += pred_ms
        turn_prompt_ms.append(prompt_ms)

    denom_tokens = total_cache_n + total_prompt_n
    cache_hit_ratio = (total_cache_n / denom_tokens) if denom_tokens > 0 else 0.0
    # Effective prefill throughput counts both cached and newly evaluated prompt tokens
    eff_prefill_tps = (denom_tokens / (total_prompt_ms / 1000.0)) if total_prompt_ms > 0 else 0.0
    decode_tps = (total_pred_n / (total_pred_ms / 1000.0)) if total_pred_ms > 0 else 0.0
    ttft_cold_ms = turn_prompt_ms[0] if turn_prompt_ms else 0.0
    ttft_warm_ms = (
        sum(turn_prompt_ms[1:]) / len(turn_prompt_ms[1:])
        if len(turn_prompt_ms) > 1
        else ttft_cold_ms
    )

    return {
        "total_time_s": round(total_wall_s, 4),
        "prefill_tps": round(eff_prefill_tps, 2),
        "decode_tps": round(decode_tps, 2),
        "ttft_cold_ms": round(ttft_cold_ms, 2),
        "ttft_warm_ms": round(ttft_warm_ms, 2),
        "cache_hit_ratio": round(cache_hit_ratio, 4),
        "prompt_tokens_total": denom_tokens,
        "output_tokens_total": total_pred_n,
    }


def run_agentic_suite(
    artifact: BuildArtifact,
    model_path: Path,
    suite: AgenticSuite,
    hardware: HardwareProfile,
    store: ExperimentStore,
    build_id: int | None = None,
    run_kind: str = "baseline",
    extra_server_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run an isolated multi-turn agentic benchmark suite and persist results to SQLite."""
    server_bin = artifact.binaries.get("llama-server")
    if not server_bin or not Path(server_bin).exists():
        raise FileNotFoundError(
            f"llama-server binary not found in build artifact ({server_bin}). "
            "Rebuild engine with `./optimizer build-engine`."
        )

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

    n_gpu_layers = _auto_gpu_layers(artifact.backend, model_path, hardware)
    threads = hardware.cpu.physical_cores or hardware.cpu.logical_cores
    workload_summaries: list[dict[str, Any]] = []

    try:
        with TelemetryMonitor(interval_s=0.5) as monitor:
            with ManagedLlamaServer(
                server_bin=Path(server_bin),
                model_path=model_path,
                n_gpu_layers=n_gpu_layers,
                threads=threads,
                ctx_size=suite.ctx_size,
                cache_reuse=suite.cache_reuse,
                extra_server_args=extra_server_args,
            ) as server:
                for idx, sc in enumerate(suite.scenarios):
                    if idx > 0 and suite.cooldown_seconds > 0:
                        time.sleep(suite.cooldown_seconds)

                    for _ in range(suite.warmup_runs):
                        execute_scenario_once(server, sc)

                    samples: list[dict[str, Any]] = []
                    for _ in range(suite.repetitions):
                        samples.append(execute_scenario_once(server, sc))

                    pp_stats = summarize([s["prefill_tps"] for s in samples])
                    tg_stats = summarize([s["decode_tps"] for s in samples])
                    tot_stats = summarize([s["total_time_s"] for s in samples])
                    cache_mean = round(sum(s["cache_hit_ratio"] for s in samples) / len(samples), 4)
                    ttft_cold = round(sum(s["ttft_cold_ms"] for s in samples) / len(samples), 2)
                    ttft_warm = round(sum(s["ttft_warm_ms"] for s in samples) / len(samples), 2)

                    store.save_workload_result(
                        run_id=run_id,
                        workload_name=sc.name,
                        weight=sc.weight,
                        prompt_tokens=samples[0]["prompt_tokens_total"],
                        output_tokens=samples[0]["output_tokens_total"],
                        prefill_tps_mean=pp_stats.mean,
                        prefill_tps_stdev=pp_stats.stdev,
                        decode_tps_mean=tg_stats.mean,
                        decode_tps_stdev=tg_stats.stdev,
                        total_time_s_mean=tot_stats.mean,
                        raw_samples=samples,
                    )
                    workload_summaries.append(
                        {
                            "workload": sc.name,
                            "weight": sc.weight,
                            "prefill_tps": pp_stats.to_dict(),
                            "decode_tps": tg_stats.to_dict(),
                            "total_time_s": tot_stats.to_dict(),
                            "cache_hit_ratio": cache_mean,
                            "ttft_cold_ms": ttft_cold,
                            "ttft_warm_ms": ttft_warm,
                        }
                    )

        total_w = sum(w["weight"] for w in workload_summaries) or 1.0
        weighted_decode = sum(w["decode_tps"]["mean"] * w["weight"] for w in workload_summaries) / total_w
        weighted_prefill = sum(w["prefill_tps"]["mean"] * w["weight"] for w in workload_summaries) / total_w
        weighted_time = sum(w["total_time_s"]["mean"] * w["weight"] for w in workload_summaries) / total_w
        weighted_cache = sum(w["cache_hit_ratio"] * w["weight"] for w in workload_summaries) / total_w

        summary = {
            "run_id": run_id,
            "suite_name": suite.name,
            "mode": "agentic",
            "weighted_decode_tps": round(weighted_decode, 2),
            "weighted_prefill_tps": round(weighted_prefill, 2),
            "weighted_total_time_s": round(weighted_time, 4),
            "weighted_cache_hit_ratio": round(weighted_cache, 4),
            "runtime_telemetry": monitor.summary,
            "workloads": workload_summaries,
        }
        store.finish_benchmark_run(
            run_id=run_id,
            status="completed",
            summary=summary,
            telemetry_after=capture_telemetry().to_dict(),
        )
        return summary
    except Exception as exc:
        store.finish_benchmark_run(
            run_id=run_id,
            status="failed",
            summary={"error": str(exc), "completed_workloads": workload_summaries},
            telemetry_after=capture_telemetry().to_dict(),
        )
        raise

"""Adapter for vLLM (OpenAI-compatible localhost server benchmarking, stdlib only)."""
from __future__ import annotations

import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from optimizer.adapters.base import (
    BenchmarkSample,
    BuildArtifact,
    EngineCapabilities,
)
from optimizer.adapters.llama_cpp import _git_info
from optimizer.config import WorkloadSpec
from optimizer.hardware.schema import HardwareProfile


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class VllmAdapter:
    """EngineAdapter implementation for vLLM."""

    engine_type = "vllm"

    def capabilities(self) -> EngineCapabilities:
        return EngineCapabilities(
            engine_type=self.engine_type,
            supported_backends=["cuda", "rocm", "cpu"],
            supports_gguf=False,
            supports_bench_json=True,
        )

    def build(
        self,
        engine_name: str,
        repo_path: Path,
        build_dir: Path,
        hardware: HardwareProfile,
        backend: str = "auto",
        extra_cmake_flags: list[str] | None = None,
    ) -> BuildArtifact:
        repo = Path(repo_path).resolve()
        out_dir = Path(build_dir).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        resolved = hardware.recommended_backend() if backend == "auto" else backend.lower()

        vllm_bin = shutil.which("vllm")
        py_bin = shutil.which("python3") or sys.executable
        binaries: dict[str, str] = {"python": str(py_bin)}
        if vllm_bin:
            binaries["vllm"] = str(Path(vllm_bin).resolve())

        git_commit, git_dirty = _git_info(repo) if (repo / ".git").exists() else (None, False)
        return BuildArtifact(
            engine_name=engine_name,
            engine_type=self.engine_type,
            repo_path=repo,
            build_dir=out_dir,
            backend=resolved,
            git_commit=git_commit,
            git_dirty=git_dirty,
            cmake_flags=list(extra_cmake_flags or []),
            binaries=binaries,
        )

    def benchmark_workload(
        self,
        artifact: BuildArtifact,
        model_path: Path,
        workload: WorkloadSpec,
        hardware: HardwareProfile,
        repetitions: int = 3,
        warmup_runs: int = 1,
    ) -> list[BenchmarkSample]:
        port = _find_free_port()
        base_url = f"http://127.0.0.1:{port}"
        vllm_bin = artifact.binaries.get("vllm")
        if vllm_bin and Path(vllm_bin).exists():
            cmd = [vllm_bin, "serve", str(model_path), "--host", "127.0.0.1", "--port", str(port)]
        else:
            py_bin = artifact.binaries.get("python", sys.executable)
            cmd = [
                py_bin,
                "-m",
                "vllm.entrypoints.openai.api_server",
                "--model",
                str(model_path),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
            ]
        cmd.extend(workload.extra_args)

        proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        try:
            deadline = time.monotonic() + 180.0
            ready = False
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    err = (proc.stderr.read() if proc.stderr else "")[-1200:]
                    raise RuntimeError(f"vLLM server exited prematurely (code {proc.returncode}): {err}")
                try:
                    with urllib.request.urlopen(f"{base_url}/health", timeout=2.0) as resp:
                        if resp.status == 200:
                            ready = True
                            break
                except (urllib.error.URLError, TimeoutError, OSError):
                    time.sleep(0.5)
            if not ready:
                raise TimeoutError("vLLM server failed to become ready within 180s")

            # Construct synthetic deterministic prompt of approximate length
            prompt_text = ("benchmark token " * max(1, workload.prompt_tokens // 2)).strip()

            def _call_once() -> BenchmarkSample:
                payload = json.dumps(
                    {
                        "model": str(model_path),
                        "prompt": prompt_text,
                        "max_tokens": workload.output_tokens,
                        "temperature": 0.0,
                        "seed": 42,
                    }
                ).encode("utf-8")
                req = urllib.request.Request(
                    f"{base_url}/v1/completions",
                    data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=180.0) as resp:
                    body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
                elapsed = time.perf_counter() - t0
                usage = body.get("usage") or {}
                comp_tokens = int(usage.get("completion_tokens", workload.output_tokens) or workload.output_tokens)
                prompt_tokens = int(usage.get("prompt_tokens", workload.prompt_tokens) or workload.prompt_tokens)
                decode_tps = (comp_tokens / elapsed) if elapsed > 0 else 0.0
                prefill_tps = (prompt_tokens / elapsed) if elapsed > 0 else 0.0
                return BenchmarkSample(
                    prefill_tps=round(prefill_tps, 4),
                    decode_tps=round(decode_tps, 4),
                    total_time_s=round(elapsed, 6),
                    raw=body,
                )

            for _ in range(warmup_runs):
                _call_once()
            return [_call_once() for _ in range(repetitions)]
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5.0)
            if proc.stderr:
                proc.stderr.close()

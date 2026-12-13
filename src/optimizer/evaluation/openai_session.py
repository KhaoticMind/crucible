"""Multi-engine OpenAI-compatible multi-turn coding-agent benchmark & profiling suite.

Runs a deterministic, interactive multi-turn autonomous coding-agent session against ANY
OpenAI `/v1/chat/completions` server (Strata `serve.server`, `llama-server`, vLLM, etc.)
using an in-memory virtual repository with zero side effects on disk.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

from optimizer.adapters.base import BuildArtifact
from optimizer.adapters.strata import _auto_find_ple_gguf
from optimizer.evaluation.agentic import _auto_gpu_layers
from optimizer.evaluation.stats import summarize
from optimizer.hardware.schema import HardwareProfile
from optimizer.hardware.telemetry import TelemetryMonitor, capture_telemetry
from optimizer.storage.db import ExperimentStore

TOOLS_SCHEMA: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_dir",
            "description": "List all files in the repository.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from the repository with optional line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "start_line": {"type": "integer", "description": "1-based start line"},
                    "end_line": {"type": "integer", "description": "1-based end line"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a substring or regex pattern across repository files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or text pattern"},
                    "path": {"type": "string", "description": "Optional single file path"},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace exact target text with replacement text in a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "target": {"type": "string"},
                    "replacement": {"type": "string"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Run the repository regression test suite (INC-101..INC-105).",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


@dataclass
class OpenAISessionSuite:
    """Configuration for a multi-turn OpenAI-compatible agentic session suite."""

    name: str
    system_prompt: str
    virtual_files: dict[str, str]
    user_script_steps: list[str]
    description: str = ""
    max_turns: int = 18
    max_tokens_per_turn: int = 1024
    target_seconds: float = 240.0
    ctx_size: int = 32768
    temperature: float = 0.0
    repetitions: int = 3
    warmup_runs: int = 0
    cooldown_seconds: float = 1.0
    extra_server_args: list[str] = field(default_factory=list)

    @classmethod
    def from_file(cls, path: str | Path) -> "OpenAISessionSuite":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=str(data.get("name") or Path(path).stem),
            description=str(data.get("description", "")),
            system_prompt=str(data["system_prompt"]),
            virtual_files=dict(data["virtual_files"]),
            user_script_steps=list(data["user_script_steps"]),
            max_turns=int(data.get("max_turns", 18)),
            max_tokens_per_turn=int(data.get("max_tokens_per_turn", 1024)),
            target_seconds=float(data.get("target_seconds", 240.0)),
            ctx_size=int(data.get("ctx_size", 32768)),
            temperature=float(data.get("temperature", 0.0)),
            repetitions=int(data.get("repetitions", 3)),
            warmup_runs=int(data.get("warmup_runs", 0)),
            cooldown_seconds=float(data.get("cooldown_seconds", 1.0)),
            extra_server_args=list(data.get("extra_server_args", [])),
        )


def is_openai_session_config(path: str | Path) -> bool:
    """Return True if a suite config file is an OpenAI multi-turn session JSON."""
    p = Path(path)
    if p.suffix.lower() != ".json" or not p.exists():
        return False
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return isinstance(data, dict) and "virtual_files" in data and "user_script_steps" in data
    except (OSError, json.JSONDecodeError):
        return False


class VirtualRepo:
    """In-memory virtual repository with deterministic tool execution and bug checks."""

    def __init__(self, files: dict[str, str]) -> None:
        self.files: dict[str, str] = dict(files)
        self.edits_applied = 0

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> str:
        if name == "list_dir":
            return "\n".join(sorted(self.files.keys()))

        if name == "read_file":
            path = str(arguments.get("path", "")).lstrip("./")
            if path not in self.files:
                return f"ERROR: File not found: {path}. Available: {', '.join(sorted(self.files.keys()))}"
            lines = self.files[path].splitlines()
            start = max(1, int(arguments.get("start_line") or 1))
            end = min(len(lines), int(arguments.get("end_line") or len(lines)))
            numbered = [f"{i}: {lines[i - 1]}" for i in range(start, end + 1)]
            return f"=== {path} (lines {start}-{end} of {len(lines)}) ===\n" + "\n".join(numbered)

        if name == "grep_search":
            pattern = str(arguments.get("pattern", ""))
            target_path = str(arguments.get("path", "")).lstrip("./")
            try:
                rx = re.compile(pattern, re.IGNORECASE)
            except re.error:
                rx = re.compile(re.escape(pattern), re.IGNORECASE)
            hits: list[str] = []
            for p, content in sorted(self.files.items()):
                if target_path and p != target_path:
                    continue
                for idx, line in enumerate(content.splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{p}:{idx}: {line}")
            return "\n".join(hits[:60]) if hits else f"No matches for pattern '{pattern}'."

        if name == "edit_file":
            path = str(arguments.get("path", "")).lstrip("./")
            target = str(arguments.get("target", ""))
            replacement = str(arguments.get("replacement", ""))
            if path not in self.files:
                return f"ERROR: File not found: {path}"
            if not target or target not in self.files[path]:
                return f"ERROR: Target text not found in {path}. Re-read the file carefully."
            self.files[path] = self.files[path].replace(target, replacement, 1)
            self.edits_applied += 1
            return f"OK: Updated {path} (total edits applied: {self.edits_applied})."

        if name == "run_tests":
            return self._evaluate_tests()

        return f"ERROR: Unknown tool '{name}'"

    def _evaluate_tests(self) -> str:
        results: list[str] = []
        passed = 0

        lru = self.files.get("src/cache/lru_ttl.py", "")
        get_body = lru.split("def get(")[1].split("def purge_expired(")[0] if "def get(" in lru else ""
        if "with self._lock:" in get_body:
            results.append("PASS test_lru_concurrent_get (INC-101)")
            passed += 1
        else:
            results.append(
                "FAIL test_lru_concurrent_get (INC-101): RuntimeError: OrderedDict mutated during iteration "
                "in src/cache/lru_ttl.py:LRUCache.get (missing self._lock)."
            )

        rb = self.files.get("src/io/ring_buffer.py", "")
        if "self._head = (self._head + 1)" in rb and "self._buf[self._head] = None" in rb:
            results.append("PASS test_ring_buffer_overwrite_and_gc (INC-102)")
            passed += 1
        else:
            results.append(
                "FAIL test_ring_buffer_overwrite_and_gc (INC-102): AssertionError: expected [3, 4, 5] after "
                "overwrite wrap-around and cleared slot reference in src/io/ring_buffer.py."
            )

        sched = self.files.get("src/scheduler/batch_queue.py", "")
        if "<= self.max_batch_tokens" in sched and "-r.prompt_tokens" not in sched:
            results.append("PASS test_scheduler_exact_budget_and_fairness (INC-103)")
            passed += 1
        else:
            results.append(
                "FAIL test_scheduler_exact_budget_and_fairness (INC-103): short request starved or exact "
                "max_batch_tokens request dropped in src/scheduler/batch_queue.py."
            )

        rl = self.files.get("src/net/rate_limiter.py", "")
        if "time.monotonic()" in rl and "min(self.capacity" in rl:
            results.append("PASS test_rate_limiter_monotonic_and_cap (INC-104)")
            passed += 1
        else:
            results.append(
                "FAIL test_rate_limiter_monotonic_and_cap (INC-104): tokens exceeded capacity or non-monotonic "
                "time.time() used in src/net/rate_limiter.py."
            )

        tel = self.files.get("src/metrics/telemetry.py", "")
        if "sorted(" in tel and ("not self._samples" in tel.split("def percentile(")[-1]):
            results.append("PASS test_latency_percentile_empty_and_unsorted (INC-105)")
            passed += 1
        else:
            results.append(
                "FAIL test_latency_percentile_empty_and_unsorted (INC-105): IndexError on empty tracker or "
                "wrong P95 on unsorted samples in src/metrics/telemetry.py."
            )

        return f"=== Test Suite Result: {passed}/5 passed ===\n" + "\n".join(results)


def call_chat_completion_stream(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int,
    temperature: float,
    api_key: str | None = None,
    timeout: float = 300.0,
) -> dict[str, Any]:
    """Stream `/v1/chat/completions` via SSE and measure exact TTFT & decode throughput."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    t0 = time.perf_counter()
    first_token_t: float | None = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls_acc: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    chunk_count = 0

    try:
        resp_ctx = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as exc:
        body = ""
        try:
            body = exc.read().decode("utf-8", errors="replace")[:500]
        except Exception:
            pass
        raise RuntimeError(f"OpenAI HTTP {exc.code} at {url}: {body or exc.reason}") from exc

    with resp_ctx as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            try:
                obj = json.loads(data_str)
            except json.JSONDecodeError:
                continue

            if isinstance(obj.get("usage"), dict) and obj["usage"]:
                usage = obj["usage"]

            choices = obj.get("choices") or []
            if not choices:
                continue
            delta = choices[0].get("delta") or {}

            rc = delta.get("reasoning_content") or delta.get("reasoning")
            if rc:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                reasoning_parts.append(str(rc))
                chunk_count += 1

            c = delta.get("content")
            if c:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                content_parts.append(str(c))
                chunk_count += 1

            for tc in delta.get("tool_calls") or []:
                if first_token_t is None:
                    first_token_t = time.perf_counter()
                idx = int(tc.get("index", 0))
                slot = tool_calls_acc.setdefault(
                    idx,
                    {
                        "id": tc.get("id") or f"call_{idx}",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                if tc.get("id"):
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
                chunk_count += 1

    t_end = time.perf_counter()
    ttft_s = (first_token_t - t0) if first_token_t is not None else (t_end - t0)
    decode_s = max(1e-6, t_end - (first_token_t or t0))

    comp_tokens = int(usage.get("completion_tokens") or chunk_count or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    cached_tokens = int(
        (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        or usage.get("cached_tokens")
        or 0
    )
    decode_tps = (max(0, comp_tokens - 1) / decode_s) if comp_tokens > 1 else (comp_tokens / decode_s)

    tool_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc)]
    return {
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
        "tool_calls": tool_calls,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "completion_tokens": comp_tokens,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "decode_s": round(decode_s, 3),
        "total_s": round(t_end - t0, 3),
        "decode_tps": round(decode_tps, 2),
    }


def execute_openai_session(
    base_url: str,
    model: str,
    suite: OpenAISessionSuite,
    api_key: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Execute a complete multi-turn coding-agent session against an OpenAI server."""
    repo = VirtualRepo(suite.virtual_files)
    steps = list(suite.user_script_steps)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": suite.system_prompt},
        {"role": "user", "content": steps[0]},
    ]
    step_idx = 1

    t_session = time.perf_counter()
    turns_log: list[dict[str, Any]] = []

    for turn in range(1, suite.max_turns + 1):
        elapsed = time.perf_counter() - t_session
        if turn > 1 and suite.target_seconds > 0 and elapsed >= suite.target_seconds:
            break

        res = call_chat_completion_stream(
            base_url=base_url,
            model=model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            max_tokens=suite.max_tokens_per_turn,
            temperature=suite.temperature,
            api_key=api_key,
        )

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": res["content"] or ""}
        had_thinking = bool(res["reasoning"].strip() or "<think>" in res["content"])
        tool_names: list[str] = []
        valid_tool_json = True

        done_script = False
        if res["tool_calls"]:
            sanitized_tool_calls: list[dict[str, Any]] = []
            tool_messages: list[dict[str, Any]] = []
            for tc in res["tool_calls"]:
                fn_name = tc["function"]["name"]
                tool_names.append(fn_name)
                raw_args = tc["function"].get("arguments") or "{}"
                args_valid = True
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    if not isinstance(parsed_args, dict):
                        parsed_args = {}
                        args_valid = False
                except json.JSONDecodeError:
                    parsed_args = {}
                    args_valid = False
                if not args_valid:
                    valid_tool_json = False
                # Always serialize valid JSON arguments in assistant history so strict
                # OpenAI/Jinja servers (e.g. llama-server) do not HTTP-500 on truncated calls.
                sanitized_tc = {
                    "id": tc["id"],
                    "type": tc.get("type", "function"),
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(parsed_args) if not args_valid else (
                            raw_args if isinstance(raw_args, str) else json.dumps(parsed_args)
                        ),
                    },
                }
                sanitized_tool_calls.append(sanitized_tc)
                if args_valid:
                    tool_out = repo.execute_tool(fn_name, parsed_args)
                else:
                    tool_out = "ERROR: malformed or truncated JSON arguments; retry with valid JSON."
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
            assistant_msg["tool_calls"] = sanitized_tool_calls
            messages.append(assistant_msg)
            messages.extend(tool_messages)
        else:
            messages.append(assistant_msg)
            if step_idx < len(steps):
                messages.append({"role": "user", "content": steps[step_idx]})
                step_idx += 1
            else:
                done_script = True

        entry = {
            "turn": turn,
            "prompt_tokens": res["prompt_tokens"],
            "cached_tokens": res["cached_tokens"],
            "completion_tokens": res["completion_tokens"],
            "ttft_ms": res["ttft_ms"],
            "decode_tps": res["decode_tps"],
            "total_s": res["total_s"],
            "had_thinking": had_thinking,
            "tool_calls": tool_names,
            "valid_tool_json": valid_tool_json,
        }
        turns_log.append(entry)
        if verbose:
            print(
                f"  Turn {turn:2d} | pp={res['prompt_tokens']:5d} (cached={res['cached_tokens']:5d}) "
                f"| gen={res['completion_tokens']:4d} | ttft={res['ttft_ms']:6.0f}ms "
                f"| tg={res['decode_tps']:5.2f} t/s | think={int(had_thinking)} "
                f"| tools={','.join(tool_names) or ('done' if done_script else 'next_step')}",
                flush=True,
            )
        if done_script:
            break

    wall_s = time.perf_counter() - t_session
    total_gen = sum(t["completion_tokens"] for t in turns_log)
    total_pp = sum(t["prompt_tokens"] for t in turns_log)
    total_cached = sum(t["cached_tokens"] for t in turns_log)
    total_new_pp = max(0, total_pp - total_cached)
    total_ttft_s = sum(t["ttft_ms"] / 1000.0 for t in turns_log)
    total_dec_s = sum(max(0.0, t["total_s"] - t["ttft_ms"] / 1000.0) for t in turns_log)
    final_tests = repo.execute_tool("run_tests", {})

    overall_decode_tps = round(total_gen / max(1e-6, total_dec_s), 2)
    overall_prefill_tps = round(total_new_pp / max(1e-6, total_ttft_s), 2) if total_new_pp > 0 else 0.0
    cache_hit_ratio = round(total_cached / max(1, total_pp), 4)

    return {
        "base_url": base_url,
        "model": model,
        "script": suite.name,
        "wall_s": round(wall_s, 2),
        "turns": len(turns_log),
        "max_prompt_tokens": max((t["prompt_tokens"] for t in turns_log), default=0),
        "total_prompt_tokens": total_pp,
        "total_cached_tokens": total_cached,
        "total_new_prompt_tokens": total_new_pp,
        "total_completion_tokens": total_gen,
        "cache_hit_ratio": cache_hit_ratio,
        "overall_prefill_tps": overall_prefill_tps,
        "overall_decode_tps": overall_decode_tps,
        "mean_ttft_ms": round((total_ttft_s * 1000.0) / max(1, len(turns_log)), 1),
        "total_tool_calls": sum(len(t["tool_calls"]) for t in turns_log),
        "edits_applied": repo.edits_applied,
        "final_test_status": final_tests.splitlines()[0],
        "turn_details": turns_log,
    }


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _find_strata_python(repo_path: Path) -> str:
    """Locate a Python interpreter capable of running Strata's terminal/serve/server.py."""
    candidates = [
        repo_path / ".venv" / "bin" / "python3",
        Path.home() / ".local" / "share" / "strata" / "terminal" / "current" / "python" / "bin" / "python3",
        Path(sys.executable),
    ]
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return shutil.which("python3") or sys.executable


def _find_strata_tokenizer(model_path: Path) -> Path | None:
    """Locate Strata tokenizer directory (containing vocab.json) beside model_path."""
    for cand in (model_path.parent / "tokenizer", model_path.parent / "tokenizer" / "tokenizer"):
        if (cand / "vocab.json").exists():
            return cand
    return None


def build_openai_server_command(
    artifact: BuildArtifact,
    model_path: Path,
    hardware: HardwareProfile,
    port: int,
    ctx_size: int = 32768,
    extra_server_args: list[str] | None = None,
    temp_dir: Path | None = None,
) -> tuple[list[str], dict[str, str], str]:
    """Build (cmd, env, model_name) to launch a local OpenAI-compatible server for any supported engine."""
    extra = list(extra_server_args or [])
    env = os.environ.copy()
    if hardware.toolchain.cuda_home:
        cuda_lib = str(Path(hardware.toolchain.cuda_home) / "lib64")
        cuda_bin = str(Path(hardware.toolchain.cuda_home) / "bin")
        env["LD_LIBRARY_PATH"] = cuda_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
        env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")

    if artifact.engine_type == "strata":
        strata_bin = artifact.binaries.get("strata-q4-lite") or artifact.binaries.get("strata")
        if not strata_bin or not Path(strata_bin).exists():
            raise FileNotFoundError(f"Strata binary not found in artifact: {artifact.binaries}")
        tok_dir = _find_strata_tokenizer(model_path)
        if not tok_dir:
            raise FileNotFoundError(
                f"Strata tokenizer (vocab.json) not found beside {model_path}. "
                "Extract it with strata_tokenizer.py into <model_dir>/tokenizer."
            )
        engine_args = ["--model", str(model_path)]
        ple = _auto_find_ple_gguf(model_path)
        if ple is not None:
            engine_args.extend(["--ple-gguf", str(ple)])
        if "--max-context" not in extra and "--max-ctx" not in extra:
            engine_args.extend(["--max-context", str(ctx_size)])
        if "--usage-profile" not in extra:
            engine_args.extend(["--usage-profile", "off"])
        engine_args.extend(extra)

        model_name = model_path.stem.lower()
        cfg_obj = {
            "exe": strata_bin,
            "args": engine_args,
            "cwd": str(Path.cwd()),
            "tokenizer": str(tok_dir),
            "model_name": model_name,
            "env": {"LD_LIBRARY_PATH": env.get("LD_LIBRARY_PATH", "")},
        }
        cfg_dir = temp_dir or Path(tempfile.gettempdir())
        cfg_file = cfg_dir / f"strata_openai_{port}.json"
        cfg_file.write_text(json.dumps(cfg_obj, indent=2), encoding="utf-8")

        terminal_dir = artifact.repo_path / "terminal"
        env["PYTHONPATH"] = str(terminal_dir) + os.pathsep + env.get("PYTHONPATH", "")
        py_bin = _find_strata_python(artifact.repo_path)
        cmd = [
            py_bin,
            "-m",
            "serve.server",
            "--engine",
            "strata",
            "--config",
            str(cfg_file),
            "--port",
            str(port),
            "--no-api-key",
        ]
        return cmd, env, model_name

    # Default: llama_cpp / ik_llama_cpp via llama-server
    server_bin = artifact.binaries.get("llama-server")
    if not server_bin or not Path(server_bin).exists():
        raise FileNotFoundError(f"OpenAI server binary not found for '{artifact.engine_type}': {artifact.binaries}")
    ngl = _auto_gpu_layers(artifact.backend, model_path, hardware)
    threads = str(hardware.cpu.physical_cores or hardware.cpu.logical_cores)
    cmd = [
        server_bin,
        "-m",
        str(model_path),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-c",
        str(ctx_size),
        "-t",
        threads,
        "--jinja",
    ]
    if ngl is not None:
        cmd.extend(["-ngl", str(ngl)])
    cmd.extend(extra)
    return cmd, env, model_path.stem


def _wait_server_ready(
    port: int,
    proc: subprocess.Popen[str],
    timeout_s: float = 120.0,
    stderr_path: Path | None = None,
) -> None:
    deadline = time.perf_counter() + timeout_s
    url = f"http://127.0.0.1:{port}/health"
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            out_err = ""
            if stderr_path and stderr_path.exists():
                out_err = stderr_path.read_text(encoding="utf-8", errors="replace")[-1500:]
            elif proc.stderr:
                out_err = proc.stderr.read()[-1500:]
            raise RuntimeError(f"OpenAI server exited prematurely (code {proc.returncode}):\n{out_err}")
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            pass
        time.sleep(0.5)
    raise TimeoutError(f"OpenAI server on port {port} did not become ready within {timeout_s}s")


@contextmanager
def managed_openai_server(
    artifact: BuildArtifact,
    model_path: Path,
    hardware: HardwareProfile,
    ctx_size: int = 32768,
    extra_server_args: list[str] | None = None,
    cmd_prefix: list[str] | None = None,
    startup_log_path: Path | None = None,
) -> Iterator[tuple[str, str]]:
    """Context manager that starts and cleanly stops a local OpenAI-compatible server."""
    port = _find_free_port()
    with tempfile.TemporaryDirectory(prefix="opt_openai_srv_") as tmp:
        tmp_path = Path(tmp)
        cmd, env, model_name = build_openai_server_command(
            artifact=artifact,
            model_path=model_path,
            hardware=hardware,
            port=port,
            ctx_size=ctx_size,
            extra_server_args=extra_server_args,
            temp_dir=tmp_path,
        )
        full_cmd = [*(cmd_prefix or []), *cmd]
        stderr_path = tmp_path / "server.err"
        # Use a temp file instead of PIPE so long multi-turn runs under profilers
        # (e.g. nsys + llama-server) never block on a full 64 KiB OS pipe buffer.
        with stderr_path.open("w", encoding="utf-8", errors="replace") as err_fh:
            proc = subprocess.Popen(
                full_cmd,
                stdout=subprocess.DEVNULL,
                stderr=err_fh,
                text=True,
                env=env,
            )
            try:
                _wait_server_ready(port, proc, timeout_s=150.0, stderr_path=stderr_path)
                if startup_log_path is not None and stderr_path.exists():
                    try:
                        startup_log_path.parent.mkdir(parents=True, exist_ok=True)
                        err_fh.flush()
                        shutil.copy2(stderr_path, startup_log_path)
                    except OSError:
                        pass
                yield f"http://127.0.0.1:{port}/v1", model_name
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    # Profilers like nsys need time after SIGTERM to flush & compress .nsys-rep
                    wait_s = 120.0 if cmd_prefix else 15.0
                    try:
                        proc.wait(timeout=wait_s)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait(timeout=5.0)


def run_openai_session_suite(
    artifact: BuildArtifact,
    model_path: Path,
    suite: OpenAISessionSuite,
    hardware: HardwareProfile,
    store: ExperimentStore,
    build_id: int | None = None,
    run_kind: str = "baseline",
    extra_server_args: list[str] | None = None,
    base_url_override: str | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    """Run an OpenAI multi-turn coding-agent suite reproducibly and persist to SQLite."""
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

    merged_extra = [*suite.extra_server_args, *(extra_server_args or [])]
    reps = max(1, int(suite.repetitions))
    rep_results: list[dict[str, Any]] = []
    startup_log_saved: Path | None = None
    try:
        with TelemetryMonitor(interval_s=0.5) as monitor:
            for rep_idx in range(1, reps + 1):
                if rep_idx > 1 and suite.cooldown_seconds > 0:
                    time.sleep(suite.cooldown_seconds)
                if reps > 1:
                    print(f"--- Repetition {rep_idx}/{reps} ({suite.name}) ---", flush=True)
                if base_url_override:
                    sess = execute_openai_session(
                        base_url=base_url_override,
                        model=model_override or model_path.stem,
                        suite=suite,
                    )
                else:
                    rep_startup_log = (
                        store.db_path.parent / "logs" / f"run_{run_id}_startup.log"
                        if rep_idx == 1
                        else None
                    )
                    with managed_openai_server(
                        artifact=artifact,
                        model_path=model_path,
                        hardware=hardware,
                        ctx_size=suite.ctx_size,
                        extra_server_args=merged_extra,
                        startup_log_path=rep_startup_log,
                    ) as (base_url, model_name):
                        if rep_startup_log and rep_startup_log.exists():
                            startup_log_saved = rep_startup_log
                        sess = execute_openai_session(
                            base_url=base_url,
                            model=model_override or model_name,
                            suite=suite,
                        )
                rep_results.append(sess)

        pp_stats = summarize([float(r["overall_prefill_tps"]) for r in rep_results])
        tg_stats = summarize([float(r["overall_decode_tps"]) for r in rep_results])
        tot_stats = summarize([float(r["wall_s"]) for r in rep_results])
        ttft_mean = round(sum(float(r["mean_ttft_ms"]) for r in rep_results) / len(rep_results), 1)
        cache_mean = round(sum(float(r["cache_hit_ratio"]) for r in rep_results) / len(rep_results), 4)
        last_res = rep_results[-1]

        store.save_workload_result(
            run_id=run_id,
            workload_name=suite.name,
            weight=1.0,
            prompt_tokens=int(last_res["total_new_prompt_tokens"]),
            output_tokens=int(last_res["total_completion_tokens"]),
            prefill_tps_mean=pp_stats.mean,
            prefill_tps_stdev=pp_stats.stdev,
            decode_tps_mean=tg_stats.mean,
            decode_tps_stdev=tg_stats.stdev,
            total_time_s_mean=tot_stats.mean,
            raw_samples=rep_results,
        )

        summary = {
            "run_id": run_id,
            "suite_name": suite.name,
            "mode": "openai_session",
            "repetitions": reps,
            "weighted_decode_tps": round(tg_stats.mean, 2),
            "weighted_prefill_tps": round(pp_stats.mean, 2),
            "weighted_total_time_s": round(tot_stats.mean, 3),
            "mean_ttft_ms": ttft_mean,
            "cache_hit_ratio": cache_mean,
            "turns": last_res["turns"],
            "max_prompt_tokens": max(int(r["max_prompt_tokens"]) for r in rep_results),
            "total_completion_tokens": last_res["total_completion_tokens"],
            "total_tool_calls": last_res["total_tool_calls"],
            "final_test_status": last_res["final_test_status"],
            "runtime_telemetry": monitor.summary,
            **(
                {"startup_log_path": str(startup_log_saved)}
                if startup_log_saved is not None
                else {}
            ),
            "workloads": [
                {
                    "workload": suite.name,
                    "weight": 1.0,
                    "prompt_tokens": last_res["total_new_prompt_tokens"],
                    "output_tokens": last_res["total_completion_tokens"],
                    "prefill_tps": pp_stats.to_dict(),
                    "decode_tps": tg_stats.to_dict(),
                    "total_time_s": tot_stats.to_dict(),
                }
            ],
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
            summary={"error": str(exc)},
            telemetry_after=telemetry_after,
        )
        raise

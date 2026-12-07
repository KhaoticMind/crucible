#!/usr/bin/env python3
"""Generic OpenAI-compatible multi-turn autonomous coding-agent benchmark & profiler driver.

Works identically against ANY OpenAI `/v1/chat/completions` server:
- Strata (`serve.server --engine strata`)
- llama.cpp (`llama-server`)
- vLLM, ik_llama.cpp, etc.

Zero external dependencies (Python 3.11+ stdlib only).
Uses an in-memory virtual repository so tool calls (`list_dir`, `read_file`, `grep_search`,
`edit_file`, `run_tests`) execute realistically with ZERO side effects on disk.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

TOOLS_SCHEMA = [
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


class VirtualRepo:
    """In-memory virtual repository with deterministic tool execution and real bug checks."""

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

        # INC-101: LRUCache.get uses self._lock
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

        # INC-102: RingBuffer advances _head on overwrite and clears slot on pop
        rb = self.files.get("src/io/ring_buffer.py", "")
        if "self._head = (self._head + 1)" in rb and "self._buf[self._head] = None" in rb:
            results.append("PASS test_ring_buffer_overwrite_and_gc (INC-102)")
            passed += 1
        else:
            results.append(
                "FAIL test_ring_buffer_overwrite_and_gc (INC-102): AssertionError: expected [3, 4, 5] after "
                "overwrite wrap-around and cleared slot reference in src/io/ring_buffer.py."
            )

        # INC-103: BatchScheduler fairness + <= budget
        sched = self.files.get("src/scheduler/batch_queue.py", "")
        if "<= self.max_batch_tokens" in sched and "-r.prompt_tokens" not in sched:
            results.append("PASS test_scheduler_exact_budget_and_fairness (INC-103)")
            passed += 1
        else:
            results.append(
                "FAIL test_scheduler_exact_budget_and_fairness (INC-103): short request starved or exact "
                "max_batch_tokens request dropped in src/scheduler/batch_queue.py."
            )

        # INC-104: TokenBucket monotonic + min(capacity, ...)
        rl = self.files.get("src/net/rate_limiter.py", "")
        if "time.monotonic()" in rl and "min(self.capacity" in rl:
            results.append("PASS test_rate_limiter_monotonic_and_cap (INC-104)")
            passed += 1
        else:
            results.append(
                "FAIL test_rate_limiter_monotonic_and_cap (INC-104): tokens exceeded capacity or non-monotonic "
                "time.time() used in src/net/rate_limiter.py."
            )

        # INC-105: LatencyTracker empty check + sorted
        tel = self.files.get("src/metrics/telemetry.py", "")
        if "sorted(" in tel and ("not self._samples" in tel.split("def percentile(")[-1]):
            results.append("PASS test_latency_percentile_empty_and_unsorted (INC-105)")
            passed += 1
        else:
            results.append(
                "FAIL test_latency_percentile_empty_and_unsorted (INC-105): IndexError on empty tracker or "
                "wrong P95 on unsorted samples in src/metrics/telemetry.py."
            )

        header = f"=== Test Suite Result: {passed}/5 passed ==="
        return header + "\n" + "\n".join(results)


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
    """Stream a `/v1/chat/completions` request via SSE and measure exact TTFT & decode speed."""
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

    with urllib.request.urlopen(req, timeout=timeout) as resp:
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
                    {"id": tc.get("id") or f"call_{idx}", "type": "function", "function": {"name": "", "arguments": ""}},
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


def main() -> int:
    ap = argparse.ArgumentParser(description="Generic OpenAI multi-turn coding-agent benchmark.")
    ap.add_argument("--base-url", required=True, help="OpenAI API base URL (e.g. http://127.0.0.1:8095/v1)")
    ap.add_argument("--model", required=True, help="Model name for /v1/chat/completions")
    ap.add_argument("--script", default="configs/agentic_long_session.json", help="Path to session JSON script")
    ap.add_argument("--max-turns", type=int, default=20, help="Maximum assistant turns")
    ap.add_argument("--max-tokens", type=int, default=1024, help="Max tokens per assistant turn")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--target-seconds", type=float, default=300.0, help="Stop after this wall-clock duration")
    ap.add_argument("--api-key", default="")
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    cfg = json.loads(Path(args.script).read_text(encoding="utf-8"))
    repo = VirtualRepo(cfg["virtual_files"])
    steps: list[str] = list(cfg["user_script_steps"])
    step_idx = 0

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": cfg["system_prompt"]},
        {"role": "user", "content": steps[0]},
    ]
    step_idx = 1

    t_session = time.perf_counter()
    turns_log: list[dict[str, Any]] = []

    print(
        f"Starting generic OpenAI agentic session: url={args.base_url} model={args.model} "
        f"max_turns={args.max_turns} target_s={args.target_seconds:.0f}s",
        flush=True,
    )

    for turn in range(1, args.max_turns + 1):
        elapsed = time.perf_counter() - t_session
        if turn > 1 and elapsed >= args.target_seconds:
            print(f"Reached target duration ({elapsed:.1f}s >= {args.target_seconds:.0f}s). Stopping.", flush=True)
            break

        res = call_chat_completion_stream(
            base_url=args.base_url,
            model=args.model,
            messages=messages,
            tools=TOOLS_SCHEMA,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            api_key=args.api_key or None,
        )

        assistant_msg: dict[str, Any] = {"role": "assistant", "content": res["content"] or ""}
        if res["tool_calls"]:
            assistant_msg["tool_calls"] = res["tool_calls"]
        messages.append(assistant_msg)

        had_thinking = bool(res["reasoning"].strip() or "<think>" in res["content"])
        tool_names: list[str] = []
        valid_tool_json = True

        if res["tool_calls"]:
            for tc in res["tool_calls"]:
                fn_name = tc["function"]["name"]
                tool_names.append(fn_name)
                raw_args = tc["function"].get("arguments") or "{}"
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                except json.JSONDecodeError:
                    parsed_args = {}
                    valid_tool_json = False
                tool_out = repo.execute_tool(fn_name, parsed_args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn_name,
                        "content": tool_out,
                    }
                )
        else:
            if step_idx < len(steps):
                messages.append({"role": "user", "content": steps[step_idx]})
                step_idx += 1
            else:
                # Session script completed!
                turns_log.append(
                    {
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
                )
                print(
                    f"Turn {turn:2d} | pp={res['prompt_tokens']:5d} (cached={res['cached_tokens']:5d}) "
                    f"| gen={res['completion_tokens']:4d} | ttft={res['ttft_ms']:6.0f}ms "
                    f"| tg={res['decode_tps']:5.2f} t/s | think={int(had_thinking)} | tools=done",
                    flush=True,
                )
                break

        turns_log.append(
            {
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
        )
        print(
            f"Turn {turn:2d} | pp={res['prompt_tokens']:5d} (cached={res['cached_tokens']:5d}) "
            f"| gen={res['completion_tokens']:4d} | ttft={res['ttft_ms']:6.0f}ms "
            f"| tg={res['decode_tps']:5.2f} t/s | think={int(had_thinking)} "
            f"| tools={','.join(tool_names) or 'next_step'}",
            flush=True,
        )

    wall_s = time.perf_counter() - t_session
    total_gen = sum(t["completion_tokens"] for t in turns_log)
    total_ttft_ms = sum(t["ttft_ms"] for t in turns_log)
    total_dec_s = sum(max(0.0, t["total_s"] - t["ttft_ms"] / 1000.0) for t in turns_log)
    final_tests = repo.execute_tool("run_tests", {})

    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "script": cfg["name"],
        "wall_s": round(wall_s, 2),
        "turns": len(turns_log),
        "max_prompt_tokens": max((t["prompt_tokens"] for t in turns_log), default=0),
        "total_completion_tokens": total_gen,
        "overall_decode_tps": round(total_gen / max(1e-6, total_dec_s), 2),
        "mean_ttft_ms": round(total_ttft_ms / max(1, len(turns_log)), 1),
        "total_tool_calls": sum(len(t["tool_calls"]) for t in turns_log),
        "edits_applied": repo.edits_applied,
        "final_test_status": final_tests.splitlines()[0],
        "turn_details": turns_log,
    }
    print("\n=== Generic OpenAI Agentic Session Summary ===", flush=True)
    print(
        f"Wall: {summary['wall_s']}s | Turns: {summary['turns']} | Max ctx: {summary['max_prompt_tokens']} tok "
        f"| Generated: {total_gen} tok | Decode: {summary['overall_decode_tps']} tok/s "
        f"| Mean TTFT: {summary['mean_ttft_ms']} ms | Tools: {summary['total_tool_calls']} "
        f"| {summary['final_test_status']}",
        flush=True,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Multi-turn long-context agentic session benchmark & profiler driver for strata-q4-lite --serve.

Simulates an autonomous coding agent session (~5 minutes, 16 turns, 4K -> ~30K context):
- Turn 1: 4096-token system+tools+repo prompt -> generates 640 tokens (thinking + tool call)
- Turns 2..16: extends exact resident token history (KV + GDN prefix reuse via RESUME) with
  1024-token tool-output deltas -> generates 640 tokens per turn.
Reports per-turn reuse, prefill_tps, decode_tps, TTFT, and h2d_mb_per_tok.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

_RESUME_RE = re.compile(r"^RESUME\s+(\d+)")
_STAT_RE = re.compile(
    r"^STAT\s+.*h2d_mb_per_tok=([0-9.]+).*decode_tps=([0-9.]+).*prefill_tps=([0-9.]+)"
)
_DONE_RE = re.compile(
    r"^DONE\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)\s+(\S+)\s+\d+\s+\d+\s+(\d+)"
)


def _make_tokens(n: int, seed: int) -> list[int]:
    # Safe non-special token IDs (avoid low control tokens and EOS 248044/248046)
    return [100 + ((i * 73 + seed * 197) % 12000) for i in range(n)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", required=True, help="Path to strata-q4-lite binary")
    ap.add_argument("--model", required=True, help="Path to .strata model")
    ap.add_argument("--ple-gguf", required=True, help="Path to PLE GGUF")
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--init-prompt", type=int, default=4096)
    ap.add_argument("--tool-delta", type=int, default=1024)
    ap.add_argument("--gen-per-turn", type=int, default=640)
    ap.add_argument("--max-ctx", type=int, default=32768)
    ap.add_argument("--extra-args", nargs="*", default=[])
    ap.add_argument("--json-out", default="")
    args = ap.parse_args()

    env = os.environ.copy()
    cuda_lib = "/usr/local/cuda-13.4/lib64"
    if Path(cuda_lib).is_dir():
        env["LD_LIBRARY_PATH"] = cuda_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")

    cmd = [
        args.bin,
        "--model",
        args.model,
        "--ple-gguf",
        args.ple_gguf,
        "--serve",
        "--max-context",
        str(args.max_ctx),
        *args.extra_args,
    ]
    t_start = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
    )
    assert proc.stdin and proc.stdout and proc.stderr

    # Wait for READY
    info_lines: list[str] = []
    for line in proc.stdout:
        s = line.strip()
        info_lines.append(s)
        if s.startswith("READY "):
            break
    else:
        err = proc.stderr.read()
        raise RuntimeError(f"strata-q4-lite --serve exited before READY:\n{err[-1500:]}")

    ready_s = time.perf_counter() - t_start
    print(f"READY in {ready_s:.2f}s | {info_lines[0] if info_lines else ''}", flush=True)

    history: list[int] = _make_tokens(args.init_prompt, seed=1)
    turn_metrics: list[dict[str, object]] = []

    for turn in range(1, args.turns + 1):
        if turn > 1:
            history.extend(_make_tokens(args.tool_delta, seed=turn * 17))
        if len(history) + args.gen_per_turn + 64 >= args.max_ctx:
            print(f"Stopping at turn {turn}: context {len(history)} near max_ctx={args.max_ctx}", flush=True)
            break

        ids_csv = ",".join(str(x) for x in history)
        req = f"GEN {args.gen_per_turn} temperature=0 top_k=1 seed=42 {ids_csv}\n"
        t0 = time.perf_counter()
        proc.stdin.write(req)
        proc.stdin.flush()

        gen_tokens: list[int] = []
        reused = 0
        h2d_mb_tok = 0.0
        stat_dec = 0.0
        stat_pf = 0.0
        prompt_ms = 0.0
        decode_ms = 0.0
        made = 0
        stop_reason = ""

        for line in proc.stdout:
            s = line.strip()
            if s.startswith("T "):
                gen_tokens.append(int(s.split()[1]))
            elif s.startswith("RESUME "):
                m = _RESUME_RE.match(s)
                if m:
                    reused = int(m.group(1))
            elif s.startswith("STAT "):
                m = _STAT_RE.match(s)
                if m:
                    h2d_mb_tok = float(m.group(1))
                    stat_dec = float(m.group(2))
                    stat_pf = float(m.group(3))
            elif s.startswith("DONE "):
                m = _DONE_RE.match(s)
                if m:
                    made = int(m.group(1))
                    prompt_ms = float(m.group(3))
                    decode_ms = float(m.group(4))
                    stop_reason = m.group(5)
                    reused = max(reused, int(m.group(6)))
                break
            elif s.startswith("ERR "):
                raise RuntimeError(f"Turn {turn} error: {s}")

        turn_wall = time.perf_counter() - t0
        new_prompt = len(history) - reused
        m_entry = {
            "turn": turn,
            "ctx_tokens": len(history),
            "reused_tokens": reused,
            "new_prompt_tokens": new_prompt,
            "generated_tokens": made,
            "prompt_ms": round(prompt_ms, 1),
            "decode_ms": round(decode_ms, 1),
            "prefill_tps": round(stat_pf, 2),
            "decode_tps": round(stat_dec, 2),
            "h2d_mb_per_tok": round(h2d_mb_tok, 2),
            "stop_reason": stop_reason,
            "wall_s": round(turn_wall, 2),
        }
        turn_metrics.append(m_entry)
        print(
            f"Turn {turn:2d} | ctx={len(history):5d} (reused={reused:5d}, new={new_prompt:4d}) "
            f"| gen={made:4d} | pp={stat_pf:6.1f} t/s ({prompt_ms:6.0f} ms) "
            f"| tg={stat_dec:5.2f} t/s ({decode_ms:6.0f} ms) | h2d={h2d_mb_tok:5.1f} MB/tok",
            flush=True,
        )
        # Keep generated tokens in history (excluding final EOS if stopped early)
        if gen_tokens:
            if stop_reason == "stop":
                gen_tokens = gen_tokens[:-1]
            history.extend(gen_tokens)

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)

    total_wall = time.perf_counter() - t_start
    total_gen = sum(int(t["generated_tokens"]) for t in turn_metrics)
    total_new_pp = sum(int(t["new_prompt_tokens"]) for t in turn_metrics)
    total_reused = sum(int(t["reused_tokens"]) for t in turn_metrics)
    total_pp_ms = sum(float(t["prompt_ms"]) for t in turn_metrics)
    total_tg_ms = sum(float(t["decode_ms"]) for t in turn_metrics)

    summary = {
        "total_wall_s": round(total_wall, 2),
        "ready_s": round(ready_s, 2),
        "turns_completed": len(turn_metrics),
        "final_ctx_tokens": len(history),
        "total_reused_tokens": total_reused,
        "total_new_prompt_tokens": total_new_pp,
        "total_generated_tokens": total_gen,
        "total_prefill_ms": round(total_pp_ms, 1),
        "total_decode_ms": round(total_tg_ms, 1),
        "prefill_time_share_pct": round(100.0 * total_pp_ms / max(1.0, total_pp_ms + total_tg_ms), 1),
        "decode_time_share_pct": round(100.0 * total_tg_ms / max(1.0, total_pp_ms + total_tg_ms), 1),
        "overall_prefill_tps": round(total_new_pp / max(1e-6, total_pp_ms / 1000.0), 2),
        "overall_decode_tps": round(total_gen / max(1e-6, total_tg_ms / 1000.0), 2),
        "turns": turn_metrics,
    }
    print("\n=== 5-Min Agentic Session Summary ===", flush=True)
    print(
        f"Wall: {summary['total_wall_s']}s | Turns: {summary['turns_completed']} | "
        f"Final ctx: {summary['final_ctx_tokens']} | Generated: {total_gen} tok | "
        f"Reused: {total_reused} tok | New PP: {total_new_pp} tok",
        flush=True,
    )
    print(
        f"Time split: Decode {summary['decode_time_share_pct']}% ({summary['overall_decode_tps']} tok/s) | "
        f"Prefill {summary['prefill_time_share_pct']}% ({summary['overall_prefill_tps']} tok/s)",
        flush=True,
    )
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

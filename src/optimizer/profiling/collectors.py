"""Portable CPU/GPU performance profilers (Nsight Systems, Linux perf, and fallback)."""
from __future__ import annotations

import csv
import io
import os
import re
import shutil
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from optimizer.adapters.base import BuildArtifact
from optimizer.adapters.llama_cpp import parse_llama_bench_json
from optimizer.adapters.strata import _auto_find_ple_gguf, _deterministic_token_line
from optimizer.evaluation.agentic import _auto_gpu_layers
from optimizer.evaluation.openai_session import (
    OpenAISessionSuite,
    execute_openai_session,
    managed_openai_server,
)
from optimizer.hardware.schema import HardwareProfile
from optimizer.profiling.schema import (
    KernelHotspot,
    ProfileReport,
    classify_bottlenecks,
)


def find_profiler_binary(name: str, hardware: HardwareProfile) -> str | None:
    """Locate a profiler binary in PATH or CUDA_HOME/bin."""
    found = shutil.which(name)
    if found:
        return found
    if hardware.toolchain.cuda_home and name in {"nsys", "ncu"}:
        cand = Path(hardware.toolchain.cuda_home) / "bin" / name
        if cand.exists():
            return str(cand)
    return None


def _cpu_sampling_allowed() -> bool:
    """Return True if Linux perf/nsys CPU sampling is permitted for the current user."""
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        return True
    paranoid = Path("/proc/sys/kernel/perf_event_paranoid")
    if paranoid.exists():
        try:
            return int(paranoid.read_text(encoding="utf-8").strip()) <= 2
        except (OSError, ValueError):
            return False
    return True


def parse_nsys_osrt_csv(csv_text: str, max_items: int = 10) -> list[KernelHotspot]:
    """Parse `nsys stats --report osrt_sum --format csv` into OS runtime/syscall hotspots."""
    _, _, ops = parse_nsys_csv_reports(csv_text)
    result: list[KernelHotspot] = []
    for op in ops[:max_items]:
        result.append(
            KernelHotspot(
                name=op.name,
                time_pct=op.time_pct,
                total_time_ms=op.total_time_ms,
                instances=op.instances,
                avg_us=op.avg_us,
                category="osrt_syscall",
            )
        )
    return result


def select_profiler(hardware: HardwareProfile, backend: str, requested: str = "auto") -> str:
    """Pick the best available profiler for this hardware and backend."""
    if requested != "auto":
        return requested.lower()
    if backend == "cuda" and find_profiler_binary("nsys", hardware):
        return "nsys"
    if hardware.os.system == "Linux" and find_profiler_binary("perf", hardware):
        return "perf"
    return "fallback"


def parse_nsys_csv_reports(
    csv_text: str,
) -> tuple[list[KernelHotspot], list[KernelHotspot], list[KernelHotspot]]:
    """Parse `nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum --format csv`."""
    kernels: list[KernelHotspot] = []
    memcpys: list[KernelHotspot] = []
    api_ops: list[KernelHotspot] = []

    lines = csv_text.splitlines()
    sections: list[list[str]] = []
    current: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            if current:
                sections.append(current)
                current = []
            continue
        if stripped.startswith("Generating") or stripped.startswith("Processing") or stripped.startswith("NOTICE:"):
            continue
        if stripped.startswith("Time (%)") and current:
            sections.append(current)
            current = [line]
        else:
            current.append(line)
    if current:
        sections.append(current)

    for sec in sections:
        header_idx = next((i for i, l in enumerate(sec) if l.strip().startswith("Time (%)")), None)
        if header_idx is None:
            continue
        reader = csv.DictReader(io.StringIO("\n".join(sec[header_idx:])))
        fieldnames = reader.fieldnames or []
        is_memcpy = any("Operation" in f for f in fieldnames)
        is_api = any("Num Calls" in f for f in fieldnames)
        name_col = next((f for f in fieldnames if "Operation" in f or "Name" in f), None)
        time_pct_col = next((f for f in fieldnames if "Time (%)" in f), None)
        total_col = next((f for f in fieldnames if "Total Time" in f), None)
        inst_col = next((f for f in fieldnames if "Instances" in f or "Count" in f or "Num Calls" in f), None)
        avg_col = next((f for f in fieldnames if "Avg" in f), None)
        if not (name_col and time_pct_col and total_col):
            continue

        def _to_ms(raw: str, col_name: str) -> float:
            val = float(raw.replace(",", ""))
            low = col_name.lower()
            if "(ns)" in low:
                return val / 1e6
            if "(us)" in low or "(µs)" in low:
                return val / 1e3
            if "(s)" in low:
                return val * 1e3
            return val

        def _to_us(raw: str, col_name: str) -> float:
            val = float(raw.replace(",", ""))
            low = col_name.lower()
            if "(ns)" in low:
                return val / 1e3
            if "(ms)" in low:
                return val * 1e3
            if "(s)" in low:
                return val * 1e6
            return val

        for row in reader:
            name = (row.get(name_col) or "").strip()
            if not name:
                continue
            try:
                pct = float((row.get(time_pct_col) or "0").replace(",", ""))
                tot_ms = _to_ms(row.get(total_col) or "0", total_col)
                inst = int(float((row.get(inst_col) or "0").replace(",", ""))) if inst_col else 0
                avg_us = _to_us(row.get(avg_col) or "0", avg_col) if (avg_col and row.get(avg_col)) else 0.0
            except ValueError:
                continue

            cat = "cuda_memcpy" if is_memcpy else ("cuda_api" if is_api else "cuda_kernel")
            spot = KernelHotspot(
                name=name,
                time_pct=round(pct, 2),
                total_time_ms=round(tot_ms, 3),
                instances=inst,
                avg_us=round(avg_us, 2),
                category=cat,
            )
            if is_memcpy:
                memcpys.append(spot)
            elif is_api:
                api_ops.append(spot)
            else:
                kernels.append(spot)

    kernels.sort(key=lambda k: k.time_pct, reverse=True)
    memcpys.sort(key=lambda m: m.time_pct, reverse=True)
    api_ops.sort(key=lambda a: a.time_pct, reverse=True)
    return kernels, memcpys, api_ops


def parse_nsys_csv_output(csv_text: str) -> tuple[list[KernelHotspot], list[KernelHotspot]]:
    """Backwards-compatible wrapper returning (kernels, memcpys)."""
    kernels, memcpys, _ = parse_nsys_csv_reports(csv_text)
    return kernels, memcpys


def parse_nsys_cpu_samples_sqlite(sqlite_path: Path, max_symbols: int = 12) -> list[KernelHotspot]:
    """Extract top resolved CPU hotspots from an nsys-exported SQLite trace (SAMPLING_CALLCHAINS)."""
    if not sqlite_path.exists():
        return []
    try:
        conn = sqlite3.connect(str(sqlite_path))
        try:
            has_table = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='SAMPLING_CALLCHAINS'"
            ).fetchone()
            if not has_table:
                return []
            total_row = conn.execute(
                "SELECT COUNT(*) FROM SAMPLING_CALLCHAINS WHERE stackDepth = 0"
            ).fetchone()
            total_samples = int(total_row[0]) if total_row and total_row[0] else 0
            if total_samples <= 0:
                return []
            rows = conn.execute(
                """
                SELECT s.value, COALESCE(m.value, ''), COUNT(*) as cnt
                FROM SAMPLING_CALLCHAINS sc
                JOIN StringIds s ON sc.symbol = s.id
                LEFT JOIN StringIds m ON sc.module = m.id
                WHERE sc.stackDepth = 0 AND s.value NOT LIKE '0x%'
                GROUP BY sc.symbol, sc.module
                ORDER BY cnt DESC
                LIMIT ?
                """,
                (max_symbols,),
            ).fetchall()
        finally:
            conn.close()
    except Exception:
        return []

    hotspots: list[KernelHotspot] = []
    for sym, mod, cnt in rows:
        pct = round((float(cnt) / float(total_samples)) * 100.0, 2)
        mod_short = Path(str(mod)).name if mod else ""
        label = f"{sym} [{mod_short}]" if mod_short else str(sym)
        if len(label) > 120:
            label = label[:117] + "..."
        hotspots.append(
            KernelHotspot(
                name=label,
                time_pct=pct,
                total_time_ms=0.0,
                instances=int(cnt),
                avg_us=0.0,
                category="cpu_symbol",
            )
        )
    return hotspots


def parse_perf_report_stdio(report_text: str, max_symbols: int = 15) -> list[KernelHotspot]:
    """Parse `perf report --stdio --no-children` into KernelHotspot symbols."""
    hotspots: list[KernelHotspot] = []
    # Format: "  24.13%  llama-bench  libggml-cpu.so  [.] ggml_vec_dot_q4_K_q8_K"
    pattern = re.compile(r"^\s*([\d.]+)%\s+\S+\s+\S+\s+\[.\]\s+(.+?)\s*$")
    for line in report_text.splitlines():
        m = pattern.match(line)
        if not m:
            continue
        pct = float(m.group(1))
        sym = m.group(2).strip()
        hotspots.append(
            KernelHotspot(
                name=sym,
                time_pct=round(pct, 2),
                total_time_ms=0.0,
                instances=0,
                avg_us=0.0,
                category="cpu_symbol",
            )
        )
        if len(hotspots) >= max_symbols:
            break
    return hotspots


def _llama_bench_profile_cmd(
    artifact: BuildArtifact,
    model_path: Path,
    hardware: HardwareProfile,
    prompt_tokens: int,
    output_tokens: int,
    profiles_dir: Path | None = None,
) -> list[str]:
    q4_bin = artifact.binaries.get("strata-q4-lite")
    if q4_bin and Path(q4_bin).exists() and "llama-bench" not in artifact.binaries:
        cmd = [q4_bin, "--model", str(model_path)]
        ple = _auto_find_ple_gguf(model_path)
        if ple is not None:
            cmd.extend(["--ple-gguf", str(ple)])
        ids_csv = _deterministic_token_line(prompt_tokens, seed_offset=0)
        if profiles_dir is not None and prompt_tokens > 1024:
            ids_file = profiles_dir / f"profile_ids_p{prompt_tokens}.txt"
            ids_file.write_text(ids_csv + "\n", encoding="utf-8")
            cmd.extend(["--ids-file", str(ids_file)])
        else:
            cmd.extend(["--ids", ids_csv])
        cmd.extend(
            [
                "--gen",
                str(output_tokens),
                "--max-ctx",
                str(max(8192, prompt_tokens + output_tokens + 256)),
            ]
        )
        return cmd

    bench_bin = artifact.binaries.get("llama-bench")
    if not bench_bin or not Path(bench_bin).exists():
        raise FileNotFoundError(f"Benchmark binary not found in artifact: {artifact.binaries}")
    ngl = _auto_gpu_layers(artifact.backend, model_path, hardware)
    threads = str(hardware.cpu.physical_cores or hardware.cpu.logical_cores)
    cmd = [
        bench_bin,
        "-m",
        str(model_path),
        "-p",
        str(prompt_tokens),
        "-n",
        str(output_tokens),
        "-r",
        "1",
        "-t",
        threads,
        "-o",
        "json",
    ]
    if ngl is None:
        cmd.extend(["-fitt", "512"])
    else:
        cmd.extend(["-ngl", str(ngl)])
    return cmd


def collect_profile(
    artifact: BuildArtifact,
    model_path: Path,
    hardware: HardwareProfile,
    profiles_dir: Path,
    profiler: str = "auto",
    prompt_tokens: int = 512,
    output_tokens: int = 128,
    build_id: int | None = None,
    experiment_id: str | None = None,
    timeout: float = 600.0,
    openai_session_suite: OpenAISessionSuite | None = None,
) -> ProfileReport:
    """Profile an engine build on the target model using nsys, perf, or fallback.

    When `openai_session_suite` is supplied, profiles a live multi-turn OpenAI coding-agent
    session (thinking + tool calls + KV prefix reuse) under nsys.
    """
    profiles_dir.mkdir(parents=True, exist_ok=True)
    chosen = select_profiler(hardware, artifact.backend, requested=profiler)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    tag = experiment_id or f"build_{build_id or 0}"
    bench_cmd = (
        []
        if openai_session_suite is not None
        else _llama_bench_profile_cmd(
            artifact, model_path, hardware, prompt_tokens, output_tokens, profiles_dir=profiles_dir
        )
    )

    if chosen == "nsys":
        nsys_bin = find_profiler_binary("nsys", hardware)
        if not nsys_bin:
            chosen = "fallback"
        else:
            prefix = profiles_dir / f"{artifact.engine_name}_{tag}_{stamp}"
            rep_file = Path(f"{prefix}.nsys-rep")
            env = os.environ.copy()
            if hardware.toolchain.cuda_home:
                cuda_bin = str(Path(hardware.toolchain.cuda_home) / "bin")
                cuda_lib = str(Path(hardware.toolchain.cuda_home) / "lib64")
                env["PATH"] = cuda_bin + os.pathsep + env.get("PATH", "")
                env["LD_LIBRARY_PATH"] = cuda_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")

            cpu_sample = _cpu_sampling_allowed()
            nsys_prefix = [
                nsys_bin,
                "profile",
                "--trace=cuda,osrt",
                "--cuda-graph-trace=node",
                f"--sample={'cpu' if cpu_sample else 'none'}",
                "--force-overwrite=true",
                "-o",
                str(prefix),
            ]
            session_notes = ""
            sess_res: dict[str, object] | None = None
            if openai_session_suite is not None:
                t0 = time.perf_counter()
                with managed_openai_server(
                    artifact=artifact,
                    model_path=model_path,
                    hardware=hardware,
                    ctx_size=openai_session_suite.ctx_size,
                    extra_server_args=openai_session_suite.extra_server_args,
                    cmd_prefix=nsys_prefix,
                ) as (base_url, model_name):
                    sess_res = execute_openai_session(
                        base_url=base_url,
                        model=model_name,
                        suite=openai_session_suite,
                        verbose=True,
                    )
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                session_notes = (
                    f"OpenAI multi-turn session '{openai_session_suite.name}': "
                    f"{sess_res['turns']} turns, max_ctx={sess_res['max_prompt_tokens']}, "
                    f"gen={sess_res['total_completion_tokens']} tok @ {sess_res['overall_decode_tps']} tok/s, "
                    f"mean_ttft={sess_res['mean_ttft_ms']}ms, cache_hit={sess_res['cache_hit_ratio']*100:.1f}%, "
                    f"{sess_res['final_test_status']}."
                )
                run_ok = rep_file.exists() and rep_file.stat().st_size > 0
            else:
                prof_cmd = [*nsys_prefix, *bench_cmd]
                t0 = time.perf_counter()
                p_run = subprocess.run(prof_cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
                wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                run_ok = p_run.returncode == 0 and rep_file.exists() and rep_file.stat().st_size > 0

            if run_ok:
                stats_cmd = [
                    nsys_bin,
                    "stats",
                    "--report",
                    "cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum",
                    "--format",
                    "csv",
                    "--force-export=true",
                    str(rep_file),
                ]
                s_run = subprocess.run(stats_cmd, env=env, capture_output=True, text=True, timeout=360.0, check=False)
                if s_run.returncode == 0:
                    kernels, memcpys, api_ops = parse_nsys_csv_reports(s_run.stdout)
                    osrt_ops: list[KernelHotspot] = []
                    sqlite_file = rep_file.with_suffix(".sqlite")
                    osrt_cmd = [nsys_bin, "stats", "--report", "osrt_sum", "--format", "csv"]
                    if sqlite_file.exists():
                        osrt_cmd.append(str(sqlite_file))
                    else:
                        osrt_cmd.extend(["--force-export=true", str(rep_file)])
                    o_run = subprocess.run(
                        osrt_cmd,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=120.0,
                        check=False,
                    )
                    if o_run.returncode == 0:
                        osrt_ops = parse_nsys_osrt_csv(o_run.stdout, max_items=10)

                    # Extract CPU hotspots directly from nsys SQLite (works for OpenAI server & CLI)
                    cpu_hotspots: list[KernelHotspot] = []
                    if cpu_sample and sqlite_file.exists():
                        cpu_hotspots = parse_nsys_cpu_samples_sqlite(sqlite_file, max_symbols=12)
                    # Optional companion CPU hotspots via Linux perf (only for single-process CLI bench if empty)
                    perf_bin = (
                        find_profiler_binary("perf", hardware)
                        if (not cpu_hotspots and cpu_sample and openai_session_suite is None and bench_cmd)
                        else None
                    )
                    if perf_bin and hardware.os.system == "Linux":
                        perf_data = profiles_dir / f"{artifact.engine_name}_{tag}_{stamp}.perf.data"
                        pr = subprocess.run(
                            [perf_bin, "record", "-F", "99", "-o", str(perf_data), "--", *bench_cmd],
                            env=env,
                            capture_output=True,
                            text=True,
                            timeout=timeout,
                            check=False,
                        )
                        if pr.returncode == 0 and perf_data.exists():
                            ps = subprocess.run(
                                [perf_bin, "report", "--stdio", "--no-children", "-i", str(perf_data)],
                                capture_output=True,
                                text=True,
                                timeout=60.0,
                                check=False,
                            )
                            if ps.returncode == 0:
                                cpu_hotspots = parse_perf_report_stdio(ps.stdout, max_symbols=12)

                    tags, summary = classify_bottlenecks(kernels, memcpys)
                    io_ops = [
                        o for o in osrt_ops[:5]
                        if any(k in o.name.lower() for k in ("read", "pread", "futex", "cond_wait", "poll"))
                    ]
                    if io_ops and io_ops[0].total_time_ms >= 100.0:
                        if "os_io_or_sync_overhead" not in tags:
                            tags.append("os_io_or_sync_overhead")
                        summary = (
                            f"{summary} OS/CPU runtime top wait: {io_ops[0].name} "
                            f"({io_ops[0].total_time_ms:.1f} ms, {io_ops[0].instances} calls)."
                        ).strip()
                    notes = (
                        "CPU sampling enabled (perf_event_paranoid<=2)."
                        if cpu_sample
                        else "CUDA + OS runtime (osrt) collected; CPU hardware sampling disabled by perf_event_paranoid>2."
                    )
                    if session_notes:
                        notes = f"{session_notes} {notes}".strip()
                    return ProfileReport(
                        profiler="nsys",
                        engine_name=artifact.engine_name,
                        hardware_fingerprint=hardware.fingerprint(),
                        model_name=model_path.name,
                        backend=artifact.backend,
                        collected_at=datetime.now(timezone.utc).isoformat(),
                        build_id=build_id,
                        experiment_id=experiment_id,
                        raw_report_path=str(rep_file),
                        top_kernels=kernels[:20],
                        memcpy_ops=memcpys[:10],
                        cuda_api_ops=api_ops[:10],
                        osrt_ops=osrt_ops,
                        cpu_hotspots=cpu_hotspots,
                        wall_time_ms=wall_ms,
                        bottleneck_tags=tags,
                        bottleneck_summary=summary,
                        notes=notes,
                    )
            # Graceful fallback if nsys failed (e.g., restricted container permissions)
            chosen = "fallback"

    if chosen == "perf":
        perf_bin = find_profiler_binary("perf", hardware)
        if not perf_bin:
            chosen = "fallback"
        else:
            perf_data = profiles_dir / f"{artifact.engine_name}_{tag}_{stamp}.perf.data"
            rec_cmd = [perf_bin, "record", "-F", "99", "-o", str(perf_data), "--", *bench_cmd]
            r_run = subprocess.run(rec_cmd, capture_output=True, text=True, timeout=timeout, check=False)
            if r_run.returncode == 0 and perf_data.exists():
                rep_cmd = [perf_bin, "report", "--stdio", "--no-children", "-i", str(perf_data)]
                s_run = subprocess.run(rep_cmd, capture_output=True, text=True, timeout=60.0, check=False)
                if s_run.returncode == 0:
                    symbols = parse_perf_report_stdio(s_run.stdout)
                    tags, summary = classify_bottlenecks(symbols, [])
                    return ProfileReport(
                        profiler="perf",
                        engine_name=artifact.engine_name,
                        hardware_fingerprint=hardware.fingerprint(),
                        model_name=model_path.name,
                        backend=artifact.backend,
                        collected_at=datetime.now(timezone.utc).isoformat(),
                        build_id=build_id,
                        experiment_id=experiment_id,
                        raw_report_path=str(perf_data),
                        top_kernels=symbols,
                        memcpy_ops=[],
                        bottleneck_tags=tags,
                        bottleneck_summary=summary,
                    )
            chosen = "fallback"

    # Portable wall-clock fallback (works on any OS/hardware without profiler permissions)
    if openai_session_suite is not None and not bench_cmd:
        if "sess_res" not in locals() or sess_res is None:
            t0 = time.perf_counter()
            with managed_openai_server(
                artifact=artifact,
                model_path=model_path,
                hardware=hardware,
                ctx_size=openai_session_suite.ctx_size,
                extra_server_args=openai_session_suite.extra_server_args,
            ) as (base_url, model_name):
                sess_res = execute_openai_session(
                    base_url=base_url,
                    model=model_name,
                    suite=openai_session_suite,
                    verbose=True,
                )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        tot_s = float(sess_res.get("wall_s") or 1.0)
        pp_tok = int(sess_res.get("total_new_prompt_tokens") or 0)
        tg_tok = int(sess_res.get("total_completion_tokens") or 0)
        pp_tps = float(sess_res.get("overall_prefill_tps") or 1.0)
        tg_tps = float(sess_res.get("overall_decode_tps") or 1.0)
        pp_ms = (pp_tok / max(1e-6, pp_tps)) * 1000.0
        tg_ms = (tg_tok / max(1e-6, tg_tps)) * 1000.0
        phase_tot = (pp_ms + tg_ms) or (tot_s * 1000.0)
        hotspots = [
            KernelHotspot(
                name=f"decode_phase ({tg_tok} tok @ {tg_tps:.1f} t/s)",
                time_pct=round((tg_ms / phase_tot) * 100.0, 2),
                total_time_ms=round(tg_ms, 2),
                instances=tg_tok,
                avg_us=round((tg_ms * 1000.0) / max(1, tg_tok), 2),
                category="phase_breakdown",
            ),
            KernelHotspot(
                name=f"prefill_phase ({pp_tok} tok @ {pp_tps:.1f} t/s)",
                time_pct=round((pp_ms / phase_tot) * 100.0, 2),
                total_time_ms=round(pp_ms, 2),
                instances=int(sess_res.get("turns") or 1),
                avg_us=round((pp_ms * 1000.0) / max(1, int(sess_res.get("turns") or 1)), 2),
                category="phase_breakdown",
            ),
        ]
        hotspots.sort(key=lambda h: h.time_pct, reverse=True)
        tags, summary = classify_bottlenecks(hotspots, [])
        return ProfileReport(
            profiler="fallback",
            engine_name=artifact.engine_name,
            hardware_fingerprint=hardware.fingerprint(),
            model_name=model_path.name,
            backend=artifact.backend,
            collected_at=datetime.now(timezone.utc).isoformat(),
            build_id=build_id,
            experiment_id=experiment_id,
            raw_report_path=None,
            top_kernels=hotspots,
            memcpy_ops=[],
            wall_time_ms=locals().get("wall_ms", round(tot_s * 1000.0, 1)),
            bottleneck_tags=tags,
            bottleneck_summary=summary,
            notes="Collected via OpenAI session phase breakdown fallback (nsys report unavailable).",
        )

    run = subprocess.run(bench_cmd, capture_output=True, text=True, timeout=timeout, check=False)
    if run.returncode != 0:
        raise RuntimeError(f"Fallback profile run failed (exit {run.returncode}): {run.stderr[-800:]}")
    samples = parse_llama_bench_json(run.stdout, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
    hotspots: list[KernelHotspot] = []
    if samples:
        s0 = samples[0]
        pp_ms = (s0.prefill_time_s or 0.0) * 1000.0
        tg_ms = (s0.decode_time_s or 0.0) * 1000.0
        tot = (pp_ms + tg_ms) or 1.0
        hotspots = [
            KernelHotspot(
                name=f"decode_phase ({output_tokens} tok @ {s0.decode_tps or 0:.1f} t/s)",
                time_pct=round((tg_ms / tot) * 100.0, 2),
                total_time_ms=round(tg_ms, 2),
                instances=output_tokens,
                avg_us=round((tg_ms * 1000.0) / max(1, output_tokens), 2),
                category="phase_breakdown",
            ),
            KernelHotspot(
                name=f"prefill_phase ({prompt_tokens} tok @ {s0.prefill_tps or 0:.1f} t/s)",
                time_pct=round((pp_ms / tot) * 100.0, 2),
                total_time_ms=round(pp_ms, 2),
                instances=1,
                avg_us=round(pp_ms * 1000.0, 2),
                category="phase_breakdown",
            ),
        ]
        hotspots.sort(key=lambda h: h.time_pct, reverse=True)

    tags, summary = classify_bottlenecks(hotspots, [])
    return ProfileReport(
        profiler="fallback",
        engine_name=artifact.engine_name,
        hardware_fingerprint=hardware.fingerprint(),
        model_name=model_path.name,
        backend=artifact.backend,
        collected_at=datetime.now(timezone.utc).isoformat(),
        build_id=build_id,
        experiment_id=experiment_id,
        raw_report_path=None,
        top_kernels=hotspots,
        memcpy_ops=[],
        bottleneck_tags=tags,
        bottleneck_summary=summary,
        notes="Collected via portable phase breakdown fallback.",
    )

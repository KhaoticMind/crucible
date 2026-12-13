"""Researcher agent prompt building, JSON hypothesis parsing, and build self-repair prompts."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from optimizer.agents.runner import _format_history, build_agent_env, run_coding_agent
from optimizer.evaluation.agentic import _estimate_model_size_gib
from optimizer.hardware.schema import HardwareProfile

VALID_OPT_CLASSES = {"A_equivalent", "B_approximate", "C_algorithmic"}


@dataclass
class ProposedHypothesis:
    hypothesis: str
    proposed_change: str
    optimization_class: str = "A_equivalent"
    scope: list[str] = field(default_factory=list)
    expected_metric: str = "total_time_s"
    raw_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _compact_hw(hardware: HardwareProfile) -> dict[str, Any]:
    primary = hardware.primary_gpu()
    return {
        "fingerprint": hardware.fingerprint(),
        "os": {
            "distro": hardware.os.distro or hardware.os.system,
            "is_wsl": hardware.os.is_wsl,
            "hugepages_kb": hardware.os.kernel_hugepages_kb,
            "numa_nodes": hardware.os.numa_nodes,
        },
        "cpu": {
            "model": hardware.cpu.model,
            "cores": f"{hardware.cpu.physical_cores}C/{hardware.cpu.logical_cores}T",
            "isa": hardware.cpu.isa,
            "l1d_kb": hardware.cpu.l1d_kb,
            "l2_kb": hardware.cpu.l2_kb,
            "l3_kb": hardware.cpu.l3_kb,
            "max_mhz": hardware.cpu.max_mhz,
            "governor": hardware.cpu.governor,
            "ram_bw_gbps": hardware.cpu.memory_bandwidth_gbps,
        },
        "memory_gib": hardware.memory.total_gib,
        "gpu": (
            {
                "name": primary.name,
                "vram_gib": primary.vram_gib,
                "compute_capability": primary.compute_capability,
                "sm_count": primary.sm_count,
                "shared_mem_per_block_kb": primary.shared_mem_per_block_kb,
                "vram_bw_gbps": primary.memory_bandwidth_gbps,
            }
            if primary
            else None
        ),
        "interconnect": {
            "pcie_h2d_gbps": hardware.interconnect.pcie_h2d_gbps,
            "pcie_d2h_gbps": hardware.interconnect.pcie_d2h_gbps,
            "transfer_latency_us": hardware.interconnect.transfer_latency_us,
        },
        "bandwidth_ratios": _compute_bandwidth_ratios(hardware),
        "recommended_backend": hardware.recommended_backend(),
    }


def _compute_bandwidth_ratios(hardware: HardwareProfile) -> dict[str, float]:
    primary = hardware.primary_gpu()
    vram_bw = primary.memory_bandwidth_gbps if primary else None
    ram_bw = hardware.cpu.memory_bandwidth_gbps
    pcie_bw = hardware.interconnect.pcie_h2d_gbps
    ratios: dict[str, float] = {}
    if vram_bw and ram_bw and ram_bw > 0:
        ratios["vram_to_ram_bw"] = round(vram_bw / ram_bw, 2)
    if ram_bw and pcie_bw and pcie_bw > 0:
        ratios["ram_to_pcie_h2d_bw"] = round(ram_bw / pcie_bw, 2)
    if vram_bw and pcie_bw and pcie_bw > 0:
        ratios["vram_to_pcie_h2d_bw"] = round(vram_bw / pcie_bw, 2)
    return ratios


def _compute_phase_time_shares(baseline_summary: dict[str, Any]) -> dict[str, Any] | None:
    """Estimate weighted prefill vs decode wall-time shares from baseline workloads (Amdahl budget)."""
    workloads = baseline_summary.get("workloads")
    if not isinstance(workloads, list) or not workloads:
        return None
    w_prefill_s = 0.0
    w_decode_s = 0.0
    for wl in workloads:
        w = float(wl.get("weight", 1.0) or 1.0)
        pp_tok = wl.get("prompt_tokens")
        tg_tok = wl.get("output_tokens")
        pp_tps = (wl.get("prefill_tps") or {}).get("mean") if isinstance(wl.get("prefill_tps"), dict) else None
        tg_tps = (wl.get("decode_tps") or {}).get("mean") if isinstance(wl.get("decode_tps"), dict) else None
        if pp_tok and pp_tps and pp_tps > 0:
            w_prefill_s += w * (float(pp_tok) / float(pp_tps))
        if tg_tok and tg_tps and tg_tps > 0:
            w_decode_s += w * (float(tg_tok) / float(tg_tps))
    total = w_prefill_s + w_decode_s
    if total <= 0:
        return None
    return {
        "weighted_prefill_time_share_pct": round((w_prefill_s / total) * 100.0, 1),
        "weighted_decode_time_share_pct": round((w_decode_s / total) * 100.0, 1),
    }


_SOURCE_EXTS = {".cu", ".cuh", ".cpp", ".cc", ".cxx", ".c", ".hip", ".metal", ".rs"}
_NINJA_BUILD_RE = re.compile(r"^build\s+[^:]+:\s+\S+\s+(.+?)(?:\s*\||$)")


def discover_compiled_sources(
    build_dir: Path | None,
    repo_path: Path,
    max_files: int = 40,
) -> list[str]:
    """Extract repo-relative source files actually compiled in the active build target."""
    if not build_dir or not build_dir.exists():
        return []
    repo = repo_path.resolve()
    found: set[str] = set()

    cc_file = build_dir / "compile_commands.json"
    if cc_file.exists():
        try:
            entries = json.loads(cc_file.read_text(encoding="utf-8"))
            for item in entries:
                src = item.get("file")
                if not src:
                    continue
                p = Path(src).resolve()
                if p.suffix.lower() in _SOURCE_EXTS:
                    try:
                        found.add(str(p.relative_to(repo)))
                    except ValueError:
                        pass
        except (OSError, json.JSONDecodeError):
            pass

    ninja_file = build_dir / "build.ninja"
    if not found and ninja_file.exists():
        try:
            for line in ninja_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if not line.startswith("build "):
                    continue
                m = _NINJA_BUILD_RE.match(line)
                if not m:
                    continue
                for tok in m.group(1).split():
                    tok = tok.replace("$:", ":").replace("$ ", " ")
                    p = Path(tok)
                    if not p.is_absolute():
                        p = (build_dir / p).resolve()
                    if p.suffix.lower() in _SOURCE_EXTS:
                        try:
                            found.add(str(p.relative_to(repo)))
                        except ValueError:
                            pass
        except OSError:
            pass

    def _rank(rel: str) -> tuple[int, str]:
        low = rel.lower()
        if low.endswith((".cu", ".hip", ".metal")):
            return (0, rel)
        if "kernel" in low or "moe" in low or "engine" in low:
            return (1, rel)
        return (2, rel)

    return sorted(found, key=_rank)[:max_files]


_DATA_MOVEMENT_TOKENS = (
    "cache_fill",
    "cache_book",
    "quantize",
    "dequant",
    "memcpy",
    "copy",
    "cpy",
    "gather",
    "scatter",
    "repack",
    "transpose",
    "permute",
)


def _compute_resource_headroom_and_contention(
    hardware: HardwareProfile,
    baseline_summary: dict[str, Any],
    profile_evidence: dict[str, Any] | None = None,
    model_path: Path | None = None,
) -> dict[str, Any]:
    """Synthesize hardware-agnostic idle headroom, contention vs compute, and Roofline gaps.

    Derived purely from measured local hardware specs, runtime telemetry, model footprint,
    and profiling traces — zero hardcoded GPU/CPU/model assumptions.
    """
    primary = hardware.primary_gpu()
    tel = baseline_summary.get("runtime_telemetry") if isinstance(baseline_summary.get("runtime_telemetry"), dict) else {}
    ratios = _compute_bandwidth_ratios(hardware)

    idle_and_headroom: dict[str, Any] = {}
    if tel.get("gpu_util_mean_pct") is not None:
        gpu_util = float(tel["gpu_util_mean_pct"])
        idle_and_headroom["gpu_util_mean_pct"] = round(gpu_util, 1)
        idle_and_headroom["gpu_idle_or_stalled_pct"] = round(max(0.0, 100.0 - gpu_util), 1)
    if tel.get("gpu_power_mean_w") is not None and primary and primary.power_limit_w:
        pwr = float(tel["gpu_power_mean_w"])
        lim = float(primary.power_limit_w)
        idle_and_headroom["gpu_power_mean_w"] = round(pwr, 1)
        idle_and_headroom["gpu_power_limit_w"] = round(lim, 1)
        idle_and_headroom["gpu_power_headroom_w"] = round(max(0.0, lim - pwr), 1)
    if tel.get("vram_free_min_mib") is not None and tel.get("vram_total_mib"):
        v_free = float(tel["vram_free_min_mib"])
        v_tot = float(tel["vram_total_mib"])
        idle_and_headroom["vram_free_min_mib"] = int(round(v_free))
        idle_and_headroom["vram_total_mib"] = int(round(v_tot))
        if v_tot > 0:
            idle_and_headroom["vram_free_pct"] = round((v_free / v_tot) * 100.0, 1)
    if tel.get("cpu_load_max_1m") is not None and hardware.cpu.physical_cores:
        load_1m = float(tel["cpu_load_max_1m"])
        cores = int(hardware.cpu.physical_cores)
        est_busy = min(100.0, (load_1m / max(1, cores)) * 100.0)
        idle_and_headroom["cpu_load_max_1m"] = round(load_1m, 2)
        idle_and_headroom["cpu_physical_cores"] = cores
        idle_and_headroom["cpu_estimated_idle_pct"] = round(max(0.0, 100.0 - est_busy), 1)

    model_gib: float | None = None
    if model_path is not None and model_path.exists():
        est = _estimate_model_size_gib(model_path)
        if est > 0:
            model_gib = round(est, 2)
            idle_and_headroom["model_footprint_gib"] = model_gib
            if primary and primary.vram_gib and primary.vram_gib > 0:
                idle_and_headroom["model_to_vram_ratio"] = round(model_gib / float(primary.vram_gib), 2)

    contention: dict[str, Any] = {}
    prof = profile_evidence or {}
    top_kernels = prof.get("top_kernels") if isinstance(prof.get("top_kernels"), list) else []
    memcpy_ops = prof.get("memcpy_ops") if isinstance(prof.get("memcpy_ops"), list) else []
    cuda_apis = prof.get("cuda_api_ops") if isinstance(prof.get("cuda_api_ops"), list) else []

    if top_kernels:
        tot_kern_ms = sum(float(k.get("total_time_ms") or 0.0) for k in top_kernels)
        micro_ms = 0.0
        micro_calls = 0
        move_ms = 0.0
        move_calls = 0
        for k in top_kernels:
            t_ms = float(k.get("total_time_ms") or 0.0)
            calls = int(k.get("instances") or 0)
            avg_us = float(k.get("avg_us") or 0.0)
            name_low = str(k.get("name") or "").lower()
            if avg_us > 0 and avg_us < 15.0 and calls >= 5000:
                micro_ms += t_ms
                micro_calls += calls
            if any(tok in name_low for tok in _DATA_MOVEMENT_TOKENS):
                move_ms += t_ms
                move_calls += calls
        if tot_kern_ms > 0:
            contention["top_kernels_sum_ms"] = round(tot_kern_ms, 1)
            if micro_calls > 0:
                contention["micro_kernel_overhead_ms"] = round(micro_ms, 1)
                contention["micro_kernel_share_of_top_pct"] = round((micro_ms / tot_kern_ms) * 100.0, 1)
                contention["micro_kernel_calls"] = micro_calls
            if move_ms > 0:
                contention["data_movement_or_prep_kernel_ms"] = round(move_ms, 1)
                contention["data_movement_or_prep_share_of_top_pct"] = round((move_ms / tot_kern_ms) * 100.0, 1)
                contention["data_movement_or_prep_calls"] = move_calls

    if memcpy_ops:
        xfer_ms = sum(float(m.get("total_time_ms") or 0.0) for m in memcpy_ops)
        xfer_calls = sum(int(m.get("instances") or 0) for m in memcpy_ops)
        if xfer_ms > 0:
            contention["device_memcpy_total_ms"] = round(xfer_ms, 1)
            contention["device_memcpy_calls"] = xfer_calls

    if cuda_apis:
        sync_ms = 0.0
        sync_calls = 0
        for api in cuda_apis:
            nm = str(api.get("name") or "").lower()
            if "sync" in nm:
                sync_ms += float(api.get("total_time_ms") or 0.0)
                sync_calls += int(api.get("instances") or 0)
        if sync_calls > 0:
            contention["host_device_sync_wait_ms"] = round(sync_ms, 1)
            contention["host_device_sync_calls"] = sync_calls

    opportunities: list[str] = []
    gpu_idle = idle_and_headroom.get("gpu_idle_or_stalled_pct")
    if isinstance(gpu_idle, (int, float)) and gpu_idle >= 15.0:
        pwr_note = (
            f" ({idle_and_headroom['gpu_power_headroom_w']} W below TDP)"
            if "gpu_power_headroom_w" in idle_and_headroom
            else ""
        )
        opportunities.append(
            f"GPU is stalled/underutilized ~{gpu_idle:.1f}% of the time{pwr_note}: prioritize eliminating "
            "synchronization barriers, host-side stalls, interconnect misses, or missing stream overlap rather than micro-tuning already-saturated math."
        )

    cpu_idle = idle_and_headroom.get("cpu_estimated_idle_pct")
    m_ratio = idle_and_headroom.get("model_to_vram_ratio")
    ram_vs_pcie = ratios.get("ram_to_pcie_h2d_bw")
    if (
        isinstance(cpu_idle, (int, float))
        and cpu_idle >= 40.0
        and (
            (isinstance(m_ratio, (int, float)) and m_ratio > 1.0)
            or contention.get("device_memcpy_total_ms", 0.0) >= 500.0
        )
    ):
        if isinstance(ram_vs_pcie, (int, float)) and ram_vs_pcie > 1.2:
            opportunities.append(
                f"CPU is ~{cpu_idle:.0f}% idle and host RAM bandwidth is {ram_vs_pcie:.2f}x faster than PCIe H2D: "
                "for cold/rarely-reused weights that miss device cache, computing them directly on idle CPU cores "
                "in parallel with GPU work can beat streaming them across PCIe."
            )
        else:
            opportunities.append(
                f"CPU is ~{cpu_idle:.0f}% idle during device/offload execution: consider asynchronous CPU-side "
                "prefetch scheduling, parallel cold-path compute, or overlapping host prep with GPU execution."
            )

    v_free = idle_and_headroom.get("vram_free_min_mib")
    if (
        isinstance(v_free, int)
        and v_free >= 512
        and (
            (isinstance(m_ratio, (int, float)) and m_ratio > 0.9)
            or contention.get("device_memcpy_total_ms", 0.0) >= 500.0
        )
    ):
        opportunities.append(
            f"{v_free} MiB of VRAM remains unused at peak while the workload spills/transfers weights across interconnect: "
            "expanding resident weight/cache capacity, compacting buffers/KV, or repacking weights can directly cut transfer contention."
        )

    if (
        contention.get("micro_kernel_calls", 0) >= 50000
        or contention.get("micro_kernel_share_of_top_pct", 0.0) >= 8.0
    ):
        opportunities.append(
            f"Micro-kernel launch & intermediate VRAM round-trip overhead is large "
            f"({contention.get('micro_kernel_calls', 0):,} launches <15 us totaling "
            f"{contention.get('micro_kernel_overhead_ms', 0.0):.1f} ms): kernel/graph fusion "
            "(e.g. fusing norm+quantize, gate+up+act, or persistent multi-op kernels) can eliminate redundant memory traffic."
        )

    if contention.get("data_movement_or_prep_share_of_top_pct", 0.0) >= 15.0:
        opportunities.append(
            f"Data-movement/cache/prep kernels represent {contention['data_movement_or_prep_share_of_top_pct']:.1f}% "
            f"of top GPU kernel time ({contention['data_movement_or_prep_kernel_ms']:.1f} ms): attack the root cause "
            "(miss rate, placement, prefetching, weight layout/repacking, or redundant re-quantization) rather than minor launch constants."
        )

    result: dict[str, Any] = {}
    if idle_and_headroom:
        result["idle_and_headroom"] = idle_and_headroom
    if contention:
        result["contention_vs_compute"] = contention
    if opportunities:
        result["structural_opportunities"] = opportunities
    return result


def build_researcher_prompt(
    engine_name: str,
    hardware: HardwareProfile,
    baseline_summary: dict[str, Any],
    history: list[dict[str, Any]],
    profile_evidence: dict[str, Any] | None = None,
    template_path: Path | None = None,
    model_path: Path | None = None,
) -> str:
    """Render the researcher prompt for generating a structured JSON hypothesis."""
    default_tpl = Path(__file__).resolve().parents[3] / "prompts" / "researcher.md"
    tpl_file = template_path or default_tpl
    if tpl_file.exists():
        template = tpl_file.read_text(encoding="utf-8")
    else:
        template = (
            "Propose ONE optimization hypothesis in JSON for {engine_name}.\n"
            "Hardware:\n{hardware_summary}\n"
            "Baseline:\n{baseline_summary}\n"
            "Profiling:\n{profile_summary}\n"
            "History:\n{history_summary}\n"
        )

    prof_payload = profile_evidence or {"note": "No profiling collected yet; run `./optimizer profile`."}
    enriched_base = dict(baseline_summary)
    phase_shares = _compute_phase_time_shares(baseline_summary)
    if phase_shares and "amdahl_phase_shares" not in enriched_base:
        enriched_base["amdahl_phase_shares"] = phase_shares
    headroom = _compute_resource_headroom_and_contention(
        hardware=hardware,
        baseline_summary=baseline_summary,
        profile_evidence=profile_evidence,
        model_path=model_path,
    )
    if headroom and "resource_headroom_and_contention" not in enriched_base:
        enriched_base["resource_headroom_and_contention"] = headroom
    return template.format(
        engine_name=engine_name,
        hardware_summary=json.dumps(_compact_hw(hardware), indent=2),
        baseline_summary=json.dumps(enriched_base, indent=2),
        profile_summary=json.dumps(prof_payload, indent=2),
        history_summary=_format_history(history),
    )


def build_repair_prompt(
    experiment: dict[str, Any],
    build_error: str,
    template_path: Path | None = None,
) -> str:
    """Render the build self-repair prompt when compilation fails."""
    default_tpl = Path(__file__).resolve().parents[3] / "prompts" / "repair.md"
    tpl_file = template_path or default_tpl
    if tpl_file.exists():
        template = tpl_file.read_text(encoding="utf-8")
    else:
        template = (
            "Fix build failure in {worktree_path} for {experiment_id}.\n"
            "Hypothesis: {hypothesis}\nChange: {proposed_change}\nError:\n{build_error}\n"
        )
    return template.format(
        experiment_id=experiment["id"],
        worktree_path=experiment.get("worktree_path") or "",
        hypothesis=experiment["hypothesis"],
        proposed_change=experiment["proposed_change"],
        build_error=build_error[-2500:],
    )


def parse_hypothesis_json(text: str) -> ProposedHypothesis:
    """Extract and validate a ProposedHypothesis JSON payload from agent output."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Researcher agent returned empty output")

    candidates: list[str] = []
    # 1. Prefer fenced ```json ... ``` blocks
    for match in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL | re.IGNORECASE):
        candidates.append(match.group(1))
    # 2. Fallback: outermost { ... } span
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        candidates.append(cleaned[start : end + 1])

    parsed: dict[str, Any] | None = None
    last_err: Exception | None = None
    for cand in candidates:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict) and "hypothesis" in obj and "proposed_change" in obj:
                parsed = obj
                break
        except json.JSONDecodeError as exc:
            last_err = exc

    if parsed is None:
        raise ValueError(
            f"Could not parse valid hypothesis JSON from researcher output: {last_err or cleaned[:200]}"
        )

    opt_class = str(parsed.get("optimization_class", "A_equivalent"))
    if opt_class not in VALID_OPT_CLASSES:
        opt_class = "A_equivalent"

    raw_scope = parsed.get("scope", [])
    if isinstance(raw_scope, str):
        scope = [raw_scope]
    elif isinstance(raw_scope, list):
        scope = [str(s) for s in raw_scope if str(s).strip()]
    else:
        scope = []

    hypothesis = str(parsed["hypothesis"]).strip()
    proposed_change = str(parsed["proposed_change"]).strip()
    if not hypothesis or not proposed_change:
        raise ValueError("Both 'hypothesis' and 'proposed_change' must be non-empty")

    return ProposedHypothesis(
        hypothesis=hypothesis,
        proposed_change=proposed_change,
        optimization_class=opt_class,
        scope=scope,
        expected_metric=str(parsed.get("expected_metric", "total_time_s")).strip() or "total_time_s",
        raw_output=cleaned,
    )


def propose_hypothesis_with_agent(
    agent: str,
    engine_name: str,
    repo_path: Path,
    hardware: HardwareProfile,
    baseline_summary: dict[str, Any],
    history: list[dict[str, Any]],
    prompt_dir: Path,
    iteration_tag: str,
    profile_evidence: dict[str, Any] | None = None,
    custom_cmd: str | None = None,
    template_path: Path | None = None,
    timeout: float = 600.0,
    reasoning_effort: str | None = None,
    web_search: bool = False,
    model_path: Path | None = None,
) -> ProposedHypothesis:
    """Invoke a coding agent in researcher mode to propose a new structured hypothesis."""
    prompt = build_researcher_prompt(
        engine_name=engine_name,
        hardware=hardware,
        baseline_summary=baseline_summary,
        history=history,
        profile_evidence=profile_evidence,
        template_path=template_path,
        model_path=model_path,
    )
    res = run_coding_agent(
        agent=agent,
        worktree_path=repo_path,
        prompt=prompt,
        prompt_dir=prompt_dir,
        exp_id=f"research_{iteration_tag}",
        custom_cmd=custom_cmd,
        timeout=timeout,
        dry_run=False,
        read_only=True,
        reasoning_effort=reasoning_effort,
        env=build_agent_env(hardware),
        web_search=web_search,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Researcher agent '{agent}' failed (exit {res.returncode}): {res.stderr[-1000:]}"
        )
    return parse_hypothesis_json(res.stdout)

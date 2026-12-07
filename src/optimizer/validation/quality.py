"""Cognitive & quality regression validator (tool-calling, coding, math, QA, perplexity).

Detects silent model degradation (wrong answers, malformed tool JSON, repetition loops)
so faster-but-broken optimizations are caught immediately.
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from optimizer.adapters.base import BuildArtifact
from optimizer.evaluation.agentic import ManagedLlamaServer, _auto_gpu_layers
from optimizer.hardware.schema import HardwareProfile


@dataclass
class QualityCase:
    case_id: str
    category: str  # tool_calling | coding | math_reasoning | general_qa
    prompt: str
    expected_substrings: list[str] = field(default_factory=list)
    expect_json_keys: list[str] = field(default_factory=list)
    n_predict: int = 96


@dataclass
class QualityReport:
    passed: bool
    cases_tested: int
    cases_passed: int
    pass_rate: float
    degeneration_count: int
    perplexity: float | None = None
    category_scores: dict[str, dict[str, Any]] = field(default_factory=dict)
    reason: str = ""
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


DEFAULT_QUALITY_CASES: list[QualityCase] = [
    QualityCase(
        case_id="tool_read_file_json",
        category="tool_calling",
        prompt=(
            'Return ONLY a single valid JSON object with keys "tool" and "path" '
            'to call read_file on "src/main.py". Do not add markdown fences.\nJSON:'
        ),
        expected_substrings=["read_file", "src/main.py"],
        expect_json_keys=["tool", "path"],
        n_predict=64,
    ),
    QualityCase(
        case_id="tool_grep_json",
        category="tool_calling",
        prompt=(
            'Return ONLY a single valid JSON object with keys "tool" and "pattern" '
            'to call grep_search for "mul_mat_q". Do not add markdown fences.\nJSON:'
        ),
        expected_substrings=["grep_search", "mul_mat_q"],
        expect_json_keys=["tool", "pattern"],
        n_predict=64,
    ),
    QualityCase(
        case_id="coding_fibonacci",
        category="coding",
        prompt=(
            "Write a short Python function `def fib(n):` that returns the nth Fibonacci number "
            "(fib(0)=0, fib(1)=1). Output only Python code:\n"
        ),
        expected_substrings=["def fib", "return"],
        n_predict=96,
    ),
    QualityCase(
        case_id="math_bandwidth_ceiling",
        category="math_reasoning",
        prompt=(
            "A GPU has 448 GB/s memory bandwidth and reads 14 GB per token. "
            "Compute 448 / 14 and give the exact integer answer.\nAnswer:"
        ),
        expected_substrings=["32"],
        n_predict=64,
    ),
    QualityCase(
        case_id="math_arithmetic",
        category="math_reasoning",
        prompt="Compute 17 * 23 and write the final integer clearly.\nAnswer:",
        expected_substrings=["391"],
        n_predict=48,
    ),
    QualityCase(
        case_id="general_cs_qa",
        category="general_qa",
        prompt=(
            "What is the average-case time complexity of hash table lookup? "
            "State it in Big-O notation.\nAnswer:"
        ),
        expected_substrings=["O(1)"],
        n_predict=48,
    ),
]


def detect_degeneration(text: str) -> bool:
    """Detect empty output or severe repetition loops (garbage generation)."""
    stripped = text.strip()
    if not stripped:
        return True
    # Check for repeated 10+ char substrings occurring >= 5 times
    if len(stripped) >= 60:
        for span in (12, 20):
            seen: dict[str, int] = {}
            for i in range(0, len(stripped) - span, span // 2):
                chunk = stripped[i : i + span]
                if not chunk.strip():
                    continue
                seen[chunk] = seen.get(chunk, 0) + 1
                if seen[chunk] >= 5:
                    return True
    # Check for long single-character runs (e.g., "!!!!!!!!!!!!")
    if re.search(r"(.)\1{15,}", stripped):
        return True
    return False


def _extract_json_object(text: str) -> dict[str, Any] | None:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        return None


def score_quality_case(case: QualityCase, output: str) -> dict[str, Any]:
    """Evaluate a single quality case output for correctness and degeneration."""
    degenerated = detect_degeneration(output)
    missing_substrings = [s for s in case.expected_substrings if s.lower() not in output.lower()]

    json_ok = True
    missing_keys: list[str] = []
    if case.expect_json_keys:
        parsed = _extract_json_object(output)
        if parsed is None:
            json_ok = False
            missing_keys = list(case.expect_json_keys)
        else:
            missing_keys = [k for k in case.expect_json_keys if k not in parsed]
            json_ok = len(missing_keys) == 0

    passed = (not degenerated) and (len(missing_substrings) == 0) and json_ok
    return {
        "case_id": case.case_id,
        "category": case.category,
        "passed": passed,
        "degenerated": degenerated,
        "json_ok": json_ok,
        "missing_substrings": missing_substrings,
        "missing_keys": missing_keys,
        "output_preview": output.strip()[:160],
    }


def load_jsonl_quality_cases(path: str | Path, max_cases: int = 50) -> list[QualityCase]:
    """Load external JSONL benchmark items (supports generic schema and GSM8K format)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Quality dataset not found: {file_path}")
    cases: list[QualityCase] = []
    for idx, line in enumerate(file_path.read_text(encoding="utf-8").splitlines()):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if "prompt" in row:
            cases.append(
                QualityCase(
                    case_id=str(row.get("id", f"case_{idx:03d}")),
                    category=str(row.get("category", "general_qa")),
                    prompt=str(row["prompt"]),
                    expected_substrings=[str(s) for s in row.get("expected_substrings", [])],
                    expect_json_keys=[str(k) for k in row.get("expect_json_keys", [])],
                    n_predict=int(row.get("n_predict", 96)),
                )
            )
        elif "question" in row and "answer" in row:
            # GSM8K format: "... #### 42"
            ans_text = str(row["answer"])
            final = ans_text.split("####")[-1].strip() if "####" in ans_text else ans_text.strip()
            cases.append(
                QualityCase(
                    case_id=f"gsm8k_{idx:03d}",
                    category="math_reasoning",
                    prompt=f"{row['question']}\nProvide the final numerical answer clearly:\n",
                    expected_substrings=[final],
                    n_predict=160,
                )
            )
        if len(cases) >= max_cases:
            break
    if not cases:
        raise ValueError(f"No valid quality cases parsed from {file_path}")
    return cases


def run_llama_perplexity(
    perplexity_bin: Path,
    model_path: Path,
    text_file: Path,
    n_gpu_layers: int = 99,
    chunks: int = 8,
    timeout: float = 300.0,
) -> float | None:
    """Run llama-perplexity on a text file and parse the final PPL value."""
    if not perplexity_bin.exists() or not text_file.exists():
        return None
    cmd = [
        str(perplexity_bin),
        "-m",
        str(model_path),
        "-f",
        str(text_file),
        "-ngl",
        str(n_gpu_layers),
        "--chunks",
        str(chunks),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    combined = proc.stdout + "\n" + proc.stderr
    m = re.search(r"Final estimate:\s*PPL\s*=\s*([\d.]+)", combined)
    if m:
        return round(float(m.group(1)), 4)
    return None


def validate_quality_suite(
    artifact: BuildArtifact,
    model_path: Path,
    hardware: HardwareProfile,
    cases: list[QualityCase] | None = None,
    min_pass_rate: float = 0.80,
    perplexity_file: Path | None = None,
    extra_server_args: list[str] | None = None,
) -> QualityReport:
    """Run isolated cognitive & anti-degeneration checks against llama-server."""
    server_bin = artifact.binaries.get("llama-server")
    if not server_bin or not Path(server_bin).exists():
        raise FileNotFoundError(f"llama-server binary not found: {server_bin}")

    test_cases = cases or DEFAULT_QUALITY_CASES
    n_gpu_layers = _auto_gpu_layers(artifact.backend, model_path, hardware)
    threads = hardware.cpu.physical_cores or hardware.cpu.logical_cores

    details: list[dict[str, Any]] = []
    with ManagedLlamaServer(
        server_bin=Path(server_bin),
        model_path=model_path,
        n_gpu_layers=n_gpu_layers,
        threads=threads,
        ctx_size=4096,
        cache_reuse=0,
        extra_server_args=extra_server_args,
    ) as server:
        for case in test_cases:
            server.erase_slot(0)
            resp = server.complete(case.prompt, n_predict=case.n_predict, cache_prompt=False)
            output = str(resp.get("content", ""))
            details.append(score_quality_case(case, output))

    ppl: float | None = None
    if perplexity_file is not None:
        ppl_bin = artifact.binaries.get("llama-perplexity")
        if ppl_bin:
            ppl = run_llama_perplexity(
                Path(ppl_bin), model_path, perplexity_file, n_gpu_layers=n_gpu_layers
            )

    cases_passed = sum(1 for d in details if d["passed"])
    degen_count = sum(1 for d in details if d["degenerated"])
    pass_rate = round(cases_passed / len(details), 4) if details else 0.0

    cat_scores: dict[str, dict[str, Any]] = {}
    for d in details:
        cat = d["category"]
        entry = cat_scores.setdefault(cat, {"passed": 0, "total": 0})
        entry["total"] += 1
        if d["passed"]:
            entry["passed"] += 1

    passed = (pass_rate >= min_pass_rate) and (degen_count == 0)
    reason = (
        f"Quality PASSED: {cases_passed}/{len(details)} ({pass_rate * 100:.1f}%), 0 degenerations."
        if passed
        else f"Quality FAILED: {cases_passed}/{len(details)} ({pass_rate * 100:.1f}% < {min_pass_rate * 100:.0f}% or {degen_count} degenerations)."
    )

    return QualityReport(
        passed=passed,
        cases_tested=len(details),
        cases_passed=cases_passed,
        pass_rate=pass_rate,
        degeneration_count=degen_count,
        perplexity=ppl,
        category_scores=cat_scores,
        reason=reason,
        details=details,
    )

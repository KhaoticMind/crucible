"""Deterministic correctness validation for candidate inference builds.

Supports the three optimization classes defined in referencia.txt:
- A_equivalent  : Greedy output must match baseline exactly (or within strict tolerance).
- B_approximate : High token/text similarity against baseline (e.g. >= 0.90).
- C_algorithmic : Smoke validation ensuring non-empty, crash-free generation.
"""
from __future__ import annotations

import difflib
import os
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from optimizer.adapters.strata import _auto_find_ple_gguf, _deterministic_token_line

_TIMING_LINE_RE = re.compile(
    r"^\s*(\[\s*Prompt:\s*[\d.]+\s*t/s.*\]|Exiting\.{0,3}|EOF by user)\s*$",
    re.IGNORECASE,
)


def clean_llama_cli_output(text: str) -> str:
    """Strip non-deterministic timing/banner lines from llama-cli stdout."""
    kept: list[str] = []
    for line in text.splitlines():
        if _TIMING_LINE_RE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept).strip()

DEFAULT_VALIDATION_PROMPTS = [
    "Answer with only the number: What is 17 * 23?",
    "List the first five prime numbers separated by commas:",
    "In one short sentence, what does a GPU memory controller do?",
]


@dataclass
class PromptCheck:
    prompt: str
    baseline_output: str
    candidate_output: str
    exact_match: bool
    similarity: float


@dataclass
class CorrectnessResult:
    passed: bool
    optimization_class: str
    prompts_tested: int
    exact_matches: int
    similarity_mean: float
    reason: str
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _run_greedy_generation(
    llama_cli_bin: Path,
    model_path: Path,
    prompt: str,
    n_predict: int = 32,
    n_gpu_layers: int | None = 99,
    timeout: float = 180.0,
) -> str:
    """Run deterministic greedy decoding with llama-cli."""
    ngl_args = ["-ngl", str(n_gpu_layers)] if n_gpu_layers is not None else []
    cmd = [
        str(llama_cli_bin),
        "-m",
        str(model_path),
        "-p",
        prompt,
        "-n",
        str(n_predict),
        "--temp",
        "0",
        "--top-k",
        "1",
        "--seed",
        "42",
        *ngl_args,
        "--single-turn",
        "--simple-io",
        "--no-display-prompt",
        "--no-perf",
    ]
    proc = subprocess.run(
        cmd,
        input="",
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    if proc.returncode != 0:
        # Fallback for older llama.cpp versions without --single-turn
        fallback_cmd = [
            str(llama_cli_bin),
            "-m",
            str(model_path),
            "-p",
            prompt,
            "-n",
            str(n_predict),
            "--temp",
            "0",
            "--top-k",
            "1",
            "--seed",
            "42",
            *ngl_args,
            "-no-cnv",
            "--no-display-prompt",
        ]
        proc = subprocess.run(
            fallback_cmd,
            input="",
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"llama-cli failed (exit {proc.returncode}): {proc.stderr[-800:]}"
            )
    return clean_llama_cli_output(proc.stdout)


def evaluate_outputs(
    baseline_outputs: list[str],
    candidate_outputs: list[str],
    prompts: list[str],
    optimization_class: str = "A_equivalent",
    min_approx_similarity: float = 0.90,
) -> CorrectnessResult:
    """Compare baseline and candidate outputs according to optimization class."""
    if not prompts:
        raise ValueError("At least one validation prompt is required")
    if len(baseline_outputs) != len(prompts) or len(candidate_outputs) != len(prompts):
        raise ValueError("Output lists must match the length of prompts")

    checks: list[PromptCheck] = []
    for prompt, base_out, cand_out in zip(prompts, baseline_outputs, candidate_outputs):
        exact = base_out == cand_out
        sim = difflib.SequenceMatcher(None, base_out, cand_out).ratio()
        checks.append(
            PromptCheck(
                prompt=prompt,
                baseline_output=base_out,
                candidate_output=cand_out,
                exact_match=exact,
                similarity=round(sim, 4),
            )
        )

    exact_matches = sum(1 for c in checks if c.exact_match)
    sim_mean = round(sum(c.similarity for c in checks) / len(checks), 4)
    non_empty_all = all(bool(c.candidate_output.strip()) for c in checks)

    if optimization_class == "A_equivalent":
        passed = exact_matches == len(checks) and non_empty_all
        reason = (
            f"Class A exact match: {exact_matches}/{len(checks)} prompts matched identically."
            if passed
            else f"Class A failed: only {exact_matches}/{len(checks)} exact matches (mean similarity {sim_mean:.3f})."
        )
    elif optimization_class == "B_approximate":
        passed = sim_mean >= min_approx_similarity and non_empty_all
        reason = (
            f"Class B passed: mean similarity {sim_mean:.3f} >= {min_approx_similarity:.2f}."
            if passed
            else f"Class B failed: mean similarity {sim_mean:.3f} < {min_approx_similarity:.2f}."
        )
    elif optimization_class == "C_algorithmic":
        passed = non_empty_all
        reason = (
            f"Class C smoke check passed ({len(checks)}/{len(checks)} non-empty responses)."
            if passed
            else "Class C failed: candidate produced empty output."
        )
    else:
        raise ValueError(f"Unknown optimization_class: {optimization_class}")

    return CorrectnessResult(
        passed=passed,
        optimization_class=optimization_class,
        prompts_tested=len(checks),
        exact_matches=exact_matches,
        similarity_mean=sim_mean,
        reason=reason,
        details=[asdict(c) for c in checks],
    )


def validate_llama_cli_equivalence(
    baseline_cli_bin: Path,
    candidate_cli_bin: Path,
    model_path: Path,
    optimization_class: str = "A_equivalent",
    prompts: list[str] | None = None,
    n_predict: int = 32,
    n_gpu_layers: int | None = 99,
) -> CorrectnessResult:
    """Run deterministic greedy decoding on baseline vs candidate binaries."""
    test_prompts = prompts or DEFAULT_VALIDATION_PROMPTS
    base_outputs = [
        _run_greedy_generation(
            baseline_cli_bin,
            model_path,
            p,
            n_predict=n_predict,
            n_gpu_layers=n_gpu_layers,
        )
        for p in test_prompts
    ]
    cand_outputs = [
        _run_greedy_generation(
            candidate_cli_bin,
            model_path,
            p,
            n_predict=n_predict,
            n_gpu_layers=n_gpu_layers,
        )
        for p in test_prompts
    ]
    return evaluate_outputs(
        baseline_outputs=base_outputs,
        candidate_outputs=cand_outputs,
        prompts=test_prompts,
        optimization_class=optimization_class,
    )


_STRATA_IDS_RE = re.compile(r"^ids:\s*(.+)$", re.MULTILINE)


def _run_strata_q4_greedy(
    strata_bin: Path,
    model_path: Path,
    ids_csv: str,
    n_predict: int = 32,
    cuda_home: str | None = None,
    timeout: float = 180.0,
) -> str:
    """Run deterministic greedy token-id generation with strata-q4-lite."""
    cmd = [str(strata_bin), "--model", str(model_path)]
    ple = _auto_find_ple_gguf(model_path)
    if ple is not None:
        cmd.extend(["--ple-gguf", str(ple)])
    cmd.extend(["--ids", ids_csv, "--gen", str(n_predict), "--max-ctx", "8192"])
    env = os.environ.copy()
    if cuda_home:
        cuda_lib = str(Path(cuda_home) / "lib64")
        env["LD_LIBRARY_PATH"] = cuda_lib + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"strata-q4-lite correctness check failed (exit {proc.returncode}): {proc.stderr[-800:]}"
        )
    m = _STRATA_IDS_RE.search(proc.stdout)
    return m.group(1).strip() if m else proc.stdout.strip()


def validate_strata_q4_equivalence(
    baseline_bin: Path,
    candidate_bin: Path,
    model_path: Path,
    optimization_class: str = "A_equivalent",
    n_predict: int = 32,
    cuda_home: str | None = None,
) -> CorrectnessResult:
    """Compare deterministic greedy token IDs from baseline vs candidate strata-q4-lite."""
    prompt_ids = [
        _deterministic_token_line(16, seed_offset=1),
        _deterministic_token_line(32, seed_offset=2),
    ]
    labels = [f"ids_len16_seed1", f"ids_len32_seed2"]
    base_outputs = [
        _run_strata_q4_greedy(baseline_bin, model_path, ids, n_predict=n_predict, cuda_home=cuda_home)
        for ids in prompt_ids
    ]
    cand_outputs = [
        _run_strata_q4_greedy(candidate_bin, model_path, ids, n_predict=n_predict, cuda_home=cuda_home)
        for ids in prompt_ids
    ]
    return evaluate_outputs(
        baseline_outputs=base_outputs,
        candidate_outputs=cand_outputs,
        prompts=labels,
        optimization_class=optimization_class,
    )

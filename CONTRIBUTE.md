# Contributing to Crucible

This guide is for developers and engineering agents who are going to **edit, fix, or extend the source code** of this repository.  
If you just want to **use** the harness to run benchmarks, autotuning, or optimizations on engines, see [README.md](README.md).

---

## 1. Non-Negotiable Architectural Principles

1. **Control Plane vs. Execution Plane separation**
   - This repository is the *control plane* (discovery, compilation, measurement, validation, orchestration, and persistence).
   - The source code of target engines (`llama.cpp`, `strata`, etc.) must **never** be versioned here; it lives in external directories (`/tmp/...`) or isolated worktrees under `workspace/worktrees/`.
   - Evaluation criteria (`src/optimizer/evaluation/`), validation (`src/optimizer/validation/`), and official workloads (`configs/*.toml`) must remain impartial and reproducible.

2. **Zero External Python Dependencies**
   - The main runtime must work with the **Python 3.11+ standard library only** (`sqlite3`, `tomllib`, `subprocess`, `urllib`, `unittest`, etc.).
   - Do not add `pip` dependencies (`numpy`, `pyyaml`, `pytest`, `requests`, etc.) to the harness code.

3. **Real Multiplatform Portability**
   - **Never hardcode** CPU/GPU models, CUDA architectures (`sm_86`, etc.), thread counts, machine-specific absolute paths, or single-engine flag lists in generic prompts (`prompts/*.md`).
   - Read real capabilities from `HardwareProfile` (`workspace/hardware_profile.json`).
   - Ensure SQLite persistence and query keys always respect `hardware_fingerprint` and `model_name` to avoid leakage across different machines or models.

---

## 2. Module Map

```text
crucible/
├── optimizer                      # Executable entrypoint (calls optimizer.cli)
├── configs/                       # TOML suites (workloads.toml, agentic_workloads.toml, optimization.toml)
├── prompts/                       # Prompt templates (researcher.md, implementer.md, repair.md, autotuner.md)
├── benchmarks/micro/              # Portable native microbenchmarks (C++17 STREAM Triad + CUDA mem/PCIe)
├── src/optimizer/
│   ├── cli.py                     # Argument parsing and dispatch of all subcommands
│   ├── config.py                  # TOML config loading and WorkspacePaths
│   ├── hardware/                  # OS/CPU/GPU/toolchain probes, microbenchmarks, and TelemetryMonitor
│   ├── adapters/                  # EngineAdapter protocol + registry + llama_cpp, ik_llama_cpp, strata, vllm, custom
│   ├── evaluation/                # Deterministic runner, agentic suite, statistics, paired comparison, and S(E)
│   ├── validation/                # Deterministic correctness (Classes A/B/C) and cognitive quality (quality.py)
│   ├── profiling/                 # nsys / perf / fallback collectors and bottleneck diagnosis
│   ├── sandbox/                   # Isolated Git worktree management and patch generation/application
│   ├── agents/                    # CLI agent runner, researcher, implementer, autotuner (B1)
│   ├── search/                    # BeamSearchSelector, CategoryBandit (UCB1), stalled-scope detector, crossover
│   ├── experiments/               # Experiment lifecycle (propose, evaluate, combine, export-best)
│   ├── orchestrator/              # Autonomous loop with budget control and auto-repair (build and runtime crash)
│   └── storage/                   # SQLite persistence + FTS5 (db.py)
└── tests/                         # Unit test suite (unittest)
```

---

## 3. How to Extend the Harness

### Adding a New `EngineAdapter`

1. Create `src/optimizer/adapters/<new_engine>.py` implementing the `EngineAdapter` protocol defined in [base.py](src/optimizer/adapters/base.py):
   - `engine_type: str`
   - `capabilities() -> EngineCapabilities`
   - `build(engine_name, repo_path, build_dir, hardware, backend, extra_cmake_flags) -> BuildArtifact`
   - `benchmark_workload(artifact, model_path, workload, hardware, repetitions, warmup_runs) -> list[BenchmarkSample]`
2. Derive architecture/GPU flags from `hardware` (`HardwareProfile`), never hardcoded.
3. Set `CCACHE_DIR` inside `build_dir.parent / ".ccache"` so it works in read-only home environments.
4. Register the adapter in [registry.py](src/optimizer/adapters/registry.py).
5. Add unit tests in `tests/` covering registration, flag detection, and output parsing.

### Evolving Agent Prompts (`prompts/`)

- Keep the prompts (`researcher.md`, `implementer.md`, `repair.md`, `autotuner.md`) **agnostic to engine and hardware**.
- Inject concrete data dynamically (hardware profile, VRAM/GPU telemetry, profiling hotspots, attempt history, and the engine's `--help`) instead of baking engine-specific heuristics into the template text.

### SQLite Schema Changes (`src/optimizer/storage/db.py`)

- Always use the `@contextmanager` `_connect()` to guarantee explicit connection closing (avoiding `ResourceWarning` on Python 3.13+).
- Keep migrations backward-compatible (`CREATE TABLE IF NOT EXISTS`, column checks via `PRAGMA table_info` + `ALTER TABLE ADD COLUMN` when needed).
- Filter history queries, runtime configs, and beam search by `hardware_fingerprint` and `model_name`.

---

## 4. Mandatory Verification and Repository Hygiene

Before opening a PR or committing any harness change, run the full test suite and make sure there are no failures or warnings:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Git and Temporary File Rules

- **Do not version** local artifacts (`workspace/`), models (`models/`, `*.gguf`, `*.strata`, `*.safetensors`), or clones of external engines.
- Use `/tmp` or external directories to clone engines for testing and store temporary models.
- Write isolated unit tests (using `tempfile.TemporaryDirectory` and mocks/fakes) that do not depend on GPUs, network, or real models so they can run in CI/locally.

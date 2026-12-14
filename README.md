# Crucible

**Crucible** is an autonomous, portable harness for **hardware discovery**, **reproducible benchmarking**, **agentic runtime autotuning**, and **autonomous code-level optimization** of LLM inference engines (`llama.cpp`, `ik_llama.cpp`, `strata`, `vllm`, and custom engines).

It uses **zero external Python dependencies** (Python 3.11+ standard library only) and is designed to be migrated between machines (Linux, macOS, Windows/WSL2; Intel/AMD/ARM CPUs; NVIDIA, AMD, Apple Silicon, Vulkan, or CPU-only GPUs), keeping builds, hardware profiles, and experiment history isolated per `hardware_fingerprint` and per model in SQLite (`workspace/experiments.db`).

> **Want to modify or extend the harness code?** See [CONTRIBUTE.md](CONTRIBUTE.md).  
> **Are you an autonomous agent?** Start with [AGENTS.md](AGENTS.md).  
> 🇺🇸 English | [Português (pt-BR)](README.pt-BR.md)

---

## Prerequisites

- **Python 3.11+** (no `pip install` or virtualenv required)
- **Git** and the target engine's native toolchain (`cmake`, `ninja` or `make`, C++17/C++20 compiler and, for NVIDIA, CUDA Toolkit / `nvcc`)
- *(Optional)* A **coding agent** in `PATH` for `autotune` / `optimize`: `codex`, `claude`, `opencode`, or a custom command (`--agent-cmd`)
- *(Optional)* **Profilers**: NVIDIA Nsight Systems (`nsys`) or Linux `perf`

---

## Quick Start

### 1. Discover hardware and measure real bandwidth (RAM, VRAM, PCIe, latency)

```bash
./optimizer discover-hardware --measure
```

Generates `workspace/hardware_profile.json` and registers the snapshot in SQLite with a unique machine `fingerprint`. When migrating to another machine, run this command first.

### 2. Register and build a target engine

Keep the engine repository **outside** this tree (e.g., `/tmp/llama.cpp` or `/tmp/strata`):

```bash
# Example: llama.cpp
./optimizer register-engine --type llama_cpp --path /tmp/llama.cpp
./optimizer build-engine --engine llama_cpp --backend auto

# Example: Strata (compiles strata-q4-lite or strata with automatic CUDA architecture)
./optimizer register-engine --type strata --path /tmp/strata
./optimizer build-engine --engine strata --backend auto
```

`--backend auto` detects the best available backend (`cuda`, `metal`, `rocm`, `vulkan`, `cpu`), finds `nvcc` even outside the default `PATH`, and configures the GPU architecture directly from `hardware_profile.json`.

### 3. Run baseline and profiling (default: agentic multi-turn session via OpenAI API)

By default, `./optimizer baseline`, `./optimizer profile`, `./optimizer autotune`, and `./optimizer optimize` use **`configs/agentic_long_session.json`** — a real multi-turn *coding agent* session via `/v1/chat/completions` (with *thinking*, *tool calls* in a side-effect-free virtual repository, and KV prefix reuse), working identically against **Strata**, **`llama-server`**, or any OpenAI-compatible server:

```bash
# Default baseline (multi-turn agentic session via OpenAI API)
./optimizer baseline \
    --engine strata \
    --model /path/to/model.strata

# Default profiling (nsys CUDA + OSRT + CPU over the multi-turn agentic session)
./optimizer profile \
    --engine strata \
    --model /path/to/model.strata

# Alternatively, classic prefill/decode or long-context suites:
./optimizer baseline --engine llama_cpp --model /path/to/model.gguf --config configs/workloads.toml
./optimizer baseline --engine strata --model /path/to/model.strata --config configs/long_context_workloads.toml
./optimizer profile --engine strata --model /path/to/model.strata --classic --prompt-tokens 16384 --output-tokens 1024
```

Each run automatically collects live GPU/VRAM telemetry (`TelemetryMonitor`: VRAM peak, minimum free VRAM, average GPU utilization, temperature, and power) and persists statistics in SQLite.

### 4. Query results

```bash
./optimizer leaderboard
```

---

## Optimization Flows

### Agentic Runtime Autotuning (no recompilation)

Discovers optimal execution-flag combinations by reading the engine's `--help` / CLI parser, `hardware_profile.json`, VRAM/GPU telemetry from previous runs, and (optionally) the web:

```bash
./optimizer autotune \
    --engine llama_cpp \
    --model /path/to/model.gguf \
    --config configs/agentic_workloads.toml \
    --agent codex \
    --web-search \
    --max-trials 5 \
    --min-speedup auto
```

- `--min-speedup auto`: computes an adaptive statistical threshold (based on measured baseline variance, avoiding accepting noise or discarding real gains).
- `--web-search`: enables web search in the agent (e.g., `codex --search exec`).
- For agentic suites with `llama-server`, runs automatic cognitive validation before accepting a configuration.

### Automatic CPU/GPU Profiling

Collects real hotspots of CUDA kernels (`nsys`: `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, `cuda_api_sum`), CPU (`perf`), or a portable fallback, and injects the diagnosis into the researcher agent prompt:

```bash
./optimizer profile \
    --engine llama_cpp \
    --model /path/to/model.gguf \
    --profiler auto
```

### Autonomous Code Optimization Loop (Linear or Beam Search)

Runs full cycles of **research → hypothesis → isolated Git worktree → edit → build (+ automatic build/crash repair) → correctness validation → paired benchmark → decision**:

```bash
# Beam Search strategy (elite population + UCB1 bandit per category + automatic crossover)
./optimizer optimize \
    --engine llama_cpp \
    --model /path/to/model.gguf \
    --config configs/agentic_workloads.toml \
    --agent codex \
    --strategy beam \
    --beam-width 3 \
    --min-speedup auto \
    --max-experiments 10 \
    --max-hours 2.0
```

After a round, visualize the experiment tree or export the winning cumulative patch (filtered by model):

```bash
./optimizer tree --engine llama_cpp
./optimizer export-best --engine llama_cpp --model /path/to/model.gguf --output best.patch
```

### Cognitive and Degeneration Validation

Checks functional quality on JSON tool-calling, coding, mathematical reasoning, QA, and loop/degeneration detection tasks:

```bash
./optimizer validate-quality \
    --engine llama_cpp \
    --model /path/to/model.gguf
```

### Manual Experiments, FTS5 Memory, and Crossover

```bash
# Create an experiment and isolated worktree
./optimizer propose-experiment \
    --engine llama_cpp \
    --hypothesis "Reducing memory traffic in MMVQ improves decode" \
    --change "Use warp-first reduction in the MMVQ kernel" \
    --class A_equivalent \
    --scope ggml-cuda

# Invoke the agent inside the worktree
./optimizer run-agent --exp exp_0001 --agent codex

# Compile, validate, and evaluate against the baseline
./optimizer evaluate-experiment --exp exp_0001 --model /path/to/model.gguf

# Combine two accepted patches (crossover)
./optimizer combine-experiments --exp-a exp_0001 --exp-b exp_0002 --model /path/to/model.gguf

# Search the experiment history (SQLite FTS5)
./optimizer history --query "mmvq"

# Remove a temporary worktree (diff and metrics stay in SQLite)
./optimizer cleanup-worktree --exp exp_0001
```

---

## Long Agentic Sessions & Extended Context (Multi-Engine OpenAI)

To evaluate and profile real long-running agentic work (multiple turns, *thinking*, *tool calls*, KV prefix reuse, and tens of thousands of tokens), the harness includes:

- **`configs/long_context_workloads.toml`**: long-context suite (`8K/512`, `16K/1024`, `32K/512`, `4K/2048`) usable with `./optimizer baseline` and `./optimizer optimize`.
- **`configs/agentic_long_session.json` + `benchmarks/agentic_openai_session.py`**: interactive *coding agent* script over an in-memory virtual repository (5 real bugs `INC-101`..`INC-105`, tools `list_dir`, `read_file`, `grep_search`, `edit_file`, `run_tests`, zero disk writes). **Works against any OpenAI `/v1/chat/completions` server** (`llama-server`, `strata serve.server`, `vLLM`, etc.):

```bash
# Generic example against any OpenAI server (Strata, llama-server, vLLM...)
python3 benchmarks/agentic_openai_session.py \
    --base-url http://127.0.0.1:8080/v1 \
    --model <model-name> \
    --script configs/agentic_long_session.json \
    --max-turns 22 \
    --max-tokens 1024 \
    --target-seconds 300 \
    --json-out workspace/profiles/agentic_openai_report.json
```

- **`benchmarks/agentic_strata_session.py`**: long-duration driver directly over `strata-q4-lite --serve` (`RESUME` / continuous KV+GDN prefix reuse from `4K → 30K` tokens), ideal for 5-minute steady-state profiling with `nsys` + `perf`.

---

## Multi-Engine Support

Engines natively supported via `--type`:

| Type | Engine | Notes |
|---|---|---|
| `llama_cpp` | `llama.cpp` | CMake auto-backend, `llama-bench`, `llama-server`, `llama-cli` |
| `ik_llama_cpp` | `ik_llama.cpp` | Fork with automatic target detection |
| `strata` | `Strata` | Supports `strata-q4-lite` (`.strata`), `strata` CMake and Cargo |
| `vllm` | `vLLM` | Benchmark via vLLM server/CLI |
| `custom` | Any engine | Configurable via `custom_engine.toml` in the target repository |

Side-by-side comparison between engines registered on the same hardware:

```bash
./optimizer compare-engines
./optimizer compare-engines --suite agentic_v1
```

---

## CLI Command Reference

| Command | Purpose |
|---|---|
| `discover-hardware` | Discovers CPU/GPU/RAM/toolchain and runs microbenchmarks (`--measure`) |
| `register-engine` | Registers an external target engine repository |
| `build-engine` | Builds the registered engine for the current hardware |
| `baseline` | Runs a reproducible benchmark suite with telemetry |
| `autotune` | Agentic execution-flag optimization (no recompilation) |
| `profile` | Collects CPU/GPU hotspots (`nsys`, `perf`, fallback) |
| `optimize` | Autonomous code-optimization loop (`linear` or `beam`) |
| `validate-quality` | Validates cognitive quality and absence of degeneration |
| `propose-experiment` | Registers a hypothesis and creates an isolated Git worktree |
| `add-idea` | Saves a prioritized optimization hypothesis to the SQLite backlog (without creating a worktree) |
| `list-ideas` | Lists saved optimization hypotheses ordered by status and priority |
| `update-idea` | Updates status, priority, evidence, or notes on a backlog idea |
| `promote-idea` | Promotes a backlog idea to an isolated experiment worktree (`--parent` or `--from-best`) |
| `run-agent` | Runs a coding agent inside an experiment's worktree |
| `evaluate-experiment` | Compiles, validates, and compares an experiment against the baseline |
| `combine-experiments` | Combines patches from two independent experiments (crossover) |
| `export-best` | Exports the cumulative patch of the best accepted experiment |
| `leaderboard` | Shows registered runs and baselines |
| `compare-engines` | Compares best results across registered engines |
| `tree` | Shows the experiment DAG with scores and status |
| `history` | Queries the experiment memory with full-text search (FTS5) |
| `cleanup-worktree` | Removes an experiment's isolated Git worktree |

---

## Configuration & Artifacts

- `configs/workloads.toml` — default prefill/decode suite (`default_phase1`)
- `configs/agentic_workloads.toml` — isolated multi-turn agentic suite (`agentic_v1`)
- `configs/long_context_workloads.toml` — long-context and sustained-decode suite (`8K–32K` tokens)
- `configs/agentic_long_session.json` — interactive *coding agent* script over a virtual repository (generic OpenAI API)
- `configs/optimization.toml` — general harness parameters
- `workspace/` *(git-ignored)* — `hardware_profile.json`, `experiments.db`, builds in `artifacts/`, and temporary worktrees
- `models/` *(git-ignored)* — suggested local location for downloaded `.gguf` / `.strata` models
- `docs/referencia-pesquisa.md` — the (pt-BR) research notes behind this design

---

## Contributing

Contributions are welcome! See [CONTRIBUTE.md](CONTRIBUTE.md) for the development workflow. The full test suite runs with the standard library only:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

Continuous integration runs the same suite on every push and pull request (Python 3.11 and 3.13).

> **Metric integrity:** during optimization sessions, never modify acceptance criteria, benchmark scripts, official workloads, or the experiment database to inflate metrics — see the inviolable rules in [AGENTS.md](AGENTS.md).

## License

Released under the [MIT License](LICENSE).

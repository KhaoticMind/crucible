# Inference Optimizer Harness (Fase 1 — MVP)

Harness portável (zero dependências externas em Python 3.11+) para **descoberta de hardware** e **baselines reproduzíveis** de engines de inferência LLM (`llama.cpp` e forks compatíveis), projetado para ser migrado facilmente entre diferentes CPUs, GPUs e sistemas operacionais (Linux, macOS, Windows/WSL2).

## Estrutura

```text
engine_harness/
├── optimizer                    # Launcher CLI direto (sem precisar de pip install)
├── pyproject.toml
├── configs/
│   ├── workloads.toml           # Suíte de workloads para baseline
│   └── optimization.toml        # Configurações gerais do harness
├── benchmarks/micro/
│   ├── cpu_mem_bw.cpp           # Microbenchmark portável C++17 (STREAM Triad RAM GB/s)
│   └── cuda_mem_bw.cu           # Microbenchmark CUDA (VRAM GB/s, PCIe H2D/D2H, latência)
├── src/optimizer/
│   ├── hardware/                # Probes Linux/macOS/Windows, microbenchmarks e telemetria
│   ├── adapters/                # Interface EngineAdapter + LlamaCppAdapter
│   ├── evaluation/              # Runner reproduzível + estatísticas + score geométrico
│   ├── storage/                 # Persistência SQLite (workspace/experiments.db)
│   └── cli.py                   # Interface CLI
└── tests/                       # Testes unitários (unittest)
```

## Uso Rápido

### 1. Descobrir hardware (e medir banda real de RAM/VRAM/PCIe)

```bash
./optimizer discover-hardware --measure
```

Gera `workspace/hardware_profile.json` e salva o snapshot em `workspace/experiments.db` com um `fingerprint` único da máquina. Ao migrar o repositório para outra máquina (ex.: Ryzen 7 5700X + RTX 5060 Ti), basta rodar esse comando novamente.

### 2. Registrar e compilar o `llama.cpp`

```bash
./optimizer register-engine --type llama_cpp --path /caminho/para/llama.cpp
./optimizer build-engine --engine llama_cpp --backend auto
```

O `--backend auto` detecta automaticamente o melhor backend (`cuda`, `metal`, `rocm`, `vulkan` ou `cpu`), localiza o `nvcc` mesmo fora do `PATH` padrão (ex.: `/usr/local/cuda/bin`) e configura a arquitetura CUDA (`CMAKE_CUDA_ARCHITECTURES`) conforme a GPU medida.

### 3. Executar baseline reproduzível

```bash
./optimizer baseline \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/workloads.toml
```

Também é possível rodar contra um binário `llama-bench` já compilado:

```bash
./optimizer baseline \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --bench-bin /caminho/para/llama-bench
```

### 4. Consultar histórico de execuções

```bash
./optimizer leaderboard
```

## Fase 2 — Experimentos Isolados (Git Worktrees + Agentes + SQLite FTS5)

```bash
# 1. Propor hipótese e criar worktree Git isolada em workspace/worktrees/exp_0001
./optimizer propose-experiment \
    --engine llama_cpp \
    --hypothesis "Habilitar Flash Attention reduz tráfego de KV cache em contextos longos" \
    --change "Ativar flash attention padrão no caminho CUDA" \
    --class A_equivalent \
    --scope ggml-cuda

# 2. (Opcional) Invocar agente de código (codex, claude, opencode ou custom) dentro da worktree
./optimizer run-agent --exp exp_0001 --agent codex --dry-run

# 3. Compilar worktree, validar corretude, rodar benchmark pareado e decidir aceitar/rejeitar
./optimizer evaluate-experiment \
    --exp exp_0001 \
    --model /caminho/para/modelo.gguf

# 4. Consultar memória experimental (SQLite FTS5)
./optimizer history --query "flash attention"

# 5. Limpar worktree após avaliação (diff e resultados permanecem no SQLite)
./optimizer cleanup-worktree --exp exp_0001
```

## Fase 3 — Loop Autônomo de Otimização

```bash
# Executar ciclo autônomo dentro de orçamento (pesquisa -> worktree -> edição -> build/repair -> validação -> benchmark)
./optimizer optimize \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --agent codex \
    --max-experiments 10 \
    --max-hours 2.0

# Exportar o patch cumulativo da melhor versão aceita
./optimizer export-best --engine llama_cpp --output best.patch
```

## Fase 4 — Profiling Automático de CPU/GPU

```bash
# Coletar hotspots de kernels CUDA (nsys), CPU (perf) ou fallback portável
# Os hotspots são salvos no SQLite e injetados automaticamente no prompt do Researcher na Fase 3
./optimizer profile \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --profiler auto
```

## Fase 5 — Busca em Árvore (Beam Search + Bandit + Crossover)

```bash
# Otimização com Beam Search (população elite + UCB1 por categoria + crossover automático)
./optimizer optimize \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --agent codex \
    --strategy beam \
    --beam-width 3 \
    --max-experiments 10

# Visualizar o DAG de experimentos com scores e status
./optimizer tree --engine llama_cpp

# Combinar manualmente dois patches independentes aceitos
./optimizer combine-experiments --exp-a exp_0001 --exp-b exp_0002 --model /caminho/para/modelo.gguf
```

## Benchmarks Agênticos Isolados + Limiar Adaptativo + Validação de Qualidade

```bash
# Baseline multi-turno isolado (prefix caching, tool-calling, coding, raciocínio via llama-server)
./optimizer baseline \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/agentic_workloads.toml

# Otimização usando a suíte agêntica e limiar de speedup adaptativo estatístico (--min-speedup auto)
./optimizer optimize \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/agentic_workloads.toml \
    --agent codex \
    --min-speedup auto \
    --max-experiments 5

# Validar qualidade cognitiva e detectar degeneração (tool JSON, coding, matemática, QA, perplexidade)
./optimizer validate-quality \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf

# Autotune agêntico de flags de execução (estágio B1, sem recompilar)
./optimizer autotune \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/agentic_workloads.toml \
    --agent codex \
    --web-search \
    --max-trials 5
```

## Fase 6 — Múltiplas Engines (`llama_cpp`, `ik_llama_cpp`, `strata`, `vllm`, `custom`)

```bash
# Registrar engines adicionais (Strata, vLLM ou engine custom via custom_engine.toml)
./optimizer register-engine --type strata --path /caminho/para/strata
./optimizer register-engine --type vllm --path /caminho/para/vllm
./optimizer register-engine --type custom --path /caminho/para/minha-engine --name custom_moe

# Comparar melhores resultados lado a lado entre engines no mesmo hardware/modelo
./optimizer compare-engines --suite agentic_v1

# Exportar o melhor patch filtrado por modelo específico
./optimizer export-best --engine llama_cpp --model /caminho/para/modelo.gguf --output best.patch
```

## Testes

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

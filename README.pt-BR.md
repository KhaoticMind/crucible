# Crucible — Harness de Otimização de Inferência

🇺🇸 [English](README.md) | **Português (pt-BR)**

Harness autônomo e portável (**zero dependências Python externas**, apenas biblioteca padrão do Python 3.11+) para **descoberta de hardware**, **benchmarks reproduzíveis**, **autotuning agêntico de runtime** e **otimização autônoma de código** em engines de inferência LLM (`llama.cpp`, `ik_llama.cpp`, `strata`, `vllm` e engines customizadas).

Projetado para ser migrado entre máquinas diferentes (Linux, macOS, Windows/WSL2; CPUs Intel/AMD/ARM; GPUs NVIDIA, AMD, Apple Silicon, Vulkan ou CPU-only), mantendo builds, perfis de hardware e históricos isolados por `hardware_fingerprint` e por modelo em SQLite (`workspace/experiments.db`).

> **Quer modificar ou estender o código do harness?** Consulte [CONTRIBUTE.md](CONTRIBUTE.md).  
> **É um agente autônomo?** Comece por [AGENTS.md](AGENTS.md).

---

## Pré-requisitos

- **Python 3.11+** (sem necessidade de `pip install` ou virtualenv)
- **Git** e toolchain nativa da engine alvo (`cmake`, `ninja` ou `make`, compilador C++17/C++20 e, para NVIDIA, CUDA Toolkit / `nvcc`)
- *(Opcional)* **Agente de código** instalado no `PATH` para `autotune` / `optimize`: `codex`, `claude`, `opencode` ou comando customizado (`--agent-cmd`)
- *(Opcional)* **Profilers**: NVIDIA Nsight Systems (`nsys`) ou Linux `perf`

---

## Início Rápido

### 1. Descobrir hardware e medir banda real (RAM, VRAM, PCIe, latência)

```bash
./optimizer discover-hardware --measure
```

Gera `workspace/hardware_profile.json` e registra o snapshot no SQLite com um `fingerprint` único da máquina. Ao migrar para outra máquina, rode este comando primeiro.

### 2. Registrar e compilar uma engine alvo

Mantenha o repositório da engine **fora** desta árvore (ex.: `/tmp/llama.cpp` ou `/tmp/strata`):

```bash
# Exemplo: llama.cpp
./optimizer register-engine --type llama_cpp --path /tmp/llama.cpp
./optimizer build-engine --engine llama_cpp --backend auto

# Exemplo: Strata (compila strata-q4-lite ou strata com arquitetura CUDA automática)
./optimizer register-engine --type strata --path /tmp/strata
./optimizer build-engine --engine strata --backend auto
```

O `--backend auto` detecta o melhor backend disponível (`cuda`, `metal`, `rocm`, `vulkan`, `cpu`), encontra `nvcc` mesmo fora do `PATH` padrão e configura a arquitetura de GPU diretamente a partir do `hardware_profile.json`.

### 3. Executar baseline e profiling (padrão: sessão agêntica multi-turno via API OpenAI)

Por padrão, `./optimizer baseline`, `./optimizer profile`, `./optimizer autotune` e `./optimizer optimize` usam **`configs/agentic_long_session.json`** — uma sessão real de *coding agent* multi-turno via `/v1/chat/completions` (com *thinking*, *tool calls* em repositório virtual sem efeitos colaterais em disco, e reaproveitamento de KV prefix), funcionando identicamente contra **Strata**, **`llama-server`** ou qualquer servidor compatível com OpenAI:

```bash
# Baseline padrão (sessão agêntica multi-turno via API OpenAI)
./optimizer baseline \
    --engine strata \
    --model /caminho/para/modelo.strata

# Profiling padrão (nsys CUDA + OSRT + CPU sobre a sessão agêntica multi-turno)
./optimizer profile \
    --engine strata \
    --model /caminho/para/modelo.strata

# Alternativamente, suítes clássicas de prefill/decode ou contexto longo:
./optimizer baseline --engine llama_cpp --model /caminho/para/modelo.gguf --config configs/workloads.toml
./optimizer baseline --engine strata --model /caminho/para/modelo.strata --config configs/long_context_workloads.toml
./optimizer profile --engine strata --model /caminho/para/modelo.strata --classic --prompt-tokens 16384 --output-tokens 1024
```

Cada execução coleta automaticamente telemetria ao vivo de GPU/VRAM (`TelemetryMonitor`: pico de VRAM, VRAM livre mínima, utilização média de GPU, temperatura e potência) e persiste estatísticas no SQLite.

### 4. Consultar resultados

```bash
./optimizer leaderboard
```

---

## Fluxos de Otimização

### Autotuning Agêntico de Runtime (sem recompilar)

Descobre combinações ótimas de flags de execução lendo o `--help` / parser de CLI da engine, o `hardware_profile.json`, a telemetria de VRAM/GPU dos testes anteriores e (opcionalmente) busca na web:

```bash
./optimizer autotune \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/agentic_workloads.toml \
    --agent codex \
    --web-search \
    --max-trials 5 \
    --min-speedup auto
```

- `--min-speedup auto`: calcula limiar estatístico adaptativo (baseado na variância medida do baseline, evitando aceitar ruído ou descartar ganhos reais).
- `--web-search`: habilita busca na web no agente (ex.: `codex --search exec`).
- Em suítes agênticas com `llama-server`, roda validação cognitiva automática antes de aceitar uma configuração.

### Profiling Automático de CPU/GPU

Coleta hotspots reais de kernels CUDA (`nsys`: `cuda_gpu_kern_sum`, `cuda_gpu_mem_time_sum`, `cuda_api_sum`), CPU (`perf`) ou fallback portável, e injeta o diagnóstico no prompt do agente pesquisador:

```bash
./optimizer profile \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --profiler auto
```

### Loop Autônomo de Otimização de Código (Linear ou Beam Search)

Executa ciclos completos de **pesquisa → hipótese → worktree Git isolada → edição → build (+ auto-reparo de build/crash) → validação de corretude → benchmark pareado → decisão**:

```bash
# Estratégia Beam Search (população elite + bandit UCB1 por categoria + crossover automático)
./optimizer optimize \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/agentic_workloads.toml \
    --agent codex \
    --strategy beam \
    --beam-width 3 \
    --min-speedup auto \
    --max-experiments 10 \
    --max-hours 2.0
```

Após a rodada, visualize a árvore de experimentos ou exporte o patch cumulativo vencedor (filtrado por modelo):

```bash
./optimizer tree --engine llama_cpp
./optimizer export-best --engine llama_cpp --model /caminho/para/modelo.gguf --output best.patch
```

### Validação Cognitiva e de Degeneração

Verifica qualidade funcional em tarefas de tool-calling JSON, coding, raciocínio matemático, QA e detecção de loops/degeneração:

```bash
./optimizer validate-quality \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf
```

### Experimentos Manuais, Memória FTS5 e Crossover

```bash
# Criar experimento e worktree isolada
./optimizer propose-experiment \
    --engine llama_cpp \
    --hypothesis "Reduzir tráfego de memória em MMVQ melhora decode" \
    --change "Usar redução warp-first no kernel MMVQ" \
    --class A_equivalent \
    --scope ggml-cuda

# Invocar agente na worktree
./optimizer run-agent --exp exp_0001 --agent codex

# Compilar, validar e avaliar contra o baseline
./optimizer evaluate-experiment --exp exp_0001 --model /caminho/para/modelo.gguf

# Combinar dois patches aceitos (crossover)
./optimizer combine-experiments --exp-a exp_0001 --exp-b exp_0002 --model /caminho/para/modelo.gguf

# Pesquisar histórico experimental (SQLite FTS5)
./optimizer history --query "mmvq"

# Remover worktree temporária (diff e métricas continuam no SQLite)
./optimizer cleanup-worktree --exp exp_0001
```

---

## Sessões Agênticas Longas e Contexto Extenso (Multi-Engine OpenAI)

Para avaliar e perfilar trabalho agêntico real de longa duração (múltiplos turnos, *thinking*, *tool calls*, reaproveitamento de KV prefix e dezenas de milhares de tokens), o harness inclui:

- **`configs/long_context_workloads.toml`**: suíte de contexto longo (`8K/512`, `16K/1024`, `32K/512`, `4K/2048`) utilizável com `./optimizer baseline` e `./optimizer optimize`.
- **`configs/agentic_long_session.json` + `benchmarks/agentic_openai_session.py`**: roteiro interativo de *coding agent* sobre um repositório virtual em memória (5 bugs reais `INC-101`..`INC-105`, ferramentas `list_dir`, `read_file`, `grep_search`, `edit_file`, `run_tests`, zero escrita em disco). **Funciona contra qualquer servidor OpenAI `/v1/chat/completions`** (`llama-server`, `strata serve.server`, `vLLM`, etc.):

```bash
# Exemplo genérico contra qualquer servidor OpenAI (Strata, llama-server, vLLM...)
python3 benchmarks/agentic_openai_session.py \
    --base-url http://127.0.0.1:8080/v1 \
    --model <nome-do-modelo> \
    --script configs/agentic_long_session.json \
    --max-turns 22 \
    --max-tokens 1024 \
    --target-seconds 300 \
    --json-out workspace/profiles/agentic_openai_report.json
```

- **`benchmarks/agentic_strata_session.py`**: driver de longa duração direto sobre `strata-q4-lite --serve` (`RESUME` / KV+GDN prefix reuse contínuo de `4K → 30K` tokens), ideal para profiling `nsys` + `perf` de 5 minutos em steady-state.

---

## Suporte Multi-Engine

Engines suportadas nativamente via `--type`:

| Tipo | Engine | Notas |
|---|---|---|
| `llama_cpp` | `llama.cpp` | CMake auto-backend, `llama-bench`, `llama-server`, `llama-cli` |
| `ik_llama_cpp` | `ik_llama.cpp` | Fork compatível com detecção automática de targets |
| `strata` | `Strata` | Suporta `strata-q4-lite` (`.strata`), `strata` CMake e Cargo |
| `vllm` | `vLLM` | Benchmark via servidor/CLI vLLM |
| `custom` | Qualquer engine | Configurável via `custom_engine.toml` no repositório alvo |

Comparação lado a lado entre engines registradas no mesmo hardware:

```bash
./optimizer compare-engines
./optimizer compare-engines --suite agentic_v1
```

---

## Referência de Comandos CLI

| Comando | Função |
|---|---|
| `discover-hardware` | Descobre CPU/GPU/RAM/toolchain e executa microbenchmarks (`--measure`) |
| `register-engine` | Registra um repositório externo de engine alvo |
| `build-engine` | Compila a engine registrada para o hardware atual |
| `baseline` | Executa suíte de benchmark reproduzível com telemetria |
| `autotune` | Otimização agêntica de flags de execução (sem recompilar) |
| `profile` | Coleta hotspots de CPU/GPU (`nsys`, `perf`, fallback) |
| `optimize` | Loop autônomo de otimização de código (`linear` ou `beam`) |
| `validate-quality` | Valida qualidade cognitiva e ausência de degeneração |
| `propose-experiment` | Registra hipótese e cria Git worktree isolada |
| `run-agent` | Executa agente de código dentro da worktree de um experimento |
| `evaluate-experiment` | Compila, valida e compara experimento contra o baseline |
| `combine-experiments` | Combina patches de dois experimentos independentes (crossover) |
| `export-best` | Exporta o patch cumulativo do melhor experimento aceito |
| `leaderboard` | Exibe execuções e baselines registrados |
| `compare-engines` | Compara os melhores resultados entre engines registradas |
| `tree` | Exibe o DAG de experimentos com scores e status |
| `history` | Consulta a memória experimental com busca full-text (FTS5) |
| `cleanup-worktree` | Remove a Git worktree isolada de um experimento |

---

## Configurações e Artefatos

- `configs/workloads.toml` — suíte padrão de prefill/decode (`default_phase1`)
- `configs/agentic_workloads.toml` — suíte agêntica multi-turno isolada (`agentic_v1`)
- `configs/long_context_workloads.toml` — suíte de contexto longo e decode sustentado (`8K–32K` tokens)
- `configs/agentic_long_session.json` — roteiro interativo de *coding agent* em repositório virtual (OpenAI API genérico)
- `configs/optimization.toml` — parâmetros gerais do harness
- `workspace/` *(ignorado pelo Git)* — `hardware_profile.json`, `experiments.db`, builds em `artifacts/` e worktrees temporárias
- `models/` *(ignorado pelo Git)* — local sugerido para modelos `.gguf` / `.strata` baixados localmente
- `docs/referencia-pesquisa.md` — as notas de pesquisa que inspiraram este design

---

## Contribuindo

Contribuições são bem-vindas! Consulte [CONTRIBUTE.md](CONTRIBUTE.md) para o fluxo de desenvolvimento. A suíte de testes completa roda apenas com a biblioteca padrão:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

A integração contínua executa a mesma suíte a cada push e pull request (Python 3.11 e 3.13).

> **Integridade de métricas:** durante sessões de otimização, nunca modifique critérios de aceitação, scripts de benchmark, workloads oficiais ou o banco de experimentos para inflar métricas — veja as regras invioláveis em [AGENTS.md](AGENTS.md).

## Licença

Distribuído sob a [Licença MIT](LICENSE).


# AGENTS.md — Inference Optimizer Harness

Este repositório é a **engine de descoberta e otimização autônoma** (*control plane*) para otimizar engines de inferência LLM (`llama.cpp`, `ik_llama.cpp`, `strata`, etc.) em função do hardware real, do modelo e do workload.

## 1. Princípio Fundamental: Separação Control Plane vs. Execution Plane

- **Control Plane (este diretório):**
  - Responsável por descobrir o hardware, compilar artefatos, executar benchmarks reproduzíveis, validar corretude e persistir histórico em SQLite (`workspace/experiments.db`).
  - **Regra para agentes otimizadores:** Durante sessões de otimização de uma engine, **NUNCA modifique** os critérios de aceitação, os scripts de benchmark (`src/optimizer/evaluation/`), os workloads oficiais (`configs/workloads.toml`) ou o banco de histórico para inflar métricas.
- **Execution Plane (repositório da engine alvo, ex.: `/tmp/llama.cpp` ou `workspace/worktrees/`):**
  - O código-fonte da engine alvo deve ficar **fora** da árvore de código do harness (em diretório externo, `/tmp`, ou Git worktrees isoladas).
  - Todas as modificações de código, kernels CUDA/CPU e flags de compilação devem ser testadas de forma isolada e avaliadas exclusivamente via CLI do harness.

## 2. Portabilidade e Reuso Multiplataforma

Este harness foi projetado para ser migrado entre máquinas diferentes (Linux, macOS, Windows/WSL2; CPUs Intel/AMD/ARM; GPUs NVIDIA/AMD/Apple/Vulkan ou CPU-only):

- **Zero dependências Python externas** no runtime principal (somente biblioteca padrão do Python 3.11+).
- **Nunca faça hardcode** de modelos de CPU, GPU, `CMAKE_CUDA_ARCHITECTURES`, número de threads ou caminhos absolutos de máquina específica.
- Sempre leia as capacidades reais a partir de `workspace/hardware_profile.json` (gerado por `./optimizer discover-hardware --measure`).
- Ao migrar para uma nova máquina, execute `./optimizer discover-hardware --measure` primeiro; o harness gera um novo `fingerprint` de hardware e mantém os builds e baselines separados por máquina no SQLite.

## 3. Fluxo de Trabalho Padrão (Fase 1 — MVP)

```bash
# 1. Descobrir hardware estático + medir banda real (RAM, VRAM, PCIe, latência)
./optimizer discover-hardware --measure

# 2. Registrar a engine alvo (em diretório externo ou /tmp)
./optimizer register-engine --type llama_cpp --path /caminho/para/llama.cpp

# 3. Compilar a engine para o hardware atual (detecção automática de backend e arch)
./optimizer build-engine --engine llama_cpp --backend auto

# 4. Executar baseline reproduzível com telemetria e estatísticas
./optimizer baseline \
    --engine llama_cpp \
    --model /caminho/para/modelo.gguf \
    --config configs/workloads.toml

# 5. Consultar resultados registrados
./optimizer leaderboard
```

## 4. Diretrizes para Agentes de Engenharia (Desenvolvimento do Harness)

- **Estrutura de módulos:**
  - `src/optimizer/hardware/` — probes multiplataforma, microbenchmarks e telemetria.
  - `src/optimizer/adapters/` — protocolo `EngineAdapter` e adapters específicos por engine.
  - `src/optimizer/evaluation/` — runner determinístico, estatísticas, comparação pareada e função objetivo `S(E)`.
  - `src/optimizer/validation/` — validação de corretude (classes A/B/C).
  - `src/optimizer/sandbox/` — gerenciamento de Git worktrees isoladas e patches.
  - `src/optimizer/agents/` — integração com agentes (`codex`, `claude`, `opencode`, `custom`) e geração de hipóteses.
  - `src/optimizer/experiments/` — ciclo de vida de experimentos e exportação do melhor patch.
  - `src/optimizer/orchestrator/` — loop autônomo com controle de orçamento e auto-reparo de build.
  - `src/optimizer/storage/` — camada SQLite + FTS5 (`workspace/experiments.db`).
  - `benchmarks/micro/` — microbenchmarks nativos portáveis (C++17 / CUDA).
- **Verificação obrigatória após alterações no harness:**
  ```bash
  PYTHONPATH=src python3 -m unittest discover -s tests -v
  ```
- **Organização de arquivos temporários:**
  - Downloads de engines (`llama.cpp`) e modelos (`.gguf`) usados para teste devem ficar em `/tmp` ou diretório externo (não versionar binários ou modelos pesados neste repositório).
  - Artefatos gerados localmente (`workspace/`) não devem ser commitados no Git.

## 5. Ciclo Experimental (Fases 2+)

Quando o harness operar em ciclo autônomo de otimização:
1. Consultar `workspace/hardware_profile.json` e o histórico em `workspace/experiments.db`.
2. Formular uma **hipótese explícita e testável** antes de editar código da engine.
3. Aplicar a mudança em uma worktree isolada da engine alvo.
4. Compilar e avaliar com o runner do harness (comparação pareada contra o baseline do mesmo `hardware_fingerprint`).
5. Registrar o resultado (melhoria, regressão ou falha) sem sobrescrever a baseline de referência.

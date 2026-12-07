# AGENTS.md — Inference Optimizer Harness

Este repositório é o **control plane** de descoberta, benchmark, autotuning e otimização autônoma para engines de inferência LLM (`llama.cpp`, `ik_llama.cpp`, `strata`, `vllm`, etc.).

## Roteamento Rápido: Qual Documento Ler Primeiro?

| Seu objetivo nesta sessão | Documento obrigatório |
|---|---|
| **Usar o harness** (descobrir hardware, compilar engines, rodar baselines, profiling, autotuning, loops de otimização ou comparar engines) | Leia **[README.md](README.md)** |
| **Editar ou desenvolver o código do harness** (adicionar adapters, corrigir bugs, alterar avaliação/busca/prompts/SQLite ou escrever testes) | Leia **[CONTRIBUTE.md](CONTRIBUTE.md)** |

---

## Regras Invioláveis para Todos os Agentes

1. **Separação Control Plane vs. Execution Plane:**
   - **Control Plane (este diretório):** descoberta de hardware, build, benchmark, validação, orquestração e memória em SQLite (`workspace/experiments.db`).
   - **Execution Plane (repositório da engine alvo, ex.: `/tmp/llama.cpp`, `/tmp/strata` ou `workspace/worktrees/`):** código-fonte da engine alvo fica sempre **fora** desta árvore e é modificado apenas em worktrees isoladas.
   - **Integridade de métricas:** durante sessões de otimização de uma engine, **NUNCA modifique** critérios de aceitação, scripts de benchmark (`src/optimizer/evaluation/`), validadores (`src/optimizer/validation/`), workloads oficiais (`configs/*.toml`) ou o banco `workspace/experiments.db` para inflar métricas.

2. **Portabilidade e Zero Dependências Externas:**
   - Apenas biblioteca padrão do **Python 3.11+** no runtime do harness (sem pacotes `pip`).
   - **Nunca faça hardcode** de CPU, GPU, `CMAKE_CUDA_ARCHITECTURES`, número de threads, caminhos absolutos da máquina atual ou listas de flags específicas de engine em prompts genéricos.
   - Sempre leia capacidades reais de `workspace/hardware_profile.json` (gerado por `./optimizer discover-hardware --measure`).

3. **Ciclo Experimental Disciplinado:**
   - Consulte `workspace/hardware_profile.json` e `workspace/experiments.db` antes de propor mudanças.
   - Formule uma **hipótese explícita e testável** antes de editar código da engine.
   - Avalie mudanças em worktrees isoladas com comparação pareada contra o baseline do mesmo `hardware_fingerprint` e `model_name`, sem sobrescrever a baseline de referência.

4. **Verificação Obrigatória após Alterações no Harness:**
   ```bash
   PYTHONPATH=src python3 -m unittest discover -s tests -v
   ```
   Não versione `workspace/`, `models/` ou binários/modelos pesados.

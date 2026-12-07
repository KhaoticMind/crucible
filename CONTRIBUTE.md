# Contribuindo para o Inference Optimizer Harness

Este guia é destinado a desenvolvedores e agentes de engenharia que vão **editar, corrigir ou estender o código-fonte** deste repositório.  
Se você quer apenas **usar** o harness para rodar benchmarks, autotuning ou otimizações em engines, consulte [README.md](README.md).

---

## 1. Princípios Arquiteturais Inegociáveis

1. **Separação Control Plane vs. Execution Plane**
   - Este repositório é o *control plane* (descoberta, compilação, medição, validação, orquestração e persistência).
   - O código-fonte das engines alvo (`llama.cpp`, `strata`, etc.) **nunca** deve ser versionado aqui; ele vive em diretórios externos (`/tmp/...`) ou worktrees isoladas em `workspace/worktrees/`.
   - Os critérios de avaliação (`src/optimizer/evaluation/`), validação (`src/optimizer/validation/`) e workloads oficiais (`configs/*.toml`) devem ser imparciais e reproduzíveis.

2. **Zero Dependências Python Externas**
   - O runtime principal deve funcionar com **apenas a biblioteca padrão do Python 3.11+** (`sqlite3`, `tomllib`, `subprocess`, `urllib`, `unittest`, etc.).
   - Não adicione dependências de `pip` (`numpy`, `pyyaml`, `pytest`, `requests`, etc.) ao código do harness.

3. **Portabilidade Multiplataforma Real**
   - **Nunca faça hardcode** de modelos de CPU/GPU, arquiteturas CUDA (`sm_86`, etc.), contagem de threads, caminhos absolutos específicos de máquina ou listas de flags específicas de uma única engine em prompts genéricos (`prompts/*.md`).
   - Leia capacidades reais de `HardwareProfile` (`workspace/hardware_profile.json`).
   - Garanta que chaves de persistência e consulta no SQLite sempre respeitem `hardware_fingerprint` e `model_name` para evitar vazamento entre máquinas ou modelos diferentes.

---

## 2. Mapa de Módulos

```text
engine_harness/
├── optimizer                      # Entrypoint executável (chama optimizer.cli)
├── configs/                       # Suítes TOML (workloads.toml, agentic_workloads.toml, optimization.toml)
├── prompts/                       # Templates de prompts (researcher.md, implementer.md, repair.md, autotuner.md)
├── benchmarks/micro/              # Microbenchmarks nativos portáveis (C++17 STREAM Triad + CUDA mem/PCIe)
├── src/optimizer/
│   ├── cli.py                     # Parsing de argumentos e despacho de todos os subcomandos
│   ├── config.py                  # Carregamento de configs TOML e WorkspacePaths
│   ├── hardware/                  # Probes OS/CPU/GPU/toolchain, microbenchmarks e TelemetryMonitor
│   ├── adapters/                  # Protocolo EngineAdapter + registry + llama_cpp, ik_llama_cpp, strata, vllm, custom
│   ├── evaluation/                # Runner determinístico, suíte agêntica, estatísticas, comparação pareada e S(E)
│   ├── validation/                # Corretude determinística (Classes A/B/C) e qualidade cognitiva (quality.py)
│   ├── profiling/                 # Coletores nsys / perf / fallback e diagnóstico de gargalos
│   ├── sandbox/                   # Gerenciamento de Git worktrees isoladas e geração/aplicação de patches
│   ├── agents/                    # Runner de agentes CLI, researcher, implementer, autotuner (B1)
│   ├── search/                    # BeamSearchSelector, CategoryBandit (UCB1), stalled-scope detector, crossover
│   ├── experiments/               # Ciclo de vida de experimentos (propose, evaluate, combine, export-best)
│   ├── orchestrator/              # Loop autônomo com controle de orçamento e auto-reparo (build e runtime crash)
│   └── storage/                   # Persistência SQLite + FTS5 (db.py)
└── tests/                         # Suíte de testes unitários (unittest)
```

---

## 3. Como Estender o Harness

### Adicionar um novo `EngineAdapter`

1. Crie `src/optimizer/adapters/<nova_engine>.py` implementando o protocolo `EngineAdapter` definido em [base.py](src/optimizer/adapters/base.py):
   - `engine_type: str`
   - `capabilities() -> EngineCapabilities`
   - `build(engine_name, repo_path, build_dir, hardware, backend, extra_cmake_flags) -> BuildArtifact`
   - `benchmark_workload(artifact, model_path, workload, hardware, repetitions, warmup_runs) -> list[BenchmarkSample]`
2. Derive flags de arquitetura/GPU a partir de `hardware` (`HardwareProfile`), nunca hardcoded.
3. Configure `CCACHE_DIR` dentro de `build_dir.parent / ".ccache"` para funcionar em ambientes com home somente-leitura.
4. Registre o adapter em [registry.py](src/optimizer/adapters/registry.py).
5. Adicione testes unitários em `tests/` cobrindo registro, detecção de flags e parsing de saída.

### Evoluir Prompts de Agentes (`prompts/`)

- Mantenha os prompts (`researcher.md`, `implementer.md`, `repair.md`, `autotuner.md`) **agnósticos à engine e ao hardware**.
- Injete dados concretos dinamicamente (perfil de hardware, telemetria de VRAM/GPU, hotspots de profiling, histórico de tentativas e `--help` da engine) em vez de fixar heurísticas específicas no texto do template.

### Alterações no Banco SQLite (`src/optimizer/storage/db.py`)

- Sempre use o `@contextmanager` `_connect()` para garantir fechamento explícito das conexões (evitando `ResourceWarning` no Python 3.13+).
- Mantenha migrações retrocompatíveis (`CREATE TABLE IF NOT EXISTS`, verificação de colunas via `PRAGMA table_info` + `ALTER TABLE ADD COLUMN` quando necessário).
- Filtre consultas de histórico, configs de runtime e beam search por `hardware_fingerprint` e `model_name`.

---

## 4. Verificação Obrigatória e Higiene do Repositório

Antes de abrir PR ou commitar qualquer alteração no harness, execute a suíte completa de testes e verifique que não há falhas nem warnings:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

### Regras de Git e Arquivos Temporários

- **Não versione** artefatos locais (`workspace/`), modelos (`models/`, `*.gguf`, `*.strata`, `*.safetensors`) ou clones de engines externas.
- Use `/tmp` ou diretórios externos para clonar engines de teste e armazenar modelos temporários.
- Escreva testes unitários isolados (usando `tempfile.TemporaryDirectory` e mocks/fakes) que não dependam de GPU, rede ou modelos reais para rodar no CI/localmente.

# Referência de Pesquisa — Otimização Autônoma de Engines de Inferência LLM

> **O que é este documento.** Notas de pesquisa de dezembro de 2026 que originaram o design do Crucible
> (este repositório). Originalmente uma discussão exploratória entre usuário e um assistente de IA; foi
> formatada e atualizada em 2026-12-12 com as medições reais do hardware local
> (`workspace/hardware_profile.json`) e com uma nota sobre o estado atual da implementação.
>
> **Aviso.** Os ganhos citados de terceiros são resultados **reportados por seus próprios autores**, não
> reproduções independentes. As faixas de ganho estimadas aqui são hipóteses de trabalho, não medições.

> **Pergunta original que originou estas notas:** *"Se você estivesse num harness num desktop e eu pedisse
> pra você criar uma engine de inferência LLM ou otimizar uma existente (llama.cpp, vLLM, Strata, etc.) para
> um único processador/placa de vídeo/ram, você vê algum ganho? Procure na internet sobre criações recentes
> e otimizações desse tipo."*

**Resposta curta:** sim — há potencial real de ganhos relevantes, especialmente se o objetivo for abandonar
a generalidade das engines atuais e otimizar agressivamente para uma única configuração de hardware, uma
família de modelos e um perfil de utilização.

Mais interessante ainda é fazer isso por meio de um agente com acesso direto ao hardware, compiladores,
profilers, código-fonte e benchmarks, operando em um ciclo de experimentação autônoma. O agente não precisaria
acertar a otimização de primeira: poderia formular hipóteses, implementá-las, medir os resultados, descartar
regressões e acumular melhorias. As pesquisas e implementações publicadas em 2026 indicam que essa abordagem
já é tecnicamente viável, inclusive quando comparada com código otimizado manualmente.

---

## 1. Projetos recentes que demonstram essa possibilidade

Existem duas linhas de trabalho particularmente relevantes: a construção de engines especializadas e a
utilização de agentes de IA para otimização de código computacional de alto desempenho.

### 1.1. InferenceKit — agentes criando engines de inferência

*Projeto open source — novembro de 2026.*

O InferenceKit é provavelmente o projeto mais próximo do que está sendo proposto. Ele transforma um coding
agent em um engenheiro de inferência, permitindo que o agente desenvolva kernels, modifique engines e valide
experimentalmente as otimizações.

Alguns resultados publicados pelo próprio projeto:

| Modelo | Hardware | Ganho | Agente |
|---|---|---|---|
| Gemma 4 26B-A4B NVFP4 | RTX 5090 | 1,33x | Claude Opus 5.5 |
| Qwen3-8B FP8 | RTX 5090 | 1,22x | Claude Opus 5.5 |
| Drama3 Speech | Apple M4 | 1,11x | GPT-6.1 |
| LTX-2.5 | RTX PRO 6000 | 1,25x | Claude Opus 5.5 |

No caso do Qwen3-8B, o agente desenvolveu kernels FP8 especializados para multiplicação matriz-vetor,
implementou CUDA Graphs para o decode e realizou fusão de operações de atenção. O resultado foi 22% superior
ao vLLM com FlashInfer, sem speculative decoding.

O caso do Gemma é ainda mais interessante: o agente desenvolveu kernels NVFP4 para MoE com batch unitário,
um sampler especializado e reorganização dos pesos sem perdas.

O projeto também publicou o custo computacional das sessões:

| Modelo | Tempo de execução do agente | Custo estimado |
|---|---|---|
| Qwen3-8B | 10 horas | US$ 125 |
| Gemma 4 26B-A4B | 19 horas | US$ 199 |
| Drama3 Speech | 70 horas | US$ 475 |

São resultados reportados pelos desenvolvedores, não reproduções independentes. Entretanto, demonstram
exatamente o tipo de engenharia autônoma em consideração.

### 1.2. KernelShift — agentes modificando o próprio llama.cpp

*Pesquisa — novembro de 2026.*

O KernelShift avaliou coding agents em 99 kernels extraídos de projetos reais, incluindo llama.cpp, ncnn e
KleidiAI. Os resultados incluem:

- Até **2,74x** sobre kernels SIMD de bibliotecas de propósito geral.
- Entre **1,3x e 1,6x** de aceleração no prefill de dois LLMs, comparativamente ao caminho otimizado do
  llama.cpp.
- Desempenho **inferior ao de especialistas humanos** em algumas extensões mais sofisticadas, como SME2.

É uma evidência importante porque não se restringe a operações matemáticas isoladas: contempla a integração
dos kernels à inferência do modelo.

### 1.3. Strata — especialização de engines para MoE

*Benchmark publicado em 27 de novembro de 2026 (Atomic Chat).*

Um benchmark realizado pela Atomic Chat comparou o Strata com o llama.cpp utilizando o mesmo arquivo GGUF do
Inkling 2 Mini, quantizado em UD-IQ3_XXS, em uma máquina com aproximadamente 12 GB de VRAM disponível.

| Métrica | llama.cpp | Strata |
|---|---|---|
| Decode (tokens/s) | 14,1 | **53,6** |
| Prefill (prompt de 16K tokens) | 403 | **1.053** |

Mesmo modelo e arquivo GGUF. Speculative decoding desativado em ambas as engines.

O ganho de 3,8x no decode decorre de uma abordagem especializada para MoE, incluindo posicionamento de
experts e processamento heterogêneo CPU/GPU. Esse é um exemplo de como decisões arquiteturais podem ser mais
importantes do que simplesmente otimizar um kernel CUDA.

### 1.4. Kinetic — engine otimizada em um notebook convencional

*Relatório técnico — 10 de novembro de 2026 (Velocity).*

O Kinetic é uma engine escrita em Rust, que utiliza CUDA, Vulkan e CPU, com suporte a GGUF. Os desenvolvedores
realizaram benchmarks em um único notebook (Ryzen 5 6600H + RTX 3060 Mobile de 6 GB), com os mesmos arquivos
GGUF utilizados pelo llama.cpp.

Resultados na RTX 3060 Mobile (tokens/s):

| Workload | Ganho | llama.cpp | Kinetic |
|---|---|---|---|
| LFM3-1.7B — edição de código | 4,50x | 229,7 | 1.033,7 |
| Qwen3.5-4B — edição de código | 2,88x | 121 | 348,1 |
| LFM3-1.7B — geração convencional | 1,02x | 194,3 | 198,4 |
| Qwen3.5-4B — geração convencional | 1,18x | 76,4 | 89,9 |

Benchmarks de edição utilizam mecanismos de speculative decoding. Observe a diferença entre os resultados de
edição de código e geração convencional: a engine chega a 4,5x de ganho em um workload específico, mas
somente 2% a 18% em geração convencional nesses testes. Essa distinção é fundamental para definir o objetivo
do agente otimizador. O relatório também documenta cenários nos quais o Kinetic é mais lento que o llama.cpp.

### 1.5. Outros projetos de otimização autônoma

| Projeto | Abordagem | Resultado reportado |
|---|---|---|
| AutoKernel | Busca iterativa de kernels Triton e CUDA | Até 3,44x sobre torch.compile em operações avaliadas |
| KernelEvolve (Meta) | Busca em árvore, profiling e conhecimento específico do hardware | Otimização de kernels em infraestrutura real |
| KernelAgent (PyTorch) | Agentes orientados por métricas do hardware | 1,56x em média sobre torch.compile |
| KernelPro | Microprofiling e Monte Carlo Tree Search | 1,23x sobre um kernel Triton otimizado por especialistas |
| Kernel Forge | Harness para geração e integração de kernels CUDA | Otimização integrada a modelos PyTorch |

Esses resultados não são diretamente comparáveis, pois utilizam baselines, workloads e métricas diferentes.

---

## 2. Por que uma engine especializada pode superar o llama.cpp?

O llama.cpp precisa acomodar uma quantidade enorme de combinações de hardware, arquiteturas de modelos,
quantizações, backends e perfis de utilização. Uma engine especializada poderia eliminar grande parte desse
espaço de generalização.

| Característica | Engine genérica | Engine especializada |
|---|---|---|
| Hardware | Múltiplas arquiteturas | Hardware conhecido |
| Kernels | Generalistas ou selecionados dinamicamente | Especializados por operação e dimensão |
| Alocação de memória | Dinâmica | Predominantemente pré-calculada |
| CPU/GPU offload | Heurísticas genéricas | Otimização experimental |
| Quantização | Diversos formatos | Seleção restrita |
| Grafo computacional | Flexível | Especialização e compilação antecipada |
| Batch | Variável | Otimizado para o workload |
| Modelos | Centenas de arquiteturas | Uma ou poucas famílias |
| Cache | Políticas genéricas | Políticas orientadas pelo comportamento real |

Não seria simplesmente recompilar o llama.cpp com `-march=native`. Seria utilizar o conhecimento completo do
ambiente para modificar decisões estruturais da implementação.

---

## 3. O que fazer neste hardware

Considerando o desktop local:

- Ryzen 7 5700X (Zen 3, 8 cores, 16 threads, AVX2, 32 MB L3, até ~4,66 GHz).
- RTX 5060 Ti de 16 GB (GDDR7, Blackwell).
- 32 GB de DDR4-3200 dual channel *(confirmado pelo perfil: 31,24 GiB totais)*.
- Linux nativo (Debian 13).

Esse ambiente é particularmente interessante para otimização de inferência heterogênea.

### Hierarquia de memória — nominal vs. medido

Valores nominais teóricos de largura de banda, e a atualização com as **medições efetivas** do
`hardware_profile.json` (fingerprint `429a7ec3978da7cd`, coletado em 2026-12-12):

| Recurso | Nominal (teórico) | Medido nesta máquina |
|---|---|---|
| VRAM — RTX 5060 Ti (GDDR7) | 448 GB/s | **365,28 GB/s** |
| RAM — DDR4-3200 dual channel | 51,2 GB/s | **26,2 GB/s** |
| PCIe H2D | ~15,75 GB/s (Gen4 x8) | **14,0 GB/s** |
| PCIe D2H | ~15,75 GB/s (Gen4 x8) | **14,25 GB/s** |
| Latência PCIe | — | **5,51 µs** |

Duas observações importantes que só as medições revelaram:

1. A banda efetiva da RAM medida (~26 GB/s) fica **bem abaixo** do teórico dual-channel (~51 GB/s) — antes de
   planejar offload CPU/GPU, vale investigar canal efetivo, frequência e metodologia de medição.
2. A razão VRAM/RAM efetiva é de ~14x (365/26,2), ainda maior que a razão de ~9x estimada pelos valores
   nominais. Isso **aumenta** o apelo de estratégias que mantêm dados quentes na GPU.

O espaço de otimização explorável inclui, em ordem de potencial:

| Otimização | Potencial relativo |
|---|---|
| Cache adaptativo de experts MoE na VRAM | Muito alto |
| Execução assíncrona CPU/GPU | Alto |
| Speculative decoding adaptativo | Muito alto |
| Prefix caching para workloads agênticos | Muito alto |
| Kernels CUDA específicos para Blackwell | Alto |
| Quantização e reorganização física dos pesos | Alto |
| Kernels AVX2 específicos para Zen 3 | Médio/alto |
| Fusão de kernels | Médio/alto |
| CUDA Graphs especializados | Médio/alto |
| Afinidade de threads e gerenciamento de cache L3 | Médio |
| Flags de compilação | Baixo |

O próprio llama.cpp já incorporou mecanismos de cache de experts na GPU em 2026. Portanto, uma investigação
séria precisaria partir dessa implementação atualizada, e não reinventar uma funcionalidade que já existe.

---

## 4. Qual ganho seria fisicamente possível?

Existe uma restrição que nenhum agente consegue eliminar: os limites físicos do hardware.

Para um modelo denso, com batch unitário, inteiramente residente na VRAM, podemos aproximar o limite de
geração convencional por:

```text
R_max ≈ BW_VRAM / bytes_lidos_por_token
```

Por exemplo, um modelo que precise ler 14 GB de pesos para produzir cada token teria um teto idealizado de
aproximadamente 32 tokens/s na RTX 5060 Ti **com a banda nominal** (448 GB/s), desconsiderando KV cache,
ativações e demais overheads. Com a banda **medida** (365 GB/s), o teto idealizado cai para ~26 tokens/s; com
75% de eficiência de utilização da memória, ~19–24 tokens/s.

Se a engine já utiliza 80% da largura de banda disponível, atingir 100% representaria somente 25% de ganho
nessa dimensão. Por outro lado, se conseguir reduzir a quantidade de dados efetivamente lidos por token ou
amortizar a leitura dos pesos entre vários tokens, poderá ultrapassar esse limite convencional. É nesse ponto
que MoE, speculative decoding, sparsity e caching se tornam especialmente interessantes.

*(Esse cálculo não considera speculative decoding, computação paralela, tráfego adicional de memória ou
reaproveitamento de pesos entre tokens.)*

---

## 5. Como construir o harness de otimização

Abordagem inspirada no "Autoresearch" de Karpathy, mas direcionada à engenharia de sistemas. O LLM teria
autonomia para modificar o código-fonte, mas **não** para alterar os critérios de aceitação ou os benchmarks
oficiais.

O ambiente experimental teria:

| Componente | Ferramenta |
|---|---|
| Agente | Codex, Claude Code ou OpenCode |
| Orquestração | Python |
| Controle de experimentos | Git worktrees |
| Profiling GPU | Nsight Compute e Nsight Systems |
| Profiling CPU | Linux perf e AMD uProf |
| Compilação | CMake, Ninja, NVCC e Clang |
| Benchmark | llama-bench e harness próprio |
| Validação numérica | Comparação de logits, perplexidade e KL divergence |
| Detecção de erros CUDA | Compute Sanitizer |
| Histórico experimental | SQLite |
| Busca de hiperparâmetros | Optuna ou busca evolucionária |

Cada experimento produziria um registro contendo a hipótese, o diff, os resultados, o consumo de memória, a
corretude e a decisão de aceitar ou rejeitar a alteração. O agente também poderia revisitar hipóteses
anteriormente descartadas quando outra otimização modificasse o cenário — o espaço de otimizações não é
independente.

### Função objetivo

Como o interesse envolve utilização de LLMs locais em workflows agênticos, tokens/s não seria a única função
objetivo. Uma possibilidade seria minimizar:

```text
J = α·T_prefill + β·T_decode + γ·T_overhead
```

Sujeito a restrições de:

- Consumo máximo de RAM e VRAM.
- Preservação da qualidade do modelo.
- Estabilidade de execução.
- Ausência de regressões funcionais.
- Comprimento de contexto suportado.

Também seria avaliado o tempo total para completar tarefas reais de coding agents. Uma engine com decode
marginalmente mais lento, mas excelente reaproveitamento de contexto, pode ser substancialmente mais rápida na
execução de uma tarefa completa.

---

## 6. Qual ganho seria esperado?

Estimativas de potencial para orientar a investigação — **não** resultados medidos no hardware local:

| Cenário | Ganho estimado |
|---|---|
| Modelo denso inteiramente na GPU | 5–30% |
| Inferência CPU-only | 10–50% |
| MoE com offload CPU/GPU | 30–200% |
| Prefill | 20–100% |
| Workloads favoráveis à especulação | 50–300% |
| Workloads com alto reaproveitamento de contexto | 100–400%+ |

Faixas hipotéticas dependentes do modelo, workload e baseline. Não são cumulativas nem garantidas. A aposta
seria em ganhos maiores para modelos MoE que não cabem integralmente na VRAM do que para modelos densos que
já executam eficientemente na GPU.

---

## 7. Criar do zero ou otimizar uma existente?

| Estratégia | Esforço | Potencial | Risco técnico |
|---|---|---|---|
| Autotuning de parâmetros | Baixo | Moderado | Baixo |
| Fork do llama.cpp | Médio | Alto | Baixo/médio |
| Fork do ik_llama.cpp | Médio | Alto | Médio |
| Fork do Strata | Médio | Alto para MoE | Médio |
| Fork do vLLM | Alto | Alto para serving | Médio |
| Engine especializada do zero | Muito alto | Muito alto | Alto |

A recomendação seria começar com três baselines: llama.cpp, ik_llama.cpp e Strata. O agente identificaria
qual implementação apresenta maior margem de melhoria e utilizaria os resultados das outras como referências
experimentais. Não se começaria escrevendo uma engine do zero — mas o agente não seria proibido de substituir
subsistemas inteiros quando os resultados experimentais justificassem essa decisão.

---

## 8. Uma possibilidade de pesquisa ainda mais interessante

Em vez de desenvolver uma engine otimizada para um computador específico, o alvo seria um harness capaz de
produzir engines especializadas para **qualquer** computador. Formalmente:

```text
E* = argmin_{E ∈ S} J(E, H, M, W)
```

Onde:

- `E`: implementação da engine.
- `H`: hardware disponível.
- `M`: arquitetura e quantização do modelo.
- `W`: distribuição dos workloads.
- `S`: espaço de implementações possíveis.

Nesse paradigma, o código-fonte passa a fazer parte do espaço de busca, não apenas os hiperparâmetros de
execução. Isso se aproxima de uma combinação de: agentic software engineering, profile-guided optimization,
program synthesis, evolutionary code search, hardware-aware compilation e automated systems research.

Essa abordagem é mais promissora do que simplesmente construir outra engine de inferência. O produto seria um
sistema de otimização autônoma que utiliza as engines existentes como ponto de partida e produz uma
implementação especializada. O InferenceKit, o KernelShift e o AutoKernel já representam trabalhos diretamente
relacionados; a originalidade científica não estaria em utilizar um LLM para otimizar código, mas
potencialmente na otimização conjunta e automatizada de kernels, escalonamento, hierarquia de memória e
execução heterogênea CPU/GPU, usando workloads reais como função objetivo.

A principal incerteza é quanto espaço de otimização ainda existe especificamente na combinação Ryzen 5700X +
Blackwell + DDR4 — algo que somente medições locais poderiam determinar.

---

# Parte II — Como seria esse harness? (proposta de arquitetura)

*Seção original da discussão, renumerada (9–21) e atualizada com o estado atual da implementação.*

Eu desenvolveria esse harness como uma plataforma de otimização autônoma de software orientada por evidências
experimentais, na qual o LLM atua como pesquisador e engenheiro de sistemas, enquanto o harness controla
deterministicamente a execução, a validação e a seleção das otimizações.

A diferença em relação a simplesmente abrir o Codex em um repositório do llama.cpp e pedir que ele melhore o
desempenho é que o harness forneceria:

- Conhecimento persistente sobre o hardware.
- Instrumentação e profiling sistemáticos.
- Controle de experimentos e versionamento.
- Busca não linear por otimizações.
- Validação funcional, numérica e estatística.
- Memória das hipóteses testadas.
- Capacidade de combinar otimizações descobertas independentemente.
- Autonomia para operar durante centenas de ciclos experimentais, dentro de um orçamento definido.

O LLM não seria responsável por decidir se uma otimização realmente melhorou o desempenho. Essa decisão seria
do código do harness.

## 9. Arquitetura geral

Separação rigorosa entre o **control plane** e o **execution plane**. O agente pode propor e implementar
alterações no código da engine, mas não pode modificar os mecanismos que avaliam essas alterações. Essa
separação é essencial para evitar reward hacking, inclusive involuntário.

## 10. Os módulos do harness

| Módulo | Responsabilidade | Implementação sugerida |
|---|---|---|
| Hardware Profiler | Identificar capacidades e limites físicos | Python, NVML, CPUID, sysfs |
| Engine Adapter | Interface padronizada para diferentes engines | Python, subprocess |
| Code Intelligence | Mapear funções, kernels e dependências | Tree-sitter, Clang, ctags |
| Experiment Manager | Gerenciar hipóteses e experimentos | Python, SQLite |
| Agent Runtime | Investigar e implementar otimizações | Codex CLI, OpenCode ou PI |
| Search Engine | Explorar alternativas de implementação | Busca em árvore, algoritmos evolucionários |
| Build Manager | Compilar e armazenar builds | CMake, Ninja, ccache |
| Benchmark Runner | Executar workloads reproduzíveis | Python, benchmarks nativos |
| Correctness Validator | Detectar regressões numéricas e funcionais | NumPy, testes diferenciais |
| Performance Profiler | Identificar gargalos | Nsight, perf, CUPTI |
| Knowledge Store | Armazenar descobertas e experimentos | SQLite e arquivos estruturados |
| Artifact Manager | Versionar código e binários | Git |

A implementação principal seria em Python. O código modificado pelo agente poderia ser C, C++, CUDA, Rust,
assembly ou qualquer outra linguagem utilizada pela engine.

### 10.1. Hardware Profiler

Não bastaria fornecer ao agente o nome da GPU e do processador. O harness deveria medir as características
efetivas da máquina:

| Subsistema | Informações coletadas |
|---|---|
| CPU | ISA, topologia, afinidade, latência e tamanho dos caches |
| RAM | Largura de banda efetiva, latência, canais de memória |
| GPU | Compute capability, SMs, registradores, shared memory |
| VRAM | Bandwidth efetivo, capacidade e latência |
| PCIe | Largura de banda H2D/D2H e latência de transferências |
| Sistema operacional | Kernel, driver, NUMA, huge pages |
| Compiladores | Versões, extensões e flags disponíveis |
| Energia | Temperatura, throttling, frequência e consumo |

Além da inspeção estática, executaria microbenchmarks específicos. O resultado seria um documento estruturado,
por exemplo:

```yaml
hardware:
  cpu:
    architecture: zen3
    physical_cores: 8
    logical_cores: 16
    isa:
      - avx2
      - fma
    memory_bandwidth_gbps: null

  gpu:
    architecture: blackwell
    vram_gib: 16
    memory_bandwidth_gbps: null

  interconnect:
    pcie_h2d_gbps: null
    pcie_d2h_gbps: null
    transfer_latency_us: null
```

Os campos `null` seriam preenchidos por medições locais, e não por estimativas do LLM. Esse documento seria
parte do contexto permanente do agente.

### 10.2. Engine Adapter

O harness não seria acoplado diretamente ao llama.cpp: criaria uma interface abstrata para que ele pudesse
trabalhar com diferentes implementações.

```python
class EngineAdapter(Protocol):

    def build(self, revision, config): ...

    def run(self, artifact, workload): ...

    def benchmark(self, artifact, workload): ...

    def profile(self, artifact, workload): ...

    def validate(self, artifact, reference): ...

    def capabilities(self): ...
```

Cada engine teria seu próprio adapter:

```text
adapters/
    llama_cpp.py
    ik_llama_cpp.py
    strata.py
    vllm.py
    custom.py
```

Isso permitiria que uma otimização encontrada em uma engine servisse de inspiração para outra, respeitando
suas diferenças arquiteturais e licenças.

## 11. A camada agêntica

Conceitualmente, o raciocínio se divide em cinco responsabilidades (que não precisam corresponder a cinco
agentes executando simultaneamente):

- **Researcher** — analisa literatura, documentação técnica, engines concorrentes e estratégias conhecidas de
  otimização.
- **Performance Analyst** — interpreta traces, contadores de hardware, cache misses, ocupação da GPU e
  gargalos.
- **Hypothesis Generator** — formula hipóteses testáveis, estima impacto, custo e probabilidade de sucesso.
- **Implementation Agent** — modifica o código, cria kernels, compila e resolve problemas de implementação.
- **Reviewer** — analisa a implementação, identifica problemas de concorrência, memória, precisão e
  generalização.

Para um MVP, uma única instância lógica de coding agent, com contextos distintos para cada responsabilidade.
A orquestração multiagente poderia ser acrescentada posteriormente, caso demonstrasse benefício.

O agente receberia ferramentas específicas do harness, por exemplo:

| Ferramenta | Finalidade |
|---|---|
| `get_hardware_profile()` | Consultar características da máquina |
| `get_hotspots()` | Consultar gargalos identificados |
| `get_experiment_history()` | Recuperar experimentos anteriores |
| `search_source_code()` | Investigar a implementação |
| `profile_function()` | Medir uma função específica |
| `benchmark_kernel()` | Executar microbenchmark |
| `propose_hypothesis()` | Registrar hipótese experimental |
| `submit_patch()` | Submeter alterações ao harness |

O agente poderia utilizar essas ferramentas por CLI ou MCP.

## 12. O ciclo experimental

Cada experimento deveria começar com uma hipótese explícita, e não apenas com uma instrução genérica para
melhorar o código. Por exemplo:

```yaml
experiment:
  id: exp_0042
  parent: exp_0031

  hypothesis: >
    A transferência síncrona de experts MoE
    está provocando períodos de ociosidade
    na GPU durante o decode.

  evidence:
    - excessive_gpu_idle_time
    - synchronous_pcie_transfers

  proposed_change: >
    Implementar prefetch assíncrono com
    double buffering em memória pinned.

  expected_improvement:
    metric: decode_latency
    target_percent: 15

  scope:
    - moe_scheduler
    - cuda_backend

  validation:
    - numerical_equivalence
    - memory_safety
    - end_to_end_benchmark
```

O ciclo seria:

1. Selecionar uma implementação candidata.
2. Identificar o gargalo predominante.
3. Formular e registrar uma hipótese.
4. Criar uma branch ou worktree isolada.
5. Solicitar ao agente que implemente a alteração.
6. Compilar e executar testes preliminares.
7. Executar microbenchmarks e testes de corretude.
8. Executar benchmarks completos, quando justificado.
9. Registrar os resultados.
10. Selecionar a próxima região do espaço de busca.

O pseudocódigo do orquestrador seria aproximadamente:

```python
while budget.available():

    parent = search_strategy.select_candidate()

    evidence = profiler.collect(parent)

    hypothesis = researcher.propose(
        hardware=hardware_profile,
        evidence=evidence,
        history=experiment_store
    )

    experiment = experiments.create(
        parent=parent,
        hypothesis=hypothesis
    )

    with isolated_worktree(parent) as workspace:

        patch = agent.implement(
            hypothesis,
            workspace
        )

        artifact = builder.build(workspace)

        result = evaluator.evaluate(
            artifact=artifact,
            reference=parent
        )

    experiment_store.save(experiment, result)

    search_strategy.update(
        experiment,
        result
    )
```

Toda a lógica de decisão, gerenciamento de estado e controle de orçamento estaria fora do LLM.

## 13. O aspecto mais importante: a estratégia de busca

O harness não seria implementado como um processo puramente guloso (greedy), em que cada otimização precisa
necessariamente melhorar o resultado da anterior — isso poderia fazer o sistema convergir prematuramente para
um ótimo local.

Imagine que uma alteração no formato de armazenamento dos pesos reduza o desempenho inicialmente, mas permita
implementar posteriormente um kernel significativamente mais eficiente. *(Exemplo hipotético: a alteração C
inicialmente apresenta uma regressão, mas permite descobrir uma implementação superior. Alterações de
diferentes ramificações também podem ser combinadas.)*

O harness poderia utilizar diferentes estratégias:

| Estratégia | Aplicação |
|---|---|
| Greedy search | Otimizações simples e de baixo risco |
| Beam search | Manter múltiplas implementações promissoras |
| Monte Carlo Tree Search | Explorar sequências de alterações |
| Busca evolucionária | Mutação e combinação de implementações |
| Bayesian optimization | Parâmetros numéricos e configurações |
| Multi-armed bandit | Distribuir orçamento entre categorias de otimização |
| Pareto optimization | Otimizar simultaneamente latência, memória e energia |

A escolha inicial seria uma combinação de beam search, busca evolucionária e multi-armed bandit: manter um
conjunto de implementações candidatas (elite population) e permitir que o agente propusesse alterações sobre
qualquer uma delas. Como o código-fonte estaria armazenado em Git, a estrutura de experimentos seria
naturalmente representada por um DAG de revisões.

## 14. Avaliação em múltiplos níveis

Executar um benchmark completo para cada alteração seria excessivamente custoso. Uma abordagem de
multi-fidelity evaluation eliminaria progressivamente candidatos inadequados:

1. Compilação e análise estática — 100 candidatos
2. Corretude preliminar — 85 candidatos
3. Microbenchmarks — 55 candidatos
4. Inferência completa — 30 candidatos
5. Benchmark representativo — 12 candidatos
6. Validação extensa — 5 candidatos

*(Exemplo ilustrativo de eliminação progressiva, não uma proporção fixa.)*

Um kernel que apresente 40% de melhoria isoladamente não necessariamente produzirá ganho perceptível na
engine. Por isso, somente os testes end-to-end poderiam confirmar o benefício final.

Os benchmarks também precisariam controlar:

- Aquecimento e temperatura do hardware.
- Frequência efetiva da CPU e GPU.
- Processos concorrentes.
- Estado do cache e warm-up.
- Variabilidade entre execuções.
- Ordem de execução dos benchmarks.
- Versões dos drivers e compiladores.

Seriam utilizadas comparações pareadas, intervalos de confiança e um conjunto de workloads de validação não
acessíveis ao agente implementador.

## 15. Validação de qualidade

O harness precisa distinguir uma engine mais rápida de uma engine que simplesmente está realizando menos
operações necessárias. Três classes de otimização:

| Classe | Alteração permitida | Validação |
|---|---|---|
| A — Equivalente | Preserva o comportamento numérico dentro da tolerância | Testes diferenciais de logits |
| B — Aproximada | Introduz pequenas diferenças numéricas | KL divergence, perplexidade |
| C — Algorítmica | Modifica a estratégia de inferência | Benchmarks de qualidade e tarefas reais |

Por exemplo, alterar a ordem de execução de operações CUDA seria diferente de introduzir uma nova quantização
ou reduzir dinamicamente o número de experts utilizados. O harness não deveria misturar essas classes nos
resultados sem identificá-las explicitamente.

## 16. Workloads e função objetivo

Evitaría utilizar somente o llama-bench como referência: o agente poderia produzir uma engine excelente nesse
benchmark, mas pouco eficiente no mundo real. Uma configuração experimental poderia ser:

```yaml
workloads:
  - name: short_chat
    prompt_tokens: 512
    output_tokens: 256
    weight: 0.15

  - name: long_context
    prompt_tokens: 32768
    output_tokens: 1024
    weight: 0.25

  - name: agentic_coding
    conversations: 100
    prefix_reuse: true
    tool_calls: true
    weight: 0.40

  - name: long_reasoning
    prompt_tokens: 4096
    output_tokens: 8192
    weight: 0.20

constraints:
  preserve_quality: true
  max_vram_gib: 16
  max_ram_gib: 28

budget:
  max_experiments: 500
  max_runtime_hours: 72
  max_llm_cost_usd: 200
```

A função objetivo poderia ser a média geométrica ponderada dos ganhos de desempenho em relação à baseline:

```text
S(E) = ∏ᵢ ( Tᵢ(E₀) / Tᵢ(E) )^wᵢ
```

Onde `Tᵢ(E)` representa o tempo de execução do workload `i` na engine candidata, e `E₀` representa a
implementação de referência. Isso evitaria que uma grande melhoria em um workload dominasse completamente os
demais. Também manteria uma fronteira de Pareto para preservar implementações com diferentes compromissos de
consumo de memória, energia e desempenho.

## 17. Memória experimental

Componente fundamental: o agente não pode começar cada experimento praticamente do zero. O harness armazenaria:

| Informação | Armazenamento |
|---|---|
| Hipóteses testadas | SQLite |
| Resultados quantitativos | SQLite |
| Relações entre experimentos | SQLite / DAG |
| Código-fonte | Git |
| Traces de profiling | Arquivos comprimidos |
| Binários compilados | Cache de artefatos |
| Conhecimento técnico acumulado | Markdown/JSON |
| Documentação externa | Base documental local |

O agente poderia fazer consultas como:

- Quais otimizações de transferência PCIe foram testadas?
- Quais alterações melhoraram o prefill, mas prejudicaram o decode?
- Quais hipóteses foram rejeitadas por incompatibilidade com CUDA Graphs?
- Quais experimentos alteraram o layout dos experts e seus respectivos kernels?

Inicialmente, SQLite com FTS5 seria suficiente. Não há necessidade de introduzir um banco vetorial, RAG
complexo ou infraestrutura distribuída antes que o volume de experimentos justifique isso.

## 18. Como seria acompanhar uma execução

Um dashboard poderia apresentar, por exemplo (valores fictícios, ilustrativos da interface):

- **Baseline:** 30,2 t/s · **Melhor candidato:** 54,1 t/s (**+79,1%**)
- **Experimentos realizados:** 128 / 500 · **Tempo experimental:** 18h 42min
- Curva de progresso do melhor candidato ao longo dos experimentos (de ~30 para ~54 t/s em 128 ciclos).

Distribuição dos experimentos:

| Resultado | Contagem |
|---|---|
| Melhorias confirmadas | 23 |
| Regressões de desempenho | 52 |
| Sem ganho significativo | 32 |
| Falhas de corretude | 14 |
| Falhas de compilação | 7 |

Melhores descobertas (ilustrativas): expert cache adaptativo (+24,3%), prefetch assíncrono (+18,1%), fusão de
kernels CUDA (+9,4%), reorganização dos pesos (+7,2%). Os ganhos individuais não são necessariamente
cumulativos.

## 19. Estrutura do projeto

Estrutura **proposta** na discussão original (a implementação atual difere — configs são TOML e não há
`engines/` versionado; veja o Mapa de Módulos em `CONTRIBUTE.md`):

```text
inference-optimizer/
├── pyproject.toml
├── configs/
│   ├── hardware.yaml
│   ├── workloads.yaml
│   └── optimization.yaml
├── src/
│   └── optimizer/
│       ├── orchestrator/
│       ├── agents/
│       ├── adapters/
│       ├── hardware/
│       ├── profiling/
│       ├── search/
│       ├── experiments/
│       ├── evaluation/
│       ├── validation/
│       ├── sandbox/
│       └── storage/
├── prompts/
│   ├── researcher.md
│   ├── analyst.md
│   ├── implementer.md
│   └── reviewer.md
├── benchmarks/
│   ├── micro/
│   ├── inference/
│   └── workloads/
├── tests/
├── engines/
│   ├── llama.cpp/
│   └── strata/
└── workspace/
    ├── experiments.db
    ├── worktrees/
    ├── profiles/
    ├── artifacts/
    └── knowledge/
```

A interface de utilização seria uma CLI:

```bash
optimizer discover-hardware

optimizer register-engine \
    --type llama_cpp \
    --path ./engines/llama.cpp

optimizer baseline \
    --config configs/workloads.yaml

optimizer optimize \
    --engine llama_cpp \
    --max-experiments 500 \
    --budget-usd 200 \
    --max-hours 72

optimizer leaderboard

optimizer export-best
```

Os agentes poderiam acessar o código em worktrees isoladas, enquanto os benchmarks oficiais, as credenciais, o
histórico experimental e os critérios de aceitação permaneceriam protegidos contra alterações pelo agente.

## 20. Como implementar o MVP

| Fase | Escopo |
|---|---|
| 1 | Descoberta de hardware e baseline reproduzível do llama.cpp |
| 2 | Integração com Codex ou OpenCode, Git worktrees e SQLite |
| 3 | Ciclo autônomo de hipótese, alteração, compilação e avaliação |
| 4 | Profiling automático de CPU e GPU |
| 5 | Busca em árvore e combinação de otimizações |
| 6 | Suporte a múltiplas engines e famílias de modelos |
| 7 | Geração de engines altamente especializadas |

Não se começaria com multiagentes, MCTS, banco vetorial, interface web ou múltiplas engines. Inicialmente, o
objetivo seria demonstrar que um único agente, operando dentro de um ciclo experimental rigoroso, consegue
produzir ganhos consistentes sobre uma baseline competitiva.

## 21. Existe potencial de pesquisa científica?

Sim. Há uma diferença importante em relação aos trabalhos que se concentram exclusivamente na geração
autônoma de kernels. O objeto da otimização não seria apenas `Kernel → Kernel otimizado`, mas:

```text
(H, M, W, E₀, B) ⟶ E*
```

Onde:

- `H`: hardware.
- `M`: modelo ou família de modelos.
- `W`: distribuição de workloads.
- `E₀`: implementação inicial.
- `B`: orçamento computacional e experimental.
- `E*`: implementação especializada resultante.

A hipótese científica seria que um sistema agêntico orientado por profiling e busca experimental consegue
realizar uma otimização conjunta de software, arquitetura computacional, movimentação de dados e escalonamento
de operações, superior às estratégias que otimizam esses elementos isoladamente.

Para avaliar essa hipótese, comparariam-se quatro abordagens:

| ID | Abordagem |
|---|---|
| B0 | Engine original, com configurações padrão |
| B1 | Engine com autotuning convencional |
| B2 | Coding agent convencional, com acesso ao terminal |
| B3 | Coding agent com ciclo experimental guloso |
| Proposta | Harness com profiling, memória, busca não linear e validação independente |

Todas receberiam orçamentos experimentais comparáveis. A comparação entre B2, B3 e a proposta permitiria
identificar quanto do ganho é proveniente do próprio LLM e quanto é efetivamente proporcionado pelo harness.

O principal diferencial do projeto não seria o agente saber escrever código CUDA melhor que um especialista.
Seria sua capacidade de realizar, organizar e acumular centenas de experimentos, explorando combinações que
seriam excessivamente trabalhosas para um engenheiro humano investigar manualmente.

---

## Estado atual (atualização de 2026-12-12)

A arquitetura proposta acima **foi implementada** como este repositório (Crucible), com algumas decisões
diferentes da proposta original:

- **Control plane / execution plane:** implementados (`src/optimizer/` + worktrees isoladas em
  `workspace/worktrees/`); critérios de aceitação e workloads oficiais são imutáveis pelo agente
  (regra inviolável em `AGENTS.md`).
- **Módulos:** todos os módulos da seção 10 existem em `src/optimizer/` (hardware, adapters, evaluation,
  validation, profiling, sandbox, agents, search, experiments, orchestrator, storage) — veja o Mapa de Módulos
  em `CONTRIBUTE.md`.
- **Configs:** TOML (`configs/*.toml`), não YAML como proposto.
- **Busca:** beam search + bandit UCB1 por categoria + crossover (`src/optimizer/search/`), conforme a
  combinação recomendada na seção 13.
- **Memória experimental:** SQLite + FTS5 (`src/optimizer/storage/db.py`), como previsto na seção 17.
- **Workloads agênticos:** a função objetivo multi-workload da seção 16 evoluiu para sessões agênticas
  multi-turno via API OpenAI (`configs/agentic_long_session.json`), além das suítes clássicas de
  prefill/decode e contexto longo.
- **Hardware de referência atual:** Ryzen 7 5700X + RTX 5060 Ti (Blackwell, CC 12.0) + 32 GB DDR4 — as
  medições efetivas estão na tabela da seção 3.

A proposta original permaneceu como registro histórico das hipóteses de design; Python, SQLite, Git, o modelo
de busca e os critérios de avaliação se mostraram substituíveis e experimentáveis, como previsto na conclusão.

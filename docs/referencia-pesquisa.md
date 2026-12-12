Se vc estivesse num harness num desktop e eu pedisse pra vc criar uma engine de inferência LLM ou otimizar uma existente (llama.cpp, vllm, strata, etc) para um único processador/placa de vídeo/ram. Você vê algum ganho. Procure na internet sobre criações recentes e otimizações desse tipo.

Sim. Vejo potencial real de ganhos relevantes, especialmente se o objetivo for abandonar a generalidade das engines atuais e otimizar agressivamente para uma única configuração de hardware, uma família de modelos e um perfil de utilização.

Mais interessante ainda é fazer isso por meio de um agente com acesso direto ao hardware, compiladores, profilers, código-fonte e benchmarks, operando em um ciclo de experimentação autônoma. O agente não precisaria acertar a otimização de primeira: poderia formular hipóteses, implementá-las, medir os resultados, descartar regressões e acumular melhorias.

As pesquisas e implementações publicadas em 2026 indicam que essa abordagem já é tecnicamente viável, inclusive quando comparada com código otimizado manualmente.
1. Projetos recentes que demonstram essa possibilidade

Existem duas linhas de trabalho particularmente relevantes: a construção de engines especializadas e a utilização de agentes de IA para otimização de código computacional de alto desempenho.
1.1. InferenceKit — agentes criando engines de inferência

Projeto open source — novembro de 2026

O InferenceKit é provavelmente o projeto mais próximo do que você está propondo. Ele transforma um coding agent em um engenheiro de inferência, permitindo que o agente desenvolva kernels, modifique engines e valide experimentalmente as otimizações.

Alguns resultados publicados pelo próprio projeto:

Modelo
	

Hardware
	

Ganho
	

Agente

Gemma 4 26B-A4B NVFP4
	

RTX 5090
	

1,33x
	

Claude Opus 5.5

Qwen3-8B FP8
	

RTX 5090
	

1,22x
	

Claude Opus 5.5

Drama3 Speech
	

Apple M4
	

1,11x
	

GPT-6.1

LTX-2.5
	

RTX PRO 6000
	

1,25x
	

Claude Opus 5.5

No caso do Qwen3-8B, o agente desenvolveu kernels FP8 especializados para multiplicação matriz-vetor, implementou CUDA Graphs para o decode e realizou fusão de operações de atenção.

O resultado foi 22% superior ao vLLM com FlashInfer, sem speculative decoding.

O caso do Gemma é ainda mais interessante: o agente desenvolveu kernels NVFP4 para MoE com batch unitário, um sampler especializado e reorganização dos pesos sem perdas.

O projeto também publicou o custo computacional das sessões:

Modelo
	

Tempo de execução do agente
	

Custo estimado

Qwen3-8B
	

10 horas
	

US$ 125

Gemma 4 26B-A4B
	

19 horas
	

US$ 199

Drama3 Speech
	

70 horas
	

US$ 475

São resultados reportados pelos desenvolvedores, não reproduções independentes. Entretanto, demonstram exatamente o tipo de engenharia autônoma que você está considerando. 
GitHub+1
1.2. KernelShift — agentes modificando o próprio llama.cpp

Pesquisa — novembro de 2026

O KernelShift avaliou coding agents em 99 kernels extraídos de projetos reais, incluindo llama.cpp, ncnn e KleidiAI.

Os resultados incluem:

    Até 2,74x sobre kernels SIMD de bibliotecas de propósito geral.

    Entre 1,3x e 1,6x de aceleração no prefill de dois LLMs, comparativamente ao caminho otimizado do llama.cpp.

    Desempenho inferior ao de especialistas humanos em algumas extensões mais sofisticadas, como SME2.

É uma evidência importante porque não se restringe a operações matemáticas isoladas: contempla a integração dos kernels à inferência do modelo. 
arXiv+1

Artigo científico — KernelShift
1.3. Strata — especialização de engines para MoE

Benchmark publicado em 27 de novembro de 2026

Um benchmark realizado pela Atomic Chat comparou o Strata com o llama.cpp utilizando o mesmo arquivo GGUF do Inkling 2 Mini, quantizado em UD-IQ3_XXS, em uma máquina com aproximadamente 12 GB de VRAM disponível.
Decode — tokens por segundo

llama.cpp

14,1

Strata

53,6
Prefill — prompt de 16K tokens

llama.cpp

403

Strata

1.053
Mesmo modelo e arquivo GGUF. Speculative decoding desativado em ambas as engines.

O ganho de 3,8x no decode decorre de uma abordagem especializada para MoE, incluindo posicionamento de experts e processamento heterogêneo CPU/GPU.

Esse é um exemplo de como decisões arquiteturais podem ser mais importantes do que simplesmente otimizar um kernel CUDA. 
Atomic Chat
1.4. Kinetic — engine otimizada em um notebook convencional

Relatório técnico — 10 de novembro de 2026

O Kinetic é uma engine escrita em Rust, que utiliza CUDA, Vulkan e CPU, com suporte a GGUF.

Os desenvolvedores realizaram benchmarks em um único notebook:

    Ryzen 5 6600H.

    RTX 3060 Mobile de 6 GB.

    Mesmos arquivos GGUF utilizados pelo llama.cpp.

Resultados na RTX 3060 Mobile

LFM3-1.7B — edição de código

4,50x

229,7

1.033,7

Qwen3.5-4B — edição de código

2,88x

121

348,1

LFM3-1.7B — geração convencional

1,02x

194,3

198,4

Qwen3.5-4B — geração convencional

1,18x

76,4

89,9
llama.cpp
Kinetic
Tokens/s. Benchmarks de edição utilizam mecanismos de speculative decoding.

Observe a diferença entre os resultados de edição de código e geração convencional. A engine chega a 4,5x de ganho em um workload específico, mas somente 2% a 18% em geração convencional nesses testes.

Essa distinção é fundamental para definir o objetivo do agente otimizador. O relatório também documenta cenários nos quais o Kinetic é mais lento que o llama.cpp. 
Velocity
1.5. Outros projetos de otimização autônoma

Projeto
	

Abordagem
	

Resultado reportado

AutoKernel
	

Busca iterativa de kernels Triton e CUDA
	

Até 3,44x sobre torch.compile em operações avaliadas

KernelEvolve — Meta
	

Busca em árvore, profiling e conhecimento específico do hardware
	

Otimização de kernels em infraestrutura real

KernelAgent — PyTorch
	

Agentes orientados por métricas do hardware
	

1,56x em média sobre torch.compile

KernelPro
	

Microprofiling e Monte Carlo Tree Search
	

1,23x sobre um kernel Triton otimizado por especialistas

Kernel Forge
	

Harness para geração e integração de kernels CUDA
	

Otimização integrada a modelos PyTorch

Esses resultados não são diretamente comparáveis, pois utilizam baselines, workloads e métricas diferentes. 
arXiv+4
2. Por que uma engine especializada pode superar o llama.cpp?

O llama.cpp precisa acomodar uma quantidade enorme de combinações de hardware, arquiteturas de modelos, quantizações, backends e perfis de utilização.

Uma engine especializada poderia eliminar grande parte desse espaço de generalização.

Característica
	

Engine genérica
	

Engine especializada

Hardware
	

Múltiplas arquiteturas
	

Hardware conhecido

Kernels
	

Generalistas ou selecionados dinamicamente
	

Especializados por operação e dimensão

Alocação de memória
	

Dinâmica
	

Predominantemente pré-calculada

CPU/GPU offload
	

Heurísticas genéricas
	

Otimização experimental

Quantização
	

Diversos formatos
	

Seleção restrita

Grafo computacional
	

Flexível
	

Especialização e compilação antecipada

Batch
	

Variável
	

Otimizado para o workload

Modelos
	

Centenas de arquiteturas
	

Uma ou poucas famílias

Cache
	

Políticas genéricas
	

Políticas orientadas pelo comportamento real

Não seria simplesmente recompilar o llama.cpp com -march=native. Seria utilizar o conhecimento completo do ambiente para modificar decisões estruturais da implementação.
3. O que eu faria no seu hardware

Considerando o desktop que você mencionou recentemente:

    Ryzen 7 5700X.

    RTX 5060 Ti de 16 GB.

    32 ou 64 GB de DDR4 3200 MHz.

    Linux nativo ou WSL2.

Esse ambiente é particularmente interessante para otimização de inferência heterogênea.
Hierarquia de memória do desktop

RTX 5060 Ti
16 GB GDDR7 · Blackwell
448 GB/s
PCIe 4.0 x8 — aproximadamente 15,75 GB/s por direção

Memória principal
DDR4 3200 · Dual channel
51,2 GB/s

Ryzen 7 5700X
Zen 3 · 8 cores · 16 threads · AVX2 · 32 MB L3
Valores nominais teóricos de largura de banda. A largura de banda efetiva deve ser medida no hardware.

A diferença de quase nove vezes entre a largura de banda da VRAM e da RAM, combinada com a limitação do PCIe, cria um espaço de otimização interessante. 
NVIDIA+1

Eu exploraria principalmente:

Otimização
	

Potencial relativo

Cache adaptativo de experts MoE na VRAM
	

Muito alto

Execução assíncrona CPU/GPU
	

Alto

Speculative decoding adaptativo
	

Muito alto

Prefix caching para workloads agênticos
	

Muito alto

Kernels CUDA específicos para Blackwell
	

Alto

Quantização e reorganização física dos pesos
	

Alto

Kernels AVX2 específicos para Zen 3
	

Médio/alto

Fusão de kernels
	

Médio/alto

CUDA Graphs especializados
	

Médio/alto

Afinidade de threads e gerenciamento de cache L3
	

Médio

Flags de compilação
	

Baixo

O próprio llama.cpp já incorporou mecanismos de cache de experts na GPU em 2026. Portanto, uma investigação séria precisaria partir dessa implementação atualizada, e não reinventar uma funcionalidade que já existe. 
GitHub+1
4. Qual ganho seria fisicamente possível?

Existe uma restrição que nenhum agente consegue eliminar: os limites físicos do hardware.

Para um modelo denso, com batch unitário, inteiramente residente na VRAM, podemos aproximar o limite de geração convencional por:
Rmax⁡≈BWVRAMWlidos por token
Rmax​≈Wlidos por token​BWVRAM​​

Por exemplo, um modelo que precise ler 14 GB de pesos para produzir cada token teria um teto idealizado de aproximadamente 32 tokens/s na RTX 5060 Ti, desconsiderando KV cache, ativações e demais overheads.
Simulador de limite de inferência
Modelo simplificado de decode limitado por largura de banda.
Localização dos pesos
VRAM — RTX 5060 Ti (448 GB/s)
RAM — DDR4 3200 (51,2 GB/s)
Pesos efetivamente lidos por token

14,0 GB
Eficiência de utilização da memória

75%
Teto idealizado
32,0
tokens/s
Com a eficiência selecionada
24,0
tokens/s
Não considera speculative decoding, computação paralela, tráfego adicional de memória ou reaproveitamento de pesos entre tokens.

Se a engine já utiliza 80% da largura de banda disponível, atingir 100% representaria somente 25% de ganho nessa dimensão.

Por outro lado, se você conseguir reduzir a quantidade de dados efetivamente lidos por token ou amortizar a leitura dos pesos entre vários tokens, poderá ultrapassar esse limite convencional. É nesse ponto que MoE, speculative decoding, sparsity e caching se tornam especialmente interessantes.
5. Como eu construiria o harness de otimização

Eu utilizaria uma abordagem inspirada no Autoresearch de Karpathy, mas direcionada à engenharia de sistemas.

O LLM teria autonomia para modificar o código-fonte, mas não para alterar os critérios de aceitação ou os benchmarks oficiais.

O ambiente experimental teria:

Componente
	

Ferramenta

Agente
	

Codex, Claude Code ou OpenCode

Orquestração
	

Python

Controle de experimentos
	

Git worktrees

Profiling GPU
	

Nsight Compute e Nsight Systems

Profiling CPU
	

Linux perf e AMD uProf

Compilação
	

CMake, Ninja, NVCC e Clang

Benchmark
	

llama-bench e harness próprio

Validação numérica
	

Comparação de logits, perplexidade e KL divergence

Detecção de erros CUDA
	

Compute Sanitizer

Histórico experimental
	

SQLite

Busca de hiperparâmetros
	

Optuna ou busca evolucionária

Cada experimento produziria um registro contendo a hipótese, o diff, os resultados, o consumo de memória, a corretude e a decisão de aceitar ou rejeitar a alteração.

O agente também poderia revisitar hipóteses anteriormente descartadas quando alguma outra otimização modificasse o cenário. Afinal, o espaço de otimizações não é independente.
Função objetivo

Como seu interesse envolve utilização de LLMs locais em workflows agênticos, eu não utilizaria exclusivamente tokens/s como função objetivo.

Uma possibilidade seria minimizar:
J=αTprefill+βTdecode+γToverhead
J=αTprefill​+βTdecode​+γToverhead​

Sujeito a restrições de:

    Consumo máximo de RAM e VRAM.

    Preservação da qualidade do modelo.

    Estabilidade de execução.

    Ausência de regressões funcionais.

    Comprimento de contexto suportado.

Também avaliaria o tempo total para completar tarefas reais de coding agents. Uma engine com decode marginalmente mais lento, mas excelente reaproveitamento de contexto, pode ser substancialmente mais rápida na execução de uma tarefa completa.
6. Qual ganho eu esperaria?

Estas são minhas estimativas de potencial para orientar a investigação, não resultados medidos no seu hardware.
Comparação com uma engine moderna razoavelmente configurada

Modelo denso inteiramente na GPU

5–30%

Inferência CPU-only

10–50%

MoE com offload CPU/GPU

30–200%

Prefill

20–100%

Workloads favoráveis à especulação

50–300%

Workloads com alto reaproveitamento de contexto

100–400%+
Faixas hipotéticas dependentes do modelo, workload e baseline. Não são cumulativas nem garantidas.

Eu apostaria em ganhos maiores para modelos MoE que não cabem integralmente na VRAM do que para modelos densos que já executam eficientemente na GPU.
7. Criar do zero ou otimizar uma existente?

Estratégia
	

Esforço
	

Potencial
	

Risco técnico

Autotuning de parâmetros
	

Baixo
	

Moderado
	

Baixo

Fork do llama.cpp
	

Médio
	

Alto
	

Baixo/médio

Fork do ik_llama.cpp
	

Médio
	

Alto
	

Médio

Fork do Strata
	

Médio
	

Alto para MoE
	

Médio

Fork do vLLM
	

Alto
	

Alto para serving
	

Médio

Engine especializada do zero
	

Muito alto
	

Muito alto
	

Alto

Eu começaria com três baselines: llama.cpp, ik_llama.cpp e Strata. O agente identificaria qual implementação apresenta maior margem de melhoria e utilizaria os resultados das outras como referências experimentais.

Não começaria escrevendo uma engine do zero. Entretanto, não proibiria o agente de substituir subsistemas inteiros quando os resultados experimentais justificassem essa decisão.
8. Uma possibilidade de pesquisa ainda mais interessante

Em vez de desenvolver uma engine otimizada para seu computador, desenvolveria um harness capaz de produzir engines especializadas para qualquer computador.

Formalmente, teríamos:
E∗=arg⁡min⁡E∈S J(E,H,M,W)
E∗=E∈Sargmin​ J(E,H,M,W)

Onde:

    E
    E: implementação da engine.

    H
    H: hardware disponível.

    M
    M: arquitetura e quantização do modelo.

    W
    W: distribuição dos workloads.

    S
    S: espaço de implementações possíveis.

Nesse paradigma, o código-fonte passa a fazer parte do espaço de busca, não apenas os hiperparâmetros de execução.

Isso se aproxima de uma combinação de:

    Agentic software engineering.

    Profile-guided optimization.

    Program synthesis.

    Evolutionary code search.

    Hardware-aware compilation.

    Automated systems research.

Considero essa abordagem mais promissora do que simplesmente construir outra engine de inferência. O produto seria um sistema de otimização autônoma que utiliza as engines existentes como ponto de partida e produz uma implementação especializada.

O InferenceKit, o KernelShift e o AutoKernel já representam trabalhos diretamente relacionados, portanto a originalidade científica não estaria simplesmente em utilizar um LLM para otimizar código. Estaria, potencialmente, na otimização conjunta e automatizada de kernels, escalonamento, hierarquia de memória e execução heterogênea CPU/GPU, usando workloads reais como função objetivo.

Os resultados encontrados justificam um experimento desse tipo. A principal incerteza é quanto espaço de otimização ainda existe especificamente na combinação Ryzen 5700X, Blackwell e DDR4, algo que somente medições locais poderiam determinar. 
Como seria esse harness?

Eu desenvolveria esse harness como uma plataforma de otimização autônoma de software orientada por evidências experimentais, na qual o LLM atua como pesquisador e engenheiro de sistemas, enquanto o harness controla deterministicamente a execução, a validação e a seleção das otimizações.

A diferença em relação a simplesmente abrir o Codex em um repositório do llama.cpp e pedir que ele melhore o desempenho é que o harness forneceria:

    Conhecimento persistente sobre o hardware.

    Instrumentação e profiling sistemáticos.

    Controle de experimentos e versionamento.

    Busca não linear por otimizações.

    Validação funcional, numérica e estatística.

    Memória das hipóteses testadas.

    Capacidade de combinar otimizações descobertas independentemente.

    Autonomia para operar durante centenas de ciclos experimentais, dentro de um orçamento definido.

O LLM não seria responsável por decidir se uma otimização realmente melhorou o desempenho. Essa decisão seria do código do harness.
1. Arquitetura geral

Eu separaria rigorosamente o control plane do execution plane. O agente pode propor e implementar alterações no código da engine, mas não pode modificar os mecanismos que avaliam essas alterações.

Essa separação é essencial para evitar reward hacking, inclusive involuntário.
2. Os módulos do harness

Módulo
	

Responsabilidade
	

Implementação sugerida

Hardware Profiler
	

Identificar capacidades e limites físicos
	

Python, NVML, CPUID, sysfs

Engine Adapter
	

Interface padronizada para diferentes engines
	

Python, subprocess

Code Intelligence
	

Mapear funções, kernels e dependências
	

Tree-sitter, Clang, ctags

Experiment Manager
	

Gerenciar hipóteses e experimentos
	

Python, SQLite

Agent Runtime
	

Investigar e implementar otimizações
	

Codex CLI, OpenCode ou PI

Search Engine
	

Explorar alternativas de implementação
	

Busca em árvore, algoritmos evolucionários

Build Manager
	

Compilar e armazenar builds
	

CMake, Ninja, ccache

Benchmark Runner
	

Executar workloads reproduzíveis
	

Python, benchmarks nativos

Correctness Validator
	

Detectar regressões numéricas e funcionais
	

NumPy, testes diferenciais

Performance Profiler
	

Identificar gargalos
	

Nsight, perf, CUPTI

Knowledge Store
	

Armazenar descobertas e experimentos
	

SQLite e arquivos estruturados

Artifact Manager
	

Versionar código e binários
	

Git

A implementação principal seria em Python. O código modificado pelo agente poderia ser C, C++, CUDA, Rust, assembly ou qualquer outra linguagem utilizada pela engine.
2.1. Hardware Profiler

Não bastaria fornecer ao agente o nome da GPU e do processador. O harness deveria medir as características efetivas da máquina.

Subsistema
	

Informações coletadas

CPU
	

ISA, topologia, afinidade, latência e tamanho dos caches

RAM
	

Largura de banda efetiva, latência, canais de memória

GPU
	

Compute capability, SMs, registradores, shared memory

VRAM
	

Bandwidth efetivo, capacidade e latência

PCIe
	

Largura de banda H2D/D2H e latência de transferências

Sistema operacional
	

Kernel, driver, NUMA, huge pages

Compiladores
	

Versões, extensões e flags disponíveis

Energia
	

Temperatura, throttling, frequência e consumo

Além da inspeção estática, executaria microbenchmarks específicos.

O resultado seria um documento estruturado, por exemplo:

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

Os campos null seriam preenchidos por medições locais, e não por estimativas do LLM.

Esse documento seria parte do contexto permanente do agente.
2.2. Engine Adapter

Eu não acoplaria o harness diretamente ao llama.cpp. Criaria uma interface abstrata para que ele pudesse trabalhar com diferentes implementações.
class EngineAdapter(Protocol):

    def build(self, revision, config):
        ...

    def run(self, artifact, workload):
        ...

    def benchmark(self, artifact, workload):
        ...

    def profile(self, artifact, workload):
        ...

    def validate(self, artifact, reference):
        ...

    def capabilities(self):
        ...

Cada engine teria seu próprio adapter:
adapters/
    llama_cpp.py
    ik_llama_cpp.py
    strata.py
    vllm.py
    custom.py

Isso permitiria que uma otimização encontrada em uma engine servisse de inspiração para outra, respeitando suas diferenças arquiteturais e licenças.
3. A camada agêntica

Conceitualmente, dividiria o raciocínio em cinco responsabilidades. Elas não precisam corresponder a cinco agentes executando simultaneamente.

Researcher

Analisa literatura, documentação técnica, engines concorrentes e estratégias conhecidas de otimização.

Performance Analyst

Interpreta traces, contadores de hardware, cache misses, ocupação da GPU e gargalos.

Hypothesis Generator

Formula hipóteses testáveis, estima impacto, custo e probabilidade de sucesso.

Implementation Agent

Modifica o código, cria kernels, compila e resolve problemas de implementação.

Reviewer

Analisa a implementação, identifica problemas de concorrência, memória, precisão e generalização.

Para um MVP, utilizaria uma única instância lógica de coding agent, com contextos distintos para cada responsabilidade. A orquestração multiagente poderia ser acrescentada posteriormente, caso demonstrasse benefício.

O agente receberia ferramentas específicas do harness, por exemplo:

Ferramenta
	

Finalidade

get_hardware_profile()
	

Consultar características da máquina

get_hotspots()
	

Consultar gargalos identificados

get_experiment_history()
	

Recuperar experimentos anteriores

search_source_code()
	

Investigar a implementação

profile_function()
	

Medir uma função específica

benchmark_kernel()
	

Executar microbenchmark

propose_hypothesis()
	

Registrar hipótese experimental

submit_patch()
	

Submeter alterações ao harness

O agente poderia utilizar essas ferramentas por CLI ou MCP.
4. O ciclo experimental

Cada experimento deveria começar com uma hipótese explícita, e não apenas com uma instrução genérica para melhorar o código.

Por exemplo:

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

O ciclo seria:

    Selecionar uma implementação candidata.

    Identificar o gargalo predominante.

    Formular e registrar uma hipótese.

    Criar uma branch ou worktree isolada.

    Solicitar ao agente que implemente a alteração.

    Compilar e executar testes preliminares.

    Executar microbenchmarks e testes de corretude.

    Executar benchmarks completos, quando justificado.

    Registrar os resultados.

    Selecionar a próxima região do espaço de busca.

O pseudocódigo do orquestrador seria aproximadamente:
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

Toda a lógica de decisão, gerenciamento de estado e controle de orçamento estaria fora do LLM.
5. O aspecto mais importante: a estratégia de busca

Eu não implementaria o harness como um processo puramente guloso (greedy), em que cada otimização precisa necessariamente melhorar o resultado da anterior.

Isso poderia fazer o sistema convergir prematuramente para um ótimo local.

Imagine que uma alteração no formato de armazenamento dos pesos reduza o desempenho inicialmente, mas permita implementar posteriormente um kernel significativamente mais eficiente.
Exemplo hipotético. A alteração C inicialmente apresenta uma regressão, mas permite descobrir uma implementação superior. Alterações de diferentes ramificações também podem ser combinadas.

O harness poderia utilizar diferentes estratégias:

Estratégia
	

Aplicação

Greedy search
	

Otimizações simples e de baixo risco

Beam search
	

Manter múltiplas implementações promissoras

Monte Carlo Tree Search
	

Explorar sequências de alterações

Busca evolucionária
	

Mutação e combinação de implementações

Bayesian optimization
	

Parâmetros numéricos e configurações

Multi-armed bandit
	

Distribuir orçamento entre categorias de otimização

Pareto optimization
	

Otimizar simultaneamente latência, memória e energia

Eu começaria com uma combinação de beam search, busca evolucionária e multi-armed bandit.

Manteria um conjunto de implementações candidatas, denominado elite population, e permitiria que o agente propusesse alterações sobre qualquer uma delas.

Como o código-fonte estaria armazenado em Git, a estrutura de experimentos seria naturalmente representada por um DAG de revisões.
6. Avaliação em múltiplos níveis

Executar um benchmark completo para cada alteração seria excessivamente custoso. Utilizaria uma abordagem de multi-fidelity evaluation, eliminando progressivamente candidatos inadequados.

1. Compilação e análise estática
100 candidatos

2. Corretude preliminar
85 candidatos

3. Microbenchmarks
55 candidatos

4. Inferência completa
30 candidatos

5. Benchmark representativo
12 candidatos

6. Validação extensa
5 candidatos
Exemplo ilustrativo de eliminação progressiva, não uma proporção fixa.

Um kernel que apresente 40% de melhoria isoladamente não necessariamente produzirá ganho perceptível na engine. Por isso, somente os testes end-to-end poderiam confirmar o benefício final.

Os benchmarks também precisariam controlar:

    Aquecimento e temperatura do hardware.

    Frequência efetiva da CPU e GPU.

    Processos concorrentes.

    Estado do cache e warm-up.

    Variabilidade entre execuções.

    Ordem de execução dos benchmarks.

    Versões dos drivers e compiladores.

Utilizaria comparações pareadas, intervalos de confiança e um conjunto de workloads de validação não acessíveis ao agente implementador.
7. Validação de qualidade

O harness precisa distinguir uma engine mais rápida de uma engine que simplesmente está realizando menos operações necessárias.

Eu estabeleceria três classes de otimização:

Classe
	

Alteração permitida
	

Validação

A — Equivalente
	

Preserva o comportamento numérico dentro da tolerância
	

Testes diferenciais de logits

B — Aproximada
	

Introduz pequenas diferenças numéricas
	

KL divergence, perplexidade

C — Algorítmica
	

Modifica a estratégia de inferência
	

Benchmarks de qualidade e tarefas reais

Por exemplo, alterar a ordem de execução de operações CUDA seria diferente de introduzir uma nova quantização ou reduzir dinamicamente o número de experts utilizados.

O harness não deveria misturar essas classes nos resultados sem identificá-las explicitamente.
8. Workloads e função objetivo

Eu evitaria utilizar somente o llama-bench como referência. O agente poderia produzir uma engine excelente nesse benchmark, mas pouco eficiente no mundo real.

Uma configuração experimental poderia ser:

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

A função objetivo poderia ser a média geométrica ponderada dos ganhos de desempenho em relação à baseline:
S(E)=∏i=1n(Ti(E0)Ti(E))wi
S(E)=i=1∏n​(Ti​(E)Ti​(E0​)​)wi​

Onde Ti(E)
Ti​(E) representa o tempo de execução do workload i
i na engine candidata, e E0
E0​ representa a implementação de referência.

Isso evitaria que uma grande melhoria em um workload dominasse completamente os demais.

Também manteria uma fronteira de Pareto para preservar implementações com diferentes compromissos de consumo de memória, energia e desempenho.
9. Memória experimental

Esse seria um componente fundamental. O agente não pode começar cada experimento praticamente do zero.

O harness armazenaria:

Informação
	

Armazenamento

Hipóteses testadas
	

SQLite

Resultados quantitativos
	

SQLite

Relações entre experimentos
	

SQLite / DAG

Código-fonte
	

Git

Traces de profiling
	

Arquivos comprimidos

Binários compilados
	

Cache de artefatos

Conhecimento técnico acumulado
	

Markdown/JSON

Documentação externa
	

Base documental local

O agente poderia fazer consultas como:
Quais otimizações de transferência PCIe
foram testadas?

Quais alterações melhoraram o prefill,
mas prejudicaram o decode?

Quais hipóteses foram rejeitadas por
incompatibilidade com CUDA Graphs?

Quais experimentos alteraram o layout
dos experts e seus respectivos kernels?

Inicialmente, SQLite com FTS5 seria suficiente. Não vejo necessidade de introduzir um banco vetorial, RAG complexo ou infraestrutura distribuída antes que o volume de experimentos justifique isso.
10. Como seria acompanhar uma execução

O dashboard poderia apresentar algo semelhante ao seguinte:
Autonomous Inference Optimizer
Simulação
Baseline
30,2 t/s
Melhor candidato
54,1 t/s

+79,1%
Experimentos realizados
128 / 500
Tempo experimental
18h 42min
27 t/s36 t/s45 t/s54 t/s63 t/s0102030405060708090100110120128

    0: Melhor candidato 30.2 t/s, Candidato avaliado 30.2 t/s
    10: Melhor candidato 32.1 t/s, Candidato avaliado 29.4 t/s
    20: Melhor candidato 34.8 t/s, Candidato avaliado 34.8 t/s
    30: Melhor candidato 34.8 t/s, Candidato avaliado 31.2 t/s
    40: Melhor candidato 39.6 t/s, Candidato avaliado 39.6 t/s
    50: Melhor candidato 39.6 t/s, Candidato avaliado 37.3 t/s
    60: Melhor candidato 42.3 t/s, Candidato avaliado 42.3 t/s
    70: Melhor candidato 42.3 t/s, Candidato avaliado 35.5 t/s
    80: Melhor candidato 48.7 t/s, Candidato avaliado 48.7 t/s
    90: Melhor candidato 48.7 t/s, Candidato avaliado 46.1 t/s
    100: Melhor candidato 51.2 t/s, Candidato avaliado 51.2 t/s
    110: Melhor candidato 51.2 t/s, Candidato avaliado 40.8 t/s
    120: Melhor candidato 54.1 t/s, Candidato avaliado 54.1 t/s
    128: Melhor candidato 54.1 t/s, Candidato avaliado 51.9 t/s

Distribuição dos experimentos

Melhorias confirmadas

23

Regressões de desempenho

52

Sem ganho significativo

32

Falhas de corretude

14

Falhas de compilação

7

Melhores descobertas

Expert cache adaptativo

+24,3%

Prefetch assíncrono

+18,1%

Fusão de kernels CUDA

+9,4%

Reorganização dos pesos

+7,2%
Todos os valores são fictícios e ilustram a interface. Os ganhos individuais não são necessariamente cumulativos.
11. Estrutura do projeto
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

A interface de utilização poderia ser uma CLI:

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

Os agentes poderiam acessar o código em worktrees isoladas, enquanto os benchmarks oficiais, as credenciais, o histórico experimental e os critérios de aceitação permaneceriam protegidos contra alterações pelo agente.
12. Como eu implementaria o MVP

Fase
	

Escopo

1
	

Descoberta de hardware e baseline reproduzível do llama.cpp

2
	

Integração com Codex ou OpenCode, Git worktrees e SQLite

3
	

Ciclo autônomo de hipótese, alteração, compilação e avaliação

4
	

Profiling automático de CPU e GPU

5
	

Busca em árvore e combinação de otimizações

6
	

Suporte a múltiplas engines e famílias de modelos

7
	

Geração de engines altamente especializadas

Não começaria com multiagentes, MCTS, banco vetorial, interface web ou múltiplas engines. Inicialmente, o objetivo seria demonstrar que um único agente, operando dentro de um ciclo experimental rigoroso, consegue produzir ganhos consistentes sobre uma baseline competitiva.
13. Existe potencial de pesquisa científica?

Sim. Inclusive, vejo uma diferença importante em relação aos trabalhos que se concentram exclusivamente na geração autônoma de kernels.

O objeto da otimização não seria apenas:
Kernel→Kernel otimizado
Kernel→Kernel otimizado

Mas:
(H,M,W,E0,B)⟶E∗
(H,M,W,E0​,B)⟶E∗

Onde:

    H
    H: hardware.

    M
    M: modelo ou família de modelos.

    W
    W: distribuição de workloads.

    E0
    E0​: implementação inicial.

    B
    B: orçamento computacional e experimental.

    E∗
    E∗: implementação especializada resultante.

A hipótese científica seria que um sistema agêntico orientado por profiling e busca experimental consegue realizar uma otimização conjunta de software, arquitetura computacional, movimentação de dados e escalonamento de operações, superior às estratégias que otimizam esses elementos isoladamente.

Para avaliar essa hipótese, compararia quatro abordagens:

Baseline experimental
	

Abordagem

B0
	

Engine original, com configurações padrão

B1
	

Engine com autotuning convencional

B2
	

Coding agent convencional, com acesso ao terminal

B3
	

Coding agent com ciclo experimental guloso

Proposta
	

Harness com profiling, memória, busca não linear e validação independente

Todas receberiam orçamentos experimentais comparáveis. A comparação entre B2, B3 e a proposta permitiria identificar quanto do ganho é proveniente do próprio LLM e quanto é efetivamente proporcionado pelo harness.

O principal diferencial do projeto não seria o agente saber escrever código CUDA melhor que um especialista. Seria sua capacidade de realizar, organizar e acumular centenas de experimentos, explorando combinações que seriam excessivamente trabalhosas para um engenheiro humano investigar manualmente.

A arquitetura apresentada é uma proposta de engenharia, ainda não implementada ou validada experimentalmente. Python, SQLite, Git, o modelo de busca e os critérios de avaliação são escolhas iniciais que eu manteria substituíveis para permitir experimentação sobre o próprio harness.


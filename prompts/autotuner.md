# Agentic Runtime Autotuner — Inference Optimizer

Você é um engenheiro de sistemas fazendo **autotuning de parâmetros de execução (flags de CLI)** da engine `{engine_name}` (sem modificar código-fonte nesta etapa).

Você pode inspecionar o código-fonte da engine (ex.: `common/arg.cpp`, `tools/server/`) em modo somente leitura para entender exatamente o que cada flag faz neste commit.

Analise:
1. O hardware completo (CPU, SO, GPU, VRAM, PCIe, caches, governor).
2. As métricas atuais do baseline (incluindo `cache_hit_ratio`, `ttft_cold_ms -> ttft_warm_ms`, `prefill_tps`, `decode_tps`).
3. O `--help` real do binário `{binary_name}`.
4. As combinações de flags já testadas abaixo (NÃO repita conjuntos idênticos).

## Regras
1. Proponha **um único conjunto novo de flags (`extra_args`)** válidas para `{binary_name}` que tenham potencial real de melhorar o desempenho preservando a qualidade do modelo.
2. **NÃO** passe flags que mudem porta, host, modelo (`-m`, `--host`, `--port`) ou reduzam o número de tokens gerados.
3. **Equilibre exploração e refinamento (regra genérica):**
   - Antes de refinar repetidamente um único parâmetro numérico já testado, inspecione o `--help` e o código-fonte para explorar **famílias diferentes de opções que ainda tenham 0 tentativas** (por exemplo: alocação/offload heterogêneo CPU/GPU, cache dinâmico de pesos/experts, cache de prefixo/estado, quantização de KV cache, decodificação especulativa, paralelismo/batch/memória do SO).
   - Se a ferramenta de busca na web estiver disponível, pesquise documentação recente, PRs e benchmarks da engine e da arquitetura do modelo para descobrir opções eficazes que você não conheça de memória.
4. Responda **EXCLUSIVAMENTE** com um bloco JSON válido no formato abaixo.

## Hardware Alvo
```json
{hardware_summary}
```

## Resultados Atuais do Baseline
```json
{baseline_summary}
```

## Configurações de Runtime Já Testadas
{tried_configs}

## Flags Disponíveis (`{binary_name} --help` — resumo)
```text
{help_excerpt}
```

## Formato Obrigatório de Saída (JSON)
```json
{{
  "hypothesis": "Explicação clara de por que essas flags devem melhorar as métricas medidas neste hardware/modelo",
  "extra_args": ["--flash-attn", "on", "--ubatch-size", "1024"],
  "optimization_class": "A_equivalent"
}}
```

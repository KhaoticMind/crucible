# Build / Runtime Self-Repair — Inference Optimizer

A compilação ou execução da worktree `{worktree_path}` para o experimento `{experiment_id}` falhou.

## Hipótese Original
- **Hipótese:** {hypothesis}
- **Mudança proposta:** {proposed_change}

## Erro de Compilação / Execução (Backtrace)
```text
{build_error}
```

## Instruções
1. Analise o erro (compilação, assert, crash de runtime/CUDA ou OOM) e corrija a causa raiz mantendo a intenção da mudança proposta.
2. Edite **apenas** arquivos dentro desta worktree (`{worktree_path}`).
3. Não remova arquivos nem altere o control plane.

"""Coding agent integration (Codex, Claude Code, OpenCode, custom) & researcher."""
from optimizer.agents.autotuner import (
    AutotuneSummary,
    ProposedRuntimeConfig,
    build_autotuner_prompt,
    parse_runtime_config_json,
    run_agentic_autotune,
)
from optimizer.agents.researcher import (
    ProposedHypothesis,
    build_repair_prompt,
    build_researcher_prompt,
    parse_hypothesis_json,
    propose_hypothesis_with_agent,
)
from optimizer.agents.runner import (
    AgentInvocationResult,
    build_agent_command,
    build_agent_env,
    build_implementer_prompt,
    run_coding_agent,
)

__all__ = [
    "AgentInvocationResult",
    "AutotuneSummary",
    "ProposedHypothesis",
    "ProposedRuntimeConfig",
    "build_agent_command",
    "build_agent_env",
    "build_autotuner_prompt",
    "build_implementer_prompt",
    "build_repair_prompt",
    "build_researcher_prompt",
    "parse_hypothesis_json",
    "parse_runtime_config_json",
    "propose_hypothesis_with_agent",
    "run_agentic_autotune",
    "run_coding_agent",
]

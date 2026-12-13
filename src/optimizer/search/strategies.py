"""Non-linear search strategies: Beam Search, UCB1 Category Bandit, Crossover & DAG Tree (Phase 5)."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from optimizer.storage.db import ExperimentStore

DEFAULT_CATEGORIES: dict[str, tuple[str, ...]] = {
    "cuda_kernels": ("mmq", "mmvq", "mul_mat", "kernel", "warp", "tile", "launch_bounds", "concat"),
    "attention_kv": ("fattn", "flash", "attention", "kv", "gdn", "delta_net", "rope", "softmax"),
    "quantization_fusion": ("quant", "q4_k", "q6_k", "q8_1", "fuse", "fusion", "rms_norm", "dequant"),
    "memory_transfer": ("pcie", "memcpy", "prefetch", "pinned", "buffer", "vram", "cache", "offload"),
    "scheduling_dispatch": ("graph", "stream", "dispatch", "sched", "batch", "thread", "cmake"),
}


@dataclass
class CandidateSelection:
    parent_id: str | None  # None means branch from baseline HEAD
    parent_score_s: float
    strategy_note: str


def _ancestors(exp_map: dict[str, dict[str, Any]], exp_id: str) -> set[str]:
    seen: set[str] = set()
    cur: str | None = exp_id
    while cur and cur in exp_map and cur not in seen:
        seen.add(cur)
        cur = exp_map[cur].get("parent_experiment_id")
    return seen


def infer_category(exp: dict[str, Any]) -> str:
    """Classify an experiment into an optimization category for bandit tracking."""
    blob = (
        f"{exp.get('hypothesis', '')} {exp.get('proposed_change', '')} "
        f"{' '.join(exp.get('scope') or [])}"
    ).lower()
    best_cat = "cuda_kernels"
    best_hits = 0
    for cat, keywords in DEFAULT_CATEGORIES.items():
        hits = sum(1 for kw in keywords if kw in blob)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


class BeamSearchSelector:
    """Maintains an elite population of size `beam_width` and selects parents via UCB1."""

    def __init__(
        self,
        beam_width: int = 3,
        exploration_c: float = 0.15,
        allow_stepping_stones: bool = False,
        stepping_stone_floor: float = 0.97,
    ) -> None:
        self.beam_width = max(1, beam_width)
        self.exploration_c = exploration_c
        self.allow_stepping_stones = allow_stepping_stones
        self.stepping_stone_floor = stepping_stone_floor

    def elite_population(
        self,
        experiments: list[dict[str, Any]],
        hardware_fingerprint: str,
    ) -> list[dict[str, Any]]:
        """Return up to `beam_width` top-scoring valid candidates for this hardware."""
        eligible: list[dict[str, Any]] = []
        for e in experiments:
            if e.get("hardware_fingerprint") != hardware_fingerprint:
                continue
            score = e.get("score_s")
            if not isinstance(score, (int, float)):
                continue
            if not (e.get("patch_diff") or "").strip():
                continue
            if e.get("status") == "accepted":
                eligible.append(e)
            elif (
                self.allow_stepping_stones
                and e.get("status") == "rejected"
                and e.get("correctness_passed") is True
                and float(score) >= self.stepping_stone_floor
            ):
                eligible.append(e)

        eligible.sort(key=lambda x: float(x["score_s"]), reverse=True)
        return eligible[: self.beam_width]

    def select_parent(
        self,
        store: ExperimentStore,
        engine_name: str,
        hardware_fingerprint: str,
        model_name: str | None = None,
        base_commit: str | None = None,
    ) -> CandidateSelection:
        """Pick the next parent node from the elite beam (+ baseline root) using UCB1."""
        all_exps = store.list_experiments(
            limit=500,
            engine_name=engine_name,
            model_name=model_name,
            base_commit=base_commit,
        )
        elite = self.elite_population(all_exps, hardware_fingerprint)
        if not elite:
            return CandidateSelection(
                parent_id=None,
                parent_score_s=1.0,
                strategy_note="beam: no elite candidates yet, branching from baseline",
            )

        # Count how many children each parent already spawned
        child_counts: dict[str | None, int] = {}
        for e in all_exps:
            if e.get("hardware_fingerprint") != hardware_fingerprint:
                continue
            p = e.get("parent_experiment_id")
            child_counts[p] = child_counts.get(p, 0) + 1

        total_visits = sum(child_counts.values()) + 1

        # Pool includes elite candidates + baseline root (so search can always start fresh branches)
        pool: list[tuple[str | None, float]] = [(e["id"], float(e["score_s"])) for e in elite]
        if len(elite) < self.beam_width:
            pool.append((None, 1.0))

        best_choice: tuple[str | None, float] = pool[0]
        best_ucb = -1e9
        for pid, score in pool:
            visits = child_counts.get(pid, 0)
            bonus = self.exploration_c * math.sqrt(math.log(total_visits + 1) / (visits + 1))
            ucb = score + bonus
            if ucb > best_ucb:
                best_ucb = ucb
                best_choice = (pid, score)

        pid, score = best_choice
        return CandidateSelection(
            parent_id=pid,
            parent_score_s=score,
            strategy_note=(
                f"beam(width={self.beam_width}, elite={len(elite)}): "
                f"selected {pid or 'baseline'} (S={score:.4f}, UCB={best_ucb:.4f})"
            ),
        )


class CategoryBandit:
    """UCB1 multi-armed bandit allocating exploration across optimization categories."""

    def __init__(self, categories: list[str] | None = None, exploration_c: float = 0.25) -> None:
        self.categories = categories or list(DEFAULT_CATEGORIES.keys())
        self.exploration_c = exploration_c

    def select_category(
        self,
        experiments: list[dict[str, Any]],
        hardware_fingerprint: str,
    ) -> tuple[str, dict[str, dict[str, float]]]:
        """Return (recommended_category, stats_by_category)."""
        pulls: dict[str, int] = {c: 0 for c in self.categories}
        rewards: dict[str, float] = {c: 0.0 for c in self.categories}

        for e in experiments:
            if e.get("hardware_fingerprint") != hardware_fingerprint:
                continue
            cat = infer_category(e)
            if cat not in pulls:
                continue
            pulls[cat] += 1
            score = e.get("score_s")
            if e.get("status") == "accepted" and isinstance(score, (int, float)):
                rewards[cat] += max(0.0, float(score) - 1.0)

        total_pulls = sum(pulls.values())
        stats: dict[str, dict[str, float]] = {}
        best_cat = self.categories[0]
        best_ucb = -1e9

        for cat in self.categories:
            n = pulls[cat]
            mean_r = (rewards[cat] / n) if n > 0 else 0.0
            ucb = float("inf") if n == 0 else mean_r + self.exploration_c * math.sqrt(math.log(total_pulls + 1) / n)
            stats[cat] = {"pulls": float(n), "mean_reward": round(mean_r, 4)}
            if ucb > best_ucb:
                best_ucb = ucb
                best_cat = cat

        return best_cat, stats


def select_crossover_pair(
    store: ExperimentStore,
    engine_name: str,
    hardware_fingerprint: str,
    model_name: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Find two independent accepted experiments suitable for patch combination."""
    all_exps = store.list_experiments(limit=500, engine_name=engine_name, model_name=model_name)
    hw_exps = [e for e in all_exps if e.get("hardware_fingerprint") == hardware_fingerprint]
    exp_map = {e["id"]: e for e in hw_exps}

    # Track pairs already combined (tagged in scope as "crossover:<idA>+<idB>")
    already_combined: set[frozenset[str]] = set()
    for e in hw_exps:
        for tag in e.get("scope") or []:
            if isinstance(tag, str) and tag.startswith("crossover:") and "+" in tag:
                pair = tag.split(":", 1)[1].split("+", 1)
                already_combined.add(frozenset(pair))

    accepted = [
        e
        for e in hw_exps
        if e.get("status") == "accepted"
        and isinstance(e.get("score_s"), (int, float))
        and (e.get("patch_diff") or "").strip()
    ]
    accepted.sort(key=lambda x: float(x["score_s"]), reverse=True)

    for i in range(len(accepted)):
        for j in range(i + 1, len(accepted)):
            a, b = accepted[i], accepted[j]
            if frozenset({a["id"], b["id"]}) in already_combined:
                continue
            anc_a = _ancestors(exp_map, a["id"])
            anc_b = _ancestors(exp_map, b["id"])
            # Skip if one is an ancestor of the other (already stacked)
            if a["id"] in anc_b or b["id"] in anc_a:
                continue
            return a, b
    return None


def format_experiment_tree(experiments: list[dict[str, Any]]) -> str:
    """Render experiments as an ASCII DAG tree rooted at baseline."""
    if not experiments:
        return "No experiments recorded yet."

    by_parent: dict[str | None, list[dict[str, Any]]] = {}
    ids = {e["id"] for e in experiments}
    for e in sorted(experiments, key=lambda x: x["id"]):
        pid = e.get("parent_experiment_id")
        if pid not in ids:
            pid = None
        by_parent.setdefault(pid, []).append(e)

    lines: list[str] = ["baseline (S=1.0000)"]

    def _walk(parent_id: str | None, prefix: str) -> None:
        children = by_parent.get(parent_id, [])
        for idx, node in enumerate(children):
            is_last = idx == len(children) - 1
            branch = "└── " if is_last else "├── "
            score = f"S={node['score_s']:.4f}" if isinstance(node.get("score_s"), (int, float)) else "S=-"
            hyp = node["hypothesis"].replace("\n", " ")[:52]
            lines.append(f"{prefix}{branch}{node['id']} [{node['status']}, {score}] {hyp}")
            next_prefix = prefix + ("    " if is_last else "│   ")
            _walk(node["id"], next_prefix)

    _walk(None, "")
    return "\n".join(lines)


def detect_stalled_scopes(
    experiments: list[dict[str, Any]],
    hardware_fingerprint: str,
    consecutive_rejections: int = 2,
    window: int = 5,
    max_stalled: int = 2,
) -> list[str]:
    """Identify scopes that stalled within a sliding window of recent evaluated failures.

    Resets on any accepted experiment, ignores no-code-change aborts, expires automatically
    as newer experiments explore other scopes, and caps the cooldown set so the engine's
    core files are never permanently locked out simultaneously.
    """
    hw_exps = [e for e in experiments if e.get("hardware_fingerprint") == hardware_fingerprint]
    # Assume experiments are newest-first (as returned by list_experiments)
    stalled_counts: dict[str, int] = {}
    first_seen_rank: dict[str, int] = {}
    inspected = 0
    for exp in hw_exps:
        if exp.get("status") == "accepted":
            # Stop streak inspection at the last accepted win so winning areas are never cooled down
            break
        if exp.get("status") not in {"rejected", "failed"}:
            continue
        reason = str(exp.get("decision_reason") or "").lower()
        if "produced no code changes" in reason:
            continue
        scopes = [str(s).strip() for s in (exp.get("scope") or []) if str(s).strip()]
        if not scopes:
            continue
        inspected += 1
        for s in scopes:
            stalled_counts[s] = stalled_counts.get(s, 0) + 1
            if s not in first_seen_rank:
                first_seen_rank[s] = inspected
        if window > 0 and inspected >= window:
            break
    candidates = [s for s, cnt in stalled_counts.items() if cnt >= consecutive_rejections]
    # Prioritize most recently stalled scopes and cap list size
    candidates.sort(key=lambda s: (first_seen_rank.get(s, 999), s))
    if max_stalled > 0:
        candidates = candidates[:max_stalled]
    return sorted(candidates)

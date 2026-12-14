"""SQLite persistence for hardware profiles, engines, builds, and baseline runs."""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from optimizer.hardware.schema import HardwareProfile

SCHEMA_SQL = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS hardware_profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    fingerprint TEXT NOT NULL,
    hostname TEXT NOT NULL,
    os_system TEXT NOT NULL,
    cpu_model TEXT NOT NULL,
    primary_gpu TEXT,
    recommended_backend TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    profile_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_hw_fingerprint ON hardware_profiles(fingerprint);

CREATE TABLE IF NOT EXISTS engines (
    name TEXT PRIMARY KEY,
    engine_type TEXT NOT NULL,
    repo_path TEXT NOT NULL,
    registered_at TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS builds (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    engine_name TEXT NOT NULL REFERENCES engines(name),
    hardware_fingerprint TEXT NOT NULL,
    git_commit TEXT,
    git_dirty INTEGER NOT NULL DEFAULT 0,
    backend TEXT NOT NULL,
    build_dir TEXT NOT NULL,
    cmake_flags_json TEXT NOT NULL,
    binaries_json TEXT NOT NULL,
    built_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS benchmark_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_kind TEXT NOT NULL,
    engine_name TEXT NOT NULL REFERENCES engines(name),
    build_id INTEGER REFERENCES builds(id),
    hardware_fingerprint TEXT NOT NULL,
    suite_name TEXT NOT NULL,
    model_path TEXT NOT NULL,
    model_name TEXT NOT NULL,
    status TEXT NOT NULL,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    summary_json TEXT NOT NULL DEFAULT '{}',
    telemetry_before_json TEXT NOT NULL DEFAULT '{}',
    telemetry_after_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS workload_results (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id INTEGER NOT NULL REFERENCES benchmark_runs(id) ON DELETE CASCADE,
    workload_name TEXT NOT NULL,
    weight REAL NOT NULL,
    prompt_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    prefill_tps_mean REAL,
    prefill_tps_stdev REAL,
    decode_tps_mean REAL,
    decode_tps_stdev REAL,
    total_time_s_mean REAL,
    raw_samples_json TEXT NOT NULL DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    parent_experiment_id TEXT REFERENCES experiments(id),
    engine_name TEXT NOT NULL REFERENCES engines(name),
    hardware_fingerprint TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    proposed_change TEXT NOT NULL,
    optimization_class TEXT NOT NULL DEFAULT 'A_equivalent',
    scope_json TEXT NOT NULL DEFAULT '[]',
    status TEXT NOT NULL DEFAULT 'created',
    worktree_path TEXT,
    branch_name TEXT,
    base_commit TEXT,
    patch_diff TEXT NOT NULL DEFAULT '',
    build_id INTEGER REFERENCES builds(id),
    run_id INTEGER REFERENCES benchmark_runs(id),
    baseline_run_id INTEGER REFERENCES benchmark_runs(id),
    score_s REAL,
    correctness_passed INTEGER,
    correctness_json TEXT NOT NULL DEFAULT '{}',
    decision_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_exp_engine_hw ON experiments(engine_name, hardware_fingerprint);
CREATE INDEX IF NOT EXISTS idx_exp_status ON experiments(status);

CREATE TABLE IF NOT EXISTS profiles (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    profiler TEXT NOT NULL,
    engine_name TEXT NOT NULL REFERENCES engines(name),
    build_id INTEGER REFERENCES builds(id),
    experiment_id TEXT REFERENCES experiments(id),
    hardware_fingerprint TEXT NOT NULL,
    model_name TEXT NOT NULL,
    backend TEXT NOT NULL,
    collected_at TEXT NOT NULL,
    raw_report_path TEXT,
    bottleneck_summary TEXT NOT NULL DEFAULT '',
    report_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_prof_engine_hw ON profiles(engine_name, hardware_fingerprint);

CREATE TABLE IF NOT EXISTS runtime_configs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    engine_name TEXT NOT NULL REFERENCES engines(name),
    build_id INTEGER REFERENCES builds(id),
    hardware_fingerprint TEXT NOT NULL,
    suite_name TEXT NOT NULL,
    model_name TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    extra_args_json TEXT NOT NULL,
    run_id INTEGER REFERENCES benchmark_runs(id),
    score_s REAL,
    quality_passed INTEGER,
    accepted INTEGER NOT NULL DEFAULT 0,
    decision_reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rtcfg_engine_hw ON runtime_configs(engine_name, hardware_fingerprint, suite_name);

CREATE TABLE IF NOT EXISTS backlog_ideas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    engine_name TEXT NOT NULL REFERENCES engines(name),
    hardware_fingerprint TEXT NOT NULL,
    model_name TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL,
    hypothesis TEXT NOT NULL,
    proposed_change TEXT NOT NULL,
    optimization_class TEXT NOT NULL DEFAULT 'A_equivalent',
    scope_json TEXT NOT NULL DEFAULT '[]',
    priority INTEGER NOT NULL DEFAULT 50,
    expected_gain TEXT NOT NULL DEFAULT '',
    evidence TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'open',
    promoted_experiment_id TEXT REFERENCES experiments(id),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_backlog_engine_hw ON backlog_ideas(engine_name, hardware_fingerprint, status, priority);
"""

FTS5_SQL = """
CREATE VIRTUAL TABLE IF NOT EXISTS experiments_fts USING fts5(
    exp_id UNINDEXED,
    hypothesis,
    proposed_change,
    scope_text,
    decision_reason
);
"""


class ExperimentStore:
    """SQLite-backed store for hardware profiles, engine builds, and benchmarks."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        self._fts5_enabled = False
        with self._connect() as conn:
            conn.executescript(SCHEMA_SQL)
            try:
                conn.executescript(FTS5_SQL)
                self._fts5_enabled = True
            except sqlite3.OperationalError:
                self._fts5_enabled = False

    # --- Hardware Profiles ---

    def save_hardware_profile(self, profile: HardwareProfile) -> int:
        primary = profile.primary_gpu()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO hardware_profiles (
                    fingerprint, hostname, os_system, cpu_model, primary_gpu,
                    recommended_backend, collected_at, profile_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    profile.fingerprint(),
                    profile.hostname,
                    profile.os.system,
                    profile.cpu.model,
                    primary.name if primary else None,
                    profile.recommended_backend(),
                    profile.collected_at,
                    profile.to_json(indent=None),  # type: ignore[arg-type]
                ),
            )
            return int(cur.lastrowid)

    def get_latest_hardware_profile(self) -> HardwareProfile | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT profile_json FROM hardware_profiles ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return None
            return HardwareProfile.from_dict(json.loads(row["profile_json"]))

    # --- Engines ---

    def register_engine(
        self,
        name: str,
        engine_type: str,
        repo_path: str | Path,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO engines (name, engine_type, repo_path, registered_at, metadata_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(name) DO UPDATE SET
                    engine_type = excluded.engine_type,
                    repo_path = excluded.repo_path,
                    registered_at = excluded.registered_at,
                    metadata_json = excluded.metadata_json
                """,
                (
                    name,
                    engine_type,
                    str(Path(repo_path).resolve()),
                    now,
                    json.dumps(metadata or {}),
                ),
            )

    def get_engine(self, name: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM engines WHERE name = ?", (name,)).fetchone()
            if not row:
                return None
            data = dict(row)
            data["metadata"] = json.loads(data.pop("metadata_json"))
            return data

    def list_engines(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM engines ORDER BY name").fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["metadata"] = json.loads(item.pop("metadata_json"))
                out.append(item)
            return out

    # --- Builds ---

    def save_build(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        git_commit: str | None,
        git_dirty: bool,
        backend: str,
        build_dir: str | Path,
        cmake_flags: list[str],
        binaries: dict[str, str],
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO builds (
                    engine_name, hardware_fingerprint, git_commit, git_dirty,
                    backend, build_dir, cmake_flags_json, binaries_json, built_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    engine_name,
                    hardware_fingerprint,
                    git_commit,
                    1 if git_dirty else 0,
                    backend,
                    str(Path(build_dir).resolve()),
                    json.dumps(cmake_flags),
                    json.dumps(binaries),
                    now,
                ),
            )
            return int(cur.lastrowid)

    def get_latest_build(
        self, engine_name: str, hardware_fingerprint: str | None = None
    ) -> dict[str, Any] | None:
        with self._connect() as conn:
            if hardware_fingerprint:
                row = conn.execute(
                    """
                    SELECT * FROM builds
                    WHERE engine_name = ? AND hardware_fingerprint = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (engine_name, hardware_fingerprint),
                ).fetchone()
            else:
                row = conn.execute(
                    "SELECT * FROM builds WHERE engine_name = ? ORDER BY id DESC LIMIT 1",
                    (engine_name,),
                ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["git_dirty"] = bool(item["git_dirty"])
            item["cmake_flags"] = json.loads(item.pop("cmake_flags_json"))
            item["binaries"] = json.loads(item.pop("binaries_json"))
            return item

    # --- Benchmark Runs ---

    def create_benchmark_run(
        self,
        run_kind: str,
        engine_name: str,
        build_id: int | None,
        hardware_fingerprint: str,
        suite_name: str,
        model_path: str | Path,
        telemetry_before: dict[str, Any] | None = None,
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        model_p = Path(model_path)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO benchmark_runs (
                    run_kind, engine_name, build_id, hardware_fingerprint,
                    suite_name, model_path, model_name, status, started_at,
                    telemetry_before_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?, ?)
                """,
                (
                    run_kind,
                    engine_name,
                    build_id,
                    hardware_fingerprint,
                    suite_name,
                    str(model_p),
                    model_p.name,
                    now,
                    json.dumps(telemetry_before or {}),
                ),
            )
            return int(cur.lastrowid)

    def save_workload_result(
        self,
        run_id: int,
        workload_name: str,
        weight: float,
        prompt_tokens: int,
        output_tokens: int,
        prefill_tps_mean: float | None,
        prefill_tps_stdev: float | None,
        decode_tps_mean: float | None,
        decode_tps_stdev: float | None,
        total_time_s_mean: float | None,
        raw_samples: list[dict[str, Any]],
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO workload_results (
                    run_id, workload_name, weight, prompt_tokens, output_tokens,
                    prefill_tps_mean, prefill_tps_stdev,
                    decode_tps_mean, decode_tps_stdev,
                    total_time_s_mean, raw_samples_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    workload_name,
                    weight,
                    prompt_tokens,
                    output_tokens,
                    prefill_tps_mean,
                    prefill_tps_stdev,
                    decode_tps_mean,
                    decode_tps_stdev,
                    total_time_s_mean,
                    json.dumps(raw_samples),
                ),
            )
            return int(cur.lastrowid)

    def finish_benchmark_run(
        self,
        run_id: int,
        status: str,
        summary: dict[str, Any],
        telemetry_after: dict[str, Any] | None = None,
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                UPDATE benchmark_runs
                SET status = ?, finished_at = ?, summary_json = ?, telemetry_after_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    now,
                    json.dumps(summary),
                    json.dumps(telemetry_after or {}),
                    run_id,
                ),
            )

    def list_benchmark_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT r.*, b.backend, b.git_commit
                FROM benchmark_runs r
                LEFT JOIN builds b ON r.build_id = b.id
                ORDER BY r.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["summary"] = json.loads(item.pop("summary_json"))
                item["telemetry_before"] = json.loads(item.pop("telemetry_before_json"))
                item["telemetry_after"] = json.loads(item.pop("telemetry_after_json"))
                out.append(item)
            return out

    def get_workload_results(self, run_id: int) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM workload_results WHERE run_id = ? ORDER BY id",
                (run_id,),
            ).fetchall()
            out: list[dict[str, Any]] = []
            for row in rows:
                item = dict(row)
                item["raw_samples"] = json.loads(item.pop("raw_samples_json"))
                out.append(item)
            return out

    def get_benchmark_run(self, run_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT r.*, b.backend, b.git_commit, b.binaries_json
                FROM benchmark_runs r
                LEFT JOIN builds b ON r.build_id = b.id
                WHERE r.id = ?
                """,
                (run_id,),
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["summary"] = json.loads(item.pop("summary_json"))
            item["telemetry_before"] = json.loads(item.pop("telemetry_before_json"))
            item["telemetry_after"] = json.loads(item.pop("telemetry_after_json"))
            bins_raw = item.pop("binaries_json", None)
            item["binaries"] = json.loads(bins_raw) if bins_raw else {}
            return item

    def get_latest_baseline_run(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        model_name: str | None = None,
        suite_name: str | None = None,
    ) -> dict[str, Any] | None:
        clauses = [
            "r.run_kind = 'baseline'",
            "r.status = 'completed'",
            "r.engine_name = ?",
            "r.hardware_fingerprint = ?",
        ]
        params: list[Any] = [engine_name, hardware_fingerprint]
        if model_name:
            clauses.append("r.model_name = ?")
            params.append(model_name)
        if suite_name:
            clauses.append("r.suite_name = ?")
            params.append(suite_name)

        sql = f"""
            SELECT r.*, b.backend, b.git_commit, b.binaries_json
            FROM benchmark_runs r
            LEFT JOIN builds b ON r.build_id = b.id
            WHERE {' AND '.join(clauses)}
            ORDER BY r.id DESC
            LIMIT 1
        """
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            if not row:
                return None
            item = dict(row)
            item["summary"] = json.loads(item.pop("summary_json"))
            item["telemetry_before"] = json.loads(item.pop("telemetry_before_json"))
            item["telemetry_after"] = json.loads(item.pop("telemetry_after_json"))
            bins_raw = item.pop("binaries_json", None)
            item["binaries"] = json.loads(bins_raw) if bins_raw else {}
            return item

    # --- Experiments & FTS5 Experimental Memory (Phase 2) ---

    def next_experiment_id(self) -> str:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
            count = int(row["cnt"]) if row else 0
            n = count + 1
            while True:
                cand = f"exp_{n:04d}"
                exists = conn.execute("SELECT 1 FROM experiments WHERE id = ?", (cand,)).fetchone()
                if not exists:
                    return cand
                n += 1

    def _sync_fts(self, conn: sqlite3.Connection, exp_id: str) -> None:
        if not getattr(self, "_fts5_enabled", False):
            return
        row = conn.execute(
            "SELECT id, hypothesis, proposed_change, scope_json, decision_reason FROM experiments WHERE id = ?",
            (exp_id,),
        ).fetchone()
        conn.execute("DELETE FROM experiments_fts WHERE exp_id = ?", (exp_id,))
        if row:
            scope_list = json.loads(row["scope_json"] or "[]")
            scope_text = " ".join(str(s) for s in scope_list)
            conn.execute(
                """
                INSERT INTO experiments_fts (exp_id, hypothesis, proposed_change, scope_text, decision_reason)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    row["id"],
                    row["hypothesis"],
                    row["proposed_change"],
                    scope_text,
                    row["decision_reason"],
                ),
            )

    def create_experiment(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        hypothesis: str,
        proposed_change: str,
        optimization_class: str = "A_equivalent",
        scope: list[str] | None = None,
        parent_experiment_id: str | None = None,
        worktree_path: str | Path | None = None,
        branch_name: str | None = None,
        base_commit: str | None = None,
        exp_id: str | None = None,
    ) -> str:
        eid = exp_id or self.next_experiment_id()
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO experiments (
                    id, parent_experiment_id, engine_name, hardware_fingerprint,
                    hypothesis, proposed_change, optimization_class, scope_json,
                    status, worktree_path, branch_name, base_commit,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'created', ?, ?, ?, ?, ?)
                """,
                (
                    eid,
                    parent_experiment_id,
                    engine_name,
                    hardware_fingerprint,
                    hypothesis,
                    proposed_change,
                    optimization_class,
                    json.dumps(scope or []),
                    str(worktree_path) if worktree_path else None,
                    branch_name,
                    base_commit,
                    now,
                    now,
                ),
            )
            self._sync_fts(conn, eid)
        return eid

    def _hydrate_experiment(self, row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["scope"] = json.loads(item.pop("scope_json") or "[]")
        item["correctness"] = json.loads(item.pop("correctness_json") or "{}")
        if item["correctness_passed"] is not None:
            item["correctness_passed"] = bool(item["correctness_passed"])
        return item

    def get_experiment(self, exp_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM experiments WHERE id = ?", (exp_id,)).fetchone()
            if not row:
                return None
            return self._hydrate_experiment(row)

    def update_experiment(self, exp_id: str, **fields: Any) -> None:
        allowed = {
            "status",
            "worktree_path",
            "branch_name",
            "base_commit",
            "patch_diff",
            "build_id",
            "run_id",
            "baseline_run_id",
            "score_s",
            "correctness_passed",
            "correctness",
            "decision_reason",
        }
        updates: list[str] = []
        values: list[Any] = []
        for k, v in fields.items():
            if k not in allowed:
                raise ValueError(f"Unsupported experiment field: {k}")
            if k == "correctness":
                updates.append("correctness_json = ?")
                values.append(json.dumps(v or {}))
            elif k == "correctness_passed":
                updates.append("correctness_passed = ?")
                values.append(None if v is None else (1 if v else 0))
            elif k == "worktree_path":
                updates.append("worktree_path = ?")
                values.append(str(v) if v is not None else None)
            else:
                updates.append(f"{k} = ?")
                values.append(v)

        if not updates:
            return
        updates.append("updated_at = ?")
        values.append(datetime.now(timezone.utc).isoformat())
        values.append(exp_id)

        with self._connect() as conn:
            conn.execute(f"UPDATE experiments SET {', '.join(updates)} WHERE id = ?", values)
            self._sync_fts(conn, exp_id)

    def list_experiments(
        self,
        limit: int = 20,
        engine_name: str | None = None,
        status: str | None = None,
        model_name: str | None = None,
        base_commit: str | None = None,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if engine_name:
            clauses.append("e.engine_name = ?")
            params.append(engine_name)
        if status:
            clauses.append("e.status = ?")
            params.append(status)
        if model_name:
            clauses.append("br.model_name = ?")
            params.append(model_name)
        if base_commit:
            clauses.append("e.base_commit = ?")
            params.append(base_commit)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT e.*
                FROM experiments e
                LEFT JOIN benchmark_runs br ON br.id = COALESCE(e.baseline_run_id, e.run_id)
                {where}
                ORDER BY e.created_at DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._hydrate_experiment(r) for r in rows]

    def search_experiments(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        """Full-text search across hypotheses, changes, scopes, and decisions (FTS5)."""
        cleaned = query.strip()
        if not cleaned:
            return self.list_experiments(limit=limit)

        with self._connect() as conn:
            if getattr(self, "_fts5_enabled", False):
                try:
                    rows = conn.execute(
                        """
                        SELECT e.*
                        FROM experiments_fts f
                        JOIN experiments e ON e.id = f.exp_id
                        WHERE experiments_fts MATCH ?
                        ORDER BY rank
                        LIMIT ?
                        """,
                        (cleaned, limit),
                    ).fetchall()
                    return [self._hydrate_experiment(r) for r in rows]
                except sqlite3.OperationalError:
                    pass

            pattern = f"%{cleaned}%"
            rows = conn.execute(
                """
                SELECT * FROM experiments
                WHERE hypothesis LIKE ? OR proposed_change LIKE ? OR scope_json LIKE ? OR decision_reason LIKE ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (pattern, pattern, pattern, pattern, limit),
            ).fetchall()
            return [self._hydrate_experiment(r) for r in rows]

    # --- Profiling Reports (Phase 4) ---

    def save_profile(self, report_dict: dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO profiles (
                    profiler, engine_name, build_id, experiment_id,
                    hardware_fingerprint, model_name, backend,
                    collected_at, raw_report_path, bottleneck_summary, report_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    report_dict["profiler"],
                    report_dict["engine_name"],
                    report_dict.get("build_id"),
                    report_dict.get("experiment_id"),
                    report_dict["hardware_fingerprint"],
                    report_dict["model_name"],
                    report_dict["backend"],
                    report_dict["collected_at"],
                    report_dict.get("raw_report_path"),
                    report_dict.get("bottleneck_summary", ""),
                    json.dumps(report_dict),
                ),
            )
            return int(cur.lastrowid)

    def get_latest_profile(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        model_name: str | None = None,
    ) -> dict[str, Any] | None:
        clauses = ["engine_name = ?", "hardware_fingerprint = ?"]
        params: list[Any] = [engine_name, hardware_fingerprint]
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        sql = f"""
            SELECT report_json FROM profiles
            WHERE {' AND '.join(clauses)}
            ORDER BY id DESC LIMIT 1
        """
        with self._connect() as conn:
            row = conn.execute(sql, params).fetchone()
            if not row:
                return None
            return json.loads(row["report_json"])

    def get_latest_baselines_all_suites(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        model_name: str,
    ) -> dict[str, dict[str, Any]]:
        """Return latest completed baseline summary per suite for full Researcher visibility."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT suite_name, summary_json
                FROM benchmark_runs
                WHERE run_kind = 'baseline'
                  AND status = 'completed'
                  AND engine_name = ?
                  AND hardware_fingerprint = ?
                  AND model_name = ?
                ORDER BY id DESC
                """,
                (engine_name, hardware_fingerprint, model_name),
            ).fetchall()
            out: dict[str, dict[str, Any]] = {}
            for r in rows:
                sname = str(r["suite_name"])
                if sname not in out:
                    out[sname] = json.loads(r["summary_json"])
            return out

    # --- Runtime Configs (Agentic Autotune B1) ---

    def save_runtime_config(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        suite_name: str,
        model_name: str,
        hypothesis: str,
        extra_args: list[str],
        build_id: int | None = None,
        run_id: int | None = None,
        score_s: float | None = None,
        quality_passed: bool | None = None,
        accepted: bool = False,
        decision_reason: str = "",
    ) -> int:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO runtime_configs (
                    engine_name, build_id, hardware_fingerprint, suite_name, model_name,
                    hypothesis, extra_args_json, run_id, score_s, quality_passed,
                    accepted, decision_reason, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    engine_name,
                    build_id,
                    hardware_fingerprint,
                    suite_name,
                    model_name,
                    hypothesis,
                    json.dumps(extra_args),
                    run_id,
                    score_s,
                    None if quality_passed is None else (1 if quality_passed else 0),
                    1 if accepted else 0,
                    decision_reason,
                    now,
                ),
            )
            return int(cur.lastrowid)

    def list_runtime_configs(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        suite_name: str | None = None,
        model_name: str | None = None,
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        clauses = ["engine_name = ?", "hardware_fingerprint = ?"]
        params: list[Any] = [engine_name, hardware_fingerprint]
        if suite_name:
            clauses.append("suite_name = ?")
            params.append(suite_name)
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        params.append(limit)
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT rc.*, br.summary_json AS run_summary_json
                FROM runtime_configs rc
                LEFT JOIN benchmark_runs br ON br.id = rc.run_id
                WHERE {' AND '.join('rc.' + c for c in clauses)}
                ORDER BY rc.id DESC LIMIT ?
                """,
                params,
            ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                item = dict(r)
                item["extra_args"] = json.loads(item.pop("extra_args_json"))
                item["accepted"] = bool(item["accepted"])
                if item["quality_passed"] is not None:
                    item["quality_passed"] = bool(item["quality_passed"])
                run_sum_raw = item.pop("run_summary_json", None)
                run_sum = json.loads(run_sum_raw) if run_sum_raw else {}
                item["runtime_telemetry"] = run_sum.get("runtime_telemetry") or {}
                out.append(item)
            return out

    def get_best_runtime_config(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        suite_name: str,
        model_name: str | None = None,
    ) -> dict[str, Any] | None:
        clauses = ["engine_name = ?", "hardware_fingerprint = ?", "suite_name = ?", "accepted = 1"]
        params: list[Any] = [engine_name, hardware_fingerprint, suite_name]
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        with self._connect() as conn:
            row = conn.execute(
                f"""
                SELECT * FROM runtime_configs
                WHERE {' AND '.join(clauses)}
                ORDER BY score_s DESC, id DESC
                LIMIT 1
                """,
                params,
            ).fetchone()
            if not row:
                return None
            item = dict(row)
            item["extra_args"] = json.loads(item.pop("extra_args_json"))
            item["accepted"] = True
            if item["quality_passed"] is not None:
                item["quality_passed"] = bool(item["quality_passed"])
            return item

    # --- Backlog Ideas ---

    @staticmethod
    def _row_to_backlog_idea(row: sqlite3.Row) -> dict[str, Any]:
        item = dict(row)
        item["scope"] = json.loads(item.pop("scope_json"))
        return item

    def add_backlog_idea(
        self,
        engine_name: str,
        hardware_fingerprint: str,
        title: str,
        hypothesis: str,
        proposed_change: str,
        *,
        model_name: str = "",
        optimization_class: str = "A_equivalent",
        scope: list[str] | None = None,
        priority: int = 50,
        expected_gain: str = "",
        evidence: str = "",
        notes: str = "",
        status: str = "open",
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO backlog_ideas (
                    engine_name, hardware_fingerprint, model_name, title,
                    hypothesis, proposed_change, optimization_class, scope_json,
                    priority, expected_gain, evidence, notes, status,
                    created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    engine_name,
                    hardware_fingerprint,
                    model_name,
                    title,
                    hypothesis,
                    proposed_change,
                    optimization_class,
                    json.dumps(scope or []),
                    int(priority),
                    expected_gain,
                    evidence,
                    notes,
                    status,
                    now,
                    now,
                ),
            )
            idea_id = int(cur.lastrowid)
        idea = self.get_backlog_idea(idea_id)
        assert idea is not None
        return idea

    def get_backlog_idea(self, idea_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM backlog_ideas WHERE id = ?",
                (int(idea_id),),
            ).fetchone()
            return self._row_to_backlog_idea(row) if row else None

    def list_backlog_ideas(
        self,
        *,
        engine_name: str | None = None,
        hardware_fingerprint: str | None = None,
        model_name: str | None = None,
        status: str | None = None,
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        clauses: list[str] = []
        params: list[Any] = []
        if engine_name:
            clauses.append("engine_name = ?")
            params.append(engine_name)
        if hardware_fingerprint:
            clauses.append("hardware_fingerprint = ?")
            params.append(hardware_fingerprint)
        if model_name:
            clauses.append("model_name = ?")
            params.append(model_name)
        if status and status != "all":
            clauses.append("status = ?")
            params.append(status)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        with self._connect() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM backlog_ideas
                {where}
                ORDER BY
                    CASE status
                        WHEN 'open' THEN 0
                        WHEN 'promoted' THEN 1
                        ELSE 2
                    END,
                    priority ASC,
                    id ASC
                LIMIT ?
                """,
                params,
            ).fetchall()
            return [self._row_to_backlog_idea(r) for r in rows]

    def update_backlog_idea(
        self,
        idea_id: int,
        *,
        status: str | None = None,
        priority: int | None = None,
        title: str | None = None,
        hypothesis: str | None = None,
        proposed_change: str | None = None,
        scope: list[str] | None = None,
        expected_gain: str | None = None,
        evidence: str | None = None,
        notes: str | None = None,
        promoted_experiment_id: str | None = None,
    ) -> dict[str, Any] | None:
        updates: list[str] = []
        params: list[Any] = []
        field_map: list[tuple[str, Any]] = [
            ("status", status),
            ("priority", None if priority is None else int(priority)),
            ("title", title),
            ("hypothesis", hypothesis),
            ("proposed_change", proposed_change),
            ("scope_json", None if scope is None else json.dumps(scope)),
            ("expected_gain", expected_gain),
            ("evidence", evidence),
            ("notes", notes),
            ("promoted_experiment_id", promoted_experiment_id),
        ]
        for col, val in field_map:
            if val is not None:
                updates.append(f"{col} = ?")
                params.append(val)
        if not updates:
            return self.get_backlog_idea(idea_id)
        updates.append("updated_at = ?")
        params.append(datetime.now(timezone.utc).isoformat())
        params.append(int(idea_id))
        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE backlog_ideas SET {', '.join(updates)} WHERE id = ?",
                params,
            )
            if cur.rowcount == 0:
                return None
        return self.get_backlog_idea(idea_id)

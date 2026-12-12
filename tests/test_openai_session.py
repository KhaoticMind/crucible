"""Unit tests for the integrated multi-engine OpenAI multi-turn coding-agent suite."""
from __future__ import annotations

import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path

from optimizer.adapters.base import BuildArtifact
from optimizer.evaluation.openai_session import (
    OpenAISessionSuite,
    VirtualRepo,
    is_openai_session_config,
    run_openai_session_suite,
)
from optimizer.hardware import discover_hardware
from optimizer.storage.db import ExperimentStore


def _dummy_hw():
    return discover_hardware(measure=False)


class TestOpenAISessionSuite(unittest.TestCase):
    def test_config_detection_and_virtual_repo_bug_fixes(self) -> None:
        cfg_path = Path(__file__).resolve().parents[1] / "configs" / "agentic_long_session.json"
        self.assertTrue(is_openai_session_config(cfg_path))
        suite = OpenAISessionSuite.from_file(cfg_path)
        self.assertEqual(suite.name, "agentic_coding_long_v1")
        self.assertGreaterEqual(len(suite.virtual_files), 5)

        repo = VirtualRepo(suite.virtual_files)
        before = repo.execute_tool("run_tests", {})
        self.assertIn("0/5 passed", before)

        # Apply fix for INC-101
        res = repo.execute_tool(
            "edit_file",
            {
                "path": "src/cache/lru_ttl.py",
                "target": "    def get(self, key: str) -> Any | None:\n        # BUG INC-101: mutates self._data and counters without holding self._lock!\n        entry = self._data.get(key)",
                "replacement": "    def get(self, key: str) -> Any | None:\n        with self._lock:\n            entry = self._data.get(key)",
            },
        )
        self.assertTrue(res.startswith("OK:"))
        after = repo.execute_tool("run_tests", {})
        self.assertIn("1/5 passed", after)

    def test_end_to_end_sse_streaming_and_sqlite_persistence(self) -> None:
        turn_counter = {"n": 0}

        class MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                turn_counter["n"] += 1
                n = turn_counter["n"]

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()

                if n == 1:
                    chunks = [
                        {"choices": [{"delta": {"reasoning_content": "Inspecting files..."}}]},
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_1",
                                                "function": {"name": "list_dir", "arguments": "{}"},
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 500,
                                "completion_tokens": 20,
                                "prompt_tokens_details": {"cached_tokens": 0},
                            },
                        },
                    ]
                else:
                    chunks = [
                        {"choices": [{"delta": {"content": "All checked."}}]},
                        {
                            "choices": [],
                            "usage": {
                                "prompt_tokens": 600,
                                "completion_tokens": 12,
                                "prompt_tokens_details": {"cached_tokens": 480},
                            },
                        },
                    ]

                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), MockOpenAIHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                store = ExperimentStore(tmp_path / "exp.db")
                hw = _dummy_hw()
                store.save_hardware_profile(hw)
                store.register_engine("strata", "strata", tmp_path)
                model = tmp_path / "dummy.strata"
                model.write_bytes(b"0")
                artifact = BuildArtifact(
                    engine_name="strata",
                    engine_type="strata",
                    repo_path=tmp_path,
                    build_dir=tmp_path,
                    backend="cpu",
                    git_commit="abc123",
                    git_dirty=False,
                    cmake_flags=[],
                    binaries={},
                )
                suite = OpenAISessionSuite(
                    name="mock_openai_session",
                    system_prompt="You are a coding agent.",
                    virtual_files={"a.py": "print(1)\n"},
                    user_script_steps=["List files and finish."],
                    max_turns=4,
                    max_tokens_per_turn=64,
                    target_seconds=30.0,
                    repetitions=1,
                )
                summary = run_openai_session_suite(
                    artifact=artifact,
                    model_path=model,
                    suite=suite,
                    hardware=hw,
                    store=store,
                    run_kind="baseline",
                    base_url_override=f"http://127.0.0.1:{port}/v1",
                    model_override="mock-model",
                )
                self.assertEqual(summary["mode"], "openai_session")
                self.assertEqual(summary["turns"], 2)
                self.assertEqual(summary["total_tool_calls"], 1)
                self.assertGreater(summary["cache_hit_ratio"], 0.4)
                self.assertGreater(summary["weighted_decode_tps"], 0.0)
                run_row = store.get_benchmark_run(int(summary["run_id"]))
                self.assertIsNotNone(run_row)
                assert run_row is not None
                self.assertEqual(run_row["status"], "completed")
        finally:
            server.shutdown()
            server.server_close()

    def test_truncated_tool_call_json_sanitized_in_history(self) -> None:
        seen_bodies: list[dict] = []

        class StrictToolServer(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: object) -> None:  # noqa: A002
                pass

            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                seen_bodies.append(body)
                # Mirror llama-server strict JSON parsing of historical assistant tool_calls
                for msg in body.get("messages", []):
                    for tc in msg.get("tool_calls") or []:
                        json.loads(tc["function"]["arguments"])

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                if len(seen_bodies) == 1:
                    chunks = [
                        {
                            "choices": [
                                {
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": 0,
                                                "id": "call_trunc",
                                                "function": {"name": "edit_file", "arguments": '{"path": "a.py", "target": "unterminated'},
                                            }
                                        ]
                                    }
                                }
                            ]
                        },
                        {"choices": [], "usage": {"prompt_tokens": 100, "completion_tokens": 10}},
                    ]
                else:
                    chunks = [
                        {"choices": [{"delta": {"content": "Recovered cleanly."}}]},
                        {"choices": [], "usage": {"prompt_tokens": 120, "completion_tokens": 5}},
                    ]
                for ch in chunks:
                    self.wfile.write(f"data: {json.dumps(ch)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), StrictToolServer)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            from optimizer.evaluation.openai_session import execute_openai_session

            suite = OpenAISessionSuite(
                name="trunc_test",
                system_prompt="sys",
                virtual_files={"a.py": "x = 1\n"},
                user_script_steps=["Edit a.py."],
                max_turns=3,
                max_tokens_per_turn=32,
                target_seconds=30.0,
                repetitions=1,
            )
            res = execute_openai_session(f"http://127.0.0.1:{port}/v1", "mock", suite, verbose=False)
            self.assertEqual(res["turns"], 2)
            self.assertFalse(res["turn_details"][0]["valid_tool_json"])
            self.assertEqual(seen_bodies[1]["messages"][2]["tool_calls"][0]["function"]["arguments"], "{}")
            self.assertIn("ERROR:", seen_bodies[1]["messages"][3]["content"])
        finally:
            server.shutdown()
            server.server_close()

    def test_compare_runs_rate_normalizes_variable_token_sessions(self) -> None:
        from optimizer.evaluation.compare import compare_runs

        with tempfile.TemporaryDirectory() as tmp:
            store = ExperimentStore(Path(tmp) / "exp.db")
            hw = _dummy_hw()
            store.save_hardware_profile(hw)
            store.register_engine("llama_cpp", "llama_cpp", Path(tmp))

            base_id = store.create_benchmark_run(
                "baseline", "llama_cpp", None, hw.fingerprint(), "agentic_coding_long_v1", Path(tmp) / "m.gguf"
            )
            store.save_workload_result(
                run_id=base_id,
                workload_name="agentic_coding_long_v1",
                weight=1.0,
                prompt_tokens=10000,
                output_tokens=10000,
                prefill_tps_mean=500.0,
                prefill_tps_stdev=2.0,
                decode_tps_mean=80.0,
                decode_tps_stdev=0.4,
                total_time_s_mean=145.0,
                raw_samples=[
                    {"overall_prefill_tps": 498.0, "overall_decode_tps": 79.6, "wall_s": 145.7},
                    {"overall_prefill_tps": 500.0, "overall_decode_tps": 80.0, "wall_s": 145.0},
                    {"overall_prefill_tps": 502.0, "overall_decode_tps": 80.4, "wall_s": 144.3},
                ],
            )
            store.finish_benchmark_run(base_id, "completed", {})

            # Slower candidate that wrote 25% fewer tokens (lower raw wall_s, slower pp & tg)
            slower_shorter_id = store.create_benchmark_run(
                "candidate", "llama_cpp", None, hw.fingerprint(), "agentic_coding_long_v1", Path(tmp) / "m.gguf"
            )
            store.save_workload_result(
                run_id=slower_shorter_id,
                workload_name="agentic_coding_long_v1",
                weight=1.0,
                prompt_tokens=10000,
                output_tokens=7500,
                prefill_tps_mean=480.0,
                prefill_tps_stdev=2.0,
                decode_tps_mean=75.0,
                decode_tps_stdev=0.4,
                total_time_s_mean=120.8,
                raw_samples=[
                    {"overall_prefill_tps": 478.0, "overall_decode_tps": 74.6, "wall_s": 121.4},
                    {"overall_prefill_tps": 480.0, "overall_decode_tps": 75.0, "wall_s": 120.8},
                    {"overall_prefill_tps": 482.0, "overall_decode_tps": 75.4, "wall_s": 120.2},
                ],
            )
            store.finish_benchmark_run(slower_shorter_id, "completed", {})

            cmp_bad = compare_runs(store, base_id, slower_shorter_id, correctness_passed=True, min_speedup="auto")
            self.assertFalse(cmp_bad.accepted)
            self.assertLess(cmp_bad.score_s, 1.0)

            # Faster candidate that wrote 20% MORE tokens (higher raw wall_s, faster pp & tg)
            faster_longer_id = store.create_benchmark_run(
                "candidate", "llama_cpp", None, hw.fingerprint(), "agentic_coding_long_v1", Path(tmp) / "m.gguf"
            )
            store.save_workload_result(
                run_id=faster_longer_id,
                workload_name="agentic_coding_long_v1",
                weight=1.0,
                prompt_tokens=12000,
                output_tokens=12000,
                prefill_tps_mean=650.0,
                prefill_tps_stdev=2.0,
                decode_tps_mean=88.0,
                decode_tps_stdev=0.4,
                total_time_s_mean=154.8,
                raw_samples=[
                    {"overall_prefill_tps": 648.0, "overall_decode_tps": 87.6, "wall_s": 155.5},
                    {"overall_prefill_tps": 650.0, "overall_decode_tps": 88.0, "wall_s": 154.8},
                    {"overall_prefill_tps": 652.0, "overall_decode_tps": 88.4, "wall_s": 154.1},
                ],
            )
            store.finish_benchmark_run(faster_longer_id, "completed", {})

            cmp_good = compare_runs(store, base_id, faster_longer_id, correctness_passed=True, min_speedup="auto")
            self.assertTrue(cmp_good.accepted)
            self.assertGreater(cmp_good.score_s, 1.10)


if __name__ == "__main__":
    unittest.main()

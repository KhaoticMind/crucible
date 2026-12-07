"""Unit tests for adaptive threshold, agentic config, and cognitive quality validation."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from optimizer.evaluation.agentic import AgenticSuite, is_agentic_config
from optimizer.evaluation.compare import compute_adaptive_threshold
from optimizer.validation.quality import (
    DEFAULT_QUALITY_CASES,
    detect_degeneration,
    load_jsonl_quality_cases,
    score_quality_case,
)


class TestAdaptiveAgenticQuality(unittest.TestCase):
    def test_adaptive_threshold_low_vs_high_noise(self) -> None:
        # Low-noise runs (~0.05% jitter)
        base_clean = [
            {
                "workload_name": "w1",
                "weight": 1.0,
                "raw_samples": [
                    {"total_time_s": 10.000},
                    {"total_time_s": 10.005},
                    {"total_time_s": 9.995},
                ],
            }
        ]
        cand_clean = [
            {
                "workload_name": "w1",
                "weight": 1.0,
                "raw_samples": [
                    {"total_time_s": 9.940},
                    {"total_time_s": 9.945},
                    {"total_time_s": 9.935},
                ],
            }
        ]
        t_clean, se_clean = compute_adaptive_threshold(base_clean, cand_clean)
        self.assertIsNotNone(se_clean)
        self.assertLess(t_clean, 1.005)

        # High-noise runs (~3% jitter)
        base_noisy = [
            {
                "workload_name": "w1",
                "weight": 1.0,
                "raw_samples": [
                    {"total_time_s": 9.5},
                    {"total_time_s": 10.0},
                    {"total_time_s": 10.5},
                ],
            }
        ]
        cand_noisy = [
            {
                "workload_name": "w1",
                "weight": 1.0,
                "raw_samples": [
                    {"total_time_s": 9.4},
                    {"total_time_s": 9.9},
                    {"total_time_s": 10.4},
                ],
            }
        ]
        t_noisy, se_noisy = compute_adaptive_threshold(base_noisy, cand_noisy)
        self.assertIsNotNone(se_noisy)
        self.assertGreater(t_noisy, 1.05)

    def test_agentic_config_loading(self) -> None:
        cfg = Path(__file__).resolve().parents[1] / "configs" / "agentic_workloads.toml"
        self.assertTrue(is_agentic_config(cfg))
        suite = AgenticSuite.from_file(cfg)
        self.assertEqual(suite.name, "agentic_v1")
        self.assertEqual(len(suite.scenarios), 4)
        self.assertEqual(suite.repetitions, 3)

    def test_quality_scoring_and_degeneration(self) -> None:
        self.assertTrue(detect_degeneration(""))
        self.assertTrue(detect_degeneration("the quick brown fox " * 10))
        self.assertTrue(detect_degeneration("!!!!!!!!!!!!!!!!!!!!"))
        self.assertFalse(detect_degeneration('{"tool": "read_file", "path": "src/main.py"}'))

        tool_case = DEFAULT_QUALITY_CASES[0]
        ok = score_quality_case(tool_case, '{"tool": "read_file", "path": "src/main.py"}')
        self.assertTrue(ok["passed"])

        bad = score_quality_case(tool_case, "Sorry, I cannot output JSON.")
        self.assertFalse(bad["passed"])
        self.assertFalse(bad["json_ok"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gsm8k.jsonl"
            p.write_text(
                json.dumps({"question": "What is 6 + 7?", "answer": "6 + 7 = 13\n#### 13"}) + "\n",
                encoding="utf-8",
            )
            loaded = load_jsonl_quality_cases(p)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].expected_substrings, ["13"])


if __name__ == "__main__":
    unittest.main()

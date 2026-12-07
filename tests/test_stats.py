"""Unit tests for statistics and weighted geometric objective."""
from __future__ import annotations

import unittest

from optimizer.evaluation.stats import summarize, weighted_geometric_speedup


class TestStats(unittest.TestCase):
    def test_summarize(self) -> None:
        s = summarize([10.0, 12.0, 14.0])
        self.assertAlmostEqual(s.mean, 12.0, places=3)
        self.assertAlmostEqual(s.median, 12.0, places=3)
        self.assertEqual(s.min_val, 10.0)
        self.assertEqual(s.max_val, 14.0)
        self.assertGreater(s.stdev, 0.0)
        self.assertGreater(s.ci95_half_width, 0.0)
        self.assertEqual(s.n, 3)

    def test_weighted_geometric_speedup(self) -> None:
        base = {"w1": 10.0, "w2": 20.0}
        cand = {"w1": 5.0, "w2": 10.0}  # 2x faster on both
        weights = {"w1": 0.3, "w2": 0.7}
        self.assertAlmostEqual(weighted_geometric_speedup(base, cand, weights), 2.0, places=3)

        # Mixed: 2x on w1 (0.5), 0.5x on w2 (0.5) => geometric mean = 1.0
        cand_mixed = {"w1": 5.0, "w2": 40.0}
        self.assertAlmostEqual(
            weighted_geometric_speedup(base, cand_mixed, {"w1": 0.5, "w2": 0.5}),
            1.0,
            places=3,
        )


if __name__ == "__main__":
    unittest.main()

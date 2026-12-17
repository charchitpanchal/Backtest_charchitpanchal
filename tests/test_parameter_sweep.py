"""Unit tests for SMA parameter-combination generation and ranking."""

import unittest

import pandas as pd

from main import generate_sweep_combinations, rank_sweep_results


class TestParameterSweep(unittest.TestCase):
    def test_only_fast_less_than_slow_pairs_are_generated(self):
        pairs = generate_sweep_combinations([10, 20, 30], [20, 30, 50])

        self.assertEqual(
            pairs,
            [(10, 20), (10, 30), (10, 50), (20, 30), (20, 50), (30, 50)],
        )

    def test_duplicate_parameter_values_are_removed(self):
        pairs = generate_sweep_combinations([10, 10, 20], [30, 30])

        self.assertEqual(pairs, [(10, 30), (20, 30)])

    def test_empty_ranges_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            generate_sweep_combinations([], [30])

    def test_no_valid_pairs_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "No valid SMA combinations"):
            generate_sweep_combinations([50], [10, 20])

    def test_sweep_is_ranked_by_sharpe_then_return(self):
        rows = [
            {"fast_sma": 10, "slow_sma": 30, "sharpe_ratio": -0.5, "total_return_pct": 5.0},
            {"fast_sma": 20, "slow_sma": 50, "sharpe_ratio": 0.2, "total_return_pct": -1.0},
            {"fast_sma": 30, "slow_sma": 50, "sharpe_ratio": None, "total_return_pct": 20.0},
        ]

        ranked = rank_sweep_results(rows)

        self.assertEqual(ranked["rank"].tolist(), [1, 2, 3])
        self.assertEqual(ranked["fast_sma"].tolist(), [20, 10, 30])
        self.assertTrue(pd.isna(ranked.loc[2, "sharpe_ratio"]))


if __name__ == "__main__":
    unittest.main()

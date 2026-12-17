"""Unit tests for SMA crossover signal generation and input validation."""

import unittest

import pandas as pd

from strategy import compute_sma_signals, run_backtest


def make_strategy_frame():
    # With fast=2 and slow=3, the sequence crosses upward and then downward.
    closes = [5.0, 4.0, 3.0, 4.0, 6.0, 7.0, 4.0, 2.0]
    dates = pd.date_range("2024-01-01", periods=len(closes), freq="D")
    return pd.DataFrame(
        {
            "symbol": ["TEST"] * len(closes),
            "date": dates,
            "open": closes,
            "high": [value + 1 for value in closes],
            "low": [value - 1 for value in closes],
            "close": closes,
            "volume": [1000] * len(closes),
            "is_close_imputed": [False] * len(closes),
        }
    )


class TestStrategy(unittest.TestCase):
    def test_sma_crossover_generates_buy_and_sell(self):
        result = compute_sma_signals(make_strategy_frame(), short_window=2, long_window=3)

        self.assertIn("BUY", result["signal"].tolist())
        self.assertIn("SELL", result["signal"].tolist())
        self.assertEqual(result.loc[result["signal"] == "BUY", "date"].iloc[0], pd.Timestamp("2024-01-05"))
        self.assertEqual(result.loc[result["signal"] == "SELL", "date"].iloc[0], pd.Timestamp("2024-01-07"))

    def test_imputed_rows_never_generate_signals_or_enter_sma(self):
        frame = make_strategy_frame()
        frame.loc[4, "is_close_imputed"] = True

        result = compute_sma_signals(frame, short_window=2, long_window=3)

        self.assertEqual(result.loc[4, "signal"], "HOLD")
        self.assertTrue(pd.isna(result.loc[4, "sma_20"]))

    def test_invalid_sma_windows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "short_window"):
            compute_sma_signals(make_strategy_frame(), short_window=3, long_window=3)

    def test_empty_backtest_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            run_backtest(pd.DataFrame(), short_window=2, long_window=3)

    def test_non_positive_capital_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "capital_per_stock"):
            run_backtest(make_strategy_frame(), capital_per_stock=0, short_window=2, long_window=3)


if __name__ == "__main__":
    unittest.main()

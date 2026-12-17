"""Unit tests for completed-trade pairing and portfolio performance metrics."""

import unittest

import pandas as pd

from metrics import build_completed_trades, compute_performance_metrics, format_completed_trades_csv


class TestMetrics(unittest.TestCase):
    def test_buy_and_sell_are_paired_with_transaction_costs(self):
        trades = pd.DataFrame(
            [
                {"symbol": "TEST", "execution_date": "2024-01-02", "side": "BUY", "shares": 10, "price": 100, "transaction_cost": 1.0},
                {"symbol": "TEST", "execution_date": "2024-01-03", "side": "SELL", "shares": 10, "price": 110, "transaction_cost": 1.1},
            ]
        )

        completed, unfinished = build_completed_trades(trades)

        self.assertEqual(unfinished, 0)
        self.assertEqual(len(completed), 1)
        self.assertAlmostEqual(completed.loc[0, "pnl"], 97.9)
        self.assertAlmostEqual(completed.loc[0, "return_pct"], (97.9 / 1001.0) * 100)

    def test_unfinished_buy_is_not_counted_as_completed_trade(self):
        trades = pd.DataFrame(
            [
                {"symbol": "TEST", "execution_date": "2024-01-02", "side": "BUY", "shares": 2, "price": 50},
            ]
        )

        completed, unfinished = build_completed_trades(trades)

        self.assertTrue(completed.empty)
        self.assertEqual(unfinished, 1)

    def test_trade_quantity_mismatch_is_rejected(self):
        trades = pd.DataFrame(
            [
                {"symbol": "TEST", "execution_date": "2024-01-02", "side": "BUY", "shares": 10, "price": 100},
                {"symbol": "TEST", "execution_date": "2024-01-03", "side": "SELL", "shares": 9, "price": 110},
            ]
        )

        with self.assertRaisesRegex(ValueError, "Quantity mismatch"):
            build_completed_trades(trades)

    def test_completed_trade_csv_has_required_column_order(self):
        formatted = format_completed_trades_csv(pd.DataFrame())

        self.assertEqual(
            list(formatted.columns),
            ["symbol", "entry_date", "entry_price", "exit_date", "exit_price", "shares", "pnl", "return_pct"],
        )

    def test_total_return_and_drawdown_are_calculated(self):
        equity = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=3, freq="D"),
                "total_equity": [100.0, 120.0, 90.0],
            }
        )
        metrics = compute_performance_metrics(equity, pd.DataFrame())

        self.assertAlmostEqual(metrics["total_return_pct"], -10.0)
        self.assertAlmostEqual(metrics["max_drawdown_pct"], -25.0)
        self.assertEqual(metrics["num_completed_trades"], 0)


if __name__ == "__main__":
    unittest.main()

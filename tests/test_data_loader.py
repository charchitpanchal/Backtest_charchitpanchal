"""Unit tests for OHLCV schema validation and data cleaning."""

import unittest

import pandas as pd

from data_loader import clean_prices, validate_schema


def make_raw_rows():
    return pd.DataFrame(
        [
            {"symbol": " aapl ", "date": "2024-01-02", "open": 10, "high": 12, "low": 9, "close": 11, "volume": "1,000"},
            {"symbol": "AAPL", "date": "01/03/2024", "open": 11, "high": 13, "low": 10, "close": None, "volume": None},
            {"symbol": "AAPL", "date": "04-01-2024", "open": 12, "high": 14, "low": 11, "close": 13, "volume": "1,200"},
        ]
    )


class TestDataLoader(unittest.TestCase):
    def test_schema_is_normalized_and_required_columns_are_enforced(self):
        raw = make_raw_rows()
        raw.columns = [f" {column.upper()} " for column in raw.columns]
        cleaned = validate_schema(raw)
        self.assertEqual(
            list(cleaned.columns),
            ["symbol", "date", "open", "high", "low", "close", "volume"],
        )

    def test_missing_close_and_volume_are_forward_filled(self):
        cleaned, report = clean_prices(make_raw_rows(), return_report=True)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(cleaned.loc[1, "close"], 11.0)
        self.assertEqual(cleaned.loc[1, "volume"], 1000)
        self.assertTrue(bool(cleaned.loc[1, "is_close_imputed"]))
        self.assertTrue(bool(cleaned.loc[1, "is_volume_imputed"]))
        self.assertEqual(report["imputed_counts"]["close_ffill"], 1)
        self.assertEqual(report["imputed_counts"]["volume_ffill"], 1)

    def test_duplicate_symbol_date_rows_are_removed(self):
        raw = make_raw_rows()
        raw = pd.concat([raw, raw.iloc[[0]]], ignore_index=True)

        cleaned, report = clean_prices(raw, return_report=True)

        self.assertEqual(len(cleaned), 3)
        self.assertEqual(report["symbol_date_duplicates"], 1)
        self.assertFalse(cleaned.duplicated(["symbol", "date"]).any())

    def test_missing_required_column_raises_value_error(self):
        raw = make_raw_rows().drop(columns=["volume"])
        with self.assertRaisesRegex(ValueError, "Missing required column"):
            validate_schema(raw)

    def test_empty_input_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            clean_prices(pd.DataFrame())


if __name__ == "__main__":
    unittest.main()

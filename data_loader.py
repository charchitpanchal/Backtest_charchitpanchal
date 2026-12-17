"""Data loading, validation, and cleaning utilities for historical stock prices.

This module reads raw OHLCV data from ``prices.csv`` without modifying the source
file, normalizes mixed date formats and formatted numeric strings, detects and
reports anomalies (duplicates, missing values, non-positive prices, and OHLC
range violations), and returns a clean, validated Pandas DataFrame.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
)
PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close")


def _parse_mixed_date(value: Any) -> pd.Timestamp:
    """Parse date strings across YYYY-MM-DD, MM/DD/YYYY, and DD-MM-YYYY formats.

    Inspecting the raw dataset shows three distinct formats:
    - ``YYYY-MM-DD`` (ISO format)
    - ``MM/DD/YYYY`` (US slash-delimited format)
    - ``DD-MM-YYYY`` (dash-delimited day-first format)

    Parsing by explicit pattern avoids day/month ambiguity.
    """
    if pd.isna(value):
        return pd.NaT

    text = str(value).strip()
    if not text:
        return pd.NaT

    if "-" in text:
        parts = text.split("-")
        if len(parts) == 3:
            fmt = "%Y-%m-%d" if len(parts[0]) == 4 else "%d-%m-%Y"
            return pd.to_datetime(text, format=fmt, errors="coerce")

    if "/" in text:
        return pd.to_datetime(text, format="%m/%d/%Y", errors="coerce")

    return pd.to_datetime(text, errors="coerce")


def _parse_numeric_volume(series: pd.Series) -> pd.Series:
    """Strip thousands-separator commas and convert volume strings to numeric."""
    cleaned = series.astype(str).str.strip().str.replace(",", "", regex=False)
    cleaned = cleaned.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})
    return pd.to_numeric(cleaned, errors="coerce")


def validate_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize column names and verify all required OHLCV columns exist."""
    if df.empty:
        raise ValueError("Input dataset is empty; no rows to process.")

    normalized = df.copy()
    normalized.columns = [str(col).strip().lower() for col in normalized.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in normalized.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s): {missing_cols}. "
            f"Found columns: {normalized.columns.tolist()}"
        )

    return normalized[list(REQUIRED_COLUMNS)].copy()


def load_raw_prices(filepath: str | Path) -> pd.DataFrame:
    """Load raw price data from a CSV file with file-level error handling."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Price dataset not found at: {path.resolve()}")
    if not path.is_file():
        raise ValueError(f"Expected a file path, got directory or special file: {path}")

    try:
        df = pd.read_csv(path)
    except pd.errors.EmptyDataError as exc:
        raise ValueError(f"Price dataset file is empty: {path}") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Failed to parse CSV file {path}: {exc}") from exc

    return validate_schema(df)


def validate_cleaned_data(df: pd.DataFrame) -> None:
    """Validate structural, chronological, and domain invariants on cleaned data."""
    if df.empty:
        raise ValueError("Cleaned dataset is empty.")

    expected_cols = list(REQUIRED_COLUMNS) + ["is_close_imputed", "is_volume_imputed"]
    missing = [col for col in expected_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Cleaned dataset is missing expected column(s): {missing}")

    if not pd.api.types.is_datetime64_any_dtype(df["date"]):
        raise TypeError("'date' column must be datetime64 dtype.")

    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        nulls = df[list(REQUIRED_COLUMNS)].isna().sum().to_dict()
        raise ValueError(f"Cleaned dataset still contains missing values: {nulls}")

    if df.duplicated(subset=["symbol", "date"]).any():
        raise ValueError("Cleaned dataset contains duplicate (symbol, date) records.")

    # Verify global sort by (symbol, date) and strictly increasing dates per symbol
    expected_order = df.sort_values(by=["symbol", "date"], ascending=[True, True]).reset_index(
        drop=True
    )
    if not df.reset_index(drop=True).equals(expected_order):
        raise ValueError("Cleaned dataset is not sorted by (symbol, date).")

    for symbol, group in df.groupby("symbol", sort=False):
        if not group["date"].is_monotonic_increasing or not group["date"].is_unique:
            raise ValueError(f"Dates are not strictly increasing for symbol '{symbol}'.")

    for col in PRICE_COLUMNS:
        if (df[col] <= 0).any():
            raise ValueError(f"Cleaned dataset contains non-positive values in '{col}'.")

    if (df["high"] < df["low"]).any():
        raise ValueError("Cleaned dataset contains rows where high < low.")

    if (df["volume"] < 0).any():
        raise ValueError("Cleaned dataset contains negative volume values.")

    actual_close = df.loc[~df["is_close_imputed"]]
    if ((actual_close["close"] > actual_close["high"]) | (actual_close["close"] < actual_close["low"])).any():
        raise ValueError("Actual (non-imputed) close prices violate [low, high] bounds.")


def clean_prices(
    raw_df: pd.DataFrame,
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and validate raw OHLCV stock price data without future-data leakage.

    Cleaning decisions:
    1. **Symbols & Dates**: Symbols are stripped and uppercased; dates are parsed
       explicitly (``%Y-%m-%d``, ``%m/%d/%Y``, ``%d-%m-%Y``). Rows with missing
       symbols or unparseable dates are logged and excluded.
    2. **Numeric types**: Price columns are coerced to ``float64``. Volume
       strings containing commas are stripped before numeric coercion.
    3. **Duplicates**: Exact and ``(symbol, date)`` duplicates are identified.
       Rows are sorted by completeness (fewest NaNs first) before deduplicating
       on ``(symbol, date)``.
    4. **Invalid prices & volumes (no artificial midpoints)**:
       - Non-positive prices (``<= 0``), negative volumes (``< 0``), and
         ``close`` values outside ``[low, high]`` are flagged, logged, and set
         to ``NaN`` rather than fabricated with midpoint estimates.
    5. **Conservative missing-value handling (no ``bfill`` / no lookahead)**:
       - Sorted chronologically by ``["symbol", "date"]`` *before* imputation.
       - Missing/invalid ``close`` values are forward-filled (``ffill``) per
         symbol only from prior actual/valid observations—producing zero return
         (``close_t == close_{t-1}``) and flagged via ``is_close_imputed=True``
         so downstream strategies can avoid trading on imputed bars.
       - Missing/invalid ``volume`` values are forward-filled (``ffill``) per
         symbol and flagged via ``is_volume_imputed=True``.
       - Any leading rows per symbol that remain ``NaN`` (no prior history to
         forward-fill) are excluded rather than back-filled.
    6. **Validation**: ``validate_cleaned_data`` verifies all structural,
       chronological, and domain invariants before returning.
    """
    df = validate_schema(raw_df)
    original_rows = len(df)
    missing_before = df.isna().sum().to_dict()

    # 1. Normalize symbols
    df["symbol"] = df["symbol"].astype(str).str.strip().str.upper()
    invalid_symbol_mask = df["symbol"].isin(["", "NAN", "NONE"])
    invalid_symbol_count = int(invalid_symbol_mask.sum())
    if invalid_symbol_count > 0:
        logger.warning("Excluding %d row(s) with missing/empty symbol.", invalid_symbol_count)
        df = df.loc[~invalid_symbol_mask].copy()

    # 2. Parse dates into datetime64[ns]
    df["date"] = df["date"].apply(_parse_mixed_date)
    invalid_date_count = int(df["date"].isna().sum())
    if invalid_date_count > 0:
        logger.warning("Excluding %d row(s) with unparseable dates.", invalid_date_count)
        df = df.dropna(subset=["date"]).copy()

    # 3. Convert numerical columns
    for col in PRICE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    df["volume"] = _parse_numeric_volume(df["volume"]).astype("float64")

    # 4. Identify and handle duplicates (prefer complete rows)
    exact_duplicates = int(df.duplicated().sum())
    symbol_date_duplicates = int(df.duplicated(subset=["symbol", "date"]).sum())

    df["_null_count"] = df[list(REQUIRED_COLUMNS)].isna().sum(axis=1)
    df = df.sort_values(by=["symbol", "date", "_null_count"], ascending=[True, True, True])
    df = df.drop_duplicates(subset=["symbol", "date"], keep="first").drop(columns=["_null_count"])

    if symbol_date_duplicates > 0:
        logger.info(
            "Excluded %d duplicate (symbol, date) row(s) (%d exact duplicates).",
            symbol_date_duplicates,
            exact_duplicates,
        )

    # 5. Flag invalid prices and volumes (do not silently discard or fabricate)
    invalid_counts: dict[str, int] = {}

    for col in PRICE_COLUMNS:
        non_pos_mask = df[col].notna() & (df[col] <= 0)
        count = int(non_pos_mask.sum())
        invalid_counts[f"{col}_non_positive"] = count
        if count > 0:
            logger.warning(
                "Flagged %d non-positive '%s' value(s) (<= 0); marking as NaN:\n%s",
                count,
                col,
                df.loc[non_pos_mask, ["symbol", "date", col]].to_string(index=False),
            )
            df.loc[non_pos_mask, col] = np.nan

    high_lt_low_mask = df["high"].notna() & df["low"].notna() & (df["high"] < df["low"])
    invalid_counts["high_lt_low"] = int(high_lt_low_mask.sum())
    if invalid_counts["high_lt_low"] > 0:
        logger.warning(
            "Flagged %d row(s) where high < low:\n%s",
            invalid_counts["high_lt_low"],
            df.loc[high_lt_low_mask, ["symbol", "date", "high", "low"]].to_string(index=False),
        )

    close_out_of_range_mask = (
        df["close"].notna()
        & df["high"].notna()
        & df["low"].notna()
        & ((df["close"] > df["high"]) | (df["close"] < df["low"]))
    )
    invalid_counts["close_outside_hl"] = int(close_out_of_range_mask.sum())
    if invalid_counts["close_outside_hl"] > 0:
        logger.warning(
            "Flagged %d row(s) where close is outside [low, high]; marking as NaN:\n%s",
            invalid_counts["close_outside_hl"],
            df.loc[close_out_of_range_mask, ["symbol", "date", "low", "high", "close"]].to_string(
                index=False
            ),
        )
        df.loc[close_out_of_range_mask, "close"] = np.nan

    neg_vol_mask = df["volume"].notna() & (df["volume"] < 0)
    invalid_counts["volume_negative"] = int(neg_vol_mask.sum())
    if invalid_counts["volume_negative"] > 0:
        logger.warning(
            "Flagged %d negative volume value(s); marking as NaN.",
            invalid_counts["volume_negative"],
        )
        df.loc[neg_vol_mask, "volume"] = np.nan

    # 6. Sort chronologically BEFORE forward-only imputation (no bfill!)
    df = df.sort_values(by=["symbol", "date"], ascending=[True, True]).reset_index(drop=True)

    # Track provenance of actual vs. imputed observations
    df["is_close_imputed"] = df["close"].isna()
    df["is_volume_imputed"] = df["volume"].isna()

    # Forward-fill per symbol ONLY (strictly past -> present, zero future leakage)
    for col in PRICE_COLUMNS:
        if df[col].isna().any():
            df[col] = df.groupby("symbol")[col].ffill()

    if df["volume"].isna().any():
        df["volume"] = df.groupby("symbol")["volume"].ffill()

    # Exclude any leading rows that still have NaNs (cannot be filled without bfill)
    unfillable_mask = df[list(REQUIRED_COLUMNS)].isna().any(axis=1)
    leading_excluded_count = int(unfillable_mask.sum())
    if leading_excluded_count > 0:
        logger.warning(
            "Excluding %d leading row(s) with missing values and no prior history (no bfill).",
            leading_excluded_count,
        )
        df = df.loc[~unfillable_mask].reset_index(drop=True)

    df["volume"] = df["volume"].round().astype("int64")

    # 7. Validate cleaned dataset invariants
    validate_cleaned_data(df)

    missing_after = df[list(REQUIRED_COLUMNS)].isna().sum().to_dict()
    close_imputed_count = int(df["is_close_imputed"].sum())
    volume_imputed_count = int(df["is_volume_imputed"].sum())
    total_excluded = (
        invalid_symbol_count
        + invalid_date_count
        + symbol_date_duplicates
        + leading_excluded_count
    )

    report: dict[str, Any] = {
        "original_rows": original_rows,
        "cleaned_rows": len(df),
        "excluded_rows_total": total_excluded,
        "excluded_breakdown": {
            "invalid_symbol": invalid_symbol_count,
            "invalid_date": invalid_date_count,
            "symbol_date_duplicates": symbol_date_duplicates,
            "leading_unfillable_no_bfill": leading_excluded_count,
        },
        "exact_duplicates": exact_duplicates,
        "symbol_date_duplicates": symbol_date_duplicates,
        "imputed_counts": {
            "close_ffill": close_imputed_count,
            "volume_ffill": volume_imputed_count,
        },
        "actual_observations": int((~df["is_close_imputed"] & ~df["is_volume_imputed"]).sum()),
        "missing_before": missing_before,
        "missing_after": missing_after,
        "invalid_values_flagged": invalid_counts,
        "symbols": sorted(df["symbol"].unique().tolist()),
        "rows_per_symbol": df["symbol"].value_counts().sort_index().to_dict(),
        "date_range": (str(df["date"].min().date()), str(df["date"].max().date())),
    }

    if return_report:
        return df, report
    return df


def load_data(
    filepath: str | Path = Path(__file__).resolve().parent / "prices.csv",
    return_report: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Load and clean historical stock prices from ``filepath``.

    Args:
        filepath: Path to the CSV file containing OHLCV stock data.
        return_report: If True, returns ``(clean_df, cleaning_report)``.

    Returns:
        Cleaned Pandas DataFrame sorted by ``symbol`` and ``date`` (and
        optionally the cleaning summary dictionary).
    """
    raw_df = load_raw_prices(filepath)
    return clean_prices(raw_df, return_report=return_report)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    clean_df, summary = load_data(return_report=True)

    print("=== Data Cleaning Summary ===")
    print(f"Original row count       : {summary['original_rows']}")
    print(f"Cleaned row count        : {summary['cleaned_rows']}")
    print(f"Excluded rows total      : {summary['excluded_rows_total']} {summary['excluded_breakdown']}")
    print(f"Imputed observations     : {summary['imputed_counts']}")
    print(f"Fully actual observations: {summary['actual_observations']}")
    print(f"Missing before cleaning  : {summary['missing_before']}")
    print(f"Missing after cleaning   : {summary['missing_after']}")
    print(f"Invalid values flagged   : {summary['invalid_values_flagged']}")
    print(f"Symbols                  : {summary['symbols']}")
    print(f"Rows per symbol          : {summary['rows_per_symbol']}")
    print(f"Date range               : {summary['date_range']}")
    print("\n=== Final DataFrame Info ===")
    clean_df.info()
    print("\n=== Sample Imputed Rows ===")
    print(clean_df[clean_df["is_close_imputed"]].head(5))

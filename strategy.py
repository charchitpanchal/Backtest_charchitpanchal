"""Trading strategy and backtest execution engine (SMA Crossover).

Implements a 20-day / 50-day Simple Moving Average (SMA) crossover strategy
with strict data-integrity and no-lookahead guarantees:
- SMAs are calculated exclusively from valid, actual (non-imputed) closing
  prices in chronological order.
- Signals (BUY / SELL / HOLD) are never generated on imputed closing prices
  or before sufficient valid historical observations exist.
- Orders execute at the next trading day's opening price (``open``), after
  validating that ``open`` is numeric, finite, and strictly positive (``> 0``).
- Long-only (no short selling) with configurable transaction costs.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_STRATEGY_COLUMNS: tuple[str, ...] = (
    "symbol",
    "date",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "is_close_imputed",
)


def _is_valid_execution_open(value: Any) -> bool:
    """Return True if an execution-day opening price is numeric, finite, and > 0."""
    if value is None or isinstance(value, bool):
        return False
    try:
        num = float(value)
    except (TypeError, ValueError):
        return False
    return math.isfinite(num) and num > 0.0


def _validate_strategy_input(
    df: pd.DataFrame,
    short_window: int,
    long_window: int,
) -> pd.DataFrame:
    """Validate input DataFrame schema, types, and SMA window parameters."""
    if df.empty:
        raise ValueError("Input DataFrame is empty; cannot compute strategy signals.")
    if short_window <= 0 or long_window <= 0:
        raise ValueError("SMA windows must be positive integers.")
    if short_window >= long_window:
        raise ValueError(
            f"short_window ({short_window}) must be less than long_window ({long_window})."
        )

    missing = [col for col in REQUIRED_STRATEGY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required column(s): {missing}")

    ordered = df.copy()
    ordered["date"] = pd.to_datetime(ordered["date"])
    ordered = ordered.sort_values(by=["symbol", "date"], ascending=[True, True]).reset_index(
        drop=True
    )
    return ordered


def compute_sma_signals(
    df: pd.DataFrame,
    short_window: int = 20,
    long_window: int = 50,
) -> pd.DataFrame:
    """Compute actual-only 20/50-day SMAs and crossover signals per symbol.

    Imputed closing prices (``is_close_imputed == True``) are excluded from all
    SMA calculations and never generate BUY or SELL signals. Crossover detection
    compares the current valid bar's SMAs against the most recent prior valid
    bar's SMAs while preserving the full chronological date sequence.
    """
    result = _validate_strategy_input(df, short_window=short_window, long_window=long_window)
    result["sma_20"] = np.nan
    result["sma_50"] = np.nan
    result["signal"] = "HOLD"

    for _, group in result.groupby("symbol", sort=False):
        valid_mask = (
            (~group["is_close_imputed"].astype(bool))
            & group["close"].notna()
            & np.isfinite(group["close"])
            & (group["close"] > 0)
        )
        valid_idx = group.index[valid_mask]
        if len(valid_idx) == 0:
            continue

        actual_close = result.loc[valid_idx, "close"].astype("float64")
        sma_short = actual_close.rolling(window=short_window, min_periods=short_window).mean()
        sma_long = actual_close.rolling(window=long_window, min_periods=long_window).mean()

        result.loc[valid_idx, "sma_20"] = sma_short
        result.loc[valid_idx, "sma_50"] = sma_long

        # Evaluate crossovers strictly across consecutive valid SMA observations
        ready_idx = valid_idx[sma_short.notna() & sma_long.notna()]
        if len(ready_idx) < 2:
            continue

        cur_short = result.loc[ready_idx, "sma_20"]
        cur_long = result.loc[ready_idx, "sma_50"]
        prev_short = cur_short.shift(1)
        prev_long = cur_long.shift(1)

        buy_mask = (prev_short <= prev_long) & (cur_short > cur_long)
        sell_mask = (prev_short >= prev_long) & (cur_short < cur_long)

        result.loc[ready_idx[buy_mask], "signal"] = "BUY"
        result.loc[ready_idx[sell_mask], "signal"] = "SELL"

    return result


def run_backtest(
    df: pd.DataFrame,
    capital_per_stock: float = 100_000.0,
    transaction_cost_rate: float = 0.001,
    short_window: int = 20,
    long_window: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Execute a long-only, next-day-open SMA crossover backtest per stock.

    Each symbol is simulated independently with its own ``capital_per_stock``
    starting cash (default USD 100,000 per stock; combined initial portfolio
    equity is ``capital_per_stock * num_symbols``).
    A signal generated at the close of day ``t`` is queued and executed at the
    opening price of the next trading day ``t + 1`` for that symbol, provided
    the execution day's ``open`` is numeric, finite, and strictly greater than 0.

    Args:
        df: Cleaned OHLCV DataFrame (from ``data_loader.load_data``).
        capital_per_stock: Starting cash per stock (> 0, default 100,000.0).
        transaction_cost_rate: Proportional fee per trade (>= 0), e.g. 0.001 = 0.1%.
        short_window: Short SMA window in valid trading days (default 20).
        long_window: Long SMA window in valid trading days (default 50).

    Returns:
        Tuple of ``(trades_df, equity_curve_df)``.
    """
    if capital_per_stock <= 0:
        raise ValueError("capital_per_stock must be strictly positive.")
    if transaction_cost_rate < 0:
        raise ValueError("transaction_cost_rate cannot be negative.")

    signals_df = compute_sma_signals(
        df, short_window=short_window, long_window=long_window
    )
    symbols = sorted(signals_df["symbol"].unique().tolist())
    combined_initial_capital = float(capital_per_stock) * len(symbols)

    trades: list[dict[str, Any]] = []
    daily_symbol_records: list[dict[str, Any]] = []

    for symbol in symbols:
        sym_df = signals_df.loc[signals_df["symbol"] == symbol].reset_index(drop=True)
        cash = float(capital_per_stock)
        shares = 0
        entry_total_cost = 0.0
        pending_signal: str | None = None
        pending_signal_date: pd.Timestamp | None = None

        for idx in range(len(sym_df)):
            row = sym_df.iloc[idx]
            cur_date: pd.Timestamp = row["date"]

            # 1. Execute any pending order from prior day's close at today's OPEN
            if pending_signal is not None:
                exec_open = row["open"]
                if not _is_valid_execution_open(exec_open):
                    logger.warning(
                        "Skipping %s for %s on %s: invalid execution open=%r.",
                        pending_signal,
                        symbol,
                        cur_date.date(),
                        exec_open,
                    )
                else:
                    exec_price = float(exec_open)
                    if pending_signal == "BUY" and shares == 0:
                        max_shares = int(
                            cash // (exec_price * (1.0 + transaction_cost_rate))
                        )
                        if max_shares > 0:
                            gross_value = max_shares * exec_price
                            fee = gross_value * transaction_cost_rate
                            total_outflow = gross_value + fee
                            cash -= total_outflow
                            shares = max_shares
                            entry_total_cost = total_outflow
                            trades.append(
                                {
                                    "symbol": symbol,
                                    "signal_date": pending_signal_date,
                                    "execution_date": cur_date,
                                    "side": "BUY",
                                    "shares": max_shares,
                                    "price": round(exec_price, 4),
                                    "gross_value": round(gross_value, 2),
                                    "transaction_cost": round(fee, 2),
                                    "net_cash_flow": round(-total_outflow, 2),
                                    "realized_pnl": 0.0,
                                }
                            )
                    elif pending_signal == "SELL" and shares > 0:
                        gross_value = shares * exec_price
                        fee = gross_value * transaction_cost_rate
                        net_proceeds = gross_value - fee
                        realized_pnl = net_proceeds - entry_total_cost
                        sold_shares = shares
                        cash += net_proceeds
                        shares = 0
                        entry_total_cost = 0.0
                        trades.append(
                            {
                                "symbol": symbol,
                                "signal_date": pending_signal_date,
                                "execution_date": cur_date,
                                "side": "SELL",
                                "shares": sold_shares,
                                "price": round(exec_price, 4),
                                "gross_value": round(gross_value, 2),
                                "transaction_cost": round(fee, 2),
                                "net_cash_flow": round(net_proceeds, 2),
                                "realized_pnl": round(realized_pnl, 2),
                            }
                        )

                pending_signal = None
                pending_signal_date = None

            # 2. Mark-to-market at end of day
            holdings_value = shares * float(row["close"])
            daily_symbol_records.append(
                {
                    "date": cur_date,
                    "symbol": symbol,
                    "cash": cash,
                    "holdings_value": holdings_value,
                    "equity": cash + holdings_value,
                }
            )

            # 3. Queue today's close signal for next trading day's open
            if row["signal"] in ("BUY", "SELL"):
                pending_signal = str(row["signal"])
                pending_signal_date = cur_date

    trades_columns = [
        "symbol",
        "signal_date",
        "execution_date",
        "side",
        "shares",
        "price",
        "gross_value",
        "transaction_cost",
        "net_cash_flow",
        "realized_pnl",
    ]
    trades_df = pd.DataFrame(trades, columns=trades_columns)
    if not trades_df.empty:
        trades_df = trades_df.sort_values(
            by=["execution_date", "symbol"], ascending=[True, True]
        ).reset_index(drop=True)

    all_dates = pd.DatetimeIndex(sorted(signals_df["date"].unique()), name="date")
    sym_equity = pd.DataFrame(daily_symbol_records)

    aligned_cash = pd.Series(0.0, index=all_dates, dtype="float64")
    aligned_holdings = pd.Series(0.0, index=all_dates, dtype="float64")
    per_symbol_equity: dict[str, np.ndarray] = {}

    for symbol in symbols:
        sym_rows = (
            sym_equity.loc[sym_equity["symbol"] == symbol, ["date", "cash", "holdings_value"]]
            .set_index("date")
            .reindex(all_dates)
        )
        # Carry forward prior cash and prior end-of-day holdings value (no future data)
        sym_rows["cash"] = sym_rows["cash"].ffill().fillna(float(capital_per_stock))
        sym_rows["holdings_value"] = sym_rows["holdings_value"].ffill().fillna(0.0)

        aligned_cash = aligned_cash + sym_rows["cash"]
        aligned_holdings = aligned_holdings + sym_rows["holdings_value"]
        per_symbol_equity[f"{symbol}_equity"] = (
            sym_rows["cash"] + sym_rows["holdings_value"]
        ).values

    equity_data: dict[str, Any] = {
        "date": all_dates,
        "cash": aligned_cash.values,
        "holdings_value": aligned_holdings.values,
        "total_equity": (aligned_cash + aligned_holdings).values,
    }
    equity_curve_df = pd.DataFrame(equity_data)
    equity_curve_df["daily_return"] = equity_curve_df["total_equity"].pct_change().fillna(0.0)
    equity_curve_df["cumulative_return"] = (
        equity_curve_df["total_equity"] / combined_initial_capital
    ) - 1.0
    for col_name, values in per_symbol_equity.items():
        equity_curve_df[col_name] = values

    return trades_df, equity_curve_df

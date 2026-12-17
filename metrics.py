"""Performance metrics calculation for backtest equity curves and trade logs.

Computes portfolio-level return, risk, drawdown, trade-level statistics, and
an optional buy-and-hold benchmark from ``strategy.run_backtest`` outputs.
All returned metric values are JSON-safe (no ``NaN`` or ``Infinity``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RISK_FREE_RATE: float = 0.04
DEFAULT_TRADING_DAYS_PER_YEAR: int = 252


def _safe_round(value: float | None, decimals: int = 4) -> float | None:
    """Round finite floats; return None for NaN or Infinity for valid JSON."""
    if value is None:
        return None
    if not math.isfinite(float(value)):
        return None
    return round(float(value), decimals)


def build_completed_trades(trades_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Pair chronological BUY and SELL records per symbol into completed round trips.

    Unfinished positions (an open BUY with no subsequent SELL) are excluded from
    completed-trade statistics and counted separately.

    If ``realized_pnl`` or ``net_cash_flow`` are absent, Net P&L and BUY cash
    outflow are calculated directly from quantity, price, and transaction cost:
        Net P&L = (sell_qty * sell_price - sell_cost) - (buy_qty * buy_price + buy_cost)
        BUY outflow = buy_qty * buy_price + buy_cost
    """
    completed_columns = [
        "symbol",
        "entry_date",
        "exit_date",
        "entry_price",
        "exit_price",
        "shares",
        "buy_outflow",
        "pnl",
        "return_pct",
    ]
    if trades_df is None or trades_df.empty:
        return pd.DataFrame(columns=completed_columns), 0

    required = {"symbol", "side", "shares", "price"}
    missing = required - set(trades_df.columns)
    if missing:
        raise ValueError(f"trades_df is missing required column(s): {sorted(missing)}")

    date_col = "execution_date" if "execution_date" in trades_df.columns else "date"
    if date_col not in trades_df.columns:
        raise ValueError("trades_df must contain 'execution_date' or 'date'.")

    df = trades_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(by=["symbol", date_col], ascending=[True, True]).reset_index(drop=True)

    has_net_cash_flow = "net_cash_flow" in df.columns
    has_realized_pnl = "realized_pnl" in df.columns
    has_cost = "transaction_cost" in df.columns

    completed_rows: list[dict[str, Any]] = []
    unfinished_positions = 0

    for symbol, group in df.groupby("symbol", sort=True):
        open_buy: pd.Series | None = None

        for _, row in group.iterrows():
            side = str(row["side"]).strip().upper()
            if side == "BUY":
                if open_buy is not None:
                    raise ValueError(
                        f"Consecutive BUY without intermediate SELL for symbol '{symbol}'."
                    )
                open_buy = row
            elif side == "SELL":
                if open_buy is None:
                    raise ValueError(
                        f"SELL without prior open BUY for symbol '{symbol}'."
                    )

                buy_qty = float(open_buy["shares"])
                sell_qty = float(row["shares"])
                if not math.isclose(buy_qty, sell_qty, rel_tol=0.0, abs_tol=1e-9):
                    raise ValueError(
                        f"Quantity mismatch for '{symbol}': BUY {buy_qty} vs SELL {sell_qty}."
                    )

                buy_price = float(open_buy["price"])
                sell_price = float(row["price"])
                buy_cost = float(open_buy["transaction_cost"]) if has_cost else 0.0
                sell_cost = float(row["transaction_cost"]) if has_cost else 0.0

                if has_net_cash_flow and pd.notna(open_buy["net_cash_flow"]):
                    buy_outflow = abs(float(open_buy["net_cash_flow"]))
                else:
                    buy_outflow = (buy_qty * buy_price) + buy_cost

                if buy_outflow <= 0:
                    raise ValueError(f"Invalid non-positive BUY cash outflow for '{symbol}'.")

                if has_realized_pnl and pd.notna(row["realized_pnl"]):
                    net_pnl = float(row["realized_pnl"])
                else:
                    sell_proceeds = (sell_qty * sell_price) - sell_cost
                    net_pnl = sell_proceeds - buy_outflow

                return_pct = (net_pnl / buy_outflow) * 100.0

                completed_rows.append(
                    {
                        "symbol": symbol,
                        "entry_date": open_buy[date_col],
                        "exit_date": row[date_col],
                        "entry_price": buy_price,
                        "exit_price": sell_price,
                        "shares": buy_qty,
                        "buy_outflow": buy_outflow,
                        "pnl": net_pnl,
                        "return_pct": return_pct,
                    }
                )
                open_buy = None
            else:
                raise ValueError(f"Unexpected trade side '{row['side']}' for '{symbol}'.")

        if open_buy is not None:
            unfinished_positions += 1

    completed_df = pd.DataFrame(completed_rows, columns=completed_columns)
    return completed_df, unfinished_positions


def compute_buy_and_hold_return(
    prices_df: pd.DataFrame,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> float | None:
    """Compute equal-weighted buy-and-hold return (%) using actual closing prices.

    Date alignment:
        When ``start_date`` and ``end_date`` are provided (typically the first
        and last dates of ``equity_curve_df``), each symbol is evaluated from its
        first actual (non-imputed) closing price on or after ``start_date`` to
        its last actual closing price on or before ``end_date``. The portfolio
        benchmark is the equal-weighted mean of per-symbol returns.
    """
    if prices_df is None or prices_df.empty:
        return None
    if not {"symbol", "date", "close"}.issubset(prices_df.columns):
        return None

    df = prices_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    if "is_close_imputed" in df.columns:
        df = df.loc[~df["is_close_imputed"].astype(bool)]

    df = df.loc[df["close"].notna() & np.isfinite(df["close"]) & (df["close"] > 0)]

    if start_date is not None:
        df = df.loc[df["date"] >= pd.to_datetime(start_date)]
    if end_date is not None:
        df = df.loc[df["date"] <= pd.to_datetime(end_date)]

    if df.empty:
        return None

    df = df.sort_values(by=["symbol", "date"], ascending=[True, True])
    symbol_returns: list[float] = []

    for _, grp in df.groupby("symbol", sort=True):
        if len(grp) < 2:
            continue
        start_close = float(grp["close"].iloc[0])
        end_close = float(grp["close"].iloc[-1])
        if start_close > 0:
            symbol_returns.append(((end_close / start_close) - 1.0) * 100.0)

    if not symbol_returns:
        return None
    return float(np.mean(symbol_returns))


def compute_performance_metrics(
    equity_curve_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    prices_df: pd.DataFrame | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    trading_days_per_year: int = DEFAULT_TRADING_DAYS_PER_YEAR,
) -> dict[str, Any]:
    """Compute portfolio and trade performance metrics from backtest outputs.

    Annualization assumptions:
        - ``trading_days_per_year = 252`` trading days per year.
        - ``risk_free_rate = 0.04`` (4% annualized), converted to daily rate
          ``risk_free_rate / trading_days_per_year``.
        - CAGR uses ``252 / N`` years where ``N = len(equity_curve) - 1``.
    """
    if equity_curve_df is None or equity_curve_df.empty:
        raise ValueError("equity_curve_df is empty; cannot compute performance metrics.")
    if not {"date", "total_equity"}.issubset(equity_curve_df.columns):
        raise ValueError("equity_curve_df must contain 'date' and 'total_equity'.")
    if trading_days_per_year <= 0:
        raise ValueError("trading_days_per_year must be positive.")

    eq = equity_curve_df.copy()
    eq["date"] = pd.to_datetime(eq["date"])
    eq = eq.sort_values("date", ascending=True).reset_index(drop=True)

    start_equity = float(eq["total_equity"].iloc[0])
    end_equity = float(eq["total_equity"].iloc[-1])
    if start_equity <= 0:
        raise ValueError(f"Starting total_equity must be positive, got {start_equity}.")

    start_date = eq["date"].iloc[0]
    end_date = eq["date"].iloc[-1]
    n_periods = len(eq) - 1

    # 1. Total Return (%)
    total_return_pct = ((end_equity / start_equity) - 1.0) * 100.0

    # 2. Annualized Return / CAGR (%)
    if n_periods >= 1 and end_equity > 0:
        cagr_pct: float | None = (
            (end_equity / start_equity) ** (trading_days_per_year / n_periods) - 1.0
        ) * 100.0
    elif n_periods == 0:
        cagr_pct = 0.0
    else:
        cagr_pct = None

    # 3 & 4. Annualized Volatility (%) and Sharpe Ratio
    returns = eq["total_equity"].pct_change().dropna()
    if len(returns) >= 2:
        daily_std = float(returns.std(ddof=1))
        annualized_vol_pct = daily_std * math.sqrt(trading_days_per_year) * 100.0
        if math.isfinite(daily_std) and daily_std > 0.0:
            daily_rf = float(risk_free_rate) / float(trading_days_per_year)
            excess_mean = float((returns - daily_rf).mean())
            sharpe_ratio: float | None = (excess_mean / daily_std) * math.sqrt(
                trading_days_per_year
            )
        else:
            sharpe_ratio = None
    else:
        annualized_vol_pct = 0.0
        sharpe_ratio = None

    # 5. Maximum Drawdown (%) and Peak-to-Trough Date Range
    running_peak = eq["total_equity"].cummax()
    drawdown = (eq["total_equity"] - running_peak) / running_peak
    min_dd = float(drawdown.min())
    max_drawdown_pct = min_dd * 100.0

    if min_dd < 0.0:
        trough_idx = int(drawdown.idxmin())
        trough_date_str: str | None = str(eq.loc[trough_idx, "date"].date())
        peak_val = float(running_peak.loc[trough_idx])
        peak_candidates = eq.loc[:trough_idx]
        peak_idx = int(peak_candidates.index[peak_candidates["total_equity"] == peak_val][-1])
        peak_date_str: str | None = str(eq.loc[peak_idx, "date"].date())
    else:
        peak_date_str = None
        trough_date_str = None

    # 6 & 7. Completed Trade Statistics (Win Rate, Avg Win/Loss %, Profit Factor)
    completed_df, unfinished_positions = build_completed_trades(trades_df)
    num_completed_trades = len(completed_df)

    if num_completed_trades > 0:
        wins = completed_df.loc[completed_df["pnl"] > 0]
        losses = completed_df.loc[completed_df["pnl"] < 0]

        win_rate_pct = (len(wins) / num_completed_trades) * 100.0
        avg_win_pct = float(wins["return_pct"].mean()) if not wins.empty else 0.0
        avg_loss_pct = float(losses["return_pct"].mean()) if not losses.empty else 0.0

        gross_profit = float(wins["pnl"].sum()) if not wins.empty else 0.0
        gross_loss = abs(float(losses["pnl"].sum())) if not losses.empty else 0.0

        if gross_loss > 0.0:
            profit_factor: float | None = gross_profit / gross_loss
            profit_factor_infinite = False
        elif gross_profit > 0.0:
            profit_factor = None
            profit_factor_infinite = True
        else:
            profit_factor = 0.0
            profit_factor_infinite = False
    else:
        win_rate_pct = 0.0
        avg_win_pct = 0.0
        avg_loss_pct = 0.0
        profit_factor = None
        profit_factor_infinite = False

    buy_and_hold_pct = compute_buy_and_hold_return(
        prices_df, start_date=start_date, end_date=end_date
    )

    return {
        "start_date": str(start_date.date()),
        "end_date": str(end_date.date()),
        "trading_days": int(len(eq)),
        "trading_days_per_year": int(trading_days_per_year),
        "risk_free_rate_annual": float(risk_free_rate),
        "initial_equity": _safe_round(start_equity, 2),
        "final_equity": _safe_round(end_equity, 2),
        "total_return_pct": _safe_round(total_return_pct, 4),
        "cagr_pct": _safe_round(cagr_pct, 4),
        "annualized_volatility_pct": _safe_round(annualized_vol_pct, 4),
        "sharpe_ratio": _safe_round(sharpe_ratio, 4),
        "max_drawdown_pct": _safe_round(max_drawdown_pct, 4),
        "max_drawdown_peak_date": peak_date_str,
        "max_drawdown_trough_date": trough_date_str,
        "num_completed_trades": int(num_completed_trades),
        "unfinished_positions": int(unfinished_positions),
        "win_rate_pct": _safe_round(win_rate_pct, 2),
        "avg_win_pct": _safe_round(avg_win_pct, 4),
        "avg_loss_pct": _safe_round(avg_loss_pct, 4),
        "profit_factor": _safe_round(profit_factor, 4),
        "profit_factor_infinite": bool(profit_factor_infinite),
        "buy_and_hold_return_pct": _safe_round(buy_and_hold_pct, 4),
    }


def format_completed_trades_csv(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Return completed round-trip trades formatted to the assessment CSV schema.

    Columns (in exact order):
        ``symbol, entry_date, entry_price, exit_date, exit_price, shares, pnl, return_pct``
    """
    required_cols = [
        "symbol",
        "entry_date",
        "entry_price",
        "exit_date",
        "exit_price",
        "shares",
        "pnl",
        "return_pct",
    ]
    completed_df, _ = build_completed_trades(trades_df)
    if completed_df.empty:
        return pd.DataFrame(columns=required_cols)

    out = completed_df[required_cols].copy()
    out["entry_date"] = pd.to_datetime(out["entry_date"]).dt.strftime("%Y-%m-%d")
    out["exit_date"] = pd.to_datetime(out["exit_date"]).dt.strftime("%Y-%m-%d")
    out["entry_price"] = out["entry_price"].round(4)
    out["exit_price"] = out["exit_price"].round(4)
    if (out["shares"] % 1 == 0).all():
        out["shares"] = out["shares"].astype("int64")
    out["pnl"] = out["pnl"].round(2)
    out["return_pct"] = out["return_pct"].round(4)
    return out.sort_values(by=["entry_date", "symbol"], ascending=[True, True]).reset_index(
        drop=True
    )


def compute_per_stock_metrics(
    equity_curve_df: pd.DataFrame,
    trades_df: pd.DataFrame,
    prices_df: pd.DataFrame | None = None,
    risk_free_rate: float = DEFAULT_RISK_FREE_RATE,
    trading_days_per_year: int = DEFAULT_TRADING_DAYS_PER_YEAR,
) -> dict[str, dict[str, Any]]:
    """Compute performance metrics independently for each stock in ``equity_curve_df``."""
    if equity_curve_df is None or equity_curve_df.empty:
        raise ValueError("equity_curve_df is empty; cannot compute per-stock metrics.")

    symbol_cols = sorted(
        col for col in equity_curve_df.columns if col.endswith("_equity") and col != "total_equity"
    )
    if not symbol_cols:
        raise ValueError(
            "equity_curve_df does not contain per-symbol equity columns (e.g. 'AAPL_equity')."
        )

    per_stock: dict[str, dict[str, Any]] = {}
    for col in symbol_cols:
        symbol = col[:-7]  # strip '_equity'
        sym_eq = equity_curve_df[["date", col]].rename(columns={col: "total_equity"})
        sym_trades = (
            trades_df.loc[trades_df["symbol"] == symbol].copy()
            if trades_df is not None and not trades_df.empty
            else pd.DataFrame(columns=["symbol", "execution_date", "side", "shares", "price"])
        )
        sym_prices = (
            prices_df.loc[prices_df["symbol"] == symbol].copy()
            if prices_df is not None and not prices_df.empty
            else None
        )
        per_stock[symbol] = compute_performance_metrics(
            equity_curve_df=sym_eq,
            trades_df=sym_trades,
            prices_df=sym_prices,
            risk_free_rate=risk_free_rate,
            trading_days_per_year=trading_days_per_year,
        )

    return per_stock


def format_metrics_summary(
    metrics: dict[str, Any],
    per_stock_metrics: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Format combined and optional per-stock metrics as a readable terminal summary."""
    pf_str = (
        "Infinity (no losing trades)"
        if metrics.get("profit_factor_infinite")
        else str(metrics.get("profit_factor"))
    )
    sharpe_str = (
        "N/A (insufficient/zero volatility)"
        if metrics.get("sharpe_ratio") is None
        else str(metrics.get("sharpe_ratio"))
    )
    bh_str = (
        "N/A"
        if metrics.get("buy_and_hold_return_pct") is None
        else f"{metrics.get('buy_and_hold_return_pct')}%"
    )
    dd_range = (
        f"{metrics.get('max_drawdown_peak_date')} -> {metrics.get('max_drawdown_trough_date')}"
        if metrics.get("max_drawdown_peak_date")
        else "None"
    )
    lines = [
        "=== Combined Portfolio Performance Summary ===",
        f"Period                  : {metrics['start_date']} to {metrics['end_date']} ({metrics['trading_days']} days)",
        f"Initial -> Final Equity : ${metrics['initial_equity']:,.2f} -> ${metrics['final_equity']:,.2f}",
        f"Total Return            : {metrics['total_return_pct']}%",
        f"CAGR                    : {metrics['cagr_pct']}%",
        f"Annualized Volatility   : {metrics['annualized_volatility_pct']}%",
        f"Sharpe Ratio (rf={metrics['risk_free_rate_annual']:.0%})   : {sharpe_str}",
        f"Max Drawdown            : {metrics['max_drawdown_pct']}% ({dd_range})",
        f"Completed Trades        : {metrics['num_completed_trades']} (unfinished: {metrics['unfinished_positions']})",
        f"Win Rate                : {metrics['win_rate_pct']}%",
        f"Avg Win / Avg Loss      : {metrics['avg_win_pct']}% / {metrics['avg_loss_pct']}%",
        f"Profit Factor           : {pf_str}",
        f"Buy-and-Hold Benchmark  : {bh_str}",
    ]

    if per_stock_metrics:
        lines.append("\n=== Per-Stock Performance Breakdown ===")
        for symbol, sm in per_stock_metrics.items():
            s_pf = "Infinity" if sm.get("profit_factor_infinite") else str(sm.get("profit_factor"))
            s_sh = "N/A" if sm.get("sharpe_ratio") is None else str(sm.get("sharpe_ratio"))
            s_bh = "N/A" if sm.get("buy_and_hold_return_pct") is None else f"{sm.get('buy_and_hold_return_pct')}%"
            lines.append(
                f"{symbol:<6} | ${sm['initial_equity']:,.0f} -> ${sm['final_equity']:,.2f} | "
                f"Ret: {sm['total_return_pct']}% | CAGR: {sm['cagr_pct']}% | "
                f"Vol: {sm['annualized_volatility_pct']}% | Sharpe: {s_sh} | "
                f"MaxDD: {sm['max_drawdown_pct']}% | Trades: {sm['num_completed_trades']} | "
                f"Win: {sm['win_rate_pct']}% | PF: {s_pf} | B&H: {s_bh}"
            )

    return "\n".join(lines)

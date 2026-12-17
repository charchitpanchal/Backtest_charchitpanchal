"""End-to-end CLI pipeline for the Stock Market Backtesting System.

Runs data loading/cleaning, independent per-stock SMA crossover backtesting,
combined and per-stock performance metric calculation, terminal reporting, and
output artifact generation inside the configured output directory.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from data_loader import load_data
from metrics import (
    compute_per_stock_metrics,
    compute_performance_metrics,
    format_completed_trades_csv,
    format_metrics_summary,
)
from strategy import run_backtest

logger = logging.getLogger(__name__)

PROJECT_DIR = Path(__file__).resolve().parent


def _resolve_project_path(raw_path: str | Path) -> Path:
    """Resolve relative paths against the project root directory."""
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_DIR / path)


def _format_display_path(path: Path) -> str:
    """Return a project-relative path string when possible, else the full path."""
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def _validate_outputs(
    equity_curve_df: pd.DataFrame,
    completed_trades_df: pd.DataFrame,
    metrics_dict: dict[str, Any],
    per_stock_metrics: dict[str, dict[str, Any]],
    report_payload: dict[str, Any],
) -> str:
    """Validate all computed outputs and JSON serialization before writing files."""
    if equity_curve_df is None or equity_curve_df.empty:
        raise ValueError("Equity curve is empty; aborting output generation.")
    if not {"date", "cash", "holdings_value", "total_equity"}.issubset(equity_curve_df.columns):
        raise ValueError("Equity curve is missing required portfolio accounting columns.")
    if equity_curve_df[["date", "cash", "holdings_value", "total_equity"]].isna().any().any():
        raise ValueError("Equity curve contains missing values.")
    if completed_trades_df is None:
        raise ValueError("Completed trades DataFrame is None.")
    if not metrics_dict:
        raise ValueError("Combined performance metrics dictionary is empty.")
    if not per_stock_metrics:
        raise ValueError("Per-stock performance metrics dictionary is empty.")

    # Validate strict JSON serialization (forbids NaN / Infinity) before touching disk
    return json.dumps(report_payload, indent=2, allow_nan=False)


def _plot_equity_curve(
    equity_curve_df: pd.DataFrame,
    combined_initial_capital: float,
    output_path: Path,
    short_window: int,
    long_window: int,
) -> None:
    """Plot the combined portfolio equity curve and save to ``output_path``."""
    fig, ax = plt.subplots(figsize=(11, 5.5))

    dates = pd.to_datetime(equity_curve_df["date"])
    equity = equity_curve_df["total_equity"]

    ax.plot(dates, equity, color="#1f77b4", linewidth=1.8, label="Combined Portfolio Equity")
    ax.axhline(
        y=combined_initial_capital,
        color="#666666",
        linestyle="--",
        linewidth=1.1,
        label=f"Combined Initial Capital (${combined_initial_capital:,.0f})",
    )

    ax.set_title(
        f"Combined Portfolio Equity Curve (SMA {short_window}/{long_window} Crossover)",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Date", fontsize=10)
    ax.set_ylabel("Portfolio Equity (USD)", fontsize=10)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(loc="best", frameon=True)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


DEFAULT_SWEEP_FAST: tuple[int, ...] = (10, 20, 30)
DEFAULT_SWEEP_SLOW: tuple[int, ...] = (30, 50, 100)


def generate_sweep_combinations(
    fast_values: list[int] | tuple[int, ...],
    slow_values: list[int] | tuple[int, ...],
) -> list[tuple[int, int]]:
    """Generate sorted valid (fast, slow) SMA pairs where 0 < fast < slow."""
    if not fast_values or not slow_values:
        raise ValueError("Both fast and slow SMA ranges must be non-empty.")

    for val in fast_values:
        if isinstance(val, bool) or int(val) <= 0:
            raise ValueError(f"Fast SMA periods must be positive integers, got {val!r}.")
    for val in slow_values:
        if isinstance(val, bool) or int(val) <= 0:
            raise ValueError(f"Slow SMA periods must be positive integers, got {val!r}.")

    unique_fast = sorted({int(v) for v in fast_values})
    unique_slow = sorted({int(v) for v in slow_values})
    combos = [(f, s) for f in unique_fast for s in unique_slow if f < s]

    if not combos:
        raise ValueError(
            f"No valid SMA combinations where fast < slow from fast={unique_fast}, slow={unique_slow}."
        )
    return combos


def rank_sweep_results(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Rank sweep results by Sharpe ratio descending (None/NaN placed last).

    Tie-breaker: higher ``total_return_pct``, then smaller ``(fast_sma, slow_sma)``.
    """
    if not rows:
        raise ValueError("Cannot rank empty sweep results.")

    def _sort_key(row: dict[str, Any]) -> tuple[int, float, float, int, int]:
        sharpe = row.get("sharpe_ratio")
        has_sharpe = 1 if (sharpe is not None and pd.notna(sharpe)) else 0
        sharpe_val = float(sharpe) if has_sharpe else float("-inf")
        ret_val = float(row.get("total_return_pct") or float("-inf"))
        return (-has_sharpe, -sharpe_val, -ret_val, int(row["fast_sma"]), int(row["slow_sma"]))

    ordered = sorted(rows, key=_sort_key)
    for idx, row in enumerate(ordered, start=1):
        row["rank"] = idx

    columns = [
        "rank",
        "fast_sma",
        "slow_sma",
        "initial_equity",
        "final_equity",
        "total_return_pct",
        "cagr_pct",
        "annualized_volatility_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "num_completed_trades",
        "win_rate_pct",
        "profit_factor",
        "profit_factor_infinite",
        "buy_and_hold_return_pct",
    ]
    return pd.DataFrame(ordered, columns=columns)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the backtesting pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the SMA crossover stock market backtesting pipeline."
    )
    parser.add_argument(
        "--data",
        default="prices.csv",
        help="Path to input CSV dataset (relative to project root, default: prices.csv).",
    )
    parser.add_argument(
        "--output",
        default="output",
        help="Output directory (default: output inside project root).",
    )
    parser.add_argument(
        "--fast",
        type=int,
        default=20,
        help="Fast SMA window in trading days (default: 20).",
    )
    parser.add_argument(
        "--slow",
        type=int,
        default=50,
        help="Slow SMA window in trading days (default: 50).",
    )
    parser.add_argument(
        "--capital-per-stock",
        type=float,
        default=100_000.0,
        help="Starting capital per stock in USD (default: 100000.0).",
    )
    parser.add_argument(
        "--cost",
        type=float,
        default=0.001,
        help="Transaction cost rate per trade (default: 0.001 = 0.1%%).",
    )
    parser.add_argument(
        "--risk-free",
        type=float,
        default=0.04,
        help="Annualized risk-free rate for Sharpe ratio (default: 0.04 = 4%%).",
    )
    parser.add_argument(
        "--sweep",
        action="store_true",
        help="Run a parameter sweep over fast/slow SMA combinations and save sweep_results.csv.",
    )
    parser.add_argument(
        "--fast-range",
        type=int,
        nargs="+",
        default=list(DEFAULT_SWEEP_FAST),
        help="Fast SMA periods for --sweep (default: 10 20 30).",
    )
    parser.add_argument(
        "--slow-range",
        type=int,
        nargs="+",
        default=list(DEFAULT_SWEEP_SLOW),
        help="Slow SMA periods for --sweep (default: 30 50 100).",
    )
    return parser.parse_args(argv)


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the full backtesting workflow and write validated output files."""
    data_path = _resolve_project_path(args.data)
    output_dir = _resolve_project_path(args.output)

    # 1. Load & clean data
    prices_df, cleaning_report = load_data(filepath=data_path, return_report=True)

    # 2. Run independent per-stock SMA crossover backtests
    trades_df, equity_curve_df = run_backtest(
        df=prices_df,
        capital_per_stock=args.capital_per_stock,
        transaction_cost_rate=args.cost,
        short_window=args.fast,
        long_window=args.slow,
    )

    # 3. Format completed round-trip trades and compute combined + per-stock metrics
    completed_trades_df = format_completed_trades_csv(trades_df)
    performance_metrics = compute_performance_metrics(
        equity_curve_df=equity_curve_df,
        trades_df=trades_df,
        prices_df=prices_df,
        risk_free_rate=args.risk_free,
    )
    per_stock_metrics = compute_per_stock_metrics(
        equity_curve_df=equity_curve_df,
        trades_df=trades_df,
        prices_df=prices_df,
        risk_free_rate=args.risk_free,
    )

    num_symbols = len(per_stock_metrics)
    combined_initial_capital = float(args.capital_per_stock) * num_symbols

    report_payload: dict[str, Any] = {
        "parameters": {
            "data_file": str(args.data),
            "short_window": int(args.fast),
            "long_window": int(args.slow),
            "capital_per_stock": float(args.capital_per_stock),
            "combined_initial_capital": combined_initial_capital,
            "transaction_cost_rate": float(args.cost),
            "risk_free_rate": float(args.risk_free),
        },
        "data_cleaning_summary": cleaning_report,
        "performance_metrics": performance_metrics,
        "per_stock_metrics": per_stock_metrics,
    }

    # Validate everything before writing any output files
    report_json_text = _validate_outputs(
        equity_curve_df=equity_curve_df,
        completed_trades_df=completed_trades_df,
        metrics_dict=performance_metrics,
        per_stock_metrics=per_stock_metrics,
        report_payload=report_payload,
    )

    # 4. Write all 4 required output files
    output_dir.mkdir(parents=True, exist_ok=True)
    trades_path = output_dir / "trades.csv"
    equity_csv_path = output_dir / "equity_curve.csv"
    equity_png_path = output_dir / "equity_curve.png"
    report_json_path = output_dir / "report.json"

    completed_trades_df.to_csv(trades_path, index=False)
    equity_curve_df.to_csv(equity_csv_path, index=False)
    _plot_equity_curve(
        equity_curve_df=equity_curve_df,
        combined_initial_capital=combined_initial_capital,
        output_path=equity_png_path,
        short_window=args.fast,
        long_window=args.slow,
    )
    report_json_path.write_text(report_json_text, encoding="utf-8")

    print()
    print(format_metrics_summary(performance_metrics, per_stock_metrics=per_stock_metrics))
    print("\n=== Generated Output Files ===")
    for p in (trades_path, equity_csv_path, equity_png_path, report_json_path):
        print(f"- {_format_display_path(p)}")

    return report_payload


def run_parameter_sweep(args: argparse.Namespace) -> pd.DataFrame:
    """Evaluate valid (fast, slow) SMA pairs independently and save sweep_results.csv."""
    data_path = _resolve_project_path(args.data)
    output_dir = _resolve_project_path(args.output)
    combinations = generate_sweep_combinations(args.fast_range, args.slow_range)

    prices_df = load_data(filepath=data_path, return_report=False)
    sweep_rows: list[dict[str, Any]] = []

    for fast_sma, slow_sma in combinations:
        trades_df, equity_curve_df = run_backtest(
            df=prices_df,
            capital_per_stock=args.capital_per_stock,
            transaction_cost_rate=args.cost,
            short_window=fast_sma,
            long_window=slow_sma,
        )
        metrics_dict = compute_performance_metrics(
            equity_curve_df=equity_curve_df,
            trades_df=trades_df,
            prices_df=prices_df,
            risk_free_rate=args.risk_free,
        )
        sweep_rows.append(
            {
                "fast_sma": fast_sma,
                "slow_sma": slow_sma,
                "initial_equity": metrics_dict["initial_equity"],
                "final_equity": metrics_dict["final_equity"],
                "total_return_pct": metrics_dict["total_return_pct"],
                "cagr_pct": metrics_dict["cagr_pct"],
                "annualized_volatility_pct": metrics_dict["annualized_volatility_pct"],
                "sharpe_ratio": metrics_dict["sharpe_ratio"],
                "max_drawdown_pct": metrics_dict["max_drawdown_pct"],
                "num_completed_trades": metrics_dict["num_completed_trades"],
                "win_rate_pct": metrics_dict["win_rate_pct"],
                "profit_factor": metrics_dict["profit_factor"],
                "profit_factor_infinite": metrics_dict["profit_factor_infinite"],
                "buy_and_hold_return_pct": metrics_dict["buy_and_hold_return_pct"],
            }
        )

    sweep_df = rank_sweep_results(sweep_rows)

    output_dir.mkdir(parents=True, exist_ok=True)
    sweep_csv_path = output_dir / "sweep_results.csv"
    sweep_df.to_csv(sweep_csv_path, index=False)

    print("\n=== SMA Parameter Sweep Results (Ranked by Sharpe Ratio) ===")
    display_cols = [
        "rank",
        "fast_sma",
        "slow_sma",
        "total_return_pct",
        "sharpe_ratio",
        "max_drawdown_pct",
        "num_completed_trades",
    ]
    print(sweep_df[display_cols].to_string(index=False))

    best = sweep_df.iloc[0]
    best_sharpe = "N/A" if pd.isna(best["sharpe_ratio"]) else f"{best['sharpe_ratio']:.4f}"
    print(
        f"\nBest historical combination: SMA ({int(best['fast_sma'])}, {int(best['slow_sma'])}) | "
        f"Sharpe: {best_sharpe} | Total Return: {best['total_return_pct']:.4f}% | "
        f"Max Drawdown: {best['max_drawdown_pct']:.4f}%"
    )
    print(
        "Note: Historical in-sample ranking does not guarantee future performance "
        "due to parameter overfitting risk."
    )
    print(f"\nSaved sweep results to: {_format_display_path(sweep_csv_path)}")
    return sweep_df


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning 0 on success and 1 on error."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        if args.sweep:
            run_parameter_sweep(args)
        else:
            run_pipeline(args)
    except (FileNotFoundError, ValueError, TypeError) as exc:
        logger.error("Backtest failed: %s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error during backtest execution: %s", exc)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

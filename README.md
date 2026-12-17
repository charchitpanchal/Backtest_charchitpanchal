# Stock Market Backtesting System

A Python backtesting pipeline that cleans raw historical OHLCV stock data (`prices.csv`), runs an independent 20/50-day Simple Moving Average (SMA) crossover strategy per stock (`AAPL`, `GOOGL`, `MSFT`), and generates trade logs, equity curves, charts, and JSON performance reports.


## Repository and Detailed Documentation

- **GitHub repository:** [Backtest_charchitpanchal](https://github.com/charchitpanchal/Backtest_charchitpanchal)
- **Detailed project documentation:** [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md)


## 7. Automated Tests

The repository includes unit tests for data cleaning, SMA signals and validation, completed-trade calculations, portfolio metrics, and parameter-sweep logic.

Run the test suite from the repository root:

```bash
python -m unittest discover -s tests -v
```

The tests use Python's built-in `unittest` framework and do not require an additional test package. They use small synthetic DataFrames so they can run without changing the supplied `prices.csv` or generated backtest outputs.

See [PROJECT_DOCUMENTATION.md](PROJECT_DOCUMENTATION.md) for the detailed testing overview.

---

## 1. Setup

- **Python version:** Python `3.13.5` (tested on Windows; Python 3.10+ supported)
- **Dependencies:** `pandas`, `numpy`, `matplotlib` (listed in `requirements.txt`)

Create and activate a virtual environment, then install dependencies:

```bash
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## 2. How to Run

Run the full pipeline with default settings (`$100,000` per stock, `20`/`50` SMA, `0.1%` transaction cost, `4%` risk-free rate):

```bash
python main.py
```

Example with custom CLI parameters:

```bash
python main.py --fast 10 --slow 30 --capital-per-stock 100000 --cost 0.001 --risk-free 0.04 --data prices.csv --output output
```

Supported CLI flags:
- `--data`: Input CSV file path (default: `prices.csv`)
- `--output`: Output directory (default: `output`)
- `--fast`: Fast SMA window in valid trading days (default: `20`)
- `--slow`: Slow SMA window in valid trading days (default: `50`)
- `--capital-per-stock`: Starting capital per stock in USD (default: `100000.0`)
- `--cost`: Proportional transaction cost per BUY/SELL (default: `0.001`)
- `--risk-free`: Annualized risk-free rate for Sharpe ratio (default: `0.04`)
- `--sweep`: Run SMA parameter sweep and write `output/sweep_results.csv` (without overwriting default backtest outputs)
- `--fast-range`: Space-separated fast SMA windows for `--sweep` (default: `10 20 30`)
- `--slow-range`: Space-separated slow SMA windows for `--sweep` (default: `30 50 100`)

```bash
python main.py --sweep
```

---

## 3. Project Structure

```text
backtest_yourname/
├── README.md            # Project documentation and backtest summary
├── requirements.txt     # Python package dependencies
├── prices.csv           # Original unmodified historical OHLCV dataset
├── data_loader.py       # Loads, validates, and cleans prices.csv
├── strategy.py          # Actual-only SMA signals and next-day open execution
├── metrics.py           # Combined and per-stock performance metrics & round-trip pairing
├── main.py              # CLI pipeline orchestrating execution and output generation
├── tests/
│   ├── test_data_loader.py
│   ├── test_strategy.py
│   ├── test_metrics.py
│   └── test_parameter_sweep.py
└── output/
    ├── trades.csv       # Completed round-trip trades (entry/exit, P&L, return %)
    ├── equity_curve.csv # Daily aligned cash, holdings, total equity, and returns
    ├── equity_curve.png # Combined portfolio equity curve chart
    ├── report.json      # Parameters, data-cleaning summary, combined & per-stock metrics
    └── sweep_results.csv # Parameter sweep results (generated when --sweep is used)
```

---

## 4. Data Cleaning Decisions

- **Schema validation:** Verifies `symbol`, `date`, `open`, `high`, `low`, `close`, and `volume` exist and are non-empty; strips commas from `volume` strings (e.g., `1,502,700`) before numeric conversion.
- **Mixed date parsing:** Explicitly parses `YYYY-MM-DD`, `MM/DD/YYYY`, and `DD-MM-YYYY` formats into `datetime64[ns]` so day-first and month-first dates are never misread.
- **Duplicates:** Sorted by row completeness (fewest `NaN`s first) and removed `45` duplicate `(symbol, date)` records (`44` exact duplicates) from `2,271` raw rows, leaving `2,226` cleaned rows.
- **Invalid prices:** Flagged `11` non-positive `close` values (`0.0`, `-100.0`) and `15` `close` values outside `[low, high]` (~5x scaling anomalies), setting them to `NaN` rather than silently keeping corrupt prices or inventing midpoints.
- **Forward-fill only (no `bfill`):** Missing/invalid `close` (`54` rows) and `volume` (`53` rows) values are forward-filled (`ffill`) per symbol after chronological sorting. Backward filling is never used to avoid future-data leakage.
- **Imputation flags & SMA isolation:** `is_close_imputed` and `is_volume_imputed` mark every filled row; `strategy.py` excludes imputed closes from SMA calculations and never generates signals on imputed days.
- **Assumptions/limitations:** Forward-filled closes yield `0%` return on missing days while keeping the calendar continuous; combined equity aligns symbols across the union of all `750` trading dates by carrying forward prior cash and holdings values.

---

## 5. Results Summary

Backtest period: **2023-01-03 to 2025-11-17** (`750` trading days, `0.1%` cost per trade, `4%` risk-free rate, next-day `open` execution):

- **Combined Portfolio (`$100,000` per stock = `$300,000` initial):**
  - Ending equity: **`$282,967.88`** | Total return: **`-5.6774%`** | CAGR: **`-1.9473%`**
  - Annualized volatility: **`11.1552%`** | Sharpe ratio: **`-0.4791`** | Max drawdown: **`-15.9177%`** (`2024-12-11` → `2025-10-24`)
  - Completed trades: **`20`** (`40.0%` win rate, profit factor `0.7533`) vs. Buy-and-Hold benchmark **`-14.1482%`**
- **Per-Stock Breakdown (`$100,000` initial each):**
  - **AAPL:** `$76,341.10` (`-23.6589%` return, `-8.6825%` CAGR, Sharpe `-0.7231`, Max DD `-28.8044%`, `6` trades, `16.67%` win rate, PF `0.2794`, B&H `-30.2764%`)
  - **GOOGL:** `$98,834.19` (`-1.1658%` return, `-0.3938%` CAGR, Sharpe `-0.0862`, Max DD `-31.7147%`, `8` trades, `62.5%` win rate, PF `0.948`, B&H `14.1424%`)
  - **MSFT:** `$107,792.59` (`+7.7926%` return, `+2.5568%` CAGR, Sharpe `-0.0039`, Max DD `-23.0814%`, `6` trades, `33.33%` win rate, PF `1.5643`, B&H `-26.3107%`)
- **Takeaway:** The 20/50 SMA crossover lost money overall (`-5.68%` total return, negative Sharpe) — only MSFT finished positive, though it outperformed buy-and-hold on AAPL and MSFT during a weak period. I would **not** trade this strategy live as-is because lag in 20/50 crossovers caused whipsaw losses (`40%` win rate, `0.75` profit factor) and negative risk-adjusted returns after transaction costs.

---

## 6. Bonus B3: SMA Parameter Sweep (`--sweep`)

- **What it does:** Runs independent backtests across a grid of `(fast_sma, slow_sma)` pairs using fresh `$100,000` capital per stock (`$300,000` combined) and identical transaction costs/execution rules.
- **Combinations tested:** By default, fast `{10, 20, 30}` × slow `{30, 50, 100}` filtered to `fast < slow`: `(10, 30)`, `(10, 50)`, `(10, 100)`, `(20, 30)`, `(20, 50)`, `(20, 100)`, `(30, 50)`, `(30, 100)` (`(30, 30)` and any `fast >= slow` are excluded).
- **Ranking & CSV interpretation:** Combinations are ranked by **Sharpe ratio** descending (with undefined/`None` Sharpe ratios placed last, then `total_return_pct` descending). Each row in `output/sweep_results.csv` reports one `(fast_sma, slow_sma)` pair's combined equity, return, CAGR, volatility, Sharpe, drawdown, trade count, win rate, profit factor, and buy-and-hold benchmark.
- **Overfitting & validation caveats:** On this dataset, `SMA (30, 50)` ranked #1 (`+4.3101%` return, `-0.1850` Sharpe), but picking the top in-sample combination does **not** guarantee future profitability. Searching across parameter grids can overfit historical noise; **out-of-sample** or **walk-forward validation** should be used before deploying any parameter set.

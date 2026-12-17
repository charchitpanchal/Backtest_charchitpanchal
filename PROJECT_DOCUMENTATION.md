# Stock Market Backtesting System — Detailed Project Documentation

**Repository:** [https://github.com/charchitpanchal/Backtest_charchitpanchal](https://github.com/charchitpanchal/Backtest_charchitpanchal)  
**Primary language:** Python  
**Data format:** Historical OHLCV CSV  
**Strategy:** Simple Moving Average (SMA) crossover  
**Assets in the supplied dataset:** AAPL, GOOGL, MSFT

---

## 1. Project Overview

This project implements an end-to-end historical stock backtesting pipeline. It reads historical Open, High, Low, Close, and Volume (OHLCV) data, validates and cleans it, applies an SMA crossover strategy independently to each stock, simulates trades, and produces portfolio performance reports.

The system is designed to make the backtest reproducible and auditable. It records the assumptions used, keeps the original input CSV unchanged, distinguishes imputed observations from actual market observations, executes signals on the next trading day's open, accounts for transaction costs, and reports both combined-portfolio and per-stock metrics.

This is a historical simulation, not a live trading system or a prediction of future returns.

## 2. Objectives

- Build a modular Python backtesting pipeline.
- Clean and validate historical OHLCV data without silently inventing prices.
- Apply a configurable fast/slow SMA crossover strategy to each symbol independently.
- Avoid look-ahead bias by executing a signal on the next trading row's open.
- Include transaction costs in simulated trade cash flows and performance.
- Calculate portfolio-level and per-stock performance metrics.
- Export trade records, an equity curve, a chart, a JSON report, and parameter-sweep results.

## 3. Repository Structure

```text
Backtest_charchitpanchal/
├── README.md
├── PROJECT_DOCUMENTATION.md
├── requirements.txt
├── prices.csv
├── data_loader.py
├── strategy.py
├── metrics.py
├── main.py
├── .gitignore
├── tests/
│   ├── test_data_loader.py
│   ├── test_strategy.py
│   ├── test_metrics.py
│   └── test_parameter_sweep.py
└── output/
    ├── trades.csv
    ├── equity_curve.csv
    ├── equity_curve.png
    ├── report.json
    └── sweep_results.csv
```

| File | Responsibility |
|---|---|
| `prices.csv` | Original historical OHLCV input data. |
| `data_loader.py` | Schema checks, date and numeric parsing, duplicate handling, invalid-price handling, imputation flags, and data validation. |
| `strategy.py` | SMA calculations, crossover signal generation, next-day execution, position and cash simulation, and combined equity alignment. |
| `metrics.py` | Completed-trade pairing, buy-and-hold benchmark, combined metrics, and per-stock metrics. |
| `main.py` | Command-line interface and orchestration of the pipeline, outputs, and parameter sweep. |
| `requirements.txt` | Python dependencies. |
| `tests/` | Automated unit tests for data cleaning, strategy logic, metrics, and parameter-sweep helpers. |
| `README.md` | Quick-start instructions, project structure, cleaning decisions, and results summary. |
| `output/trades.csv` | Completed entry/exit round trips. |
| `output/equity_curve.csv` | Daily equity and portfolio series. |
| `output/equity_curve.png` | Visual equity-curve output. |
| `output/report.json` | Run parameters, cleaning summary, and performance metrics. |
| `output/sweep_results.csv` | SMA parameter-sweep results, created by running the sweep. |

## 4. System Workflow

1. **Load input:** `main.py` passes the input CSV path to the data loader.
2. **Validate and clean:** `data_loader.py` checks required columns, parses dates and numeric values, resolves duplicate symbol/date records, handles invalid closes, fills eligible missing values forward within each symbol, and records imputation flags.
3. **Generate strategy signals:** `strategy.py` calculates fast and slow SMAs using actual close observations and identifies crossovers.
4. **Simulate execution:** A signal observed at a day's close is executed at the next available trading row's open. The simulator maintains cash and holdings separately for each symbol and includes transaction costs.
5. **Build portfolio series:** Per-symbol equity series are aligned on the union of dates for combined reporting.
6. **Calculate metrics:** `metrics.py` computes completed trades, portfolio metrics, per-stock metrics, and a buy-and-hold comparison.
7. **Write outputs:** `main.py` exports CSV, PNG, and JSON files to the output directory.

## 5. Input Data and Cleaning

### 5.1 Expected schema

The input CSV contains these columns:

- `symbol`
- `date`
- `open`
- `high`
- `low`
- `close`
- `volume`

The loader parses supported mixed date formats and converts price and volume columns to numeric types. Volume strings containing commas are normalized before conversion.

### 5.2 Dataset cleaning summary

For the supplied dataset, the recorded cleaning summary is:

| Check | Result |
|---|---:|
| Raw rows | 2,271 |
| Cleaned rows | 2,226 |
| Duplicate symbol/date records removed | 45 |
| Exact duplicates | 44 |
| Invalid/non-positive close values | 11 |
| Close values outside the low/high range | 15 |
| Close values forward-filled | 54 |
| Volume values forward-filled | 53 |
| Fully actual observations | 2,121 |

### 5.3 Cleaning decisions

- Duplicate records are resolved after sorting by row completeness, retaining the more complete record.
- Non-positive closes and closes outside the recorded low/high range are treated as invalid and set to missing.
- Missing close and volume values are forward-filled within each symbol after chronological sorting.
- Backward filling is not used because it could introduce information from a future observation into an earlier date.
- The loader records `is_close_imputed` and `is_volume_imputed` flags.
- Imputed closes are excluded from SMA indicator calculations, and imputed rows do not generate crossover signals.
- The original `prices.csv` remains unchanged.

Forward-filling a close keeps the time series continuous but implies a zero close-to-close move on that imputed row. This is a modeling assumption and a limitation that should be considered when interpreting results.

## 6. Strategy: Simple Moving Average Crossover

### 6.1 Moving averages

A simple moving average over a window of (N) valid observations is:

```text
SMA(N) = (C[t] + C[t-1] + ... + C[t-N+1]) / N
```

where the (C) values used by this implementation are actual, non-imputed closing prices.

The default configuration uses:
- Fast SMA: 20 valid trading observations.
- Slow SMA: 50 valid trading observations.

### 6.2 Signal rules

- **BUY:** the fast SMA crosses from at-or-below the slow SMA to above it.
- **SELL:** the fast SMA crosses from at-or-above the slow SMA to below it.
- **HOLD:** no crossover occurs, or the current row is ineligible to produce a signal.

The strategy is long-only. It does not open short positions.

### 6.3 Execution timing and look-ahead control

The crossover is identified using information available at the close of a trading row. The resulting order is executed at the next available trading row's open. This prevents the simulation from using the same closing price to both form a signal and execute that signal.

If a valid next-row open is unavailable, the strategy cannot execute that order at that row.

### 6.4 Capital and transaction costs

- Starting capital: USD 100,000 independently for each stock.
- With three symbols, initial combined capital is USD 300,000.
- Transaction cost: 0.1% per BUY and 0.1% per SELL.
- Each stock is simulated independently; one stock's cash is not used to fund another stock's position.
- The simulator uses available per-stock cash to size purchases according to its execution and cost rules.

Transaction costs are included in trade cash flows and net P&L.

## 7. Performance Metrics

The pipeline reports combined-portfolio and per-stock metrics. The principal metrics are:

- **Total return:** percentage change from starting equity to ending equity.
- **CAGR:** annualized compound growth rate over the measured date range.
- **Annualized volatility:** standard deviation of periodic portfolio returns scaled by the square root of 252 trading days.
- **Sharpe ratio:** annualized excess return divided by annualized volatility, using a 4% annual risk-free rate and 252 trading days per year.
- **Maximum drawdown:** largest peak-to-trough percentage decline in the equity curve, with the relevant dates reported.
- **Number of completed trades:** count of completed BUY-to-SELL round trips.
- **Win rate:** percentage of completed trades with positive net P&L.
- **Average win/loss size:** average result for winning and losing completed trades.
- **Profit factor:** gross profit from winning trades divided by the absolute gross loss from losing trades. It is undefined when there are no losing trades.
- **Buy-and-hold return:** benchmark return over the same period, calculated from actual close observations using the project's equal-weighted benchmark method.

The completed-trade export contains one round trip per row with the columns:

```text
symbol, entry_date, entry_price, exit_date, exit_price, shares, pnl, return_pct
```

Open positions that have not been closed are not exported as completed round trips.

## 8. Running the Project

### 8.1 Requirements

- Python 3.10 or newer.
- Packages listed in `requirements.txt`: pandas, numpy, and matplotlib.

### 8.2 Setup on Windows PowerShell

From the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 8.3 Run the default backtest

```powershell
python main.py
```

### 8.4 Run a custom SMA configuration

```powershell
python main.py --fast 10 --slow 30 --capital-per-stock 100000 --cost 0.001 --risk-free 0.04
```

### 8.5 Run the parameter sweep

```powershell
python main.py --sweep
```

The sweep accepts custom fast and slow windows, for example:

```powershell
python main.py --sweep --fast-range 10 20 30 --slow-range 30 50 100
```

Only combinations satisfying `fast < slow` are evaluated.

### 8.6 Command-line options

| Option | Meaning | Default |
|---|---|---|
| `--data` | Input CSV path | `prices.csv` |
| `--output` | Output directory | `output` |
| `--fast` | Fast SMA window | `20` |
| `--slow` | Slow SMA window | `50` |
| `--capital-per-stock` | Starting USD capital for each symbol | `100000.0` |
| `--cost` | Proportional transaction cost per side | `0.001` |
| `--risk-free` | Annual risk-free rate used by Sharpe | `0.04` |
| `--sweep` | Run parameter sweep | Off |
| `--fast-range` | Fast windows for sweep | `10 20 30` |
| `--slow-range` | Slow windows for sweep | `30 50 100` |

## 9. Output Files

### `output/trades.csv`
Contains completed round-trip trades. Each row identifies the symbol, entry and exit dates and prices, shares, net P&L, and return percentage.

### `output/equity_curve.csv`
Contains the aligned portfolio time series, including per-symbol equity and combined equity/accounting series.

### `output/equity_curve.png`
A plot of the combined portfolio equity curve over the backtest period.

### `output/report.json`
A machine-readable report containing run parameters, data-cleaning summary, combined metrics, and per-stock metrics. The report is written as strict JSON.

### `output/sweep_results.csv`
Contains the results for each valid fast/slow SMA parameter pair. It is generated by the `--sweep` command and ranked by Sharpe ratio descending; undefined Sharpe values are placed last, with total return used as a tie-breaker.

## 10. Backtest Results for the Supplied Dataset

### 10.1 Default configuration

The default 20/50 SMA run covers 2023-01-03 through 2025-11-17 (750 aligned dates), with USD 100,000 starting capital per stock, 0.1% transaction cost per side, and a 4% annual risk-free rate.

| Combined portfolio metric | Result |
|---|---:|
| Starting equity | $300,000.00 |
| Ending equity | $282,967.88 |
| Total return | -5.6774% |
| CAGR | -1.9473% |
| Annualized volatility | 11.1552% |
| Sharpe ratio | -0.4791 |
| Maximum drawdown | -15.9177% |
| Completed trades | 20 |
| Win rate | 40.0% |
| Profit factor | 0.7533 |
| Buy-and-hold return | -14.1482% |

### 10.2 Per-stock results

| Symbol | Ending equity | Total return | CAGR | Sharpe | Max drawdown | Trades | Win rate |
|---|---:|---:|---:|---:|---:|---:|---:|
| AAPL | $76,341.10 | -23.6589% | -8.6825% | -0.7231 | -28.8044% | 6 | 16.67% |
| GOOGL | $98,834.19 | -1.1658% | -0.3938% | -0.0862 | -31.7147% | 8 | 62.5% |
| MSFT | $107,792.59 | +7.7926% | +2.5568% | -0.0039 | -23.0814% | 6 | 33.33% |

### 10.3 Interpretation

The default 20/50 SMA configuration lost 5.6774% overall during this historical period. Its Sharpe ratio was negative, and its profit factor was below 1. MSFT finished positive, while AAPL and GOOGL finished below their starting capital.

The strategy's buy-and-hold benchmark also declined over the combined period. That comparison provides context for the strategy result; it does not establish that the strategy is profitable or suitable for live trading.

## 11. Bonus Feature: SMA Parameter Sweep

The parameter sweep evaluates multiple fast/slow SMA pairs using the same data-cleaning process, capital allocation, transaction costs, and execution assumptions.

By default, it evaluates the valid pairs from fast windows 10, 20, and 30 and slow windows 30, 50, and 100, excluding pairs where fast is greater than or equal to slow.

For the supplied dataset, the top-ranked tested pair was **SMA 30/50**:

| Metric | SMA 30/50 |
|---|---:|
| Ending combined equity | $312,930.16 |
| Total return | +4.3101% |
| CAGR | +1.4299% |
| Annualized volatility | 10.7988% |
| Sharpe ratio | -0.1850 |
| Maximum drawdown | -13.3724% |
| Completed trades | 18 |
| Win rate | 61.11% |
| Profit factor | 1.3249 |

This is the best-ranked combination among the tested in-sample pairs, not proof of future performance. Parameter search can overfit historical noise. Out-of-sample testing and walk-forward validation would be appropriate next steps before drawing stronger conclusions.

## 12. Testing and Verification

The project was audited using the following checks:

- Default pipeline execution: `python main.py`.
- Parameter sweep execution: `python main.py --sweep`.
- Strategy verification script: `verify_strategy.py`.
- Metrics verification script: `verify_metrics.py`.
- Sweep verification script: `verify_sweep.py`.
- Input dataset integrity check against the original CSV hash.
- Output checks for expected columns, row counts, equity reconciliation, and strict JSON parsing.

The verification scripts were used during development/audit. They are not listed in the published repository structure above unless separately added to the repository.

## 13. Automated Test Cases

The repository contains a lightweight unit-test suite built with Python's standard-library `unittest` framework. The tests use synthetic input data and do not modify the supplied historical dataset or the generated output files.

Run all tests from the repository root:

```powershell
python -m unittest discover -s tests -v
```

### Test coverage

| Test module | Coverage |
|---|---|
| `test_data_loader.py` | Required schema, mixed date parsing, forward-fill behavior and imputation flags, duplicate symbol/date removal, missing columns, and empty input. |
| `test_strategy.py` | BUY and SELL crossover generation, exclusion of imputed closes from indicators/signals, invalid SMA windows, empty input, and invalid starting capital. |
| `test_metrics.py` | BUY/SELL pairing, transaction-cost-aware P&L, unfinished positions, quantity mismatch, required CSV column order, total return, and maximum drawdown. |
| `test_parameter_sweep.py` | Valid fast/slow combinations, duplicate parameter removal, invalid/empty ranges, and Sharpe-based ranking including undefined Sharpe values. |

These are focused unit tests of individual functions. They complement, rather than replace, the end-to-end backtest and the separate verification scripts used during the project audit.

## 14. Assumptions and Limitations

- The results depend on the supplied historical dataset and the selected date range.
- Forward-filled closes are a data-continuity assumption; they are not observed market prices.
- The strategy uses a simple long-only SMA crossover and may lag rapid market changes.
- Transaction costs are modeled as a fixed proportional rate; actual brokerage, taxes, slippage, liquidity, and market impact may differ.
- Execution is modeled at the next trading row's open, which may not be achievable in real markets.
- The parameter sweep ranks historical results and can overfit.
- The system is a backtesting/educational project, not investment advice or a live execution engine.

## 15. Potential Future Improvements

- Add out-of-sample and walk-forward evaluation.
- Model slippage, brokerage fees, taxes, and liquidity constraints.
- Add additional strategies and compare them under identical assumptions.
- Add richer visualizations and per-symbol trade analysis.
- Add automated tests to the repository and a continuous-integration workflow.
- Add optional live historical-data retrieval with clear data-source and reproducibility controls.

## 16. Repository

Source code, input dataset, generated outputs, and the quick-start README are available here:

**[https://github.com/charchitpanchal/Backtest_charchitpanchal](https://github.com/charchitpanchal/Backtest_charchitpanchal)**

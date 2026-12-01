# Quant Workspace (`fts` + `portfolio_analyser`)

A `uv` monorepo workspace containing two quantitative finance applications sharing a common core domain, market-data layer, and Plotly visualization library.

---

## Workspace Structure

```text
fts/
├── packages/
│   ├── quant_core/              # Pure domain models, ledger replay, corporate-action & KPI math
│   ├── quant_data/              # SQLAlchemy market-data cache, TieredDataProvider
│   ├── quant_broker/            # Broker access: account & ledger readers, order venues (IBKR)
│   └── quant_ui/                # Shared Plotly chart builders and themes
├── private/                     # Your own files (client ledgers, account ids): git-ignored
└── apps/
    ├── fts/                     # Event-driven ML trading bot, ONNX registry & backtester
    │   ├── src/trading_bot/     # Core engine (ingestion, strategy, risk, execution, backtesting, catalog)
    │   ├── src/plugins/         # Plugins (nets, ccxt, yfinance, argentina)
    │   ├── specs/               # YAML training, sweep & backtest specifications
    │   ├── models/              # Registered ONNX models and Optuna trial artifacts
    │   ├── notebooks/           # Jupyter research & backtest notebooks
    │   ├── runs/                # Optuna/TensorBoard logs and HTML backtest/sweep reports
    │   └── tests/               # Unit and integration tests
    ├── workbench/               # Streamlit UI over both apps (Portfolio, What-if, Models, Backtests, Cache, FX)
    └── portfolio_analyser/      # CLI for broker snapshots, ledger replay & HTML client reviews
        ├── src/portfolio_analyser/
        │   ├── main.py          # Click CLI (`portfolio-analyser` script)
        │   ├── data_layer/      # Market history, benchmark & ledger reconciliation binding
        │   └── visualization/   # Static HTML client-review report builder
        ├── tests/               # Analyser test suite
        └── HOW_TO_USE.md        # Portfolio Analyser usage guide
docs/
├── BACKLOG.md                   # Workspace roadmap: PR order and status (the only place for status)
├── plans/                       # One design per PR or epic: decisions, why and how
├── architecture/                # fts architecture notes and agent constitution
└── fts/                         # fts presentation and research notes
```

---

## Applications & Shared Packages

### Shared Packages (`packages/`)

* **`quant_core`**: Pure domain schemas (Pydantic), FIFO trade/ledger replay (`ledger.py`), split & total-return corporate-action adjustments, CCL FX extraction, returns/drawdown/ratio/benchmark math (`analytics/`), and unified KPI composition (`compute_performance_metrics`, `compute_benchmark_metrics`).
* **`quant_data`**: SQLAlchemy cache (`markets`, `bar_data_logs`, `corporate_actions`) in one `market_cache.db` at the workspace root shared by both apps (`MARKET_CACHE_URL` to move it), `TieredDataProvider` with rate-limiting throttle and cache-integrity checks, Yahoo Finance & CCXT adapters.
* **`quant_broker`**: the only code that talks to a broker. `AccountReader` (holdings now), `LedgerReader` (history) and `Venue` (orders); account and ledger files with a `kind:` (`yaml`, `ibkr`); IBKR via `ib_async` (read-only accounts, paper-only orders).
* **`quant_ui`**: Reusable Plotly figures for performance curves, drawdowns, rolling volatility, benchmark regressions, and hyperparameter sweeps.

### `apps/fts` (Automated Trading & Research System)

An event-driven, modular quantitative trading and ML experimentation system:

```text
Data Ingestion (Bars) → Strategy Engine (TradeSignal) → Risk Manager (OrderRequest) → Execution Engine (ExecutionResult) → Portfolio Update
```

1. **Data Ingestion** (`trading_bot/data_ingestion/`): Market data provider registry and bar resampling.
2. **Strategy Engine** (`trading_bot/strategy/`): Signal generation and investable universe filtering.
3. **Risk & Position Management** (`trading_bot/risk_management/`): Single market-close portfolio equity tracking (in memory; positions are derived from fills, never stored), allocation limits, and sizing (Fixed amount, Fixed %, Kelly Criterion).
4. **Execution Engine** (`trading_bot/execution/`): Order routing, bar-delay simulation, slippage models, and handlers (Simulated, Polymarket CLOB).
5. **Monitoring** (`trading_bot/monitoring/`): Structured logging and SQLite prediction tracking (`DatabasePredictionLogger`).
6. **Runs** (`trading_bot/runs/`): The only module that knows the run tables. `RunRecorder` writes a run (run card, model segments, orders, one row per fill at its bar time, predictions, equity); `RunStore` lists, loads and deletes whole runs. Everything lives in the one research database (`DATABASE_URL`, `dev.db`); bars come from the shared price cache (`market_cache.db`). Each backtest ends by replaying its saved fills, which must give the Portfolio's final positions and cash.
7. **Backtesting & Catalog** (`trading_bot/backtesting/`, `trading_bot/core/catalog_repository.py`): Historical replay loop, HTML report/sweep exporters, and `CatalogQueryService`, the read side the workbench calls (models, runs, their KPIs and chart series).
8. **Modeling** (`trading_bot/modeling/`): The framework-free half of model training: the trainer interfaces and registry (`@register_trainer`, found through the `fts.trainers` entry point), the shared windows + purged split, the ONNX model metadata, the `ONNXPredictor`, and the validation scorer. It never imports a model plugin or an ML library (import-linter contracts).

Plugins in `apps/fts/src/plugins/`:
* **`nets`**: The PyTorch/sklearn/XGBoost model families (`LSTM`, `RNN`, `CNN`, `LinearRegression`, `XGBoost`) built on `trading_bot.modeling`, Optuna hyperparameter search, and confidence sizing. fts core doesn't depend on its plugins; the workspace installs them.
* **`ccxt`**, **`yfinance`**, **`argentina`**: Market data provider plugins.

### `apps/portfolio_analyser`

Standalone Click CLI (`uv run portfolio-analyser`, package `portfolio_analyser`) for valuing holdings at the latest market close, converting multi-currency books (USD/ARS at CCL), reconciling transaction ledgers against snapshots, and exporting interactive HTML client reviews (`client_review_yaml.html`). See [apps/portfolio_analyser/HOW_TO_USE.md](apps/portfolio_analyser/HOW_TO_USE.md) for full details.

---

## Quickstart & CLI Usage

### 1. Install Workspace Dependencies

Run from the repository root (`/home/alfred/github/fts`):

```bash
uv sync --all-extras --dev --all-packages
```

*(A plain `uv sync` omits dev tools like `pytest` and some workspace package extras.)*

### 2. Portfolio Analyser (`apps/portfolio_analyser`)

```bash
cd apps/portfolio_analyser

# Value an account at the latest market close
uv run portfolio-analyser analyze --account examples/demo_account.yaml

# Generate an interactive HTML client review from an account and its ledger
uv run portfolio-analyser client-review --account examples/demo_account.yaml --ledger examples/demo_ledger.yaml
uv run portfolio-analyser what-if --spec examples/what_if.yaml   # hypothetical backtest of target weights
```

### 3. FTS Trading Bot (`apps/fts`)

All `fts` commands assume `apps/fts/` as the working directory:

```bash
cd apps/fts
```

1. **Ingest Historical Market Data** into the shared price cache `market_cache.db` at the workspace root (raw bars, plus splits and dividends for `yfinance`; the dataset is registered in `dev.db`):

   ```bash
   uv run python -m trading_bot.utils.ingest_historical -p yfinance -t AAPL -f 1d -d 1y
   ```

2. **Run Hyperparameter Search & Train Candidate Models** (exports ONNX files to `apps/fts/models/registry/trials/` and logs to `dev.db` & `apps/fts/runs/optuna/`):

   ```bash
   uv run python -m nets.training.hparam_search --spec specs/train/BTCUSDT/lstm_hparam_close.yaml
   ```

3. **Promote a Candidate Model to Production**:

   ```bash
   uv run python -m trading_bot.utils.promote <model_id>
   ```

4. **Run a Trading Task or Backtest** (exports HTML reports to `apps/fts/runs/reports/`):

   ```bash
   uv run python -m trading_bot --config nets_task.yaml
   ```

5. **Launch the workbench** (portfolio reviews, promote/archive models, compare backtest curves; see [apps/workbench/README.md](apps/workbench/README.md)):

   ```bash
   uv run workbench  # http://127.0.0.1:8501; --port for another port
   ```

---

## Running the Test Suites

Because `apps/fts/tests` and `packages/quant_core/tests` both define a `tests` package, run the four suites separately:

```bash
uv run pytest packages
uv run pytest apps/portfolio_analyser/tests
uv run pytest apps/workbench/tests
cd apps/fts && uv run pytest tests
```

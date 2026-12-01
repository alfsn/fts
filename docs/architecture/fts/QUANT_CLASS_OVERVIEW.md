# Quantitative Architecture & Business Class Overview
*Mapping and domain logic for [`02_strategy_hparam_training.ipynb`](file:///home/alfred/github/fts/notebooks/02_strategy_hparam_training.ipynb), [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb), and [`04_parameter_sweep_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/04_parameter_sweep_backtest.ipynb)*

---

## 1. System High-Level Workflows

```mermaid
graph TD
    subgraph Workflow 1: Model Optimization & Selection (02.ipynb)
        A[Market Data Storage] -->|MarketDataRepository| B[DatasetBuilder]
        B -->|Feature Matrices| C[Optuna Search Engine]
        C -->|HParamStudySpec| D[NN Training & Evaluation]
        D -->|Best Model Weights & Config| E[ModelRepository Registry]
    end

    subgraph Workflow 2: Event-Driven Single Backtest (03.ipynb)
        F[Historical Bar Replay] -->|HistoricalReplayLoop| G[TradingPipeline / Transforms]
        G -->|Engineered Features| H[ONNXPredictor & Classifier]
        H -->|ML Predictions & Signals| I[NetsStrategy / StrategyEngine]
        I -->|Target Positions| J[Portfolio & RiskManager]
        J -->|Validated Orders| K[ExecutionEngine & SimVenue]
        K -->|Fills & Cash Updates| F
        K -->|Logs & Metric Metrics| L[BacktestVisualizer & Exporter]
    end

    subgraph Workflow 3: Multi-Run Parameter Sweep (04.ipynb)
        M[SweepSpec Config Space] -->|Parameter Grid| N[Parallel Backtest Runner]
        N -->|Run Iterations| Workflow2
        N -->|Aggregated SweepResult| O[SweepVisualizer & Heatmaps]
    end
```

---

## 2. Quant Domain 1: Data Management & Feature Engineering

### [MarketDataRepository](file:///home/alfred/github/fts/src/trading_bot/core/repository.py)
* **Used in:** [`02_strategy_hparam_training.ipynb`](file:///home/alfred/github/fts/notebooks/02_strategy_hparam_training.ipynb), [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Serves as the single source of truth for historical market data retrieval. It abstracts raw database queries to provide clean, windowed OHLCV (Open, High, Low, Close, Volume) time-series data for training and simulation while guaranteeing point-in-time consistency.

### [DatasetBuilder](file:///home/alfred/github/fts/src/trading_bot/core/dataset.py)
* **Used in:** [`02_strategy_hparam_training.ipynb`](file:///home/alfred/github/fts/notebooks/02_strategy_hparam_training.ipynb)
* **Quant Business Logic:** Converts raw historical market bars into tabular or sequential machine learning feature datasets (X) and forward return targets (y). Handles windowing, sequence creation, feature transformation pipelines, and splitting train/validation splits without look-ahead leakage.

### [BaseTransform](file:///home/alfred/github/fts/src/trading_bot/core/transforms.py) & [LogReturnTransform](file:///home/alfred/github/fts/src/trading_bot/core/transforms.py)
* **Used in:** [`02_strategy_hparam_training.ipynb`](file:///home/alfred/github/fts/notebooks/02_strategy_hparam_training.ipynb), [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Standardizes price time series into stationary financial inputs. By computing log returns and normalized feature representations, it removes non-stationary price drifts so deep learning models can generalize across varying volatility regimes.

### [SQLBacktestDataReader](file:///home/alfred/github/fts/src/trading_bot/backtesting/readers.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** A high-throughput data reader designed to stream historical price bars from database storage into the replay engine bar-by-bar, ensuring memory efficiency during large-scale backtesting.

---

## 3. Quant Domain 2: Model Training, Selection & Inference

### [HParamStudySpec](file:///home/alfred/github/fts/src/plugins/nets/spec.py) & [NNTrainingConfig](file:///home/alfred/github/fts/src/plugins/nets/models.py)
* **Used in:** [`02_strategy_hparam_training.ipynb`](file:///home/alfred/github/fts/notebooks/02_strategy_hparam_training.ipynb)
* **Quant Business Logic:** Defines the hyperparameter search space (e.g., neural net depth, dropout rates, learning rates, lookback horizons) and concrete training execution configs for automated Optuna optimization studies.

### [ModelRepository](file:///home/alfred/github/fts/src/trading_bot/core/repository.py)
* **Used in:** [`02_strategy_hparam_training.ipynb`](file:///home/alfred/github/fts/notebooks/02_strategy_hparam_training.ipynb), [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Model asset registry and catalog. Stores trained model weights (ONNX format), input schema definitions, feature specs, and out-of-sample score performance logs for versioning and seamless backtest loading.

### [ONNXPredictor](file:///home/alfred/github/fts/apps/fts/src/trading_bot/modeling/inference.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** High-performance, low-latency ML inference wrapper. Loads compiled ONNX models to produce raw model outputs (e.g., directional return probability distributions) on each new bar during live simulation.

### [DynamicThresholdClassifier](file:///home/alfred/github/fts/src/plugins/nets/output_selectors/output_selectors.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Quant decision rule layer that translates raw model probabilities into discrete directional predictions (Long / Short / Flat). Uses adaptive probability thresholds (e.g., confidence quantiles) to filter out weak noise signals.

---

## 4. Quant Domain 3: Signal Generation & Strategy Engine

### [TradingPipeline](file:///home/alfred/github/fts/src/trading_bot/core/pipeline.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Stateful real-time feature orchestrator. Maintains rolling lookback buffers of market data during bar-by-bar execution and applies feature transformations dynamically prior to inference.

### [NetsStrategy](file:///home/alfred/github/fts/src/plugins/nets/strategies/nets_strategy.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Specialized quantitative trading strategy class. Integrates the feature transformation pipeline, ONNX inference predictor, and dynamic signal selector to evaluate market conditions and output actionable alpha signals.

### [StrategyEngine](file:///home/alfred/github/fts/src/trading_bot/strategy/engine.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Master strategy coordinator. Manages multiple underlying strategy instances, converts raw alpha signals into target portfolio position allocations, and dispatches target requests to risk management.

---

## 5. Quant Domain 4: Portfolio, Sizing & Risk Management

### [Portfolio](file:///home/alfred/github/fts/src/trading_bot/risk_management/portfolio.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Keeps track of real-time account state: available cash balance, gross/net position exposure, unrealized/realized PnL, and current held contract quantities.
* **In memory only (M1):** no database code. Fills are the truth and are saved by the `ExecutionEngine`; positions are derived from them. `update_order_status(result)` returns the order whose fill it applied, so the engine saves exactly that fill. A restarted live bot starts flat until the live book (M6).
* **Valuation (PR 7b):** `equity()` is the single equity number: cash plus every position at its last bar close, carried over ticks without a bar. The backtest equity log, `get_state` (so the RiskManager and the sizers) all use it. Best bid/ask is used only in `calculate_unrealized_pnl`, for the allocation-limit check. Outcome (YES/NO) positions stay at cost basis (backlog PR 7b).

### [FixedPercentageSizer](file:///home/alfred/github/fts/src/trading_bot/risk_management/sizing/fixed_percentage.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Position sizing algorithm determining order contract counts based on a fixed percentage of current portfolio equity, enforcing controlled position allocation.

### [RiskManager](file:///home/alfred/github/fts/src/trading_bot/risk_management/manager.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Risk control gateway. Evaluates proposed strategy trades against account constraints (max position size, drawdown limits, leverage limits) and adjusts or blocks orders that violate portfolio risk guidelines.

---

## 6. Quant Domain 5: Execution Simulation & Market Impact

### [SimVenueSpec](file:///home/alfred/github/fts/apps/fts/src/trading_bot/execution/spec.py) & [`quant_core.fills`](file:///home/alfred/github/fts/packages/quant_core/src/quant_core/fills.py)
* **Used in:** task YAMLs (`venue:` with `kind: simulated`), `BacktestSpec` / `SweepSpec`, [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** How a simulated order fills (M4). It is the `simulated` kind of a `venue:` block; `plugin` loads a handler by class path, and `ibkr` is an IBKR paper account (`quant_broker.ibkr.venue.IBKRVenueSpec`, M5). A signal on bar $N$ fills at the run's fill (F1, `trading_bot.modeling.targets.RunFill`): the model's target entry, or the simulator-only `fill_override` for a what-if run; a price point (`quant_core.price_points.PricePoint`), the `open` or `close` of bar $N + $ `offset` (at least 1), stamped when that price traded (a close at the last instant of the bar's period, end − 1 µs), made worse by `slippage` (`flat`: a fraction against the trader on both sides), and pays `commission` (`per_share`, IBKR fixed pricing, or `fraction_of_value`). `order` gives one style for entries and one for exits (`quant_core.orders`, M5): `market`, or an auction `limit` that fills only within `collar` of the order's price (the signal's close); a limit gapped past is cancelled with nothing filled, as at a broker. The `RiskManager` marks each order an entry or an exit (`OrderRequest.purpose`). The rules live in `quant_core.fills`, so the analyser's what-if can reuse them. Rates are fractions (0.001 = 0.1%), and the spec is saved on the run card (`runs.venue`; a plugin venue saves only its kind and class path, never its params).

### [TargetSpec](file:///home/alfred/github/fts/packages/quant_core/src/quant_core/price_points.py) & [`target_returns`](file:///home/alfred/github/fts/packages/quant_core/src/quant_core/analytics/targets.py)
* **Used in:** training and sweep specs (`target:`), `BaseTrainerConfig`, `ONNXModelMetadata` (required, with the model's bar size `interval`), the model registry, `trading_bot.modeling.targets` (the run's fill)
* **Quant Business Logic:** What a model predicts (T1): `log(exit / entry)` between two price points of the bars after the signal bar t, on total-return prices (`analytics.adjustment_factor` applied to any OHLC field). Default fill to fill, `{open, 1} → {open, 1 + h}`; the horizon `h` (the bars the return spans: on a timeline of half-bar slots, open[k] at 2k and close[k] at 2k + 1, at least 1) drives purge, embargo and Newey-West lags. The exit is never at offset 0; an entry at offset 0 can only be the close. The run's fill is the model's entry (F1, `run_fill` / `resolve_run_fill`): `quant_core.price_points.fill_event(entry, interval)` turns it and the model's bar size into a `FillEvent` (a daily open or close → the open or close auction, an intraday open → the next trade); a target without an event, or exiting at another field, is refused unless the simulator's `fill_override` sets the fill on purpose. The fill, bar size, event and source go on the run card (`runs.target_check`).

### [SimVenue](file:///home/alfred/github/fts/apps/fts/src/trading_bot/execution/sim_venue.py) & [ExecutionEngine](file:///home/alfred/github/fts/src/trading_bot/execution/engine.py)
* **Used in:** the runner, `BacktestEngine` pipelines, the sweep runner, [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** The simulated venue, made only by `trading_bot.execution.build.build_venue(spec, run_fill)`, which also connects a broker venue (`kind: ibkr`, given the `FillEvent`) or loads a `kind: plugin` one. Every venue implements `quant_broker.interfaces.Venue` and lists its `fill_events`; `build_venue` refuses one that can't trade the run's event before building it. The simulator moves one bar per new bar, never per heartbeat. The run card's record comes from the spec and the fill (`build.venue_record`), never a broker's connection. A venue that is neither simulated nor a paper account is refused by the runner. It queues orders, fills them as the `SimVenueSpec` says, and reports the commission as `ExecutionResult.fees`. It holds no cash: the Portfolio takes the fees out of cash (a cost, not a cash flow), and the `ExecutionEngine` saves orders and each fill, fees included, through its `RunRecorder`.

---

## 7. Quant Domain 6: Backtesting Engine, Audit Logging & Parameter Sweeps

### [HistoricalReplayLoop](file:///home/alfred/github/fts/src/trading_bot/core/loop.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Event loop dispatcher. Drives time forward tick-by-tick or bar-by-bar during backtests, synchronizing data ingestion, feature generation, strategy evaluation, and order matching in strict chronological order.

### [DatabasePredictionLogger](file:///home/alfred/github/fts/src/trading_bot/monitoring/prediction_logger.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Quantitative audit system. Records raw model prediction scores, threshold classifications and generated signals through the run's `RunRecorder`, for diagnostic post-hoc analysis.

### [RunRecorder, RunStore](file:///home/alfred/github/fts/apps/fts/src/trading_bot/runs/__init__.py)
* **Used in:** `BacktestEngine`, the catalog, the visualizers, the sweep runner and the live runner.
* **Quant Business Logic:** One home for "which tables make up a run" (M1). `SqlRunRecorder(run_id, kind)` writes a run into the session it is given and never commits; `RunStore` lists, loads (`RunRecord`: card, segments, equity, fills, predictions) and deletes runs. A run's model and deployment come from its segments (one per backtest; one per fold in walk-forward), and its strategy line, commit and dirty flag from its card (M3, `trading_bot.deployment`). `check_fills_match` replays the saved fills with the `quant_core` ledger at the end of each backtest and raises `RunIntegrityError` if they don't give the Portfolio's final positions and cash. Old runs are disposable: `python -m trading_bot.runs.reset --db-url <url>`.

### [BacktestSpec](file:///home/alfred/github/fts/src/trading_bot/backtesting/spec.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Complete declarative configuration for a single backtest run (start/end dates, initial account equity, strategy selection, risk parameters, execution cost assumptions).

### [BacktestEngine](file:///home/alfred/github/fts/src/trading_bot/backtesting/engine.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Orchestration facade for single backtest execution. Assembles the replay loop, pipeline, strategy engine, risk manager, and execution handler, and reports overall strategy statistics (Sharpe Ratio, Max Drawdown, Win Rate, CAGR). These KPIs are not computed in fts: `quant_core.analytics` is the only home for performance and risk maths, composed by `quant_core.metrics.compute_performance_metrics` and reached from fts through `trading_bot/core/performance.py`.

### [BacktestVisualizer](file:///home/alfred/github/fts/src/trading_bot/backtesting/visualizer.py) & [HTMLBacktestExporter](file:///home/alfred/github/fts/src/trading_bot/backtesting/exporter.py)
* **Used in:** [`03_custom_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/03_custom_backtest.ipynb)
* **Quant Business Logic:** Reporting and analytics suite. Renders interactive equity curves, underwater drawdown charts, trade entry/exit markers, and exports complete self-contained HTML performance report dashboards.

### [SweepSpec](file:///home/alfred/github/fts/src/plugins/nets/spec.py) & [SweepResult](file:///home/alfred/github/fts/src/trading_bot/backtesting/sweep_results.py)
* **Used in:** [`04_parameter_sweep_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/04_parameter_sweep_backtest.ipynb)
* **Quant Business Logic:** Defines parameter grid spaces for sensitivity testing across multiple strategy/risk configurations, and captures aggregated performance matrix results across all backtest runs.

### [SweepVisualizer](file:///home/alfred/github/fts/src/trading_bot/backtesting/sweep_visualizer.py) & [HTMLSweepExporter](file:///home/alfred/github/fts/src/trading_bot/backtesting/sweep_exporter.py)
* **Used in:** [`04_parameter_sweep_backtest.ipynb`](file:///home/alfred/github/fts/notebooks/04_parameter_sweep_backtest.ipynb)
* **Quant Business Logic:** Comparative analytics dashboard. Visualizes cross-run parameter sensitivity heatmaps, metric distribution plots (e.g. Sharpe vs. Drawdown tradeoffs), and exports summary reports for multi-parameter robustness evaluation.

# Plan: modularize by hidden decisions (Parnas review)

> Agreed in discussion 2026-11-26. Written against `beac7fb` (PR 10b).
> It interleaves with the workbench plan (`UI-plan.md`, steps W1–W4) and doesn't replace it.

## In plain words

No big rewrite. Following Parnas ("On the Criteria To Be Used in Decomposing Systems into
Modules", 1972), we list the decisions likely to change and give each to **one** module that
hides it. Today several of them are known by many modules:

- How a backtest run is stored is known by about six modules, and the code that deletes a run is written twice.
- fts reads the price-cache tables directly instead of going through `quant_data`.
- The sweep builds its own trading pipeline by hand. It ignores the execution settings in its YAML,
  calculates win rate itself and scores every trial on the same test period.
- The IBKR API is split between a read side (`quant_data`) and an order side (fts).

The fix is a series of small stacked PRs. Each one hides one decision behind a small interface,
and every rule that might change (fill price, commissions, data split, search sampler, scoring,
acceptance) is a pluggable class chosen in YAML, never an if/else or a hardcoded default.

## The test we apply

For each decision: who knows it today, and who should?

| Decision likely to change | Known today by | Should be known by |
|---|---|---|
| Which tables make up a run | backtest engine, sweep runner, results, visualizer, sweep visualizer, catalog | `RunStore` (M1) |
| The price-cache schema | `quant_data`, fts `readers.py`, fts `core/models.py` | `quant_data` only (M2) |
| What counts as a strategy version | nobody (a new ID per process start) | Deployment ID (M3) |
| How fills and costs are simulated | simulator if/else, sweep runner `.get` defaults | `venue:` (`SimVenueSpec`) + pluggable classes + one builder (M4) |
| How IC and its uncertainty are computed | `plugins/nets/training/evaluator.py` | `quant_core.analytics.forecast` (R1) |
| How experiments are split, searched, scored, accepted | sweep runner, orchestrator, hparam search (overlapping) | one experiment loop (R2) |
| How models are trained (framework-free parts) | `plugins/nets` | `trading_bot.modeling` (M8) |
| The broker APIs | `quant_data` brokers (fake) + fts execution handlers | `quant_broker` (M5) |
| Where live state lives | fts `Portfolio` + DB, no reconcile | live book + `ledger.reconcile` (M6) |

## Decisions

| # | Decision |
|---|---|
| D1 | No big rewrite and no NautilusTrader. Incremental stacked PRs. |
| D2 | Order: workbench first (W1, W2, M1, M2, W3, W4), then M3, M4, R1, M8, R2 (M8 moved before R2, 2026-11-28), then the IBKR path (M5, M5b, R3, M6, M7, M9). A1 any time after W2. No live trading is planned soon. |
| D3 | **A live session is not a run.** Live trading is an append-only book of the fills IBKR reports. The broker is the source of truth. Live is compared with backtests through an on-demand shadow backtest, joined on the deployment ID. Backtests and live save the same **result shape** (transactions + equity + cash flows) but not the same storage or lifecycle. |
| D4 | **One ID per deployment** = hash(code commit, model file, config). A retrained model is a new deployment. The UI groups deployments into a **strategy line** (strategy + config without the model). |
| D5 | Default simulated fill = **next bar's open**. The fill price, slippage and commission are pluggable classes chosen in YAML. The commission model starts with the simplest (per share, IBKR fixed pricing: check the numbers on IBKR's site first). |
| D6 | New package `quant_broker`: `AccountReader` (read-only, OK for client accounts) and `Venue` (orders and fills, only the user's own account at first). IBKR via `ib_async`. Paper account first. One deployment per account at first. |
| D7 | The `Venue` interface lives in `quant_broker`, `SimVenue` lives in fts, and the cost models (commission, slippage) live in `quant_core` so the analyser's what-if can reuse them. |
| D8 | When live positions don't match IBKR (a quantity break), the bot **stops trading**. A cash break is a warning (as in `ledger.reconcile`). |
| D9 | Searches tune **model hyperparameters** only (not strategy settings). **Optuna is the only search tool.** A grid sweep is `sampler: grid` (`GridSampler`). |
| D10 | Every trial is scored with **walk-forward** splits. `Splitter` is pluggable (`ExpandingWindow`, `RollingWindow`). Window, step (default `1M`), gap (in bars, default = horizon, rejected if smaller), `min_train` (bars), holdout (**bars**) and `max_folds` are config. |
| D11 | Objective = **rank IC** (Spearman), aggregated over folds by a pluggable `FoldAggregate` (default `mean`). Std, n, IR and the share of positive folds are always shown beside it. |
| D12 | **Every displayed IC carries SE bars.** Per-fold and holdout IC: Newey-West SE (lags ≥ horizon − 1, because targets overlap). Mean across folds: std(fold ICs, ddof=1)/√folds. Each result stores which SE it used. |
| D13 | After a search: retrain the best settings on all data before the holdout, score the holdout **once**, and save the model as `candidate` if a pluggable `AcceptanceRule` passes (default `IC > 0`), else as `rejected` with the reason. |
| D14 | Search budget: 10 minutes on a laptop by default (Optuna `timeout`, median pruner, `max_folds`). |
| D15 | Existing backtest runs and trial models are **disposable**: new schema, reset, no migration. The reset of `dev.db` still needs the user's go-ahead at that step. |
| D16 | **One fts research database today; the live book gets its own later.** Drop `BACKTEST_DATABASE_URL` and the `"test"`-in-URL switch in `BacktestEngine.run`. Every write of a run goes to the one session passed in. Checked 2026-11-26: `backtests.db` is empty, and the existing backtest rows (980 predictions, 280 orders) are already in `dev.db`. Each store (`RunStore`, `MarketDataRepository`, the model registry, later the live book) gets its session from one place in config, so moving a store to its own file later is a config change. The live book (M6) gets its own database: it's never reset and must be backed up. R2 saves full runs only for the final candidate and holdout; other trials keep their scores in Optuna. (UI-plan D9 updated to match.) Positions are not stored: they are derived from fills (D19). |
| D17 | One instrument per model and per search for now. Multi-instrument models are in the backlog under "Future stuff". |
| D18 | **One price cache shared by both apps**, as the last step of M2. Bars, corporate actions and the cache's market rows move from `dev.db` and `portfolio_analyser.db` into one file (e.g. `market_cache.db`), set by one env var used by both apps and the workbench. fts then has two files (research + cache) because they have different lifecycles: the cache is shared and disposable. The shared cache starts empty and is refilled from the providers, since cache tables are disposable (`AGENTS.md`). That also avoids merging two files whose symbols may come from different vendors. |
| D19 | **Fills are the truth, positions are derived** (agreed 2026-11-27). No positions table: a backtest checks at the end that replaying its saved fills (`ledger.holdings`, `ledger.cash`) gives the Portfolio's final positions and cash; live checks its fill book against IBKR (M6, D8). A snapshot table is only worth it when replay is slow, which it isn't at our size. Until M6 a restarted live bot starts flat. |

## PR sequence

| # | PR | In brief | Hides |
|---|---|---|---|
| W1 | Package the analyser | As in the UI plan. | — |
| W2 | Use cases + date window | As in the UI plan. | The analyser pipeline |
| **M1** | `RunStore` + one database | One fts module saves, loads and deletes a run (transactions, equity, flows, predictions; which model traded each segment). The visualizer, results, sweep visualizer and `CatalogQueryService` go through it. Removes the duplicated delete code, the raw SQL in `visualizer.py`, `BACKTEST_DATABASE_URL` and the `"test"` switch (D16). Disposable runs are reset (D15). | Which tables make up a run |
| **M2a** | Bars via `quant_data` | `SQLBacktestDataReader`, the nets loaders, the visualizer and ingest read through `MarketDataRepository`, which returns `BarData`. The interval is required, a split in the window raises, and the gap rule comes from the vendor. fts stops importing `BarDataLog` / `Market`. | The price-cache schema |
| **M2b** | One cache file | Both apps point at one shared cache file through `MARKET_CACHE_URL` (D18). fts gets its own `Base`, and the FKs to `markets` go. | Where the cache lives |
| W3a / W3b | Workbench shell; Cache + FX pages | As in the UI plan (split 2026-11-28, UI-plan D12); the Backtests page is built on M1. | — |
| W4 | Cleanups | As in the UI plan. | — |
| **M3** | Deployment ID | `deployment_id` = hash(commit, model file, config) and `strategy_line_id` = hash(strategy + config without the model). The line, commit and dirty flag go on the run card, and the deployment on each run segment (orders and predictions reach both through `run_id`). The live runner stops making its run ID from a hash of the start time. [Design](#m3-design-deployment-id) | What a version is |
| **M4** | Configurable fills | One `venue:` key; its simulated kind is `SimVenueSpec` (fractions, no `.get` defaults). `FillPrice` (`NextBarOpen` default, `NextBarClose`), `PriceSlip` (exists), `CommissionModel` (`PerShareCommission`) in `quant_core`. One builder turns the spec into `SimVenue`; the live runner and every backtest use it. The run card keeps the spec. [Design](#m4-design-configurable-fills) | How fills and costs are simulated |
| **R1** | Forecast maths in `quant_core` | `quant_core.analytics.forecast`: `rank_ic(pred, target)` (NaN when undefined), `ic_se_newey_west(pred, target, horizon)` built on the existing `hac_ols`, fold aggregates and their SE. A `ForecastMetrics` model (`extra="forbid"`, `min_obs`). `evaluator.py` calls these; its Pearson IC and `0.0` fallbacks go. | How IC and its SE are computed |
| **R2** | One experiment loop | `ExperimentSpec` → builder → `run_experiment(spec)`. `search(base_spec, space, sampler, splitter, objective, aggregate, acceptance)` on Optuna, with the study name including a spec hash. Walk-forward folds, holdout scored once, candidate/rejected. Deletes `sweep_runner.py`, the duplicated parts of `orchestrator.py` and `hparam_search.py`, and `SweepSpec` (a sweep becomes a YAML with `sampler: grid`). Win rate comes from `quant_core` (closed round trips, NaN when none). One trainer builder from `trading_bot.modeling.get_trainer_and_config`: each family owns its config (sklearn/XGB never get an `NNTrainingConfig`), one constructor contract, no `inspect.signature` sniffing (M8-D11). No trainer calls `FeaturePipeline.fit` yet; R2 fits it per training fold ("Must verify before R2" item 1). Also folds in: `ModelRepository.promote_to_production` refuses a missing `.onnx` file before demoting production, `XGBoostTrainer` omits `early_stopping_rounds` when `len(X_val) == 0`, and `03_custom_backtest.ipynb` drops its unversioned local `.onnx` fallback. | How experiments are split, searched, scored and accepted |
| **M8** | Generic training out of `nets` | Trainer registry, `BaseONNXModelTrainer` and the framework-free training base move to `trading_bot.modeling`, with the `ONNXPredictor`, the scorer and the selector interfaces. `nets` keeps the model families and architectures. A second ONNX family then plugs in a trainer only. [Design](#m8-design-generic-training-in-trading_botmodeling) | How models are trained |
| **M5** | `quant_broker` package | `AccountReader`, `LedgerReader` and `Venue` interfaces; `BrokerVenue` holds the checks every broker shares; order styles (market, auction limit) per entry and exit in `quant_core.orders`, used by the simulator too. IBKR via `ib_async` (paper only); YAML account and ledger files with a `kind:`; the fake IBKR/IOL/Inviu readers and `--broker`/`--file` deleted. The analyser takes `--account` and `--ledger` and reconciles them. [Design](#m5-design-quant_broker) | The broker APIs |
| **M5b** | Partial fills | A fill row per execution (`fill_id`), the Portfolio books each piece, the cash held shrinks as pieces fill; `SimVenue` and `BrokerVenue` report the pieces. Schema change (run tables reset). | How an order fills over time |
| **R3** | Tradeable IC | Next to the IC on all bars: the IC on the bars where the strategy's order would have filled, and the fill rate. General: the strategy's selector turns predictions into BUY/SELL/HOLD, and the venue's own `order` styles answer `fills(side, reference, price)` per bar (`quant_core.orders`, the rule the simulator uses), so any style (market, limit, later stop or volume cap) gives its own tradeable set; no maths specific to one style. The metrics are `compute_forecast_metrics` on that subset (n and Newey-West SE shown, as R1). | What "tradeable" means |
| **M6** | Live book | IBKR fills saved as `Transaction`s, append-only, tagged with `deployment_id` (IBKR `orderRef`). Reconcile on startup and every bar with `ledger.reconcile`. A quantity break stops trading (D8). Instruments with open orders are skipped. Also folds in: `ExecutionEngine._safe_portfolio_update` stops swallowing fill-mismatch `RuntimeError`s, `catalog_repository._count_rows` narrows `except Exception` to `OperationalError`, and `argentina/data_providers.py` logs failures instead of silent `return []`. | Where live state lives |
| **M7** | IBKR paper | One deployment on a paper account, from YAML. | — |
| **M9** | Shadow backtest + Live page | A workbench button re-runs a deployment over its live period, and the Live page overlays live vs shadow, grouped by strategy line. Also folds in: CLI backtests in `trading_bot/__main__.py` route through `BacktestEngine.run()` so they share `BacktestEquityLog`, `check_fills_match`, and crash cleanup. | — |
| A1 | Analyser what-if | Weights + `quant_core.rebalance` → `Transaction`s → `ledger.replay` → existing metrics and figures. Costs from `quant_core.fills` (M4). Design: [A1 design](#a1-design-analyser-what-if). | How what-ifs are simulated |

## M1 design: `RunStore` + one database

> Written 2026-11-27 against `b749df3` (W2); the live DBs were read read-only.

**In plain words.** One package, `trading_bot.runs`, knows which tables make up a run. Everyone else asks it
to "write this fill", "load run X" or "delete run X". There's one database, and fills are the truth (D19).

**What we found**
- `trade_logs` is never written, so the catalog win rate is always NaN.
- The 280 orders in `dev.db` have no `run_id`, so deleting a run leaves them behind.
- `PositionRepository.save_position` ignores `run_id`, and the live bot reloads every open position.
- `order_logs` has two writers (`ExecutionEngine` and `Portfolio` via `OrderRepository`).
- The visualizer uses the wall-clock `updated_at` as the trade time.
- `BacktestEngine.run` swaps sessions, but the Portfolio's repos keep the old one, so a run can end up split across two files.
- The catalog guesses the model from the run name.
- The sweep runner reads `TradeLog.realized_pnl`, which doesn't exist.

**Modules** (`apps/fts/src/trading_bot/runs/`)

| Module | Job |
|---|---|
| `tables.py` | The run schema, hidden: `RunLog` (run card: kind, strategy, instrument, start, end), `RunSegmentLog` (which model traded from when to when; one row per backtest today, one per fold in R2), `OrderLog`, `TradeLog` (one row per fill, stamped with the bar time), `PredictionLog` and its subclasses, `BacktestEquityLog`. `RUN_TABLES` is the only list of them, parents before children, so deletes run in reverse and never trip a foreign key (`trade_logs` → `order_logs`). |
| `records.py` | Pydantic records callers see (`extra="forbid"`): `RunHeader` (the card, with `initial_cash`), `Segment`, `EquityPoint`, `Fill`, `Prediction`, `RunRecord`. No ORM objects leave the package. |
| `recorder.py` | Write side during a run: the `RunRecorder` Protocol and `SqlRunRecorder(run_id, kind)`. Every method takes the session to write into, so one run can't be split across two sessions; it never commits (the loop or the execution engine owns the transaction). A `run_id` is started once: `start` raises `RunExistsError` for a saved run, so a rerun clears it first (`clear_previous_run=True`). |
| `store.py` | Read/delete side: `RunStore(session_factory)` with `list`, `markets`, `load`, `delete` and `counts`. `markets` reads the predictions, not the card, so the run picker lists a run under every instrument and strategy it predicted. |
| `integrity.py` | Fills → `quant_core` `Transaction`s (the run card's `initial_cash` is one `DEPOSIT`, the run's cash flow; the instrument key includes the outcome, so YES and NO never merge). The end-of-run check against the Portfolio raises `RunIntegrityError`, and `BacktestEngine` then deletes the run (orders and fills are committed as they happen, so a rollback can't). A run without fills must end flat with its initial cash. |
| `reset.py` | `python -m trading_bot.runs.reset --db-url <url>` drops the run tables (and the legacy `positions` table) only. |

`ExecutionEngine`, the prediction logger and `BacktestEngine` receive a `RunRecorder`. The readers (`BacktestResult`,
the catalog, the visualizers, the sweep runner, the dashboard) receive a `RunStore`. `Portfolio` is in-memory only.
`core/performance.py` takes records, not ORM rows. The bar SQL in the visualizer stays until M2.

**Quant pitfalls.**
Handled:
1. Fill time is the bar time.
2. Win rate counts round trips over fills that now exist.
3. The outcome is part of the replay key.
4. The initial balance is a cash flow.
5. One session per run.
6. No backtest state can leak into live.
7. A test checks that `RUN_TABLES` covers every table with a `run_id` column.
8. A fill is committed before the Portfolio applies it. If that commit fails, the Portfolio is untouched and the order stays open, and the next status check saves and applies it, once (`record_fill` is idempotent per order).
9. An order id is unique within a run, not across runs: `order_logs` is unique on `(run_id, order_id)` and `trade_logs` points at that pair. Backtests and live runs share one database, and the simulator and venues use 8-hex-digit ids. (Added after the PR 60 review.)
10. A backtest that raises for any reason, not only the fills check, deletes its rows. A run_id that already exists is never touched.
11. Reconciliation applies fills without the error-swallowing wrapper, so a Portfolio error counts as a failure and the item stays queued, once (the queue holds each order once). An order whose first write failed is recorded from its queued request and applied, not logged as `UNKNOWN_MARKET`.
12. A cancel call that raises changes nothing: the order may still be live, so its row and the Portfolio keep it open for the next status check.

Known limits:
1. A restarted live bot starts flat until M6.
2. The replay check compares the final state only.
3. `Transaction` is dated, so only end-of-run totals are compared, and those don't depend on the order within a day.
4. The quote currency is one of `quant_core.enums.Currency` (USD, ARS, EUR). `ExecutionRiskSpec` and `Portfolio` refuse anything else up front; adding one (e.g. USDT) means adding it to that enum.

**Tests.**
1. A fixture backtest lands in one DB, and `delete` empties every run table.
2. Fills carry the bar time, and the win rate is a number on a closed round trip.
3. Removing a fill row makes the integrity check raise.

## M3 design: deployment ID

> Written 2026-11-28 against `eb6bdc1` (W4).

**In plain words.** A run is one session. A deployment is one version of the bot (code + model file +
settings), and a strategy line is the settings alone. Restarting the same version gives a new run
on the same deployment. Retraining the model gives a new deployment on the same line.

`trading_bot.deployment.deployment_ids(task, code)` is the only place that computes them:

| `TaskConfig` part | line | deployment |
|---|---|---|
| `strategies` (minus model-file params), `sizing_strategy`, `market_ids` (sorted) | ✓ | ✓ |
| model files: bytes → `generate_model_id`, sorted | | ✓ |
| `git rev-parse HEAD`, plus a hash of `git diff HEAD --binary` (config-independent flags) and the untracked files when the tree is dirty; the task YAML itself is left out | | ✓ |
| `name`, `loop_driver`, `market_provider`, `venue` (was `execution_handler`), `external_providers`, `extra_models` | | |

- Canonical JSON (`sort_keys`) → sha256, 16 hex characters. Each payload carries `{"v": 1, "kind": ...}`, and the
  deployment's payload includes the line ID.
- A component names its model-file params in a `model_file_params` ClassVar (`ONNXPredictor`: `("model_path",)`), so a new
  model family needs no change here. The path is never hashed; the bytes are.
- Storage: `runs.strategy_line_id`, `runs.commit`, `runs.dirty`; `run_segments.deployment_id` next to `model_id` (an R2
  walk-forward run has one segment per fold, so several deployments). `RunStore.list(strategy_line_id=...)`.
- A dirty tree is allowed for simulated runs (the edits are in the ID). A non-simulated run refuses to start.
- The runner's run ID is `<kind>_<deployment[:8]>_<UTC time>`.

**Known limits.** (1) An explicit default and an omitted param hash differently (over-splits, never merges).
(2) The bar interval isn't hashed (it sits in `loop_driver.data_reader`, and live hardcodes `1m`); M7 makes it a
top-level field. (3) Data inputs (`external_providers`, the vendor) are covered only through the model bytes.
(4) Fill rules are not in the ID (pitfall 9); M4 records them on the run. (5) Dependency versions count only
through the committed `uv.lock`. (6) Sweep-runner runs have no IDs until R2 replaces it. (7) git is needed at
runtime; a deploy without `.git` needs a baked-in commit (M7). (8) **Multi-strategy tasks:** the IDs keep the
*set* of model files, not which strategy loads which, so swapping two strategies' model files keeps the same
deployment ID. `deployment_ids` logs a warning when a task loads more than one distinct model file; strategies
sharing one file count it once.

## M2 design: bars via `quant_data` (M2a + M2b)

> Written 2026-11-28 against `e738aca` (M1). Two stacked PRs: M2a hides the cache schema and changes no data or files; M2b gives both apps one cache file.

**In plain words.** Only `quant_data` knows the cache tables. fts asks it for "the 1h bars of BTC/USDT from A to B" and gets `BarData` back. The interval is always required, so one symbol's 1h and 1d bars never mix. fts uses raw prices, so a split inside the window stops the load with a clear error. Afterwards both apps share one `market_cache.db`, and `dev.db` keeps only research data (models, runs, Optuna).

**What we found**
- Five hand-written row → `BarData` mappings: `readers.py` (×2), `orchestrator.py`, `hparam_search.py` and `TieredDataProvider._cached_bars`.
- `SQLBacktestDataReader` and `visualizer._bars` don't filter on interval.
- `MarketDataRepository.get_bars` returns ORM rows, treats `interval=None` as "all intervals", and compares aware datetimes with SQLite's naive UTC as given.
- fts never adjusts for splits or dividends. `dev.db` holds raw AAPL 1d bars and no corporate actions, because ingest never fetches them.
- `calculate_dataset_hash` hashes `timestamp.isoformat()`: naive and aware give different hashes.
- `order_logs`, `trade_logs` and `prediction_logs` have `ForeignKey("markets.instrument_id")`. The relationships are unused, and SQLite never enforced the FKs (`foreign_keys` is never set).
- fts and the cache share one `Base`, so `init_db` creates the cache tables in `dev.db`.
- `TieredDataProvider` has one gap rule for every vendor and interval (`MAX_CALENDAR_GAP = 5 days`), so it misses multi-day holes in 1h crypto data.

**Decisions**

| # | Decision |
|---|---|
| M2-D1 | Two stacked PRs: M2a (one door to the bars) and M2b (one cache file, D18). |
| M2-D2 | Bars stay raw, and a split inside the loaded window (warm-up included) raises `UnadjustedSplitError`. Adjusted research data is a backlog item. |
| M2-D3 | `MARKET_CACHE_URL`. The one default lives in `quant_data.db.cache.cache_url`: `market_cache.db` in the workspace root (the folder holding `uv.lock`). `PA_DATABASE_URL` goes. |
| M2-D4 | The shared cache starts empty. The old cache tables and `markets` are dropped from `dev.db` (after the user's go-ahead), and `portfolio_analyser.db` is deleted. |
| M2-D5 | The gap rule comes from the data vendor: `GapRule.max_gap(interval)`. `BarGap(5)` (5 × interval) for 24/7 venues (ccxt); `SessionGap(5, 5 days)` (max of 5 × interval and 5 days) for exchange-hours vendors (yfinance, the default). An exchange calendar can replace it later. |
| M2-D6 | Dividends: no guard and no warning. It's a known limit, fixed by the backlog item. |

**M2a modules**

| Where | Job |
|---|---|
| `quant_data.db.repositories.MarketDataRepository` | `load_bars(instrument_id, interval, start, end, bar_type)` and `load_bars_before(…, before, count)` return `BarData`, which is the only row mapping. Bounds go through `_naive_utc`, timestamps come back UTC-aware, and both bounds are inclusive. Also `intervals`, `instruments`, `market_name` and `counts`. `get_bars` becomes private. |
| `quant_core.intervals` | `interval_to_timedelta` (fts's `timeframe_to_seconds` now delegates to it), the `GapRule` ABC, `BarGap` and `SessionGap`. `BaseMarketDataProvider.gap_rule` defaults to `SessionGap()`; each vendor sets `gap_rule = GAP_RULES["<its name>"]` from `quant_data.reference.gaps`, the one home of the rules (`BarGap()` for ccxt). `TieredDataProvider` and ingest's gap warning ask the rule of the series' vendor. |
| `trading_bot/core/bars.py` | `load_research_bars(repo, instrument_id, interval, start, end, warmup)` is fts's raw-bar policy: it loads the bars, then runs `quant_core.analytics.split_factor` over them, and a factor that isn't constant raises. |
| Callers | The reader (`interval` required, YAML included), the sweep runner (`model_entry.interval`), the nets orchestrator and hparam search, the visualizer (interval picker), the catalog counts and ingest (which also caches corporate actions when the vendor has them). `calculate_dataset_hash` hashes naive UTC, so existing `dataset_id`s don't change. |

**M2b modules**

| Where | Job |
|---|---|
| `quant_data.db.cache` | `cache_url(override=None)` returns the override, else `$MARKET_CACHE_URL`, else the one default, `sqlite:///<workspace root>/market_cache.db` (the workspace root is the first parent folder holding `uv.lock`). `init_cache(engine)` creates the cache tables only (`markets`, `bar_data_logs`, `corporate_actions`; `fx_rates` retired in W4). Both are exported from `quant_data.db`. |
| `trading_bot.config.Settings` | No `MARKET_CACHE_URL` field (changed in the PR 59 review). pydantic reads `.env.{APP_ENV}` into `settings`, not into `os.environ`, so a cache URL there would reach fts but not the analyser or `quant_data.db.reset`. `cache_url()` reads only the real environment, and `Settings` refuses a `MARKET_CACHE_URL` in its `.env` file. `cache_url` also resolves a relative SQLite path against the workspace root. |
| `trading_bot.core.database` | fts gets its own registry, `class ResearchBase(DeclarativeBase)`; `runs/tables.py` and `core/models.py` inherit from it, so `init_db` no longer creates cache tables in `dev.db`. `cache_engine` / `CacheSessionLocal` are built from `cache_url()`, and `init_market_cache()` runs `init_cache` on it wherever bars are read or written. |
| `runs/tables.py` | The three `ForeignKey("markets.instrument_id")` on `order_logs`, `trade_logs` and `prediction_logs` go: a FK can't point into another file, nothing uses them (the relationships went in M2a), and SQLite never enforced them (`PRAGMA foreign_keys` is never set). `instrument_id` stays an indexed string. `model_registry → time_series_datasets` stays: both are research tables. |
| fts callers | Every bar or market read and write uses the cache session; the registry, datasets and runs use the research session (`SessionLocal`). The reader's `session=None` fallback is `CacheSessionLocal()`, and the sweep runner and notebooks 02 and 03 use a cache session. Ingest writes bars and actions to the cache and the dataset to research. The nets orchestrator and hparam search load bars in a cache-session block and register the dataset in a research-session block; Optuna stays on `DATABASE_URL`. The visualizer (and `HTMLBacktestExporter`) take `cache_db_url` beside `db_url` and keep a second sessionmaker for the cache (bars, intervals, instruments); `RunStore` stays on research. `CatalogQueryService` gets a cache session factory injected for `counts()` instead of opening URLs itself. The dashboard wires the cache URL the same way as `DATABASE_URL` (`dashboard.cli --cache`, passed to the Streamlit process as `MARKET_CACHE_URL`). The fts test suite's `tests/conftest.py` points the cache at a temp file per module (via `MARKET_CACHE_URL` in `os.environ`), so tests never write into the real cache. |
| Analyser | `APP_DIR`'s `DEFAULT_DB_URL` and `PA_DATABASE_URL` go. `--db-url` takes `envvar="MARKET_CACHE_URL", default=None`; `review.prepare_history` resolves it with `cache_url` and calls `init_cache` instead of `Base.metadata.create_all`. |
| `quant_data.db.reset` | `markets` joins `CACHE_TABLES` (safe now that nothing outside the cache points at it), and `--db-url` defaults to `cache_url()`. `trading_bot.runs.reset` is unchanged. |
| Guards | A text test scanning `trading_bot`, `plugins` and the analyser's `src`: no `market_cache.db`, `portfolio_analyser.db` or `PA_DATABASE_URL` in app sources, and no `MARKET_CACHE_URL` default outside `quant_data/db/cache.py` (that half also scans `packages/*/src`). A `quant_data` test that `cache_url` honours the override, then the env var, then the workspace-root default. |
| Data (M2-D4) | The shared cache starts empty and refills from the vendors. After the user's go-ahead, a one-off step drops the cache tables and `markets` from `dev.db`, and `apps/portfolio_analyser/portfolio_analyser.db` (cache only) is deleted. The two old files are never merged. |

**Quant pitfalls.**
Handled:
1. Mixed intervals (interval required).
2. Unadjusted splits (raise).
3. Naive/aware bound bugs.
4. The dataset hash stays stable.
5. Warm-up is strictly before the start.
6. One vendor per series (writes still go through `save_bars`/`replace_bars`).
7. No fill or interpolation in the door.
8. Intraday holes are caught (gap rule per vendor).
9. Two apps' vendors are never merged (the cache starts empty).

Known limits:
1. "No actions cached" isn't "no splits" (bars cached before M2a, or a failed vendor call).
2. Dividends: raw prices drop on the ex-date and the backtest never credits the cash, so P&L is low by about the yield.
3. Ingest may cache a still-forming last bar.
4. Nothing checks that a YAML backtest's interval matches the model's.
5. The reader hardcodes `TradFiDetails(STOCK, US)`.

## R1 design: forecast maths in `quant_core`

> Written 2026-11-28 against `eb6bdc1` (W4).

**In plain words.** "How good is this forecast, and how sure are we?" gets one home: `quant_core.analytics.forecast`
holds the maths, and `quant_core.metrics.compute_forecast_metrics` puts it into one `ForecastMetrics` record. The
headline score becomes the **rank IC** (Spearman): does a higher prediction go with a higher realised return? It
always comes with a Newey-West standard error and the number of points behind it. When it can't be computed
(constant predictions, too few points) it is NaN, never 0.0. The nets evaluator calls this instead of
`np.corrcoef`, and the IC finally reaches the model registry and the Workbench Models page.

**What we found**
- `MetricsCalculator.calculate_metrics` (`plugins/nets/training/evaluator.py`) computes a **Pearson** IC with
  `np.corrcoef`. It returns `0.0` when a series is constant, and `0.0` / `0.5` for every metric when the arrays
  are empty. It has no SE and no sample size.
- The same function computes `directional_accuracy` (`sign(pred) == sign(target)`: two zeros count as a hit),
  `selector_accuracy` (`0.5` with no signals) and `ic_decay` (Pearson at lags 0–5, logged only to TensorBoard).
- **The IC never reaches the registry.** `orchestrator.train_and_register_candidate` reads `trainer.last_val_ic`
  and `last_val_loss`, which no trainer sets. So the registry's `val_ic` is always `None`, the Workbench "Val IC"
  column is empty, and `sweep_runner` stores `0.0` for every trial. `hparam_search` stores `ic` (not `val_ic`) with
  `0.0` / `0.5` fallbacks, and its composite ranking reads `ic` with a `0.0` default.
- The target is `y[:, -1, 0]`: the **one-bar** log return `horizon` bars ahead, not the cumulative return over the
  horizon. So today's targets don't overlap, and D12's reason for lags ≥ horizon − 1 doesn't apply yet. The rule
  stays: it's conservative (more lags only widen the SE) and is right once R2 or the "target matches the fill
  rule" check moves to cumulative targets.
- Validation sets are chronological and unshuffled (`shuffle=False`; `split_train_val_purged_embargoed` puts
  them at the end), so the Newey-West lag structure is meaningful.
- `hac_ols` already gives Bartlett-kernel HAC SEs that match statsmodels (`test_hac_ols_matches_statsmodels`).
  The slope of standardized target ranks on standardized prediction ranks **is** the Spearman correlation, so
  its HAC SE is the IC's SE (as noted in "Does each call do what we intend?"). No new estimator is needed.
- Every trainer outputs one value per sample (`nn.Linear(..., 1)`, sklearn, XGBoost). The 3-class
  cross-entropy branch never runs. It isn't forecast maths, so R1 leaves it alone.
- No other IC maths exists in fts, the analyser or the packages. `quant_ui.plots.sweeps` only draws `val_ic`.

**Decisions**

| # | Decision |
|---|---|
| R1-D1 | The objective and the displayed IC are the **rank IC** (Spearman, average ranks for ties), D11. Pearson goes. |
| R1-D2 | The IC SE is the HAC SE of the standardized-rank slope via `hac_ols`, with lags `max(newey_west_lags(n), horizon − 1)` (D12). `ForecastMetrics.se_method = "newey_west"` records it, and `hac_lags` records the lags used. |
| R1-D3 | `MIN_FORECAST_OBS = 30` (user, 2026-11-28): below 30 pairs the IC, its SE, the hit rate and the decay values are NaN, and `n_obs` / `min_obs` are always stored. It's lower than `MIN_SAMPLE_OBS` (252) because validation sets are about 100 points. The SE shows how noisy the number is. |
| R1-D4 | The hit rate moves too (user): the share of pairs whose signs agree. Pairs with a zero sign on either side are left out (no direction), and the count is `hit_n`. The selector accuracy uses the same function on the selector's +1/0/−1 signals, so a flat signal is left out as today, and a zero realised return is now left out instead of counted as a miss. |
| R1-D5 | IC decay moves too (user), as rank IC at lags 0–`decay_lags` (prediction i against target i + k). Values only: no SE per lag (known limit). |
| R1-D6 | Fold aggregates (D11/D12) live in R1 as maths: `compute_fold_ic_summary(fold_ics)` → `FoldICSummary` (mean, median, std with ddof=1, SE = std/√folds with `se_method = "fold_std"`, IR = mean/std, share of positive folds, `n_folds`, `n_undefined`). NaN folds are left out and counted. The pluggable `FoldAggregate` that chooses the objective is R2. Nothing calls the fold summary until R2 has folds. |
| R1-D7 | Fix the registry wiring (user): the orchestrator and `hparam_search` store the same keys from the evaluator's `ForecastMetrics`: `val_loss`, `val_ic`, `val_ic_se`, `val_ic_n`, `val_hit_rate`. These come from one helper, `registry_metrics`, in the evaluator module. `hparam_search`'s ranking reads `val_ic` / `val_hit_rate`, with NaN defaults. A model is ranked only with a defined `val_loss` and IC (an undefined hit rate rescales the other weights); the rest are listed last with an `unscored_reason` (added in review of PR 66). NaN is stored as JSON `null`. Old registry rows are disposable (D15). |
| R1-D8 | The Workbench Models page shows "Val IC", "IC SE" and "n" (user; D12). It only reads stored fields. |
| R1-D9 | `horizon` is a required argument of the evaluator and of `compute_forecast_metrics` (no default), like `periods_per_year`. |

**Modules**

| Where | Job |
|---|---|
| `quant_core.analytics.forecast` | `rank_ic(pred, target)`, `ic_hac_lags(n, horizon)`, `ic_se_newey_west(pred, target, horizon) -> (se, lags)`, `rank_ic_decay(pred, target, lags)`, `hit_rate(pred, target) -> (rate, n)` and `drop_unpaired(pred, target)`. Inputs are array-likes of equal length in time order. Pairs with a NaN on either side are dropped first. Every function returns NaN when undefined (fewer than 3 pairs, or constant ranks). Exported from `quant_core.analytics`. |
| `quant_core.models` | `ForecastMetrics` (`extra="forbid"`): `n_obs`, `min_obs`, `horizon`, `rank_ic`, `rank_ic_se`, `se_method`, `hac_lags`, `hit_rate`, `hit_n`, `ic_decay`. `FoldICSummary` (`extra="forbid"`): the fields of R1-D6. Fractions, NaN by default. |
| `quant_core.metrics.forecast` | `compute_forecast_metrics(pred, target, horizon, min_obs=MIN_FORECAST_OBS, decay_lags=5)` and `compute_fold_ic_summary(fold_ics)`. They apply `min_obs` and are the only place the record is filled in. |
| `plugins/nets/training/evaluator.py` | `MetricsCalculator.calculate_metrics(preds, targets, horizon, …)` keeps the losses. It puts `forecast: ForecastMetrics` in the dict, and the old keys `ic`, `directional_accuracy`, `ic_decay` and `selector_accuracy` read from it. Empty arrays give NaN, never 0.0 or 0.5. `registry_metrics(metrics)` maps the dict to the registry keys (R1-D7). TensorBoard logs the IC SE too. |
| Trainers (`abc.py`, `training.py`) | Pass `horizon` and keep `best_val_metrics`. The `hparam/val_ic` defaults become NaN. |
| `orchestrator.py`, `hparam_search.py` | Store `registry_metrics(trainer.best_val_metrics)`. `TrainingResult.val_ic` comes from it. |
| `sweep_runner.py`, `sweep_results.py`, `quant_ui.plots.sweeps` | `val_ic` defaults to NaN instead of 0.0 (R2 deletes the sweep). |
| `workbench/views/models.py` | "IC SE" and "n" columns beside "Val IC". |
| Guard | A text test in `apps/fts/tests/unit/test_architecture_cleanup.py`: no `corrcoef`, `spearmanr`, `pearsonr`, `.corr(` or `.corrwith(` in `trading_bot/` or `plugins/`. |

**Quant pitfalls.**
Handled:
1. Constant predictions (a dead network) give NaN, not 0.0, so a search can't treat "no signal" as "zero skill".
2. Overlapping targets: lags ≥ horizon − 1 (D12), whatever `newey_west_lags(n)` says.
3. Small samples: below `MIN_FORECAST_OBS` everything is NaN, and `n_obs` is always shown.
4. Ties (e.g. zero-filled returns, a classifier's discrete outputs) get average ranks, as in `spearmanr`.
5. Rank IC is robust to the fat-tailed return outliers that dominate a Pearson IC.
6. NaN pairs are dropped, never filled. Ranks are computed after dropping them, so a gap can't shift the ranks.
7. Hit rate: a zero sign has no direction and is left out, so a model that outputs zeros scores NaN, not 50%.
8. Fold SE uses `ddof=1` across folds. A single fold gives a mean but a NaN std, SE and IR.
9. The SE method is stored with every IC, so a fold-std SE is never mistaken for a Newey-West SE (D12).

Known limits:
1. The validation IC is still in-sample for model selection: early stopping picks the epoch by validation loss,
   and the search picks trials on the same split. Walk-forward folds and a once-scored holdout are R2 (D10, D13).
2. IC decay has no SE per lag.
3. `LogReturnTransform` turns NaN/inf returns into 0.0 (`nan_to_num`). Those zeros enter the targets as real
   returns: they tie in the ranks and are left out of the hit rate. Fixing that is feature-pipeline work, outside R1.
4. Newey-West with a Bartlett kernel is biased downwards in small samples with strong autocorrelation. At
   n ≈ 100 the SE is a guide, not a test.
5. The target is a single bar `horizon` bars ahead (see "What we found"). Whether it should be the cumulative
   return from the fill bar is "Must verify before R2" item 4.

**Tests.**
1. `rank_ic` matches `scipy.stats.spearmanr`, with ties and NaN pairs.
2. Constant predictions give NaN for the IC, its SE and the hit rate; fewer than `min_obs` pairs give NaN with `n_obs` set.
3. `ic_se_newey_west` matches statsmodels' HAC SE (reference numbers, as in `test_hac_ols_matches_statsmodels`), and `hac_lags` is `horizon − 1` when that is larger.
4. `hit_rate` leaves out zero signs. `compute_fold_ic_summary` gives std with ddof=1 and SE = std/√n, and leaves out NaN folds.
5. A trained `LinearRegressionTrainer`'s `registry_metrics(best_val_metrics)` holds a finite `val_ic` and its SE (regression test for the `last_val_ic` bug).

## M4 design: configurable fills

> Written 2026-11-28 against `5c27a2f` (M3). IBKR prices read on 2026-11-28 from
> <https://www.interactivebrokers.com/en/pricing/commissions-stocks.php> (United States, IBKR Pro – Fixed).

**In plain words.** A YAML's `venue:` key says where orders go: `kind: simulated` (the simulator) or `kind: plugin`
(a handler loaded by class path). For the simulator it says how an order fills: how many bars later (`delay_bars`), at which price of
that bar (`fill_price`, the next bar's open by default), how much worse than that price (`slippage`) and what the
broker charges (`commission`). One builder turns that into a `SimVenue`; the runner and every backtest use it. The
run card keeps the settings, so a close-fill run and an open-fill run never look alike. The price and cost maths
lives in `quant_core`, so the analyser's what-if (A1) can charge the same costs.

**What we found**
- `SimulatedExecutionHandler(execution_price_source="close")`: a string flag with an if/else, default **close**, set
  by no spec or YAML. Every backtest so far filled at the close of bar t+1.
- The fill bar: `TradingPipeline.run_tick` calls `execution.on_tick` (filling the orders due on this bar) **before** the
  strategies run. A signal at bar t's close with k = 1 fills on bar t+1, so "next bar's open" is `open[t+1]` (D5).
- `sweep_runner.run_model_backtest` reads `execution_delay_bars` / `slippage_bps` with `.get` defaults (1, 5 bp), but
  `SweepSpec.execution` (`ExecutionRiskSpec`) has `execution_delay_k` / `slippage_pct`: a sweep **always** ran with k = 1
  and 5 bp. `generate_backtest_run_id(params=...)` hashes that dict, so once the keys are read, two sweeps differing
  only in slippage must still get different run_ids (`clear_previous_run=True` would overwrite).
- `ExecutionRiskSpec.execution_delay_k` allowed 0 (`ge=0`); `KBarExecuteDelay` rejected k < 1.
- `ExecuteDelay` / `KBarExecuteDelay`: an ABC with one implementation, `current + k`.
- `PriceSlip` (`execution/abc.py`) and `FlatPriceSlip` (`execution/slippage.py`): adverse on both sides
  (buy × (1+s), sell × (1−s)). Its `slippage_pct` holds a **fraction** (0.001 = 0.1%).
- **No commission anywhere in fts**: `ExecutionResult` has no fee, `Portfolio` moves cash by quantity × price, and
  `trade_logs` has no fee column. `quant_core` has the other half: `Transaction.fees` and the ledger's
  cash = −(q·p + fees) / +(q·p − fees), with fees internal (part of the return, not a flow).
- `trade_win_rate` → `quant_core.analytics.trades.round_trip_pnls` uses (signed quantity, price) only. Only fts calls it.
- `SimulatedExecutionHandler` kept its own `_balances` (hardcoded `{"USD": 10000}`), a second copy of the Portfolio's
  cash; `get_account_balances` is never called.
- Construction sites: the runner (`PluginLoader` from `execution_handler: class_path` in `nets_task.yaml`), the sweep
  runner (by hand), notebook 03 (by hand) and the tests. `BacktestEngine` receives a built pipeline.
- `BacktestSpec` and `specs/backtests/**` are loaded only by `tests/unit/test_specs.py`.
- `specs/components/markets/btc_usdt_30m.yaml` said `market_id:`; `MarketSpec`'s field is `instrument_id`, so the key was
  ignored and the default (also BTC/USDT 30m) used. The same bug as the sweep's keys.
- `deployment_ids` hashes an allowlist of `TaskConfig` fields (`_LINE_FIELDS`), so a new `execution` field stays out
  of the IDs without a change (pitfall 9, M3 limit 4).
- IBKR Pro **Fixed**, US stocks: **USD 0.005 per share, minimum USD 1.00 per order, maximum 1% of trade value**; "in the
  event the calculated maximum per order is less than the minimum per order, the maximum per order will be assessed".
  Published examples: 100 sh @ 25 = 1.00; 1,000 sh @ 25 = 5.00; 1,000 sh @ 0.25 = 2.50; 10 sh @ 0.20 = 0.02. Fixed
  passes through regulatory fees only (SEC 0.0000206 × sale value, FINRA CAT 0.000003 × quantity).
- Crypto: the vendor is ccxt `binance`; ccxt's metadata gives spot taker = maker = 0.001 (regular tier).
  binance.com/en/fee/schedule refuses automated fetches, so that number is unconfirmed (known limit 7).

**Decisions**

| # | Decision |
|---|---|
| M4-D1 | `SimVenueSpec` (`trading_bot.execution.spec`, `extra="forbid"`, frozen): `kind: simulated` (required, so one component file fits tasks and specs), `delay_bars: int ≥ 1`, `fill_price` (default `NextBarOpen`, D5), `slippage`, `commission`. Only `fill_price` has a default (user). Each pluggable part is a pydantic model with a `kind` discriminator, so the YAML picks the class and its fields are validated: no `class_path`, no untyped params, no `.get`. |
| M4-D2 | `quant_core.fills`: `NextBarOpen` / `NextBarClose` (`price(bar)`), `FlatPriceSlip(fraction)` (`apply(side, price)`, moved from fts with the same maths), `PerShareCommission(per_share, min_per_order, max_fraction_of_value)` (IBKR fixed rule) and `FractionOfValueCommission(fraction)` (user, for crypto), both `commission(quantity, price)`. No fts types. |
| M4-D3 | `SimVenue` (`trading_bot.execution.sim_venue`) replaces `SimulatedExecutionHandler`: the `BaseExecutionHandler` methods, `on_tick` and a read-only `spec`. The `_balances` copy and `get_account_balances` (from the ABC too; nobody calls it) go, as do `ExecuteDelay`, `KBarExecuteDelay`, `slippage.py` and `abc.PriceSlip`. M5 writes the `Venue` interface against this surface. |
| M4-D4 | One key and one builder (second commit). `TaskConfig.venue: VenueSpec`, a union on `kind`: `SimVenueSpec` or `PluginVenueSpec(class_path, params)` (`extra="forbid"`; a `class_path` naming `SimVenue` is rejected). It replaces the first commit's `execution:` / `execution_handler:` pair and its exactly-one validator: one key can't be set twice. `trading_bot.execution.build.build_venue(spec)` (overloaded: a `SimVenueSpec` returns a `SimVenue`) makes either; the runner, the backtests and the sweep all call it. M5 adds `kind: ibkr` with typed fields. |
| M4-D5 | Commissions are costs, not cash flows (pitfall 8): `ExecutionResult.fees` → `Portfolio` takes them out of cash on both sides → `trade_logs.fees` / `Fill.fees` → `integrity.to_transactions` passes `fees`, so the ledger replay still ties out. The only flow stays the initial deposit. |
| M4-D6 | The run card keeps the settings (user): `runs.venue` = `handler.venue_record()`: the venue describes itself, so the runner, `BacktestEngine` and the sweep save the same thing. `SimVenue` gives its full `SimVenueSpec` dump; `BaseExecutionHandler` gives a plugin's `{kind: plugin, class_path}` from its class (never its `params`: a broker's would hold credentials), so every handler is recorded. `build_venue` refuses a plugin that is not a `BaseExecutionHandler`. The catalog turns it into a `fill_rule` label of all four rules (e.g. `next_bar_open +1 bar · slippage flat fraction=0.001 · commission fraction_of_value fraction=0.001`), and the Workbench Backtests page shows it as "Fill rule". No hash, and execution stays out of `deployment_id`. |
| M4-D7 | Win rate is net of fees (user): `round_trip_pnls` takes an optional fee per fill and charges each closed lot its pro-rata share of the entry and exit fees. |
| M4-D8 | `ExecutionRiskSpec` splits: the fill settings become `SimVenueSpec`; `initial_balance`, `quote_currency`, `position_size_pct` become `PortfolioSpec` under `portfolio:`. `SweepSpec` / `BacktestSpec` take both, `venue: SimVenueSpec` required, so a backtest can't be pointed at a broker. The sweep calls `build_venue(spec.venue)` and its run_id params include the venue dump (a minimal edit; R2 deletes the file). |
| M4-D9 | YAMLs: `next_bar_open`, `delay_bars: 1` and `fraction_of_value` 0.001 for BTC/USDT; slippage keeps each file's value (`flat` 0.001 in the venue component, 0.0 in `nets_task.yaml`). An IBKR `per_share` block (0.005 / 1.00 / 0.01) is the commented example for stocks. `market_id:` → `instrument_id:`. The component `specs/components/execution/default_paper_execution.yaml` becomes `specs/components/venue/simulated_binance_spot.yaml`: "paper" will mean IBKR's paper account (a real venue) after M5. |
| M4-D10 | A buy reserves its costs (review of #69). `BaseExecutionHandler.buy_cost(quantity, price)` is the cash a buy needs: the order's value by default, plus slippage and commission in `SimVenue`. The `RiskManager` (given the `venue`) checks it against available cash, and `ExecutionEngine` passes it to `Portfolio.add_open_order(reserve=...)`, so cash held for open buys includes it too. It is priced at the sizing price: a gap to the fill bar's open can still cost more. `BacktestEngine`'s own run_id includes the handler's `venue_record()`, as the sweep's does. |

**Modules**

| Where | Job |
|---|---|
| `quant_core.fills` | The fill-price, slippage and commission models (M4-D2) and their discriminated unions `FillPriceModel`, `SlippageModel`, `CommissionModel`. Fractions, `extra="forbid"`, no defaults. |
| `quant_core.analytics.trades` | `round_trip_pnls` accepts `(qty, price)` or `(qty, price, fee)` fills (M4-D7). |
| `trading_bot.execution.spec` | `SimVenueSpec`, `PluginVenueSpec`, `VenueSpec`. |
| `trading_bot.execution.sim_venue` | `SimVenue(spec)`: an order queued at tick n fills at tick n + `delay_bars`: `fill_price.price(bar)` → `slippage.apply` → `commission.commission` → `ExecutionResult(avg_price, fees, timestamp=bar time)`. |
| `trading_bot.execution.build` | `build_venue(spec)`: the only `SimVenue(` call; refuses a plugin that is not a `BaseExecutionHandler`. |
| `quant_core.models.ExecutionResult` | `fees ≥ 0` (0.0 for a venue that reports none). |
| `trading_bot.risk_management.portfolio` | Fees out of cash; cost basis stays the price. |
| `trading_bot.runs` | `trade_logs.fees`, `runs.venue` (JSON); `Fill.fees`, `RunHeader.venue` (a plain dict, so `runs` never imports `execution`); fees in the replay. Schema change: `trading_bot.runs.reset`. |
| `trading_bot.config`, `__main__` | `TaskConfig.venue`; the runner builds through `build_venue` and writes the card's `venue`. |
| `trading_bot.backtesting.engine` | Writes the card's `venue` from the pipeline's `SimVenue`. |
| `core.spec_models`, `backtesting.spec`, `nets.spec` | `PortfolioSpec`; `venue: SimVenueSpec`. |
| `nets.training.sweep_runner` | `run_model_backtest(..., venue=...)` builds through the builder; nothing else changes. |
| `trading_bot.core.catalog_repository`, `workbench.views.backtests` | `BacktestRunCatalogItem.fill_rule` from the card; the page draws it as "Fill rule". |

**Quant pitfalls.**
Handled:
1. Look-ahead from a close fill: the default fills at `open[t+1]`. `delay_bars ≥ 1` everywhere (the old spec allowed a
   same-bar fill at the close the signal was computed from).
2. Commissions are costs, not cash flows: they lower cash and equity; the only flow is the deposit (pitfall 8).
3. Saved fills replay with their fees, so the integrity check ties out to the Portfolio's cash.
4. Slippage is adverse on both sides (maths unchanged, now in `quant_core`).
5. Win rate is net of fees: a gross win eaten by commission is a loss.
6. IBKR's "max below min → max" rule (the $0.20 stock example).
7. Old and new fill rules can be told apart: the spec is on the run card (pitfall 9).
8. Two sweeps differing only in execution get different run_ids.
9. Fractions throughout (`fraction: 0.001`, `max_fraction_of_value: 0.01`); no `bps` / `pct` names.

Known limits:
1. No volume or liquidity model and no partial fills: an order fills in full on its due bar, and the commission is
   charged once per order. All three are in the backlog's "Future stuff".
2. `PerShareCommission` is IBKR fixed only: regulatory fees (SEC, CAT), tiered pricing and FX costs are left out.
3. `NextBarClose` stamps the fill with the bar's timestamp (its open time for ccxt / yfinance bars).
4. In a live paper loop, `NextBarClose` reads a bar that may still be forming; `NextBarOpen` doesn't.
5. After a data gap, "next bar" can be days later; the fill happens there without a warning.
6. The training target still starts at close t, not at the fill ("Must verify before R2", item 4).
7. The binance 0.1% is the regular-tier rate from ccxt's metadata, not read on binance.com.
8. A venue that reports no fees records 0.0, not NaN (Polymarket charges none today).
9. `kind: plugin` is untyped (`params` is a free dict) until M5 gives each broker its own kind; a plugin run's card has
   no fill rules (`fill_rule` is None), since a real venue reports its own fills.

**Tests.**
1. On one fixture backtest, `next_bar_close` and `next_bar_open` fill at `close[t+1]` and `open[t+1]`.
2. Sweep regression: two sweep YAMLs differing only in `slippage.fraction` reach `run_model_backtest` as different
   `SimVenueSpec`s and fill at different prices.
3. `PerShareCommission` matches IBKR's four published examples.
4. A backtest with commission ends with cash lower by the fees, passes the replay check, and its card holds the spec.
5. A round trip at +0.50 gross with 2.00 of fees is a loss.
6. A `kind: plugin` task loads its handler, and the card keeps its kind and class path, not its params.
7. A `BacktestSpec` with `kind: plugin` is rejected.

## M8 design: generic training in `trading_bot.modeling`

> Written 2026-11-29 against `5c27a2f` (M3 + R1). Order changed with the user: M8 before R2 (D2).

**In plain words.** Training a model used to mean going through `nets`, the torch plugin: the trainer list, the
ONNX base trainer, the scorer and the ONNX predictor all lived there. M8 gives the parts that don't need an ML
library one home, `trading_bot.modeling`. `nets` keeps the model families (torch, sklearn, XGBoost) and their
architectures. A new ONNX family is a trainer file with `@register_trainer(...)` plus one entry-point line in its
plugin's `pyproject.toml`; no generic code changes. Close-only and default-transform YAMLs train identical models
(same scores, weights, graph and metadata, checked against `main`; sklearn/XGB bytes identical). The `*_ohlcv` specs change on purpose (pitfall 7).

**What we found**
- **Prior art:** `trading_bot.core.training.BaseModelTrainer` (one abstract `train`) already existed; only nets used it.
- `trading_bot` imported nothing from `nets` or torch, but its `pyproject.toml` depended on `fts-plugin-nets` and
  `fts-plugin-argentina` (added in `8ce3c14` with no code reason): a packaging cycle, so installing core installed
  torch (1.1 GB).
- `trading_bot.core.transforms` imports sklearn, which `trading_bot` didn't declare.
- `BaseONNXModelTrainer.log_to_tensorboard` used torch's `SummaryWriter`. Only `NNTrainingConfig` has
  `tensorboard_log_dir`, so in practice only torch trainers reached it.
- The data prep (matrix → transform → windows → purged split) was copied three times (LR, XGB, the torch base),
  and the target `y[:, -1, 0]` three times.
- **The YAML feature pipeline was ignored.** `hparam_search` never passed `features.feature_pipeline`, and the
  orchestrator dropped it for CNN/RNN/LSTM (no `transform` parameter). The `*_ohlcv` specs trained on
  `LogReturnTransform()` over all five columns, so their target (column 0) was the **open** log return. The ONNX
  metadata always recorded the transform actually used, so live inference matched training.
- Found while fixing it: `hparam_search` built the sklearn/XGB config from the trial's parameters only, so those
  trainers never got the spec's `feature_cols` or `lookback_period`. The `*_ohlcv` LR/XGB searches trained on
  close only with a 20-bar lookback, whatever the YAML said (the orchestrator already passed both).
- Torch's ONNX export records each node's source location (`pkg.torch.onnx.stack_trace`, absolute path), so a
  torch model's bytes, and its model ID, depend on where the repo is checked out. Weights, graph and metadata don't.
- `XGBoostTrainer()` without a config raised `NameError` (`XGBoostConfig` wasn't imported). Every caller passed one.
- No YAML or test `class_path` pointed at `nets.training`; `nets.inference.inference.ONNXPredictor` was the only
  one that moves. `specs/**` name models by `model_type` only, and those names stay.
- No trainer calls `FeaturePipeline.fit`, and `to_dict()` saves only constructor parameters (handed to R2).

**Decisions**

| # | Decision |
|---|---|
| M8-D1 | M8 comes before R2 (user, 2026-11-28). R2 rewrites the search, the orchestrator and the sweep; M8 moves only generic training. |
| M8-D2 | Registry = decorator + entry point. `@register_trainer("lstm", config=LSTMConfig)` on each trainer; a plugin declares `[project.entry-points."fts.trainers"]`. The registry loads the group on the first unknown name. A name registered twice by different classes raises; an unknown name raises `ValueError` listing what's registered; a plugin that fails to import raises with its name. |
| M8-D3 | LinearRegression and XGBoost trainers stay in `nets`: `trading_bot.modeling` imports no ML library. |
| M8-D4 | `PredictionSignal`, `BaseOutputSelector` and `BaseRegressionOutputSelector` move; the concrete selectors stay in `nets` (their class_paths don't change). |
| M8-D5 | `orchestrator.py`, `hparam_search.py` and `sweep_runner.py` stay in `nets`; only their imports change (plus D6). |
| M8-D6 | Fix: the spec's features reach every trainer. `hparam_search` passes the `feature_pipeline`, and gives the sklearn/XGB config the spec's `feature_cols` and `lookback_period` (as the orchestrator does); CNN/RNN/LSTM accept `transform`. Without the second half the OHLCV pipeline would index a one-column matrix and raise. |
| M8-D7 | Fix: `XGBoostTrainer()` builds with its default config. |
| M8-D8 | `ONNXPredictor` moves too: the writer (base trainer) and the reader of the model-file metadata share one home. |
| M8-D9 | One opt-in data-prep helper, `BaseONNXModelTrainer._prepare_windows`, used by all three trainer bases. It rejects a pipeline whose output width differs from `feature_cols`. |
| M8-D10 | `trading_bot` no longer depends on the plugin packages; the workspace root lists them, so `uv sync` still installs everything. |
| M8-D11 | Handed to R2: (a) one trainer builder from `get_trainer_and_config`, each family owning its config, no signature sniffing; (b) fitting the feature pipeline (see "Must verify before R2" item 1). |

**Modules** (`apps/fts/src/trading_bot/modeling/`)

| Module | Holds | From |
|---|---|---|
| `base.py` | `BaseModelTrainer`, `BaseONNXModelTrainer` (`train` template that adds the ONNX metadata, `_prepare_windows`, a no-op `log_to_tensorboard` hook), `extract_validation_bars` | `core/training.py`, `nets/training/abc.py` |
| `config.py` | `BaseTrainerConfig` | `nets/models/schemas.py` |
| `metadata.py` | `ONNXModelMetadata` (custom-metadata round trip, lookahead guard) | `nets/models/schemas.py` |
| `signals.py` | `PredictionSignal`, `BaseOutputSelector`, `BaseRegressionOutputSelector` | `nets/enums.py`, `nets/output_selectors/abc.py` |
| `evaluation.py` | `MetricsCalculator`, `selector_summary`, `registry_metrics` (maths in `quant_core`, R1) | `nets/training/evaluator.py` |
| `registry.py` | `register_trainer`, `get_trainer_and_config`, `trainer_types` | `nets/training/registry.py` |
| `inference.py` | `ONNXPredictor` | `nets/inference/inference.py` |

Stays in `nets`: `BasePyTorchTrainer` (with the TensorBoard hparams override), `ValidationEvaluator` (torch loop),
`TimeSeriesDataset`, the five trainers, the architectures and their configs (`NNTrainingConfig`, `CNNConfig`,
`RNNConfig`, `LSTMConfig`, `XGBoostConfig`), the concrete selectors, `NetsStrategy`, `ConfidenceSizer`, the
search/sweep code and `spec.py`. No re-export shims.

**Quant pitfalls.**
Handled:
1. The fitted state travels with the export. Transforms are stateless today; the fitted scaling lives inside the
   ONNX graph (torch mean/std from the training windows, sklearn `StandardScaler` fitted on training rows). The
   pipeline's configuration goes into the `feature_pipeline` metadata, which `ONNXPredictor` rebuilds.
2. The split is the same purged, embargoed, chronological `DatasetBuilder` function; the helper doesn't change it.
3. The lookahead guard's `train_end_date` uses the same arithmetic as before.
4. A pipeline whose output width differs from `feature_cols` raises, so it can't mis-size a torch model or move
   the target column.
5. One family can't silently replace another's name in the registry.
6. Undefined scores stay NaN (the R1 scorer moves unchanged).
7. With D6 the `*_ohlcv` models predict the **close** log return (column 0 of the YAML pipeline), not the open,
   and the LR/XGB ones see all five columns over the spec's lookback. Old `*_ohlcv` registry rows aren't
   comparable (disposable, D15).

Known limits:
1. `_get_training_metadata` and `extract_validation_bars` assume transformed rows = bars − 1. True for today's
   pipelines; a pure-ratio pipeline would make the guard one bar too strict (the safe direction).
2. No trainer calls `FeaturePipeline.fit`, and fitted state isn't serialised, so only stateless transforms work (R2).
3. The orchestrator and `hparam_search` still sniff trainer signatures and build an `NNTrainingConfig` for every family (R2).
4. An install of `fts` alone can't run a nets YAML (`PluginLoader` raises ImportError): install the plugin or sync the workspace.
5. A plugin's entry point registers only after `uv sync`.
6. `ONNXPredictor`'s class_path changed, so the `strategy_line_id` of every nets task changed once (M3 hashes it).
7. A torch model's ONNX bytes depend on the checkout path (torch's stack-trace annotations), so the same code
   trained in two checkouts gives two model IDs. Harmless for deployment IDs (a model file is hashed once it
   exists), but "same code, same ID" holds only per checkout for torch.
8. `hparam_search` drops search-space keys its configs don't define (e.g. `min_child_weight` in the XGBoost
   specs) without a warning (R2's spec validation).

**Tests.** The moves add no tests; existing tests only change import paths. The fixes add two: `XGBoostTrainer()`
builds with its default config, and a search (LSTM and LinearRegression) over a spec with the OHLCV
`feature_pipeline` and a 10-bar lookback registers a model whose ONNX metadata records both. Both fail on `main`. The guards add `tests/unit/test_spec_components.py`: every `class_path` in
`specs/` and `nets_task.yaml` loads, and every `model_type` is registered.

## Search config (R2, sketch)

```yaml
split:
  window: expanding          # expanding | rolling
  train_length: null         # rolling only, in bars
  step: "1M"                 # walk-forward step = live retrain cadence
  gap_bars: null             # null → horizon; rejected if < horizon
  min_train: null            # bars; folds below it are skipped and reported
  holdout_bars: 250          # locked final period, scored once
  max_folds: null
search:
  sampler: tpe               # tpe | random | grid
  space: {...}
  objective: rank_ic         # rank_ic | val_loss
  aggregate: mean            # mean | median | ir
  timeout: "10m"
  pruner: median
acceptance:
  rule: ic_above
  threshold: 0.0
```

## A1 design: analyser what-if

> Written 2026-11-29 against `3223fc3` (M4).

**In plain words.** A YAML lists tickers and weights, a rebalance rule, a window, the starting cash and the broker's
costs. `quant_core.rebalance.simulate` deposits the cash, buys whole shares at the close, books dividends, follows splits
and rebalances on schedule, and writes it all as ordinary ledger lines. The existing `ledger.replay` and the
`client-review` figures do the rest, so a what-if and a real ledger are valued and charted by the same code.

**What we found**
- `quant_core.rebalance` (from the first quant_core commit, after the old analyser v2 plan) had no users: neither fts's
  `RiskManager` nor its own `Portfolio` uses it. It asked a priced `Portfolio` + `FXContext` (so a simulation would have
  built one per session), kept hidden state (`update_state`), and `DeviationRebalanceStrategy` looped over held
  positions only, so a target not yet held never triggered.
- `ledger.holdings` applied splits with its own loop, a second home beside `analytics.split_factor` (the same dates).
  Nothing turned a share count and the cached dividends into cash; fts ignores dividends (backlog).
- The cache holds daily closes only, so there is no open to fill at.

**Decisions** (user, 2026-11-29)

| # | Decision |
|---|---|
| A1-D1 | Fill at the rebalance day's raw close, then `FlatPriceSlip.apply` and `commission.commission` (fts's order: commission on the slipped price). |
| A1-D2 | One currency per what-if: every target trades in `currency`, the base. The ledger has no FX line. |
| A1-D3 | A YAML spec, `WhatIfSpec(RebalancePlan)` (`extra="forbid"`), reusing the fills `kind:` blocks. |
| A1-D4 | A Workbench What-if page over `review.prepare_what_if`. |
| A1-D5 | Whole shares, rounded down; the rest stays in cash. Buys are scaled to the cash after sells, costs included (a commission minimum can still tip it: then one share at a time off the largest order). |
| A1-D6 | Rules: `calendar` (`every: month \| quarter \| year`, the first session of each period) and `threshold` (`max_deviation`, checked at each close; an unheld target is weight 0, NaN counts as a deviation). |
| A1-D7 | Dividends: cash on the ex-date, shares at the previous close × amount × (1 − `withholding`). The same `withholding` nets the benchmark's dividends. |
| A1-D8 | `quant_core.rebalance` is rewritten in place: frozen pydantic rules with `due(day, last, weights, targets)`, `RebalancePlan`, `simulate`. The ABC, `update_state` and the `Portfolio` dependency go. |
| A1-D9 | One home for corporate actions on share counts, next to `adjust`: `analytics.split_ratios(index, actions)` (from `split_factor`) and `analytics.dividends_per_share(index, actions, withholding)`. `ledger.holdings` uses the first; fts's split- and dividend-adjusted backtest can use both later. `ledger.cash_change(t)` is the one cash rule for `cash()` and `simulate`. |

**Modules**

| Where | Job |
|---|---|
| `quant_core.analytics.corporate_actions` | `split_ratios`, `dividends_per_share` |
| `quant_core.ledger` | `holdings` on `split_ratios`; `cash_change` |
| `quant_core.rebalance` | `CalendarRebalance`, `ThresholdRebalance`, `RebalanceRule`, `RebalancePlan`, `simulate` → `Simulation` (lines, start, rebalance days, postponed, commission, slippage cost, final holdings) |
| `portfolio_analyser.review` | `WhatIfSpec`, `load_what_if`, `prepare_what_if` → `WhatIf`; shares `_fetch_history` and `_benchmark_and_risk_free` with `prepare_review` |
| `portfolio_analyser.main` | `what-if --spec [--db-url]` |
| `portfolio_analyser.visualization.plot_factory` | `what_if_heading`; `write_report(heading=)` |
| `workbench.views.what_if` | the page |

**Quant pitfalls.**
Handled:
1. Costs are not flows: commission and slippage stay inside cash, and the only flow is the opening deposit.
2. Splits: raw close × split-adjusted share count, through the same dates as `adjust(SPLIT)` (an agreement test on the
   NVDA fixture).
3. Dividends are booked, because the benchmark is total return. Leaving them out would understate the mix by the yield.
4. A missing close is never filled for a trade: the rebalance waits for a fully priced session (counted). Valuation uses
   the ledger's staleness limit and drop rule.
5. Cash never goes negative: sells first, and buys sized with slippage and the commission minimum.
6. A target not held, or unpriced, triggers the drift rule (the old bug).
7. A ticker listed after `start`: the start moves to the first session on which all trade (a warning), never a
   backfill.
8. The report says "Hypothetical backtest" in its heading.

Known limits (documented, not fixed):
1. The threshold rule decides and trades on the same close, which is slightly optimistic (a decision lag is a
   possible later field).
2. Dividends are credited on the ex-date, not the pay date (vendors rarely give it).
3. Idle cash earns 0, and there is no minimum trade size (a tight threshold pays the commission minimum often).
4. One currency only. The ticker's currency is the user's claim, and the per-share commission is in the quote
   currency (use `fraction_of_value` for ARS).
5. Flat slippage regardless of size (as in M4).

**Tests.** The rules (calendar once per period; threshold on an unheld target and a NaN), whole shares and cash
remainder, buys under a commission minimum, cost drag = booked costs, the replay ties out to the simulation (holdings,
cash, last value, deposit-only flows), postponement, a late listing, dividends net of withholding, value continuity
across a split, `split_ratios` vs `adjust(SPLIT)`, the CLI report and the Workbench page.

## M5 design: `quant_broker`

> Written 2026-11-30 against `ce39d13` (A1). `ib_async` 2.1.0 (PyPI, 2025-12-08) API read from the installed
> package: `IB.connect(host, port, clientId, timeout, readonly, account)`, `positions`, `accountValues`,
> `placeOrder` → `Trade`, `cancelOrder`, `trades`, `fills` (each with `execution` and `commissionReport`),
> `Order.orderRef`/`tif`/`lmtPrice`, `OrderStatus.DoneStates = {Filled, Cancelled, ApiCancelled, Inactive}`.

**In plain words.** One new package, `quant_broker`, is the only code that talks to a broker. It offers three
small interfaces, and a source implements the ones it can:

- **`AccountReader`**: "what do I hold right now?" (positions + cash). It can't trade.
- **`LedgerReader`**: "what happened, and when?" (deposits, trades, dividends: `Transaction`s).
- **`Venue`**: "send this order and tell me how it went." fts trades this way.

A YAML file is an `AccountReader` and a `LedgerReader`. IBKR (through `ib_async`) is an `AccountReader` and a
`Venue` (paper accounts only). Later brokers (Schwab, IOL, IBKR Flex for history) plug into the same interfaces:
nothing outside their own folder knows them. The fake IBKR, IOL and Inviu connectors are deleted.

How an order is priced is one shared rule in `quant_core.orders`: a **market** order, or an **auction limit**
order (fill at the open or close, but never worse than the last close ± a `collar`; no fill if the price gaps past
it). Entries and exits each state their own style (e.g. limit entries, market exits, so an exit always gets out on a
gap down). The simulator and every broker use the same rule, and every venue YAML states it, so a backtest misses the
same trades that live trading would.

The analyser reads two files, each with a `kind:`: an **account** (`kind: yaml` with positions and cash, or
`kind: ibkr` with connection settings) and a **ledger** (`kind: yaml` with transactions). `--broker`/`--file` are
gone. Real client files go in a git-ignored `private/` folder; working examples are committed.

`client-review` can take the holdings live from a broker and the history from a YAML ledger
(`--account examples/ibkr_paper_account.yaml --ledger private/x_ledger.yaml`). The existing reconcile then checks that the ledger adds
up to what the broker holds, so a missing or mistyped trade stops the report.

**What we found**
- `quant_data.providers.brokers`: `BrokerConnector.get_portfolio() -> Portfolio`; `IBKRConnector`, `IOLConnector`,
  `InviuConnector` return hard-coded holdings; `LocalYamlConnector` is real. Users: the analyser CLI
  (`_connector`), `review.load_portfolio` (which the Workbench Portfolio page calls) and one analyser test.
- fts's order side is `trading_bot.execution.abc.BaseExecutionHandler`: `execute_order`, `cancel_order`,
  `get_order_status` (abstract), plus `market_name`, `is_simulated`, `fill`, `buy_cost` and `venue_record`. The
  last one is run-card knowledge (fts), so it can't move into a shared package.
- `OrderRequest`, `ExecutionResult`, `OrderSide`, `OrderStatus` and `OrderType` already live in `quant_core`, but
  `trading_bot.core.enums` re-declares the three enums. They compare equal by value, so nothing breaks today, but
  `Venue` needs one copy of each.
- fts's `RiskManager` sends a LIMIT order (the `quant_core` default) at the sizer's price, the last close, with
  **fractional shares**. `SimVenue` ignores the type and the price, and fills the full quantity at its `fill` price
  point, whatever the gap.
- The Portfolio books only `FILLED` (`update_order_status`), and `record_fill` keeps one fill row per
  `(run_id, order_id)`. An order cancelled after a partial fill would lose its shares without a word.
- IBKR sends the commission in a separate message that can arrive after the fill.
- `client-review` needs `portfolio.transactions`; `build_snapshot` already reconciles a ledger against the snapshot
  (`reconcile_snapshot` → `QuantityBreakError`), today both typed by hand in one file.
- `ib_async` 2.1.0 requires `tzdata<2026`. The lock has 2026.4, but only pandas on Windows uses tzdata.

**Decisions**

| # | Decision |
|---|---|
| M5-D1 | `quant_broker` (new workspace package; imports `quant_core` only, plus `pyyaml`, and `ib_async` in `quant_broker.ibkr`). |
| M5-D2 | Three interfaces (`quant_broker.interfaces`), each one question: `AccountReader.get_account() -> Account` (positions, cash, base currency, as-of time), `LedgerReader.get_ledger() -> Ledger` (base currency, transactions), `Venue` (orders). `Account` and `Ledger` are small `quant_core` models (`extra="forbid"`); `Portfolio` stays the analyser's combined view. |
| M5-D3 | `Venue` = today's `BaseExecutionHandler` minus `venue_record`: `execute_order`, `cancel_order`, `get_order_status` (abstract), `market_name`, `is_simulated` (default False), `is_paper` (default False), `fill` (default None), `buy_cost`. `BaseExecutionHandler` is deleted; `SimVenue` and `PolymarketHandler` subclass `Venue`. `on_tick` stays `SimVenue`'s own (it takes an fts type). |
| M5-D4 | **`BrokerVenue(Venue)`** (`quant_broker.broker_venue`) holds everything that is not broker-specific, once: round down to whole shares (below 1 share → `REJECTED`, no call), refuse a SELL larger than the broker's position (no accidental shorts), the limit price from `quant_core.orders`, our own order id (`fts-<uuid8>`, known before sending), refuse at connect an order style the broker doesn't support. A broker implements only translation: `_held(instrument)`, `_submit(id, side, quantity, style, limit)`, `_result(id)`, `_cancel(id)`, `is_paper`, `supports(style, fill)`. |
| M5-D5 | **Order styles in `quant_core.orders`**, next to `fills`: `MarketOrder` (`kind: market`) and `LimitOrder` (`kind: limit`, `collar` > 0, a fraction). Each style answers one question, `fills(side, reference, price) -> bool` ("would this order fill if the auction prints `price`?"): market always, a limit when `price` is inside reference × (1 ± collar). `LimitOrder.limit_price(side, reference)` gives the broker its limit. The reference is `OrderRequest.price` (the sizer's price, the last close). A later style (stop, volume cap) is one more class with the same method; the simulator, the brokers and the tradeable IC (R3) only call `fills`. |
| M5-D6 | **Every venue states `order: {entry: <style>, exit: <style>}`**, the simulator too, with no default (like its costs). An order is an entry or an exit: `OrderRequest.purpose` (`ENTRY`/`EXIT`, `quant_core`), set by the `RiskManager`, which already builds exits separately (its flat/exit path). `SimVenue`: at the fill bar it takes the `fill` price, applies the slippage, and fills only if the purpose's style `fills` at the slipped price; otherwise the order is `CANCELLED` (0 filled), like an unfilled auction order. The YAMLs (`nets_task.yaml`, `simulated_binance_spot.yaml`, the notebooks' specs) get `{entry: {kind: market}, exit: {kind: market}}` so today's results don't move; a limit is a deliberate change. |
| M5-D7 | `trading_bot.execution.build.venue_record(spec)` builds the run card from the spec, not the venue: simulated = the full spec; plugin = kind + class path; a broker = kind, fill, order and commission, never its connection (host, port, client id, account, token names). The runner and `BacktestEngine` call it. |
| M5-D8 | `trading_bot.core.enums` re-exports `OrderSide`, `OrderStatus` and `OrderType` from `quant_core.enums` (its copies go). The other duplicated enums are out of scope. |
| M5-D9 | **Sources are specs, one per kind, in `quant_broker`** (`extra="forbid"`, a `kind` literal), the same pattern as fts's `venue:`. `AccountSpec` = `YamlAccount(kind: yaml, base_currency, positions, cash_balances)` \| `IBKRConnection(kind: ibkr, host=127.0.0.1, port=7497, client_id, account=None)` → `build_account_reader(spec)`. `LedgerSpec` = `YamlLedger(kind: yaml, base_currency, benchmark=None, transactions)` → `build_ledger_reader(spec)`. A secret is never a field: a broker that needs one (e.g. a token) names the env var that holds it, and its PR adds the `.env.example` line. M5 needs no secret (the IBKR API trusts the TWS login), so no `.env` file. A new source adds a spec class and one union entry. |
| M5-D10 | **`kind: ibkr` in fts's `venue:`**: `IBKRVenueSpec` = `IBKRConnection` fields + `fill` (offset 1, open or close) + `order` + `commission` (an estimate used only by `buy_cost`; the real fee comes from IBKR) + `currency` (one per venue). `build_venue` connects and returns an `IBKRVenue`, so a bad port fails before the run row is written. Adding Schwab later = its spec class in `quant_broker` + one entry in fts's `VenueSpec` union + one `build_venue` branch. |
| M5-D11 | **IBKR translation** (`quant_broker.ibkr`): `fill: open` → `tif=OPG` (market-on-open, or limit-on-open with `lmtPrice`); `fill: close` → `MOC` / `LOC`. Both trade in the exchange auction, which prints the official open/close that daily vendor bars record. The id goes in `Order.orderRef`; lookups go by `orderRef` across `ib.trades()`, so the id is known even if a send times out. `get_order_status` first lets `ib_async` process waiting messages (`ib.sleep(0)`). |
| M5-D12 | **Status mapping** (one pure function per broker, `result_of(trade)`): still working, even partly filled → `OPEN`. Final with fills → `FILLED` for the **filled quantity** (fills are the truth, D19), avg price weighted over the fills, fees = sum of commission reports, timestamp = the last fill's execution time (UTC), but only once every fill has its commission report (otherwise `OPEN`, retried next tick). Final with no fills: `Cancelled`/`ApiCancelled` → `CANCELLED`, `Inactive` → `REJECTED`. A commission in a currency other than `currency` raises (loud every tick, never booked wrong). Unknown id → `KeyError` (as `SimVenue`). Booking each piece of a partial fill is the next PR (M5b). |
| M5-D13 | **Paper only for now, for any broker**: the fts runner refuses a venue that is neither simulated nor `is_paper`. IBKR's `is_paper`: the account id starts with `D` (paper ids are `DU…`; checked in the smoke test). Existing guards still apply: no `HistoricalReplayLoop`, no dirty tree; backtests and sweeps accept only the simulator (M4). |
| M5-D14 | **`IBKRAccountReader`** connects with `readonly=True` (IBKR refuses orders on that connection). Positions: `secType == "STK"` and long only (ETFs are `STK` at IBKR); anything else stops with an error listing the holdings (options' `avgCost` includes the multiplier, bonds are quoted in % of par). `cost_basis = avgCost` (per share, commissions included), `current_price = None` (the analyser prices from its cache at the as-of close, as for YAML). Cash: the `CashBalance` rows per currency, skipping IBKR's `BASE` total; `available = total`. A currency outside `quant_core.Currency` fails validation. |
| M5-D15 | **YAML sources** (`quant_broker.yaml_file`, from the old `LocalYamlConnector`): `YamlAccountReader` and `YamlLedgerReader`, two files with a `kind: yaml` line. The demo is split: `examples/demo_account.yaml` (positions, cash) and `examples/demo_ledger.yaml` (base currency, benchmark, transactions). `apps/portfolio_analyser/portfolio.yaml` is deleted. New `examples/ibkr_paper_account.yaml` (`kind: ibkr`, port 7497, `client_id: 2`, no account id). |
| M5-D16 | **Analyser**: `--broker` and `--file` are deleted (no back-compat). `analyze --account <file>`; `client-review --account <file> --ledger <file>` (both required). `review.combine(account, ledger)` builds the `Portfolio`: positions and cash from the account, transactions from the ledger. The report's base currency is the ledger's (the account's for `analyze`); the benchmark is `--benchmark`, else the ledger's `benchmark:`, else SPY. The existing `reconcile_snapshot` checks the ledger against the account: a quantity break stops the report, a cash break warns. The Workbench Portfolio page takes an account file and a ledger file (so it can read IBKR too, with no new code: it still calls `review` only). |
| M5-D18 | **`private/` at the workspace root is git-ignored**, for real client accounts and ledgers and any spec with an account id. The examples stay committed in `examples/`. The `.db` files stay where they are: they are already ignored (`*.db`), disposable or regenerated, and their one default lives in `quant_data.db.cache` / fts's settings. |
| M5-D17 | Tests use a **fake `IB`** (a small object with the methods above), passed in place of a connection. One opt-in test, `@pytest.mark.ibkr`, runs only when `IBKR_PAPER_PORT` is set: it reads the paper account, places one 1-share limit-on-open order far from the price and cancels it. |

**Modules**

| Where | Job |
|---|---|
| `quant_core.orders` | `MarketOrder`, `LimitOrder` (`fills`, `limit_price`), `OrderStyle` union, `OrderPolicy` (entry, exit) |
| `quant_core.models` / `enums` | `OrderRequest.purpose`, `OrderPurpose` |
| `quant_core.models` | `Account`, `Ledger` |
| `quant_broker.interfaces` | `AccountReader`, `LedgerReader`, `Venue` |
| `quant_broker.broker_venue` | `BrokerVenue` (the shared order checks) |
| `quant_broker.yaml_file` | `YamlAccountReader`, `YamlLedgerReader` |
| `quant_broker.build` | `AccountSpec`, `LedgerSpec`, `build_account_reader`, `build_ledger_reader` |
| `quant_broker.ibkr.connection` | `IBKRConnection`, `connect(conn, readonly)` → `IB` |
| `quant_broker.ibkr.reader` | `IBKRAccountReader` |
| `quant_broker.ibkr.venue` | `IBKRVenueSpec` fields, `IBKRVenue(BrokerVenue)`, `result_of` |
| `quant_data.providers.brokers` | deleted, with its test |
| `trading_bot.execution` | `abc.py` deleted; `spec.py`: `order:` on `SimVenueSpec`, `IBKRVenueSpec` in the union; `build.py`: the `ibkr` branch and `venue_record(spec)`; `sim_venue.py`: the limit rule |
| `portfolio_analyser.main` / `review` | `--account`, `--ledger`, `combine`; `--broker`/`--file` deleted |
| `workbench.views.portfolio` | account + ledger file inputs |

**Is anything IBKR-only outside `quant_broker.ibkr`?** No. Whole shares, the no-short check, the limit price, our
order id, paper-only and the run card are shared (`BrokerVenue`, `quant_core.orders`, fts). The words `ibkr`/`IBKR`
appear outside that folder only as the `kind` value in the two spec unions, in the docs and the YAML examples (text
test). Two things may differ for the next broker and are already general: a secret (an env var name in its spec) and
no paper account (Schwab's API may have none; unverified): the paper-only rule then blocks it until we decide to
trade live.

**Does each call do what we intend?**

| Call | Intended | Verified |
|---|---|---|
| `IB.connect(..., readonly=True)` | the analyser can never place an order | parameter exists in 2.1.0 ✅; IBKR rejects orders on a read-only API session (smoke test) |
| `IB.positions(account)` | holdings, per-share average cost | returns `Position(account, contract, position, avgCost)` ✅; `avgCost` × multiplier for options → refused (D14) |
| `IB.accountValues(account)`, tag `CashBalance` | cash per currency | one row per currency plus a `BASE` total → skip `BASE` |
| `Order(tif="OPG")`, `orderType="MOC"`/`"LOC"` | the open/close auction, as the backtest fill | IBKR order types; on-open orders must arrive before 09:28 ET. **Smoke test checks** that an on-close order sent after the close is accepted for the next session |
| `Trade.fills[i].commissionReport` | fees per fill | can arrive after the fill: wait for every `execId` (D12) |
| `Order.orderRef` | our own id | field exists ✅; kept by TWS across reconnects |
| `reconcile_snapshot(portfolio, ...)` | ledger vs live holdings | already replays `transactions` with splits from the cache and compares with `positions` ✅; works unchanged on the combined `Portfolio` |
| `ExecutionResult(status=fts OrderStatus.FILLED)` | one enum | the two enums compare equal by value today; D8 makes them the same object |

**Quant pitfalls.**
Handled:
1. **Fill realism:** live orders trade in the same auction the backtest assumes (on-open/on-close), so the T1 target
   check (`fill` vs the model's target) still holds live. A plain market order sent at the close would fill after
   hours or at the first trade, not at the official open.
2. **Limit orders that "touch":** a plain day limit can't be backtested honestly (a touch isn't a fill, and
   which of high and low came first is unknown). The auction limit is decided by one known price, so the simulator
   replays it exactly.
3. **Adverse selection of limits:** limit orders miss the big gap moves. The simulator uses the same rule, so the
   backtest misses them too instead of looking better than live. A missed order comes back `CANCELLED` with 0 shares:
   the order row says so, the held cash is released, and the `RiskManager` sizes the next order from the Portfolio's
   positions, so it knows it is still flat (or still holds) and re-signals on the next bar, as live would.
4. **Stuck in a falling position:** exits have their own style, so an exit can be a market order that always gets
   out on a gap down, while entries keep the limit's protection.
5. **Fees:** real commissions from the broker, costs (not flows), never read before they arrive.
6. **Partial fills:** a cancelled order's filled shares are booked, not dropped (D12); each piece is M5b.
7. **Fractional shares:** rounded down explicitly; the booked quantity is what traded.
8. **Accidental shorts and backtests sending live orders:** refused (D4, D13).
9. **Valuation:** the reader never takes the broker's live mark; the analyser values everything at one as-of close.
10. **Wrong assets valued as shares:** options, futures, bonds and shorts stop the report (D14).
11. **A hand ledger that disagrees with the broker:** with `--ledger`, the replay must match the broker's holdings
    (a quantity break stops the report), so a forgotten trade can't produce a wrong performance figure.
12. **Time:** fills stamped at the execution time in UTC, not when we polled.
13. **Credentials and identity:** no secret in a spec, and the run card never keeps the connection or account id.

Known limits (documented, not fixed):
1. Paper fills are optimistic (no real queue or impact), as in the plan's limit 1.
2. Daily bars only: on-open/on-close is wrong for intraday bars. M7 adds the runner check that refuses a broker
   venue on non-daily bars.
3. A limit order that doesn't fill means no trade on that bar; the model's IC is still scored on every bar, so the
   strategy captures less than the IC suggests. The run's cancelled orders show how often; R3 adds a tradeable IC.
4. No reconnect: if TWS restarts or drops mid-run, calls fail and the engine logs them as failed orders (M6, M7).
5. fts's Portfolio and the broker are not compared until M6, and a restarted bot starts flat (D19).
6. `buy_cost` uses the close and the commission estimate; an opening gap inside the collar can cost more.
7. One currency per venue. IBKR symbols with a space (`BRK B`) won't match the vendor's (`BRK-B`): use a YAML.
8. No broker history yet (IBKR's API keeps days, not years): `--ledger` is a YAML file, one source per review.

**As built (2026-11-30).** IBKR's base currency is read from the `NetLiquidation` row's currency (to confirm in
the paper smoke test, with the `DU` paper-id rule and on-close orders sent after the close). Limits are rounded to
the cent inside the collar (a buy down, a sell up); sub-dollar stocks are not handled. Click 8.5 counts an explicit
`default=None` as a value, so a required option must not set one (`--ledger` on `client-review`).

**Tests.** `fills` for each style, both sides, and `limit_price`; entry vs exit style picked by `purpose`; `SimVenue` with a limit (gap past the collar → cancelled, inside →
filled at the slipped price) and with `market` (unchanged results); the `BrokerVenue` checks on a fake broker
(rounding, 1-share minimum, no short, unsupported style refused); IBKR `result_of` (working, partial then cancelled,
filled waiting for commission, inactive) and order translation (OPG / MOC / LOC, `lmtPrice`); the reader
(positions, cash, `BASE`, non-stock refusal); `venue_record` leaves out the connection; paper-only refusal in the
runner; `review.combine` (a quantity break stops it); the CLI and the Workbench page on the committed demo account + ledger
(the documented commands), and every file in `examples/` loads as its spec; the opt-in paper smoke test.

**Guards** (as in "Guards per PR"): `quant_broker` joins `root_packages` and the "shared packages never import an
app" contract; `quant_broker` imports no workspace package but `quant_core`; `quant_core`/`quant_data`/`quant_ui`
never import `quant_broker`; `ib_async` only in `quant_broker.ibkr` (every other root package and `quant_broker`'s
other modules); `portfolio_analyser` never imports `quant_broker.interfaces.Venue`'s implementations
(`quant_broker.broker_venue`, `quant_broker.ibkr.venue`). As built: the last rule covers the analyser only, indirect
imports included. The Workbench reaches fts's catalog, which reaches fts's `venue:` spec and so the IBKR venue spec;
it still imports neither itself. Text tests: no `BrokerConnector`, `IBKRConnector`,
`IOLConnector`, `InviuConnector`, `LocalYamlConnector`, `BaseExecutionHandler`, `providers.brokers`, `--broker` or
`--file` in code or user docs; no `ibkr`/`ib_async` in `trading_bot` or `portfolio_analyser` except the spec unions; every venue YAML has an
`order:` block (the existing spec test).

**Docs in this PR.** Analyser `HOW_TO_USE.md` and `README.md` (`--account`, `--ledger`, the examples, `private/`,
TWS/Gateway must be running with the API enabled), root `.gitignore` (`private/`), root `README.md` (`quant_broker`; `quant_data` loses the
brokers), `packages/quant_broker/README.md` (the three interfaces and how to add a broker), the Workbench caption,
fts `QUANT_CLASS_OVERVIEW.md`, `nets_task.yaml` (`order:` and a commented `kind: ibkr` example), notebook 03's venue
text, this plan's M5 rows, `BACKLOG.md`.

## Does each call do what we intend?

| Call | Intended | Verified |
|---|---|---|
| `ledger.reconcile(holdings_at, cash_at, portfolio)` | live vs IBKR check, quantity break = stop | `Breaks.ok` is false only on a quantity break; a cash break is a warning ✅ |
| `hac_ols(y, X, lags)` | Newey-West SE for the IC | takes explicit `lags`; Bartlett, n/(n−k), matches statsmodels ✅. The rank IC is the slope of standardized target ranks on standardized prediction ranks, so its HAC SE is that slope's SE |
| `newey_west_lags(n)` | lag count | gives `floor(4(n/100)^(2/9))`, i.e. 4 lags at n = 250: **too few when horizon > 5**, so use `max(newey_west_lags(n), horizon − 1)` |
| `SimulatedExecutionHandler(execution_price_source=...)` | next-bar open | was a string flag, default `"close"`, never set by any spec or YAML: M4 replaced it with `SimVenue` + `SimVenueSpec.fill_price` (default `NextBarOpen`) |
| `SweepSpec.execution` → `run_model_backtest` | apply the YAML delay and slippage | keys `execution_delay_k`/`slippage_pct` vs read keys `execution_delay_bars`/`slippage_bps`: **were ignored**, defaults k=1, 5 bp used. M4: the sweep builds its venue from `venue:` (`SimVenueSpec`, regression test) |
| `optuna.samplers.GridSampler` | a sweep as a search | tries every combination of the given lists ✅ |
| `optuna.create_study(load_if_exists=True)` | resume a study | joins old trials of a changed spec under the same name: study name must include the spec hash |
| `quant_core.rebalance` | A1 what-if | had no users and depended on a priced `Portfolio`/`FXContext`; its drift rule skipped unheld targets. A1 rewrote it as pydantic rules + `simulate` (A1-D8) |
| `ledger.holdings` splits | one home for corporate actions | had its own split loop (`_action_day`), the same dates as `analytics.split_factor`; A1 moved it onto `analytics.split_ratios` |

## Quant pitfalls

**Handled**
1. Selection bias: trials are chosen on walk-forward folds; the holdout is never seen by the search and is scored once.
2. Leakage across the train/test boundary: `gap_bars ≥ horizon` is enforced.
3. Overlapping targets make IC look more significant than it is: Newey-West SE with lags ≥ horizon − 1.
4. Pruned trials have fewer folds: the default aggregate (mean) doesn't depend on n; t-stat and lower-bound scores aren't offered as objectives.
5. IC IR blows up when std is tiny: it's shown, and only used as the objective if chosen explicitly.
6. Undefined IC (constant predictions) is NaN, not 0.0.
7. Win rate: closed round trips only, from `quant_core`, NaN with no trades.
8. Commissions are costs, not cash flows (otherwise returns would look better).
9. Fill rule changes (close → open) make old runs incomparable. The deployment ID leaves execution out on purpose, so that a backtest and a live run of one version share it (M3 design). M4 records the fill rule on the run instead.
10. Short holdouts: `holdout_bars` is in bars, and the holdout IC is always shown with its SE and n.
11. Retrains split the live record: deployments are grouped into strategy lines.
12. Live reconcile false alarms: instruments with open orders are skipped. Splits overnight still stop the bot (safe), and corporate actions are fetched before reconciling.

**Known limits (documented, not fixed)**
1. IBKR paper fills are optimistic (no real liquidity).
2. One deployment per account, one instrument per model.
3. `PerShareCommission` is IBKR fixed pricing only; tiered pricing, exchange fees and FX costs are left out.
4. 500 daily bars (`dev.db`, per the UI plan) give few folds after a 250-bar holdout; early folds may be skipped by `min_train`.

## Must verify before R2

1. **`FeaturePipeline` is fitted on the training fold only** (`trading_bot/core/transforms.py`, `fit` at line 145). If a scaler sees test data, every walk-forward score leaks. **No trainer ever calls `FeaturePipeline.fit`** (found in M8): today's transforms are stateless, and `to_dict()` saves only constructor parameters, so a stateful transform (e.g. a z-score) would never be fitted and its fitted state wouldn't travel with the ONNX export. R2 fits the pipeline on each training fold only and stores the fitted state in the model metadata.
2. The ONNX export carries the fitted pipeline (`predictor.pipeline` in `sweep_runner.py`), so live inference uses training-fold statistics. (M8: it carries the pipeline's configuration; the fitted scaling lives inside the ONNX graph.)
3. IBKR fixed per-share pricing numbers, from IBKR's site. Read 2026-11-28 for M4: USD 0.005/share, min 1.00, max 1% of value ([M4 design](#m4-design-configurable-fills)).
4. **The target matches the fill rule.** With `NextBarOpen` and delay k, a signal at bar t's close fills at bar t+k's open, so the target the model learns (and the IC that scores it) should start there, not at close t. Otherwise the search rewards a return the strategy can't capture. Raised before in `docs/fts/presentation.md` §17 ("Target Realism"). Owned by T1: [targets-and-positions.md](targets-and-positions.md).

## Verification

- The three test runs from `AGENTS.md` after each PR.
- M1: a backtest's equity, trades and predictions land in the one database; deleting a run removes every row of it (one test that lists all run tables).
- M4: a YAML with `NextBarClose` and one with `NextBarOpen` give different fill prices on a fixture; changing `slippage.fraction` in a sweep YAML changes the result (regression test for the ignored keys).
- R1: `rank_ic` vs `scipy.stats.spearmanr`; constant predictions → NaN; HAC SE vs statsmodels on a fixture.
- R2: a grid search on a fixture reproduces the old sweep's trial list; the holdout is never passed to the objective (assert on fold indices); gap < horizon raises.
- Each PR adds the guards listed for it in "Guards per PR" below.

## Guards per PR

Every PR in this plan ends by turning its boundary into a check, so later changes (by people or agents)
can't quietly undo it. A guard arrives **in the PR that makes it true**; adding it earlier fails CI.

- **Import rules** → an import-linter contract in the root `pyproject.toml` (`[[tool.importlinter.contracts]]`),
  checked by `uv run lint-imports` in CI.
- **Rules that aren't imports** (a setting name, a function call) → a small pytest test that searches the
  source files, with a narrow pattern so comments and docs don't trip it.
- **Prove each new guard bites:** plant the forbidden import or text in a temporary file, run the check, see
  it fail, delete the file.
- **Never weaken a contract to make a change pass** (`AGENTS.md`). If a boundary is wrong, change the plan first.

**How to write them**
- `root_packages` lists only `quant_core`, `quant_data` and `quant_ui` today. A contract about app code needs
  the app added there first (`trading_bot`, `nets`; `portfolio_analyser` after W1; `quant_broker` after M5;
  `workbench` after W3). Libraries such as `streamlit`, `optuna` or `ib_async` can be named as forbidden
  modules because `include_external_packages = true`.
- `forbidden` contracts also follow **indirect** imports: importing `quant_data.db` reaches `quant_data.db.models`
  through its `__init__`. Set `allow_indirect_imports = true` when the rule is about direct imports only, or
  use `ignore_imports` for one named, explained exception.
- import-linter sees only `import` statements. Components loaded from YAML by `PluginLoader`
  (`importlib` + `class_path`) are invisible to it, so a boundary crossed through config needs a pytest test
  that loads the specs and checks their `class_path`s.

| PR | Guard | Kind |
|---|---|---|
| Existing (in `pyproject.toml`) | Shared packages never import an app; `quant_core` imports no workspace package; `quant_data` and `quant_ui` never import each other; `quant_ui` never imports a data library (`sqlalchemy`, `yfinance`, `ccxt`) | contracts |
| W1 | The apps never import each other: `portfolio_analyser` ↛ `trading_bot`/`nets`/`argentina`, and the reverse. The analyser's old top-level names (`main`, `data_layer`, `visualization`) leave the first contract's list | contract |
| W2 | The analyser CLI reaches the pipeline only through `review`: `portfolio_analyser.main` never imports `portfolio_analyser.data_layer` (the workbench side is checked in W3) | contract |
| M1 | Only `trading_bot.runs` imports `trading_bot.runs.tables` (`RunLog`, `RunSegmentLog`, `OrderLog`, `TradeLog`, `PredictionLog`, `BacktestEquityLog`). Text test: no `BACKTEST_DATABASE_URL`, no `"test" in` URL checks, no `PositionRepository` in `trading_bot/` | contract + test |
| M2a | fts (`trading_bot`, `nets`) never imports `quant_data.db.models` (bars and markets go through the repository); `Base` is re-exported from `quant_data.db` for `trading_bot.core.database`, with `allow_indirect_imports = true` | contract |
| M2b | Text test: no hardcoded cache file path; both apps read the one cache env var (`quant_data.db.cache.cache_url`) | test |
| W3a | `streamlit` is imported only by `workbench` (forbidden for every package and app, `quant_ui` included); `workbench` never imports `quant_core.analytics` / `metrics`, `quant_data.db` / `providers` / `history`, `sqlalchemy`, or an app's internals (`portfolio_analyser.data_layer` / `main`, `trading_bot.runs` / `backtesting`, `nets`, `argentina`): pages draw and call use cases (`portfolio_analyser.review`, the fts catalog service). Text test: no `cummax` / `pct_change` / `cumprod` / `* 100` in the workbench | contracts + text test |
| W3b | `quant_data.inspect` never reaches `quant_data.providers`, `yfinance` or `ccxt` (indirect imports included: the inspector only reads). Text test: only `quant_core.intervals.find_gaps` compares a hole with `max_gap` | contract + text test |
| M3 | Text test: `hashlib` only in `trading_bot.deployment` and the allowlisted model/run/dataset hashes; `rev-parse` and `DeploymentIds(` only in `trading_bot.deployment` | test |
| M4 | Text test: no `execution_price_source`, `execution_delay_bars`, `execution_delay_k`, `slippage_bps`, `slippage_pct`, `SimulatedExecutionHandler`, `KBarExecuteDelay`, `ExecutionSpec`, `build_sim_venue` or `default_paper_execution` in `trading_bot/`, `plugins/`, the notebooks or the specs, and none of those nor `execution_handler:` in the fts READMEs, `docs/architecture` or `DUMB_HOW_TO_USE.md`; `SimVenue(` only in `trading_bot/execution/build.py`. Spec test: no fts YAML has a top-level `execution:` or `execution_handler:`, every `venue:` block loads through `VenueSpec` (`extra="forbid"`), and no YAML `class_path` names a simulated venue | test |
| R1 | Text test: no `corrcoef`, `spearmanr`, `pearsonr`, `.corr(` or `.corrwith(` in `trading_bot/` or `plugins/` (IC maths only in `quant_core`) | test |
| R2 | `optuna` is imported only by the search module (`ignore_imports` lists nothing else); `sweep_runner`, `SweepSpec` and `run_model_backtest` don't exist (text test) | contract + test |
| M8 | `trading_bot` never imports `nets`, `plugins` or `torch`, indirect imports included (core doesn't know the plugin); `trading_bot.modeling` never imports `torch`, `sklearn`, `xgboost`, `skl2onnx`, `onnxmltools`, `tensorboard` or `optuna` itself (`allow_indirect_imports`: `core.transforms` builds on sklearn); `trading_bot.modeling` joins the M1 contract's sources. Test (`tests/unit/test_spec_components.py`): every `class_path` in `specs/` and `nets_task.yaml` loads and every `model_type` is registered | contracts + test |
| M5 | `quant_broker` may import `quant_core` only; `quant_core`/`quant_data`/`quant_ui` never import `quant_broker`; `ib_async` only in `quant_broker.ibkr`; `portfolio_analyser` never imports the order side (`quant_broker.broker_venue`, `quant_broker.ibkr.venue`). Text tests: the deleted connector and `BaseExecutionHandler` names are gone; no `ibkr` outside `quant_broker` except the spec unions; every venue YAML has `order:` | contracts + tests |
| M6 | Only the live-book module imports the live-book tables; text test: the live book has no delete or update of fill rows (append-only) | contract + test |
| A1 | `portfolio_analyser` still ↛ `trading_bot` (the W1 contract covers it; the what-if uses `quant_core` only); the workbench page goes through `review` (W3a contract) | — |

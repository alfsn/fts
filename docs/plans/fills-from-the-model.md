# The fill comes from the model (F1)

Written 2026-11-30 against `feat/m5-quant-broker` at `38d8884`, to stack on M5. One PR: **F1**.
Revised 2026-12-01 (F-D10, F-D11, and the amendments under them) after checking each finding against `38d8884`.

## In plain words

A model learns one move, e.g. "buy at the next bar's open". What "next bar" means in time depends on the bar
size it was trained on: tomorrow for a daily model, a minute from now for a 1-minute model. Today fts writes
the fill a second time in the venue YAML (`fill: {open, 1}`) and checks that the two copies agree, but it
never looks at the bar size. So a 1-minute model passes the check on IBKR and then fills at tomorrow's
opening auction. Live, the bot also fetches 1-minute bars whatever the model was trained on, and runs the
model again on every poll, even when no new bar has closed.

F1 fixes this in four steps:

1. **The model file records its bar size**, beside its target.
2. **The fill is read from the model**, never written in a venue YAML. fts turns the model's target and bar
   size into a fill event: a daily model's "next open" is the next opening auction, a 1-minute model's is the
   next trade. A broker says which events it can do and refuses the rest. A target with no event at all is
   refused everywhere, the simulator included, unless a simulator run overrides the fill on purpose.
3. **Live data is fetched at the model's bar size**, not `"1m"`.
4. **Heartbeat and bar close are separate.** The loop wakes on its heartbeat (to check orders), but the model
   runs only when a new closed bar of its size has arrived, and the simulator moves one bar only when a new
   bar arrives.

## What we found

| # | Finding | Where |
|---|---|---|
| 1 | The model file has no bar size; only the registry row does, and the runner reads the file. | `trading_bot/modeling/metadata.py:15-33`, `core/models.py:109` |
| 2 | The bars a model trains on already carry their interval, so the trainer can stamp it without a new parameter. | `modeling/base.py:46-76`, `BarData.interval` (`quant_core/models.py:314`) |
| 3 | The fill is a fact stated twice: the model's `target.entry` and the venue's `fill`. `check_target_fill` compares them and `allow_target_mismatch` turns the check off. | `modeling/targets.py:19-61`, `execution/spec.py:26`, `ibkr/venue.py:37` |
| 4 | The check compares price points only (`target.entry == fill`), so bar size never enters. | `modeling/targets.py:25` |
| 5 | IBKR accepts only `{open\|close, offset: 1}` and always maps it to an auction (OPG / MOC / LOC). No intraday order exists. | `ibkr/venue.py:42-50, 140-154` |
| 6 | The live runner subscribes at a hardcoded `"1m"`, which overrides the provider's default. | `__main__.py:130`, `yfinance_provider.py:134` |
| 7 | Every heartbeat runs the whole pipeline; nothing checks for a new bar. A daily model polled every minute predicts on the same bar again and again. | `core/loop.py:77-92`, `core/pipeline.py:49-95` |
| 8 | **The simulator counts heartbeats as bars.** `SimVenue.on_tick` adds one to the instrument's bar count on every call, so in a live run on the simulator an order "fills at the next bar" on the next poll, at the price of a bar it has already seen. Replays are unaffected (one call per bar). | `execution/sim_venue.py:118-135` |
| 9 | The pipeline returns before `on_tick` when there is no market data, so order status is only checked on heartbeats that bring data. | `core/pipeline.py:73-78` |
| 10 | The "is this bar finished?" rule lives privately in the cache. It calls a daily bar finished 24 h after its stamp, i.e. at the next session's open (NYSE stamps 13:30/14:30 UTC), after IBKR's on-open cutoff. | `quant_data/db/repositories.py:30-35`, `quant_data/history.py:52-54` |
| 11 | `daily_closes` already treats a daily bar as final from the next 00:00 UTC (prior art for the daily rule). | `quant_data/history.py:57-60` |
| 12 | The backtest reader's `interval` is typed by hand ("the model's training interval; required") and checked against nothing in the runner. The sweep builds its reader from the model's registry interval, so it is consistent by construction. | `nets_task.yaml`, `backtesting/readers.py:27,121`, `sweep_runner.py:152-156` |
| 13 | Venues are built after strategies in the runner, so the model's fill can be passed in. The sweep builds its venue per model; only the sweep uses `BacktestEngine`. | `__main__.py:113-119`, `sweep_runner.py:66,159` |
| 14 | `Venue.fill` is read only by the two checks F1 deletes and by `SimVenue` itself. `BrokerVenue.supports(style, fill)` accepts every style for IBKR. | `quant_broker/interfaces.py:45-49`, `broker_venue.py:55-60,122-124`, `ibkr/venue.py:82-83` |
| 15 | Two model files sit in `apps/fts/models/registry/`; `nets_task.yaml` points at a third that no longer exists. Making `interval` required refuses the two until retrained. | `apps/fts/models/registry/` |
| 16 | `PolymarketHandler` is the only plugin venue; today `Venue.fill` is None for it, so the target check is skipped and nothing says how it fills. `PluginLoader.load_class` resolves a class without building it. | `execution/handlers/polymarket_handler.py:16`, `core/loader.py:13` |
| 17 | `BaseStrategy.target` is the strategy interface's hook for the model's target (default None); the target checks reach it with `getattr`. | `strategy/abc.py:38` |

## Decisions

| ID | Decision |
|---|---|
| F-D1 | **The model file records its bar size** (user). `ONNXModelMetadata.interval: str`, required. `_get_training_metadata` takes it from the bars and raises if they mix intervals. A file without it is refused when loaded (finding 15: retrain). It joins the version with no extra code, because model bytes are already in `deployment_id`. `NetsStrategy` exposes `interval` beside `target`. |
| F-D2 | **The fill is read from the model, never written in a venue YAML** (user). The run's fill is the model's `target.entry`. `fill:` leaves `SimVenueSpec` and `IBKRVenueSpec` (`extra="forbid"` turns an old YAML's `fill:` into a clear error). `check_target_fill`, `check_run_targets`, `allow_target_mismatch` and `Venue.fill` are deleted. This is not the reverse of T1-D4: the target is still never derived from the venue; the venue's fill is derived from the target, and one model still runs on many venues. |
| F-D3 | **A what-if fill is a simulator-only override** (user). `SimVenueSpec.fill_override: Optional[PricePoint]` (open or close, offset ≥ 1, as today's `fill`). Writing it is the deliberate act, so there is no allow flag. It is also the only way to backtest a target that has no fill event (F-D5). Brokers have no such field. The run card records where the fill came from: `model`, `override` or `default`. |
| F-D4 | **A run without a model states its bar size** (user). `TaskConfig.interval: Optional[str]`: required when no strategy has a model, refused when it differs from the model's. The fill is then the default `{open, 1}` (`source: default`), and only the simulator runs it: `build_venue` refuses any other venue (a broker or a plugin). |
| F-D5 | **Fill events, one home** in `quant_core.price_points`: `FillEvent` = `open_auction \| close_auction \| next_trade`, and `fill_event(point, interval) -> FillEvent`, which raises with the reason when no event matches. Before S1: the offset must be 1 (an order goes out at the signal; it can reach only the next event); a one-day interval maps open → `open_auction` and close → `close_auction`; an interval under a day maps open → `next_trade`; anything else (an intraday close, weekly bars, offset ≠ 1) has no event. Intervals are compared as durations (`interval_to_timedelta`), never as strings. **Every run needs an event** (user), the simulator included, unless `fill_override` is set: a backtest can't credit a model with fills no broker can give it. |
| F-D6 | **A broker knows events only.** fts computes the event; `BrokerVenue` receives the `FillEvent` (not a price point, not a bar size) and refuses one missing from its `fill_events` ClassVar. `supports()` is deleted (finding 14). IBKR's `fill_events` are all three (user: `next_trade` now): `open_auction` → OPG (MKT or LMT), `close_auction` → MOC / LOC, `next_trade` → MKT or LMT with `tif=DAY`. |
| F-D7 | **One rule resolves the run's fill.** `trading_bot.modeling.targets`: `run_fill(target, interval, override) -> RunFill` (`{fill, interval, event, source, target}`; refuses a target whose entry is `{close, 0}` or whose exit field differs from its entry field, unless overridden) and `resolve_run_fill(strategies, *, override, interval)`, which picks the model (refusing two models with different targets or intervals) and calls `run_fill`. The runner uses `resolve_run_fill`; `SweepSpec`'s validator calls `run_fill(spec.target, spec.market.interval, spec.venue.fill_override)` when it loads. `build_venue(spec, run_fill)` gives the simulator the price point and a broker the event. `BacktestEngine` takes the `RunFill` for the card instead of checking (`allow_target_mismatch` gone). The card keeps it in `runs.target_check` (JSON; no schema change); `venue_record(spec, run_fill)` adds `fill` so the catalog's fill-rule label still reads it. |
| F-D8 | **Live data at the model's bar size.** The runner subscribes at `RunFill.interval`, and refuses a task backtest whose reader `interval` differs. |
| F-D9 | **Heartbeat ≠ bar close.** (a) `quant_core.intervals.bar_closed(bar, now)` is the one rule (the cache's `_closed` moves there): a bar of one day or longer is closed from 00:00 UTC after the date of its last day, `(bar_end − 1 day).date() < now.date()` (a daily bar: the next midnight; a weekly NYSE bar: the Monday after); a shorter bar once `bar_end <= now`; untimed bars always. (b) `DataIngestionEngine` drops unfinished bars from `recent_bars`. (c) The pipeline calls `execution.on_tick` on every heartbeat, before its "no data" return, and `StrategyEngine` runs each strategy only on instruments whose newest bar that strategy hasn't handled (a no-op in replays, where every bar is new). Each strategy keeps its own record, moved once it has turned the bars into signals, before any order goes out: a strategy that fails retries the bar on the next heartbeat until a newer bar replaces it (user), the strategies that worked don't run it again, and a failed send is never resent. A strategy that keeps failing is only logged (user). An instrument whose bars are all unfinished is left out of the tick, so it can't pass as data without bars. (d) `SimVenue.on_tick` counts a bar only when its timestamp is newer than the last one (finding 8). (e) On a restart the live loop's first heartbeat only records the newest bar and trades nothing (user), so a restart can't double an order. (f) The runner refuses a heartbeat longer than the bar, since live would skip bars the backtest trades. |

| F-D10 | **Every venue states its fill events** (user). `Venue.fill_events: ClassVar[FrozenSet[FillEvent]]`, empty by default; `SimVenue` lists all three, `IBKRVenue` all three, a plugin none unless it declares them (the mock `PolymarketHandler` lists `next_trade`, its instant fill). `build_venue` resolves the class first (`PluginLoader.load_class` for a plugin) and refuses an event missing from `cls.fill_events` before it builds, so a refused IBKR run never connects. This is the one home of the check; `BrokerVenue` only stores the event it is given. A plugin venue that lists none can't run a model. |
| F-D11 | **One small model is retrained in this PR** (user), so `nets_task.yaml` points at a real file that records its `interval`, and the documented backtest runs before commit. The two old registry files are refused when loaded (finding 15). |

Amendments found while checking:

- `BaseStrategy.interval -> Optional[str]` (default None) sits beside `BaseStrategy.target`; `NetsStrategy` reads both from its model's metadata. `resolve_run_fill` reads the interface, not `getattr` (finding 17).
- `DataIngestionEngine` takes an injected clock (`now: Callable[[], datetime]`, default UTC now) for `bar_closed`, so tests set the time instead of patching it.
- `StrategyEngine` remembers, per strategy and instrument, the newest bar the strategy handled. `execute_single_tick(db, trade=True)`: with `trade=False` it calls `on_tick` and `StrategyEngine.skip_tick` (records the bars for every strategy, runs none); the live loop passes `False` on its first heartbeat (F-D9e).

## Does each call do what we intend

| Call | Intended | Checked |
|---|---|---|
| `BarData.interval` on training bars | Carries the bar size into the metadata | Set by the cache reader; `SimVenue` already relies on it (`sim_venue.py:126`) |
| `interval_to_timedelta` / `bar_end` | Compare intervals as durations; find a bar's last day | `quant_core/intervals.py:24-49`; months via `bar_end` |
| `_closed` → `bar_closed` | One "finished" rule for the cache and the live feed | `repositories.py:30-35`; its only caller is `save_bars` (`:104,110`). `quant_core.models` imports only `enums`, so `intervals` can import `BarData` without a cycle |
| `ONNXPredictor.model_metadata` | Where the strategy reads target and interval | `modeling/inference.py:32` |
| `ExecutionEngine.on_tick` | Polls open orders on every heartbeat | `execution/engine.py:512-523`; today skipped when data is empty (finding 9) |
| `SimVenue.on_tick` | Moves one bar per new bar | `sim_venue.py:118-135`; counts calls today (finding 8) |
| `ib_order(..., fill, limit, ...)` | Becomes `ib_order(..., event, limit, ...)` | `ibkr/venue.py:140-154` |
| `LimitOrder.limit_price(side, price)` | Collar around the signal's close, also for a `next_trade` day order | `broker_venue.py:88-92` |
| `_fill_rule` (catalog label) | Still reads `venue["fill"]` | `catalog_repository.py:405-416` |

## Changes

- `quant_core.price_points`: `FillEvent`, `fill_event`. `quant_core.intervals`: `bar_closed`.
- `quant_data`: `save_bars` uses `bar_closed`; `_closed` is deleted.
- `trading_bot.modeling`: `ONNXModelMetadata.interval`; `_get_training_metadata` stamps it; `run_fill`, `resolve_run_fill`, `RunFill` replace the target checks.
- `nets`: `NetsStrategy.interval`; `SweepSpec` validates with `run_fill` and loses `allow_target_mismatch`; the sweep passes the `RunFill` to `build_venue` and `BacktestEngine`.
- `trading_bot.execution`: `SimVenueSpec.fill` → `fill_override`; `SimVenue(spec, fill)` counts new bars only; `build_venue(spec, run_fill)`; `venue_record(spec, run_fill)`.
- `quant_broker`: `Venue.fill`, `IBKRVenueSpec.fill`, `_an_auction` and `supports` deleted; `BrokerVenue(event, ...)` with a `fill_events` ClassVar; `ib_order` gains `next_trade`.
- Runner (`__main__.py`): resolve the fill after the strategies, build the venue with it, subscribe at its interval, refuse a reader interval or a heartbeat that doesn't fit (`trading_bot.core.loop.check_loop`, before the venue is built, so a refused run never connects). `TaskConfig`: `interval` added, `allow_target_mismatch` removed.
- `DataIngestionEngine` drops unfinished bars; `TradingPipeline` runs `on_tick` before its empty-data return and `StrategyEngine` gates each strategy on a new bar; `RealTimePollingLoop` records without trading on its first heartbeat.
- `BacktestEngine`: takes a `RunFill`; `_target_check` and `allow_target_mismatch` removed.
- Docs (same PR): `DUMB_HOW_TO_USE.md` (target, backtest interval, venue paragraphs), `nets_task.yaml`, `specs/components/venue/simulated_binance_spot.yaml`, `plugins/nets/README.md`, `docs/architecture/fts/QUANT_CLASS_OVERVIEW.md`; a note in `targets-and-positions.md` that F1 replaces T1-D2 and T1-D10; AGENTS.md (Brokers): "A fill is read from the model's target and bar size, never written in a venue YAML; only the simulator takes an override, and every other run needs a fill event."

## Quant pitfalls

**Handled**

1. **A 1-minute model passes on an auction venue** (the original bug): `fill_event` maps it to `next_trade`, and IBKR fills it with a day order, not OPG.
2. **A backtest credits fills no broker can give**: a target without a fill event is refused on the simulator too, unless overridden on purpose (F-D5).
3. **A model fed bars of another size**: live subscribes at the model's interval; a task backtest reader of another interval is refused.
4. **Repeated signals on one bar**: the strategy runs once per new closed bar, not once per heartbeat.
5. **Simulated live fills at a stale price**: the simulator moves one bar per new bar, not per heartbeat (finding 8).
6. **Order status checked only when data arrives**: `on_tick` runs before the empty-data return (finding 9).
7. **Unfinished bars as features**: dropped before the strategy, with the same rule the cache uses.
8. **A daily signal too late for the open auction**: the old 24 h rule would finish day t's bar at day t+1's open, after the OPG cutoff, a session late. The 00:00 UTC rule finishes it hours before the open.
9. **Weekly bars finished too early**: the rule uses the date of the bar's last day, not its stamp.
10. **Heartbeat slower than the bar**: refused, so live can't skip bars the backtest trades.
11. **A duplicate order after a restart**: the first heartbeat only records.
12. **`"1d"` vs `"1D"`**: intervals are compared as durations.
13. **A venue that fills by rules fts can't see** (a plugin): refused unless it lists the event (F-D10).

**Known limits (documented, not fixed)**

1. **00:00 UTC is a stand-in for the session close.** Right for US, BYMA and crypto (all close before midnight UTC on their bar's date); wrong for an exchange whose session crosses midnight UTC (e.g. Sydney). S1 replaces it with the calendar's session close.
2. **The last intraday bar of a session.** A 1-minute signal after the last bar sends a day order outside regular hours. The simulator fills it at the next session's first open; IBKR may hold, reject or cancel it (to verify on paper, M7). S1's calendar can tell these bars apart.
3. **An on-open order sent on a weekend or before a holiday** waits for the next session at IBKR, as the simulator's next row does; confirm on paper (M7).
4. **An intraday close and a delayed entry (`open[t+2]`) have no event**, so they need `fill_override` even on the simulator. After S1 the session's last bar can map to `close_auction`.
5. **Data delay.** A vendor's bar can arrive after it closed; live then trades later than the backtest. Measure it on paper (M9 shadow backtest).
6. **IBKR doesn't know the instrument type.** A daily crypto model on IBKR would send OPG. Out of scope; IBKR is used for listed stocks.
7. **A restart skips the bar that just closed.** Accepted (user); the portfolio already starts flat on restart until the live book (M6).
8. **A run without a model states its interval twice in a backtest** (task and reader); the runner checks they agree. Only test configs run without a model.
9. **`next_trade` is not the next bar's open print.** A market or day order sent at a bar's close trades at the quote then: spread plus latency away from the open the simulator fills at. The venue YAML's slippage is the only stand-in; measure the gap on paper (M9).
10. **The UTC date of a bar's stamp is taken as its trading date.** A vendor stamping daily bars at local midnight east of UTC (Tokyo 00:00 JST = 15:00 UTC the day before) dates them a day early, so `bar_closed` finishes them before the session opens. The same stand-in as limit 1; S1 replaces it.

## Tests (behaviour only)

- `fill_event`: `1d` open/close → auctions; `1m`/`30m` open → `next_trade`; intraday close, weekly, offset 2 → refused.
- `run_fill` / `resolve_run_fill`: daily model → `open_auction`; 1-minute model → `next_trade`; 30-minute crypto model on the simulator → `{open, 1}`; a 1-minute close-entry model on the simulator → refused, and runs with `fill_override` (source `override`); no model without `interval` → refused; two intervals → refused.
- `build_venue`: an event outside the class's `fill_events` is refused before building (IBKR never connects; a plugin that lists none is refused); `ib_order` for `next_trade` → MKT / LMT with `tif=DAY`.
- Metadata: `interval` round-trips; a file without it is refused.
- `bar_closed`: a daily NYSE bar is open at 20:00 UTC and closed at 00:00 UTC the next day; a weekly bar closes after its last day; a 1-minute bar at `bar_end`.
- Pipeline: two heartbeats on the same bar call the strategy once and `on_tick` twice; a heartbeat with no data still calls `on_tick`.
- `SimVenue`: two `on_tick` calls with the same bar don't fill an order due on the next bar.
- Live loop: the first heartbeat sends no order.
- Runner: subscribes at the model's interval; a heartbeat longer than the bar and a reader of another interval are refused.

Existing tests that set `fill:` or `allow_target_mismatch` are updated, not duplicated.

## After S1

The calendar replaces the two stand-ins: `bar_closed` for exchange bars uses the session close, and
`fill_event` maps an intraday bar that ends a session to `close_auction` (finding that bar needs sessions).
Nothing else in F1 changes.

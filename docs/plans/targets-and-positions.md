# Targets and positions (T1, P1)

Written 2026-11-29 against `main` at `5c27a2f` plus the M4 branch (#69); findings rechecked after M8 merged
(#70, `0870259`). Two PRs: **T1** (what a model predicts) and **P1** (what position the strategy holds).
Order: M4, R1, M8, **T1**, **P1**, R2.

## In plain words

A model predicts a move from price A to price B. A trade buys at price C and sells at price D. The backtest's
P&L is always C → D (the venue's fill prices, after fees). The target only decides what the model learns and
how its IC is scored. When A ≠ C, or the trade is held longer or shorter than the target's horizon, a model can
score a good IC and still trade badly. Nothing today tells those causes apart.

Stock example: a signal at Monday's close (100). The model learned close → close and predicts Tuesday's close
(102, +2%). The venue fills at Tuesday's open (101.5, after overnight news). The IC credits the model with +2%;
the trade can earn at most 0.5%.

T1 makes the target explicit: a return between two **price points**, written in the training spec, defaulting
to what a trade captures (fill to fill). P1 makes the holding rule explicit, so the trade is held as long as
the target assumes.

## What we found

1. **The target is implicit.** Every trainer takes `y[:, -1, 0]` (`trading_bot/modeling/base.py:145`
   documents it; the slices are `nets/training/dataset.py:16` and `nets/training/training.py:67, 80, 147, 166`
   after M8): column 0 of the transformed features. Before M8 the YAML feature pipeline was ignored, so the
   `*_ohlcv` models' target was the **open** return (M8 design, "What we found"). Since M8 both families
   predict close → close, only because the first transform in the pipeline is the close return
   (`specs/components/features/ohlcv_transforms.yaml`, `col_idx: 3`). Reordering the transforms changes the
   target without a word.
2. **It is one bar, not the horizon.** `y[:, -1, 0]` is the return of bar t+h alone, not t → t+h. The purge
   and embargo (`core/dataset.py:110`) treat the label as the whole window, so the two already disagree. No
   effect yet: every spec that sets a horizon (10 backtest specs) uses `horizon: 1`, where both are the same. Already noted in the R1 design of
   `modularization.md` (known limit 5, "Must verify before R2" item 4) but owned by no PR.
3. **The strategy trades every signal.** `NetsStrategy` emits BUY / SELL / FLAT on every bar. A repeated BUY
   buys again, so the position grows each bar until `max_allocation_per_market` (25%) blocks it; SELL sells a
   sized amount; FLAT closes everything. Neither "until the signal flips" nor "hold h bars".
4. M8 made all data prep (matrix → transform → windows → purged split) one helper,
   `BaseONNXModelTrainer._prepare_windows` (`trading_bot/modeling/base.py:137`), and moved the ONNX metadata
   to `trading_bot.modeling.metadata`. T1 changes those.

## T1 design: explicit target

**Price points.** A price point is a field of a bar and an offset in bars from the signal bar t:
`PricePoint(field: open | high | low | close, offset: int >= 0)`.

- Each field has a time: open = the bar's start; close = its end (start + `interval`); high and low happened at
  an unknown moment inside the bar.
- A **fill** is a price point a market order can trade at: field `open` or `close`, offset ≥ 1.
- A **target** is the log return between two price points, `entry` and `exit`: `y = log(exit / entry)`. The
  horizon is `exit.offset − entry.offset`; purge, embargo and Newey-West lags all read it.

> F1 ([fills-from-the-model.md](fills-from-the-model.md)) replaces T1-D2 and T1-D10: the venue no longer states a fill (`SimVenueSpec.fill` became the simulator-only `fill_override`), the fill is the model's target entry on its bar size, and `allow_target_mismatch` is gone.

| # | Decision |
|---|---|
| T1-D1 | `PricePoint` lives in `quant_core` (a neutral module, e.g. `quant_core.price_points`), with `time(bar)` (start for open, end for close; high/low have none). Shared by fills and targets, and later by the analyser's what-if (A1). |
| T1-D2 | **The fill rule becomes a price point** (user). `SimVenueSpec.fill: PricePoint` replaces `fill_price` (`NextBarOpen` / `NextBarClose`) and `delay_bars`; `{field: open, offset: 1}` is today's default. Validation: field `open` or `close`, offset ≥ 1. The fill is stamped at `PricePoint.time(bar)`, which fixes close fills being stamped at the bar's start. The two fill-price classes are deleted; venue YAMLs, `venue_record` and the catalog's fill-rule label follow. |
| T1-D3 | **No same-day close fill** (user). `{field: close, offset: 0}` would trade at the close the signal was computed from; it is only honest if the signal is computed just before the close with intraday data, which fts does not do. Refused by T1-D2's offset ≥ 1. The honest stock use of close fills is a market-on-close order the next day, `{close, 1}`. |
| T1-D4 | **The target is stated in the training spec** (user), not derived from the venue. Reasons: M3 keeps execution out of a version, and a target derived from the venue would put it in the model; one model can then be backtested on several venues. `TargetSpec(entry: PricePoint, exit: PricePoint)`, `extra="forbid"`; validation: exit after entry in time; an entry may be `{close, 0}` (known at the signal), an exit may not. |
| T1-D5 | **Default target: fill to fill** (user): `entry {open, 1}`, `exit {open, 1 + h}`, matching the default venue. Cumulative over the horizon by construction, which fixes finding 2. Close to close (`{close, 0}` → `{close, h}`) stays available. |
| T1-D6 | **Targets use total-return prices** (user): `TOTAL_RETURN`, what holding the stock earns. `quant_core.analytics.adjust` takes closes only, so T1 adds the adjustment factors as their own function and applies them to any field (opens included). Crypto has no actions: no change. |
| T1-D7 | The target maths is in `quant_core.analytics` (one home): the target series from bars, a `TargetSpec` and actions. `_prepare_windows` uses it instead of column 0; no `y[:, -1, 0]` remains. |
| T1-D8 | **The target is required in the model metadata** (user). `ONNXModelMetadata` gains `target: TargetSpec`; the horizon comes from it. A model without one is refused: `dev.db` was wiped 2026-11-28, so there is nothing old to support. The target is in the model file, so it is in the `deployment_id` with no new hashing. |
| T1-D9 | **The registry and the Models page show the target** (user). An IC on close to close and one on fill to fill are not comparable: scores are compared only between models with the same target. |
| T1-D10 | **Mismatch check** (user): every run (backtest, paper, live) compares the model's `target.entry` with the venue's `fill`, and the target's exit field with the fill's field. A mismatch **refuses the run** (user) unless the run's spec marks it deliberate (e.g. `allow_target_mismatch: true`, for a venue sensitivity test); either way the result goes on the run card. A silent mismatch is the failure T1 exists to prevent. |
| T1-D11 | `_prepare_windows` checks `len(returns) >= lookback + max_offset` (not `lookback + 1`), returning `None` cleanly before empty window slicing when `horizon > 1`. |
| T1-D12 | `BaseTrainerConfig` and concrete ML config schemas (`NNTrainingConfig`, `CNNConfig`, `RNNConfig`, `LSTMConfig`, `XGBoostConfig`) set `model_config = ConfigDict(extra="forbid")` alongside `TargetSpec`, so misspelled or misplaced hyperparameters fail loudly instead of being silently dropped. |

**Known limits**
1. Total-return targets, but the backtest Portfolio pays no dividends yet (user: accepted, dividends come soon;
   backlog "Split- and dividend-adjusted research"). Until then a model is scored on dividends its backtest
   never receives.
2. The holding period is still today's every-signal behaviour until P1.
3. High and low are allowed in a target (for later range targets) but never as a fill; market orders only.

**Guards**
- Text test: no `y[:, -1, 0]` (or column-0 target slicing) in fts.
- Text test: `NextBarOpen`, `NextBarClose`, `delay_bars` are gone.
- A `TargetSpec` / `PricePoint` validation test per rule above (offset ≥ 1 for fills, exit after entry).

**Tests**
- On a fixture of bars, the default target equals `log(open[t+1+h] / open[t+1])`, and close to close equals
  `log(close[t+h] / close[t])`, for h = 1 and h = 3 (h = 3 fails on today's code).
- A `{close, 1}` fill is stamped at the last instant of the bar's period (end − 1 µs; calendar months), so a daily close keeps its date. The exchange's session close needs a calendar (backlog: exchange calendars).
- A backtest whose venue fill differs from the model's entry is refused; with `allow_target_mismatch: true` it runs and records the mismatch on the run card.

## P1 design: position policy

The strategy says what the model thinks (up, down, flat). A **position policy** turns those views into a target
position, and the RiskManager trades the difference between the target and the current position. Each rule is
one small class behind one interface, so a new rule never changes the others.

| # | Decision |
|---|---|
| P1-D1 | `PositionPolicy` interface: given the new view and the current position (with each lot's age in bars), return the target position. The strategy keeps emitting views; the RiskManager trades the difference. |
| P1-D2 | Three policies (user): `UntilSignalFlips` (long while up, flat or short when the view changes; a repeated BUY does nothing), `HoldFixedBars` (enter on a view, exit after h bars), and `EverySignal` (today's behaviour: act on every signal and keep adding), kept so old results can be reproduced. |
| P1-D3 | **Default: `UntilSignalFlips`** (user). |
| P1-D4 | **`HoldFixedBars` uses tranches** (user): each bar's view opens a slice held h bars, so up to h slices are open at once. This matches overlapping cumulative targets exactly. A slice is `position_size_pct / h`, so the full position matches a one-shot entry. |
| P1-D5 | **h comes from the model's target** (user, T1-D8), never from the strategy's config, so the policy and the model can't disagree. |
| P1-D6 | **Per-order minimum fees: accept and warn** (user). h slices pay h commission minimums (IBKR: 1.00 each). The sizer warns when a slice is below the size where the minimum stops dominating. |
| P1-D7 | The policy is a strategy setting, so it is part of the `strategy_line_id` (the version), not of execution. |
| P1-D8 | Before R2 (user): R2 accepts models on results the policy changes. |
| P1-D9 | **Allocation cap on target exposure:** rewrite `RiskManager._passes_risk_checks` Check 4 around the post-trade absolute exposure (`abs(new_position_value) / total_equity <= max_allocation_per_market`), so exposure-reducing `SELL` orders on longs are never blocked and short positions cannot bypass the cap. |
| P1-D10 | **Fix `KellyCriterionSizer` (keep, do not delete):** fix binary-contract sizing (SELL share count `amount_quote / (1 - price)`, signal-confidence semantics vs. `P(YES)`, and upper price guard `< 1.0`), and design bar-based continuous Kelly sizing for stocks/crypto (when `order_book` is `None`) with an explicit source for the risk-to-reward / payoff ratio (e.g. predicted return vs. EWMA volatility or stop/target levels). |
| P1-D11 | **The current position counts open orders** (user, from the F1 review). The RiskManager trades the difference between the target and held + open orders (`Portfolio._open_orders`), so an order still waiting for its fill (a daily open-auction order sits open overnight) is not sent again on the next bar, and running the same bar twice gives the same target and no new order. `EverySignal` is not idempotent by design. |

**Tests**
- `UntilSignalFlips`: BUY, BUY, BUY gives one entry, not three.
- `HoldFixedBars(3)`: each slice exits exactly 3 bars after its entry; at most 3 slices are open.
- `EverySignal` reproduces today's fills on a fixture.

## Ideas (not scheduled)

In the backlog's "Future stuff": a range target for volatility (high − low, for the sizer, not the signal:
volatility clusters and is far more predictable than direction), and several targets from one shared network
plus limit orders. High/low only become tradeable with limit or stop orders, which need a rule for which of
high and low came first inside a bar, since bar data can't tell.

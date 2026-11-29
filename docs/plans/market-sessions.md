# Market sessions and holes (S1, S2)

Written 2026-11-29 against `feat/t1-explicit-target` at `8329a89` (T1, #72). Two PRs: **S1** (exchange
calendars, the session grid and what every consumer does with a hole) and **S2** (repairing a hole with
reconciled bars from a second vendor). Order: T1, **S1**, **S2**. S2 needs S1's grid to find holes.

## In plain words

Every offset in fts counts **rows**: "the next bar" is the next row the cache happens to have. When a
session is missing from the cache, the next row is two sessions later, and nothing notices:

- a 1-bar target quietly covers two sessions;
- a feature log return inside the lookback covers two sessions;
- a backtest order fills a session late, at a price from the wrong day.

S1 puts every series on the **sessions its exchange was open** (a calendar), so a hole is an explicit
empty session instead of a missing row, and offsets count sessions. S2 then fills holes with **real bars
from a second vendor**, but only when that vendor agrees with the first one around the hole.

Example (daily, lookback 20, target `open[t+1] → open[t+2]`, Wednesday missing):

| | Today (rows) | S1 (sessions) |
|---|---|---|
| Monday's target | open Tue → open Thu, labelled 1 bar | NaN: dropped, counted |
| Tuesday's signal | fills Thursday's open | NaN target: dropped; a backtest order fills Thursday, flagged late |
| 20 feature windows over the hole | a 2-session return read as 1 | kept, chained across (option B), counted |

## What we found (2026-11-29, live cache)

1. **No calendar exists.** Gaps are judged by a per-vendor `GapRule` (`quant_data.reference.gaps`):
   `BarGap` for ccxt (24/7), `SessionGap` for yfinance and local CSV. `SessionGap` tolerates holes up to
   `max(5 bars, 5 days)` (`quant_core.intervals`), so a single lost Tuesday is never seen. It is keyed by
   vendor, but yfinance serves both NYSE and BYMA.
2. **No instrument knows its exchange.** `TradFiDetails` has `asset_type`, `geography`, `industry`,
   `currency`; nothing names the listing exchange.
3. **US daily series are complete.** AAPL, AGG, AOR, GGAL, SPY, YPF and ^IRX match SPY's dates exactly.
4. **BYMA series can't be checked.** GGAL.BA and YPFD.BA have 1221 bars and differ from SPY's dates by 67
   missing and 33 extra days, mostly the two countries' holidays; only a BYMA calendar can tell a holiday
   from a hole.
5. **The cache holds vendor-padded bars.** GGAL.BA and YPFD.BA on 2026-11-10: volume 0 and
   open = high = low = close = the 2026-11-06 close (Monday 11-09 is absent). That is a filled price,
   against "a missing price is dropped, never filled": training sees a fake 0% day, and a fill at that
   open trades at a price that never traded.
6. **Volume 0 alone is not a halt.** ^IRX (an index) has volume 0 on all 1255 bars.
7. **`BarData` can't hold a hole.** Its prices are `gt=0`, so NaN is refused. The grid lives in the
   pandas layer (`target_returns` and the feature frames), not in `BarData` lists.
8. **One vendor per symbol is enforced** in `MarketDataRepository.save_bars` (refuses another source;
   `replace_bars` switches the whole series) and in `TieredDataProvider` ("a switch refetches the full
   range and replaces, it never stitches"). Corporate actions follow the bars' vendor.
9. **No second bar vendor covers our stocks.** yfinance is the only stock vendor; the IOL, Inviu and IBKR
   connectors read holdings, not bars. ccxt covers crypto per exchange, and two exchanges are two markets.
10. **Feature returns already zero-fill.** `LogReturnTransform` / `RatioTransform` use `nan_to_num`
    (backlog: "No zero-filled returns in the feature transforms"). S1's NaN rows would be turned into fake
    0% returns unless that is fixed first or together.

## Decisions

| # | Decision |
|---|---|
| S-D1 | **Sessions belong to the listing exchange, not the venue** (one IBKR venue trades NASDAQ and BYMA). An instrument names its exchange by MIC (`XNYS`, `XNAS`, `XBUE`, …); 24/7 instruments name none and get a grid of every interval. |
| S-D2 | **One home for sessions:** `quant_core.sessions` (pure: a `Calendar` gives the sessions in a window and each session's open and close) with the calendar library behind it (e.g. `exchange_calendars`; check XBUE coverage first). `quant_data` maps a symbol to its MIC. No app builds a session list itself (text test). |
| S-D3 | **The grid:** a series is reindexed to its sessions; a session with no bar is a NaN row; a bar outside every session (vendor noise) is reported, not used. Offsets count grid rows. `find_gaps` / `GapRule` are replaced by "sessions with no bar". |
| S-D4 | **A no-trade session is a hole too** (user: apply halt best practice). A bar on a session with volume 0 and open = high = low = close, for an instrument whose series reports volume (indices don't), is a no-trade session: a halt or a vendor-padded row, which we don't need to tell apart. It stays in the cache as the vendor sent it (raw); readers put NaN on its grid row. |
| S-D5 | **Targets: drop and count** (user: option B). A sample whose entry or exit is a NaN row is dropped before the purged split; the count is reported (`hole_samples`), like `unpriced_obs`. |
| S-D6 | **Features: chain across and count** (option B). A feature return across a hole is the return between the bars on either side (real prices, never filled), and the samples whose window holds one are counted (`hole_windows`). The transforms stop zero-filling (finding 10), in S1 or before it. |
| S-D7 | **Backtests: run and count** (user). An order due on a hole fills at the next session with a bar, at that bar's price, and is flagged late (`sessions_late`). A position is valued only on sessions with a price; a hole is dropped and the return chained across it (the existing valuation rule). The run card records the holes in the window and the late fills (`runs.session_holes`). No refusal and no override flag. |
| S-D8 | **Close fills are stamped at the session close** (half days included), replacing T1's end-of-period − 1 µs. Needed for intraday stock bars (user: planned). 24/7 bars keep end of interval. |
| S-D9 | **The grid comes with 24/7 hole detection in the same PR** (user): ccxt series get the every-interval grid. |
| S-D10 | **Repairs relax "one vendor per symbol" only for reconciled bars** (user). The primary vendor stays the series' vendor. A second vendor's bar fills a hole only after the reconciliation check (S2). Each repaired bar keeps its own `source`; unreconciled stitching stays refused. AGENTS.md's rule changes in S2, in the same PR. |

## S1: Exchange calendars and the session grid (`quant_core`, `quant_data`, fts)

- `quant_core.sessions`: `Calendar` (sessions in a window; session open and close), `SessionGrid` for a
  series, the no-trade rule (S-D4), and `session_holes(series, calendar)` listing the empty sessions with
  their kind (`missing` or `no_trade`).
- `quant_data`: symbol → MIC (a reference table beside `GAP_RULES`; unknown symbol → refused for
  exchange instruments, not defaulted). `quant_data.inspect` and the workbench Cache page show holes by
  kind instead of `SessionGap` gaps.
- Targets: `target_returns` reads a frame on the grid; the trainer drops NaN targets and reports
  `hole_samples` (S-D5).
- Features: no zero-fill; returns chain across holes; `hole_windows` reported (S-D6).
- Backtest: the replay knows each instrument's grid; late fills flagged and counted on the run card
  (S-D7).
- `PricePoint.time` for a close: the session close from the calendar (S-D8).
- Retire `GapRule`, `BarGap`, `SessionGap`, `find_gaps` and the `GAP_RULES` table once nothing reads
  them; the cache's "interior gap triggers one refetch" uses `session_holes` instead.
- Schema: a MIC per market (cache tables are disposable: `quant_data.db.reset`); `runs.session_holes`
  (`trading_bot.runs.reset`).

**Done when:** GGAL.BA's 2026-11-10 bar is reported as `no_trade`; a test series missing one Wednesday
drops exactly h + 1 targets and counts L windows; a backtest across that hole fills one session late and
says so on the run card; a ccxt series with a missing hour shows one hole.

## S2: Repairing a hole from a second vendor (`quant_data`)

A hole found by S1 is filled with real bars from a second vendor, only when the two vendors agree around it.

1. **Candidates.** The other vendors in the `TieredDataProvider` chain that cover the symbol (through each
   vendor's own symbol mapping). None: the hole stays, counted as today.
2. **Fetch** the hole plus K sessions on each side (K = 5 to start) from the candidate.
3. **Put both on one basis:** raw prices, the same currency, the same corporate actions (each adapter
   already un-adjusts its own data, PR 2a). A corporate action inside the window: no repair (too easy to
   mis-scale), counted.
4. **Reconcile** on the sessions both vendors have:
   - at least `min_overlap` sessions on each side (3 to start);
   - every overlapping close within `close_tol`, and every open within `open_tol` (opens differ more
     across vendors: official open vs first trade);
   - the candidate's bars inside the hole are real trades (volume > 0 and not flat, S-D4).

   Tolerances are set from measured disagreement, not guessed: S2 starts by measuring two vendors on
   series they both cover.
5. **Write** the hole's bars with the candidate's `source` and a `repair` mark naming the primary vendor
   and the check's result. The rest of the series is untouched. Repaired bars are never a reason to
   switch the series' vendor.
6. **Report** repairs per series (inspect / Cache page, and the run card's hole count: a repaired session
   is not a hole).

Refused, as today: a bar from another vendor outside a hole, or one that failed the check. A primary
vendor's later revision of a repaired session replaces the repair.

**Blocked on a second vendor.** For stocks there is none (finding 9). S2 is worth building once one
exists, e.g. IBKR historical bars after M5, or an IOL bar adapter for BYMA. For crypto, a second ccxt
exchange is a different market, so its tolerance must cover the basis between exchanges, or be refused.

**Done when:** a test series with one hole, and a second vendor that agrees around it within tolerance,
gets the hole filled and marked; one that disagrees (or has a split inside the window, or a flat bar in
the hole) leaves it a hole, with the reason reported.

## Open questions

- The calendar library: `exchange_calendars` vs `pandas_market_calendars` (a wrapper of the former); XBUE
  coverage and its holiday accuracy for BYMA's recent years.
- Where an instrument's MIC is written: the cache's `markets` row (from the vendor's metadata), or a
  hand-kept table in `quant_data.reference`.
- Starting values of `close_tol` / `open_tol` (from S2's measurement).

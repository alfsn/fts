# 💼 Portfolio Analyser: How To Use

The **Portfolio Analyser** is a standalone CLI tool for extracting your broker data, calculating your overall portfolio value (in a standardized base currency), and generating beautiful client-facing review dashboards.

> [!IMPORTANT]
> Run these commands from the `portfolio_analyser` app folder: the example paths below are relative to it and the report is written to the current folder. (The market-data cache is the workspace's `market_cache.db`, shared with fts, wherever you run from.)
> ```bash
> cd /home/alfred/github/fts/apps/portfolio_analyser
> ```

---

## 🚀 Running the Commands

Every command reads two files, each with a `kind:` line (section 9):
- an **account** (`--account`): what you hold now. A YAML file you type (`kind: yaml`), or a broker's settings, read live (`kind: ibkr`).
- a **ledger** (`--ledger`): what happened (deposits, trades, dividends). A YAML file (`kind: yaml`).

Your real files go in `private/` at the workspace root, which git ignores ([private/README.md](../../private/README.md)). The committed `examples/` are the starting points: copy one there and edit it.

### 1. Simple Value Analysis
To value what an account holds today:
```bash
uv run portfolio-analyser analyze --account examples/demo_account.yaml
```
Add `--ledger <file>` to also check the ledger against the holdings (as in section 2).

Positions are valued at the **latest market close** on which every holding and the CCL rate have data (the date is printed). A `current_price` in the YAML is ignored. Market data is cached in `market_cache.db` at the workspace root (shared with fts) wherever you run the command from (`--db-url` or `MARKET_CACHE_URL` to change it).

### 2. Generate a Client Dashboard
The review is built from a **transactions ledger**, replayed day by day and valued at market, so it needs both files:
```bash
uv run portfolio-analyser client-review --account examples/demo_account.yaml --ledger examples/demo_ledger.yaml
```
This writes `client_review_<ledger file name>.html` (here `client_review_demo_ledger.html`) in your current folder. Double-click it to open it in your browser.

Before anything is drawn the ledger is **reconciled** with the account's holdings on the valuation date: a share-count difference stops the run (a trade or a split is missing from the ledger), a cash difference is printed as a warning. With a live account (`kind: ibkr`), this checks a hand-typed ledger against what the broker really holds.

### 3. The transactions ledger
```yaml
kind: yaml
base_currency: USD                       # the report's currency
benchmark: {symbol: SPY, currency: USD}  # optional (section 4)
transactions:
  - {date: 2024-01-02, type: transfer_in, currency: USD, instrument_id: AAPL, quantity: 5}   # held before the ledger starts
  - {date: 2024-01-02, type: deposit,     currency: USD, amount: 10000}
  - {date: 2024-01-03, type: buy,         currency: USD, instrument_id: AAPL, quantity: 10, price: 185.6, fees: 1.0}
  - {date: 2024-02-16, type: dividend,    currency: USD, instrument_id: AAPL, amount: 3.60}  # pay date
  - {date: 2024-03-01, type: deposit,     currency: ARS, amount: 1500000}
  - {date: 2024-03-04, type: buy,         currency: ARS, instrument_id: YPF, provider_symbol: YPFD.BA, quantity: 100, price: 23500}
  - {date: 2024-06-28, type: fee,         currency: ARS, amount: 12000, note: custody Q2}
```
- Every number is positive; `type` gives the direction (`buy`, `sell`, `transfer_in`, `transfer_out`, `deposit`, `withdrawal`, `dividend`, `fee`).
- `date` is the local trade date (the pay date for a dividend). Prices are as traded, per share.
- Don't type splits: they come from the cached corporate actions. Bonds and coupons are not supported yet.
- Only deposits, withdrawals and transfers are external flows; dividends and fees are part of the return.

### 4. Benchmark, alpha and beta
`client-review` compares the portfolio with a **total-return** benchmark (dividends reinvested) in the portfolio's base currency, on the days both have a price:
```bash
uv run portfolio-analyser client-review --account examples/demo_account.yaml --ledger examples/demo_ledger.yaml \
    --benchmark SPY --risk-free-rate 0.04 --dividend-withholding 0.30
```
- `--benchmark` (USD listing; default: the ledger's `benchmark:` block, else `SPY`). A non-USD benchmark goes in the ledger: `benchmark: {symbol: "^MERV", currency: ARS}`.
- `--risk-free-rate`: annual fraction. Without it, the daily 13-week US T-bill (`^IRX`) is used, for Sharpe and Sortino too. A portfolio whose base currency isn't USD must pass it.
- `--dividend-withholding`: tax withheld on the benchmark's dividends (0.30 for a non-US holder of SPY). Default 0, labelled "gross dividends".

How to read it:
- **Alpha** is arithmetic and annualised (daily intercept x periods per year), with a Newey-West (HAC) standard error and 95% interval. **R²** says how much the benchmark explains: with a low R², alpha is mostly just the portfolio's own excess return.
- **Dimson beta** adds the response to the previous day's benchmark move. When it's far above beta, prices aren't synchronous (BYMA vs NYSE closes, holidays) and the daily beta understates exposure.
- Below **252 daily observations** every benchmark statistic shows n/a; the observation count is always shown. That's a year of stock trading days, but only about 8 months for crypto.
- Cash in the portfolio lowers beta: that's real exposure, not an error.
- The benchmark reinvests dividends on the ex-date, while the ledger books them on the pay date, so tracking error is slightly noisier around dividends.

### 5. Expected volatility (EWMA forecast)
`client-review` also forecasts how much the portfolio will move tomorrow and checks that forecast against what really happened. There are no new flags.
- **The forecast** is RiskMetrics EWMA on the daily returns of the flow-adjusted wealth index (deposits and withdrawals aren't volatility). Yesterday's move counts the most; each older day counts 6% less (decay λ = 0.94). It is shown annualised ("next-day volatility, ann."), using the portfolio's own trading calendar (about 252 days a year for stocks, 365 for crypto). It starts after 30 daily returns.
- **The chart** draws each day's forecast next to the volatility actually realised over the **following month**, and a lazy baseline: the average squared daily return of the **last year**. All three lines assume an average daily return of 0, like EWMA, so they measure the same thing.
- **The table** scores both forecasts on the same out-of-sample days (each forecast only uses data up to the day before):
  - **QLIKE**: lower is better. Only the comparison between the two columns means something, not the level.
  - **Mincer-Zarnowitz slope** (regression of the realised squared return on the forecast, Newey-West SE): 1 is ideal. Below 1 the forecast over-reacts, and near 0 it carries no information.
  - **R²** is low by construction: one day's squared return is a very noisy measure of that day's variance. Don't judge the forecast by it.
  - **RMS of standardized returns** (root mean square of return / forecast vol, taken about zero like the forecast): about 1 if the forecast is calibrated. Above 1, it understates risk (or the returns have fat tails).
- Below **252 common out-of-sample days** (about 8 months of crypto) the scores show n/a; the day count is always shown. Days with a zero forecast (a flat stretch, e.g. all cash) are left out of the count. The baseline needs a year to start, so the scores need about two years of history.
- Limits: λ = 0.94 is tuned on developed markets, not re-estimated for ARS assets. EWMA has no mean reversion, so after a shock the annualised number overstates a true 1-year volatility. It describes the portfolio as it was held, not today's weights. Stale BYMA prices make it look calmer.

### 6. A date window
`client-review` can report on one period instead of the whole ledger:
```bash
uv run portfolio-analyser client-review --account examples/demo_account.yaml --ledger examples/demo_ledger.yaml \
    --start 2025-01-01 --end 2025-12-31
```
- Returns start from the **last close before `--start`** (for 2025: the close of 2024-12-31), so the first day's move counts and back-to-back periods compound exactly to the longer one. Money deposited on that close is the starting capital.
- Every KPI and chart is rebased on the window: the benchmark and the T-bill are lined up with it, the EWMA forecast restarts (30 days), and the rolling-volatility lines start again.
- A short window shows n/a below the minimum sample printed next to each table (`min 252` for the benchmark statistics), with the day count. A calendar year can fall just short: on the demo, 2025 has 250 days shared with SPY, so its alpha is n/a.
- A window reaching before the first ledger day or after the valuation date is trimmed to the ledger, with a warning. Fewer than two valued days is an error.
- Reconciliation still checks the ledger against today's snapshot, whatever the window.

### 7. The demo
`examples/demo_account.yaml` and `examples/demo_ledger.yaml` have real tickers and real closing prices, but the trades are **synthetic**, so their numbers are illustrative only. There is a USD sleeve (AAPL with dividends, a partial sell and a withdrawal) and an ARS sleeve (GGAL.BA, YPFD.BA held across YPFD's 10:1 split on 2026-08-03). The ledger replays to the account's holdings:
```bash
uv run portfolio-analyser analyze --account examples/demo_account.yaml --ledger examples/demo_ledger.yaml
uv run portfolio-analyser client-review --account examples/demo_account.yaml --ledger examples/demo_ledger.yaml
```
The first run downloads the prices from Yahoo into the cache.

### 8. What-if backtest
`what-if` asks "what would this mix have done?": it backtests target weights instead of reporting a real ledger. Everything is **hypothetical**, and the report says so in its heading.
```bash
uv run portfolio-analyser what-if --spec examples/what_if.yaml
```
It starts with one deposit, buys **whole shares** at the close, rebalances back to the weights on schedule and pays slippage and commission. The result is an ordinary ledger, replayed and charted exactly like `client-review` (`what_if_<spec>.html`). The terminal shows the number of rebalances and trades and the total commission and slippage. The spec (`examples/what_if.yaml`; unknown fields are rejected):

| Field | Meaning |
|---|---|
| `currency` | the base currency; **every ticker must trade in it** (one currency per what-if) |
| `initial_cash`, `start`, `end` | the opening deposit and the window (`end: null` = the last cached close) |
| `weights` | fractions, each > 0, summing to at most 1; the rest stays in cash (no leverage, no shorts). Quote a ticker YAML reads as a boolean: `"ON"`, `"YES"`, `"NO"`, `"Y"`, `"N"`, `"OFF"` |
| `rule` | `{kind: calendar, every: month \| quarter \| year}` (first session of each period) or `{kind: threshold, max_deviation: 0.05}` (on the first session, then whenever a weight drifts more than 5 points; a rebalance that would not bring the weights closer to the band, e.g. because one share of a target costs too much, is skipped) |
| `slippage`, `commission` | the same blocks as fts's `venue:` (`flat`; `per_share` = IBKR fixed, `fraction_of_value`) |
| `withholding` | tax on dividends received, also applied to the benchmark (0.30 for a non-US holder) |
| `benchmark`, `risk_free_rate` | as in `client-review`; the rate is an annual fraction (`0.04`, not `4`; `null` = daily ^IRX, USD only) |

- Trades fill at the rebalance day's close, made worse by the slippage. Sells come first, then the buys that cash can pay for, costs included.
- If a ticker has no close on a rebalance day, the rebalance waits for the next session on which all of them trade (counted in a warning). The start moves to the first session on which every ticker has a close.
- Dividends are cash on the **ex-date** (shares held the evening before × amount × (1 − withholding)) and are reinvested at the next rebalance. Splits change the share count, so the value stays continuous on raw prices.
- Known limits: the threshold rule decides and trades on the same close, which is slightly optimistic. Dividends arrive on the ex-date, a few weeks before the pay date. Idle cash earns nothing. Slippage is flat whatever the size. There is no minimum trade size.

The Workbench's **What-if** page runs the same spec.

---

## 9. Account and ledger files

### An account typed by hand (`kind: yaml`)
```yaml
kind: yaml
base_currency: USD
positions:
  - {instrument_id: AAPL, currency: USD, quantity: 10, cost_basis: 150.0}
  - {instrument_id: YPF, provider_symbol: YPFD.BA, currency: ARS, quantity: 100, cost_basis: 12000.0}
cash_balances:
  - {currency: USD, total: 5000.0, available: 5000.0}
  - {currency: ARS, total: 250000.0, available: 250000.0}
```
- `instrument_id` is the broker's name for the holding; `provider_symbol` is the market-data symbol when it differs (YPF in ARS trades as `YPFD.BA`).
- `current_price` may be present but is ignored: positions are valued at the cached market close (section 1). FX comes from the market too (the CCL rate for ARS), never typed by hand.
- `base_currency` is the reporting currency (`USD` or `ARS`) when no ledger is given. With `--ledger` (always for `client-review`), the ledger's `base_currency` is used instead.
- Unknown fields are rejected, so a ledger's `transactions:` can't slip into an account file.

### An IBKR account, read live (`kind: ibkr`)
`examples/ibkr_paper_account.yaml`:
```yaml
kind: ibkr
host: 127.0.0.1
port: 7497        # TWS paper (7496 live; IB Gateway 4002 paper, 4001 live)
client_id: 2      # each connected program needs its own
# account: DU1234567   # only when the login manages several accounts
```
```bash
uv run portfolio-analyser analyze --account examples/ibkr_paper_account.yaml
```
- TWS or IB Gateway must be running and logged in, with the API enabled (TWS: *Configure → API → Settings*). The API has no password: the TWS login is the authentication, so the file holds no secret. A copy that names your account id belongs in `private/`.
- The analyser only reads: it never sends an order. IBKR itself refuses orders only when *Read-Only API* is ticked in TWS (*Configure → API → Settings*), and that blocks every program on that TWS, fts included.
- Only **long stocks and ETFs** can be valued. Options, futures, bonds, FX and short positions stop the report with a list of them (valuing them as shares would be wrong).
- Holdings are valued at the cached market close, like a YAML account, never at IBKR's live price.
- IBKR symbols with a space (`BRK B`) don't match Yahoo's (`BRK-B`): use a YAML account for those.
- IBKR's API only keeps days of trades, so the **history stays a YAML ledger**: `client-review --account <ibkr file> --ledger <your ledger>` checks your ledger against what IBKR holds.

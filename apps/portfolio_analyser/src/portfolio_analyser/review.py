"""The analyser's use cases (W2): one pipeline for every front end.

The CLI and the workbench call these functions, then print or draw what they
return. Nothing here prints or draws, and nothing here calculates: the maths
is `quant_core`, the mapping to it is `data_layer`.

    prepare_history  → cached raw closes + corporate actions
    build_snapshot   → today's holdings valued at the latest common close
    prepare_snapshot → both of the above
    prepare_review   → the snapshot, plus the ledger replayed over a date window,
                       the benchmark and the risk-free rate
    prepare_what_if  → target weights simulated into a hypothetical ledger
                       (`quant_core.rebalance`), replayed the same way (A1)
    load_portfolio   → an account file and a ledger file, combined (M5)
    cash_rows, position_rows → what a front end shows of it
"""

from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Optional, Sequence, Union

import pandas as pd
import yaml
from portfolio_analyser.data_layer.benchmark import (
    benchmark_label,
    benchmark_level,
    treasury_bill_rate,
)
from portfolio_analyser.data_layer.ledger_binding import (
    reconcile_snapshot,
    replay_ledger,
)
from portfolio_analyser.data_layer.market_history import (
    Actions,
    ccl_series,
    fx_context_at,
    fx_symbols,
    history_symbols,
    history_window,
    price_positions,
    usd_per_unit,
    valuation_date,
)
from pydantic import Field
from quant_broker.build import (
    build_account_reader,
    build_ledger_reader,
    load_account_spec,
    load_ledger_spec,
)
from quant_core.analytics import window, window_bound
from quant_core.enums import Currency
from quant_core.ledger import Breaks, replay
from quant_core.models import Account, Benchmark, FXContext, Ledger, Portfolio
from quant_core.rebalance import RebalancePlan, Simulation, simulate

Date = Union[datetime, pd.Timestamp, str, None]

# The committed demo (W2): real tickers, synthetic trades, reconciles exactly.
# The holdings and the history are two files (M5), as with a live account.
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
DEMO_ACCOUNT = EXAMPLES / "demo_account.yaml"
DEMO_LEDGER = EXAMPLES / "demo_ledger.yaml"
# The committed what-if (A1): a 60/40 ETF mix, rebalanced monthly.
DEMO_WHAT_IF = EXAMPLES / "what_if.yaml"


class ReviewError(ValueError):
    """The inputs can't give a review (no ledger, no risk-free rate, ...).
    `breaks` is the reconciliation, when the run got that far, so the CLI can
    still show it."""

    def __init__(self, message: str, breaks: Optional[Breaks] = None):
        super().__init__(message)
        self.breaks = breaks


class QuantityBreakError(ReviewError):
    """Ledger and snapshot disagree on share counts: the run stops (D7)."""

    def __init__(self, breaks: Breaks):
        super().__init__(
            "Ledger and snapshot disagree on share counts: a trade or a split is missing.",
            breaks,
        )


@dataclass(frozen=True)
class HistoryRow:
    """Cache coverage of one symbol; `bars == 0` means no prices."""

    symbol: str
    first: Optional[pd.Timestamp]
    last: Optional[pd.Timestamp]
    bars: int


@dataclass(frozen=True)
class Snapshot:
    portfolio: Portfolio  # positions priced at `as_of`
    as_of: pd.Timestamp
    fx: pd.DataFrame  # USD per unit of each currency, per session
    fx_context: FXContext
    total_value: float
    breaks: Optional[Breaks]  # None without a ledger; quantity breaks raise

    @property
    def ars_per_usd(self) -> Optional[float]:
        """The CCL at the as-of close (ARS per USD), when ARS is held."""
        if Currency.ARS not in self.fx_context.rates:
            return None
        return 1 / self.fx.at[self.as_of, Currency.ARS]


@dataclass(frozen=True)
class CashRow:
    currency: str
    total: float
    available: float
    value_in_base: float


@dataclass(frozen=True)
class PositionRow:
    instrument_id: str
    currency: str
    quantity: float
    cost_basis: float
    close: Optional[float]  # at the snapshot's as-of date
    value_in_base: float  # NaN when unpriced


@dataclass(frozen=True)
class Review:
    snapshot: Snapshot
    values: pd.Series  # windowed ledger replay, base currency
    flows: pd.Series
    dropped: list  # unpriced days inside the window
    benchmark: Optional[pd.Series]  # total-return level, base currency
    benchmark_name: str
    risk_free: Union[float, pd.Series]  # NaN when there are no quotes
    warnings: list = field(default_factory=list)

    @property
    def period(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self.values.index[0], self.values.index[-1]


class WhatIfSpec(RebalancePlan):
    """A what-if (A1): the rebalance plan (weights, rule, slippage, commission,
    dividend `withholding`, also applied to the benchmark), plus where it runs.
    Every target trades in `currency`, which is also the base currency."""

    currency: Currency
    initial_cash: float = Field(..., gt=0)
    start: date
    end: Optional[date] = None  # None: the last cached close
    benchmark: Benchmark = Field(default_factory=Benchmark)
    # annual fraction (0.04, not 4); None: daily ^IRX (USD)
    risk_free_rate: Optional[float] = Field(None, ge=-0.1, lt=1.0)


@dataclass(frozen=True)
class WhatIf:
    """A hypothetical ledger and its replay; the same series a `Review` gives
    the figures, plus what the simulation did."""

    spec: WhatIfSpec
    simulation: Simulation
    values: pd.Series
    flows: pd.Series
    dropped: list
    benchmark: Optional[pd.Series]
    benchmark_name: str
    risk_free: Union[float, pd.Series]
    warnings: list = field(default_factory=list)

    @property
    def period(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        return self.values.index[0], self.values.index[-1]


def load_what_if(path: Union[str, Path]) -> WhatIfSpec:
    """A what-if spec from YAML; unknown fields are rejected."""
    with open(path, encoding="utf-8") as f:
        try:
            data = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ReviewError(f"Bad YAML: {e}") from e
    return WhatIfSpec.model_validate(data)


def load_portfolio(
    account_path: Union[str, Path], ledger_path: Union[str, Path, None] = None
) -> Portfolio:
    """The holdings from an account file (``kind: yaml``, or a broker's
    settings such as ``kind: ibkr``) and, optionally, the history from a
    ledger file, as one portfolio (M5)."""
    account = build_account_reader(load_account_spec(account_path)).get_account()
    ledger = (
        None
        if ledger_path is None
        else build_ledger_reader(load_ledger_spec(ledger_path)).get_ledger()
    )
    return combine(account, ledger)


def combine(account: Account, ledger: Optional[Ledger] = None) -> Portfolio:
    """Positions and cash from the account; transactions, the base currency
    and the benchmark from the ledger, when there is one. Whether they agree is
    ``build_snapshot``'s reconciliation: a quantity break stops the review."""
    if ledger is None:
        return Portfolio(
            timestamp=account.timestamp,
            base_currency=account.base_currency,
            positions=account.positions,
            cash_balances=account.cash_balances,
        )
    return Portfolio(
        timestamp=account.timestamp,
        base_currency=ledger.base_currency,
        positions=account.positions,
        cash_balances=account.cash_balances,
        transactions=ledger.transactions,
        benchmark=ledger.benchmark or Benchmark(),
    )


def cash_rows(snapshot: Snapshot) -> list[CashRow]:
    """Each cash balance, valued in the base currency at the as-of FX."""
    return [
        CashRow(
            currency=cb.currency.value,
            total=cb.total,
            available=cb.available,
            value_in_base=cb.total * snapshot.fx_context.get_rate(cb.currency),
        )
        for cb in snapshot.portfolio.cash_balances
    ]


def position_rows(snapshot: Snapshot) -> list[PositionRow]:
    """Each position at the as-of close, valued in the base currency."""
    return [
        PositionRow(
            instrument_id=p.instrument_id,
            currency=p.currency.value,
            quantity=p.quantity,
            cost_basis=p.cost_basis,
            close=p.current_price,
            value_in_base=p.market_value(snapshot.fx_context),
        )
        for p in snapshot.portfolio.positions
    ]


def prepare_history(
    portfolio: Portfolio,
    db_url: str | None,
    extra_symbols: Sequence[str] = (),
    sources=None,
) -> tuple[pd.DataFrame, Actions]:
    """Cache-backed raw daily closes and corporate actions for everything the
    snapshot and ledger need valuing, plus `extra_symbols` (benchmark,
    risk-free). `sources` are the providers behind the cache (default: Yahoo).
    Prices stay raw; `adjust` on read (PR 2a). `db_url` None means the shared
    cache (`quant_data.db.cache_url`, D18)."""
    symbols = history_symbols(portfolio) | set(extra_symbols)
    return _fetch_history(symbols, *history_window(portfolio), db_url, sources)


def _fetch_history(
    symbols: set[str], start: datetime, end: datetime, db_url: str | None, sources
) -> tuple[pd.DataFrame, Actions]:
    from quant_data.db import cache_url, create_db_session, init_cache
    from quant_data.history import fetch_corporate_actions, fetch_daily_closes
    from quant_data.providers import TieredDataProvider, YFinanceMarketDataProvider

    with create_db_session(cache_url(db_url)) as session:
        init_cache(session.get_bind())
        provider = TieredDataProvider(
            session, list(sources or [YFinanceMarketDataProvider()])
        )
        closes = fetch_daily_closes(provider, symbols, start, end)
        return closes, fetch_corporate_actions(provider, symbols)


def history_rows(portfolio: Portfolio, closes: pd.DataFrame) -> list[HistoryRow]:
    rows = []
    for symbol in sorted(history_symbols(portfolio)):
        series = closes[symbol].dropna() if symbol in closes else pd.Series(dtype=float)
        if series.empty:
            rows.append(HistoryRow(symbol, None, None, 0))
        else:
            rows.append(
                HistoryRow(symbol, series.index[0], series.index[-1], len(series))
            )
    return rows


def build_snapshot(
    portfolio: Portfolio, closes: pd.DataFrame, actions: Actions
) -> Snapshot:
    """Value the holdings at the latest session with every price and FX rate,
    and reconcile the ledger (if any) against them. Raises MissingFXRateError,
    ValueError (no price) or QuantityBreakError."""
    fx = usd_per_unit(ccl_series(closes, actions), closes.index)
    as_of = valuation_date(portfolio, closes, fx)
    fx_context = fx_context_at(portfolio, fx, as_of)
    price_positions(portfolio, closes, as_of)
    breaks = None
    if portfolio.transactions:
        breaks = reconcile_snapshot(portfolio, closes, actions, as_of)
        if not breaks.ok:
            raise QuantityBreakError(breaks)
    return Snapshot(
        portfolio=portfolio,
        as_of=as_of,
        fx=fx,
        fx_context=fx_context,
        total_value=portfolio.total_value(fx_context),
        breaks=breaks,
    )


def prepare_snapshot(
    portfolio: Portfolio, db_url: str | None, sources=None
) -> Snapshot:
    closes, actions = prepare_history(portfolio, db_url, sources=sources)
    return build_snapshot(portfolio, closes, actions)


def prepare_review(
    portfolio: Portfolio,
    db_url: str | None,
    *,
    benchmark_symbol: Optional[str] = None,
    risk_free_rate: Optional[float] = None,
    withholding: float = 0.0,
    start: Date = None,
    end: Date = None,
    sources=None,
) -> Review:
    """
    The ledger replayed day by day, valued at market, from the last close
    before `start` to `end` (default: the whole ledger up to the as-of date).
    KPIs rebase on that window; reconciliation is always at the as-of date.
    `risk_free_rate` is an annual fraction; None means the daily T-bill (^IRX),
    which only a USD portfolio may use.
    """
    if not portfolio.transactions:
        raise ReviewError(
            "client-review needs a transactions ledger: performance is rebuilt "
            "day by day from it, never back-cast from today's holdings."
        )
    _check_risk_free(portfolio.base_currency, risk_free_rate)
    benchmark = (
        portfolio.benchmark
        if benchmark_symbol is None
        else Benchmark(symbol=benchmark_symbol)
    )
    extra = _reference_symbols(benchmark, risk_free_rate)
    closes, actions = prepare_history(portfolio, db_url, extra, sources)
    snapshot = build_snapshot(portfolio, closes, actions)

    try:
        replayed = replay_ledger(
            portfolio, closes, actions, snapshot.fx, snapshot.as_of
        )
        warnings = _clip_warnings(replayed.values.index, start, end)
        values, flows = window(replayed.values, replayed.flows, start, end)
    except ValueError as e:
        raise ReviewError(str(e), snapshot.breaks) from e
    dropped = [d for d in replayed.dropped if values.index[0] <= d <= values.index[-1]]
    level, risk_free = _benchmark_and_risk_free(
        closes,
        actions,
        benchmark,
        snapshot.fx,
        portfolio.base_currency,
        withholding,
        risk_free_rate,
        warnings,
    )
    return Review(
        snapshot=snapshot,
        values=values,
        flows=flows,
        dropped=dropped,
        benchmark=level,
        benchmark_name=benchmark_label(benchmark, withholding),
        risk_free=risk_free,
        warnings=warnings,
    )


def prepare_what_if(spec: WhatIfSpec, db_url: str | None, sources=None) -> WhatIf:
    """
    Target weights simulated into a hypothetical ledger from `spec.start` to
    `spec.end` (`quant_core.rebalance.simulate`: whole shares at each
    rebalance day's close, slippage and commission from `quant_core.fills`,
    dividends as cash), then replayed and benchmarked like `prepare_review`.
    The only external flow is the opening deposit.
    """
    _check_risk_free(spec.currency, spec.risk_free_rate)
    targets = list(spec.weights)
    symbols = set(targets) | set(
        _reference_symbols(spec.benchmark, spec.risk_free_rate)
    )
    symbols |= fx_symbols({spec.currency, spec.benchmark.currency})
    start = datetime.combine(spec.start, datetime.min.time(), timezone.utc)
    end = datetime.now(timezone.utc)
    if spec.end is not None:
        end = datetime.combine(spec.end, datetime.max.time(), timezone.utc)
    closes, actions = _fetch_history(symbols, start, end, db_url, sources)

    missing = [s for s in targets if s not in closes or closes[s].isna().all()]
    if missing:
        raise ReviewError(f"No cached or vendor prices for {', '.join(missing)}.")
    inside = closes[
        (closes.index >= pd.Timestamp(start)) & (closes.index <= pd.Timestamp(end))
    ]
    calendar = inside.index[inside[targets].notna().any(axis=1)]
    try:
        sim = simulate(
            spec,
            inside.loc[calendar, targets],
            actions,
            spec.currency,
            spec.initial_cash,
        )
        dates = calendar[calendar >= sim.start]
        # One currency: every line is in the base currency, at rate 1.
        replayed = replay(
            sim.transactions,
            inside[targets],
            pd.DataFrame({spec.currency: 1.0}, index=dates),
            actions,
            dates,
        )
    except ValueError as e:
        raise ReviewError(str(e)) from e

    warnings = []
    if sim.start.date() > spec.start:
        warnings.append(
            f"Starts on {sim.start.date()}, the first session on which "
            f"{', '.join(targets)} all have a close."
        )
    if sim.postponed:
        warnings.append(
            f"{sim.postponed} rebalance(s) waited for a session on which every "
            "target had a close."
        )
    fx = usd_per_unit(ccl_series(closes, actions), closes.index)
    level, risk_free = _benchmark_and_risk_free(
        closes,
        actions,
        spec.benchmark,
        fx,
        spec.currency,
        spec.withholding,
        spec.risk_free_rate,
        warnings,
    )
    return WhatIf(
        spec=spec,
        simulation=sim,
        values=replayed.values,
        flows=replayed.flows,
        dropped=replayed.dropped,
        benchmark=level,
        benchmark_name=benchmark_label(spec.benchmark, spec.withholding),
        risk_free=risk_free,
        warnings=warnings,
    )


def _check_risk_free(base: Currency, risk_free_rate: Optional[float]) -> None:
    if risk_free_rate is None and base is not Currency.USD:
        raise ReviewError(
            f"Base currency {base.value}: the US T-bill is not its risk-free "
            "rate. Pass one as an annual fraction (--risk-free-rate, or "
            "risk_free_rate: in a what-if spec)."
        )


def _reference_symbols(
    benchmark: Benchmark, risk_free_rate: Optional[float]
) -> list[str]:
    from quant_data.reference import RISK_FREE_SYMBOL

    return [benchmark.symbol] + ([RISK_FREE_SYMBOL] if risk_free_rate is None else [])


def _benchmark_and_risk_free(
    closes: pd.DataFrame,
    actions: Actions,
    benchmark: Benchmark,
    fx: pd.DataFrame,
    base: Currency,
    withholding: float,
    risk_free_rate: Optional[float],
    warnings: list[str],
) -> tuple[Optional[pd.Series], Union[float, pd.Series]]:
    """The benchmark's total-return level in `base` and the risk-free rate
    (the given annual fraction, else ^IRX); a missing one is a warning."""
    from quant_data.reference import RISK_FREE_SYMBOL

    level = benchmark_level(closes, actions, benchmark, fx, base, withholding)
    if level is None:
        warnings.append(
            f"No prices for benchmark {benchmark.symbol}: "
            "benchmark statistics are n/a."
        )
    risk_free = risk_free_rate
    if risk_free is None:
        risk_free = treasury_bill_rate(closes)
        if risk_free is None:
            warnings.append(
                f"No {RISK_FREE_SYMBOL} quotes: Sharpe, Sortino, alpha "
                "and beta are n/a (or pass a risk-free rate)."
            )
            risk_free = float("nan")
    return level, risk_free


def _clip_warnings(index: pd.DatetimeIndex, start: Date, end: Date) -> list[str]:
    """A window reaching outside the ledger is trimmed to it, with a warning (Q3)."""
    warnings = []
    if len(index) == 0:
        return warnings
    if start is not None and window_bound(start, index) < index[0]:
        warnings.append(
            f"Window starts at {index[0].date()}, the first valued ledger day."
        )
    if end is not None and window_bound(end, index, end=True) > index[-1]:
        warnings.append(f"Window ends at {index[-1].date()}, the valuation date.")
    return warnings

from datetime import date, datetime, timezone
from typing import Dict, Iterable, List, Literal, Mapping, Optional, Tuple, Union

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Annotated

from .enums import (
    AssetType,
    BarType,
    CorporateActionType,
    Currency,
    Geography,
    OrderPurpose,
    OrderSide,
    OrderStatus,
    OrderType,
    RateType,
    TransactionType,
)


class MissingFXRateError(Exception):
    pass


class FXContext(BaseModel):
    base_currency: Currency
    rates: Mapping[Currency, float] = Field(default_factory=dict)

    def get_rate(self, target_currency: Currency) -> float:
        if target_currency == self.base_currency:
            return 1.0

        if target_currency not in self.rates:
            raise MissingFXRateError(
                f"Missing FX rate to convert {target_currency.value} to {self.base_currency.value}"
            )

        return self.rates[target_currency]


# --- 1. Instrument Taxonomy (Composition) ---


class TradFiDetails(BaseModel):
    type: Literal["tradfi"] = "tradfi"
    asset_type: AssetType
    geography: Geography
    industry: str
    currency: str


class PredictionMarketDetails(BaseModel):
    type: Literal["prediction"] = "prediction"
    end_date: datetime
    resolution_source: str


InstrumentDetails = Annotated[
    Union[TradFiDetails, PredictionMarketDetails], Field(discriminator="type")
]


class Instrument(BaseModel):
    instrument_id: str
    name: str
    details: InstrumentDetails


# --- 2. Live & Historical Holdings ---


class Position(BaseModel):
    instrument_id: str
    currency: Currency = Field(default=Currency.USD)
    outcome: Optional[str] = None
    quantity: float
    cost_basis: float = Field(..., ge=0)
    current_price: Optional[float] = Field(None, ge=0)
    # Market-data symbol when it differs from the broker's id (e.g. YPF in ARS -> YPFD.BA).
    provider_symbol: Optional[str] = None

    @property
    def market_symbol(self) -> str:
        return self.provider_symbol or self.instrument_id

    def market_value(self, fx_context: "FXContext") -> float:
        """In the base currency. An unpriced position is NaN, never 0."""
        price = float("nan") if self.current_price is None else self.current_price
        return price * self.quantity * fx_context.get_rate(self.currency)


class CashBalance(BaseModel):
    currency: Currency
    total: float
    available: float


class OrderRequest(BaseModel):
    instrument_id: str
    side: OrderSide
    quantity: float = Field(..., gt=0)
    price: float = Field(..., gt=0)
    order_type: OrderType = Field(OrderType.LIMIT)
    outcome: Optional[str] = None
    # Entry or exit (M5): picks the venue's order style. Required, so an exit
    # can never quietly get the entry's limit.
    purpose: OrderPurpose


# A listing is one instrument in one currency: YPF in ARS and YPF in USD are
# different holdings with different prices (PR 2b, D13).
Listing = Tuple[str, Currency]


def listing_symbols(items: Iterable["Position | Transaction"]) -> Dict[Listing, str]:
    """One market symbol per listing across positions and ledger lines."""
    symbols: Dict[Listing, str] = {}
    for item in items:
        if item.instrument_id is None:
            continue
        key = (item.instrument_id, item.currency)
        symbol = item.market_symbol
        if symbols.setdefault(key, symbol) != symbol:
            raise ValueError(
                f"Listing {key[0]} in {key[1].value} maps to two market symbols: "
                f"{symbols[key]} and {symbol}."
            )
    return symbols


class Benchmark(BaseModel):
    """What a portfolio is compared against (PR 7): a listing and its currency."""

    model_config = ConfigDict(extra="forbid")

    symbol: str = "SPY"
    currency: Currency = Currency.USD


class Portfolio(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    base_currency: Currency = Field(default=Currency.USD)
    positions: List[Position]
    cash_balances: List[CashBalance]
    open_orders: List[OrderRequest] = Field(default_factory=list)
    # Hand-written ledger (PR 2b). Empty means "snapshot only".
    transactions: List["Transaction"] = Field(default_factory=list)
    benchmark: Benchmark = Field(default_factory=Benchmark)

    @model_validator(mode="after")
    def _ledger_is_consistent(self) -> "Portfolio":
        listing_symbols([*self.positions, *self.transactions])
        if self.transactions:
            first_day = min(t.date for t in self.transactions)
            opening = {TransactionType.DEPOSIT, TransactionType.TRANSFER_IN}
            if not any(
                t.type in opening for t in self.transactions if t.date == first_day
            ):
                raise ValueError(
                    "The ledger must start with a deposit or transfer_in: the first "
                    "valued day needs something to value."
                )
        return self

    def total_value(self, fx_context: "FXContext") -> float:
        """Market value in the base currency; NaN if any position is unpriced."""
        val = 0.0
        for p in self.positions:
            val += p.market_value(fx_context)
        for cb in self.cash_balances:
            rate = fx_context.get_rate(cb.currency)
            val += cb.total * rate
        return val


class Account(BaseModel):
    """What an account holds right now (M5, ``AccountReader``): positions and
    cash, no history."""

    model_config = ConfigDict(extra="forbid")

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    base_currency: Currency = Field(default=Currency.USD)
    positions: List[Position] = Field(default_factory=list)
    cash_balances: List[CashBalance] = Field(default_factory=list)


class Ledger(BaseModel):
    """What happened in an account (M5, ``LedgerReader``): its transactions.
    ``benchmark`` is the comparison the ledger's owner chose, if any."""

    model_config = ConfigDict(extra="forbid")

    base_currency: Currency = Field(default=Currency.USD)
    transactions: List["Transaction"]
    benchmark: Optional[Benchmark] = None


# --- 3. Ledger & Operational Logs ---


_TRADES = {TransactionType.BUY, TransactionType.SELL}
_TRANSFERS = {TransactionType.TRANSFER_IN, TransactionType.TRANSFER_OUT}
_CASH_ONLY = {TransactionType.DEPOSIT, TransactionType.WITHDRAWAL}


class Transaction(BaseModel):
    """
    One hand-typed ledger line (PR 2b). Every number is positive; ``type``
    gives the direction. ``date`` is the exchange's local trade date (the pay
    date for a dividend); the event is in that day's close.
    """

    model_config = ConfigDict(extra="forbid")

    date: date
    type: TransactionType
    currency: Currency
    instrument_id: Optional[str] = None
    # Market-data symbol when it differs from the broker's id (as Position).
    provider_symbol: Optional[str] = None
    quantity: Optional[float] = Field(None, gt=0)  # shares
    price: Optional[float] = Field(None, gt=0)  # raw, per share, in `currency`
    amount: Optional[float] = Field(None, gt=0)  # cash, in `currency`
    fees: float = Field(0.0, ge=0)  # commission on a trade, in `currency`
    note: Optional[str] = None

    @property
    def market_symbol(self) -> str:
        return self.provider_symbol or self.instrument_id

    @property
    def listing(self) -> "Listing":
        return (self.instrument_id, self.currency)

    @model_validator(mode="after")
    def _fields_per_type(self) -> "Transaction":
        t = self.type
        if t is TransactionType.SPLIT:
            raise ValueError(
                "split lines are not accepted: splits come from the cached corporate "
                "actions (PR 2a), so typing them would count them twice."
            )
        if t is TransactionType.COUPON:
            raise ValueError(
                "coupon lines are not accepted yet: bonds have no price source (PR 2c)."
            )
        if t in _TRADES:
            required, forbidden = ("instrument_id", "quantity", "price"), ("amount",)
        elif t in _TRANSFERS:
            required, forbidden = ("instrument_id", "quantity"), ("price", "amount")
        elif t in _CASH_ONLY:
            required = ("amount",)
            forbidden = ("instrument_id", "quantity", "price")
        elif t is TransactionType.DIVIDEND:
            required, forbidden = ("instrument_id", "amount"), ("quantity", "price")
        else:  # FEE: may name the instrument it relates to
            required, forbidden = ("amount",), ("quantity", "price")
        for field in required:
            if getattr(self, field) is None:
                raise ValueError(f"{t.value} needs {field}.")
        for field in forbidden:
            if getattr(self, field) is not None:
                raise ValueError(f"{t.value} must not have {field}.")
        if t not in _TRADES and self.fees:
            raise ValueError(f"{t.value} must not have fees; type a fee line instead.")
        if self.provider_symbol and self.instrument_id is None:
            raise ValueError("provider_symbol needs instrument_id.")
        return self


class ExecutionResult(BaseModel):
    order_id: str
    status: OrderStatus
    filled_quantity: float = Field(..., ge=0)
    avg_price: float = Field(..., ge=0)
    # Commission on the filled quantity, in the quote currency: a cost, not a
    # cash flow. 0.0 for a venue that reports none.
    fees: float = Field(0.0, ge=0)
    timestamp: datetime
    order_type: OrderType = Field(OrderType.LIMIT)


# --- 4. Market Data (Data Ingestion) ---


class PriceLevel(BaseModel):
    price: float = Field(..., gt=0)
    quantity: float = Field(..., ge=0)


class OrderBook(BaseModel):
    bids: List[PriceLevel]
    asks: List[PriceLevel]


class Trade(BaseModel):
    price: float = Field(..., gt=0)
    quantity: float = Field(..., gt=0)
    timestamp: datetime
    side: OrderSide
    outcome: Optional[str] = None


class BarData(BaseModel):
    timestamp: datetime
    open: float = Field(..., gt=0)
    high: float = Field(..., gt=0)
    low: float = Field(..., gt=0)
    close: float = Field(..., gt=0)
    volume: float = Field(..., ge=0)
    bar_type: BarType
    interval: Optional[str] = None
    ticks_count: int = Field(..., ge=1)
    dollar_volume: float = Field(..., ge=0)


class MarketData(BaseModel):
    instrument_id: str
    order_book: Optional[OrderBook] = None
    recent_trades: Optional[List[Trade]] = None
    details: Instrument
    recent_bars: List[BarData] = Field(default_factory=list)


class MarketDataRequest(BaseModel):
    instrument_id: str
    interval: str
    count: int = 100
    start_date: Optional[datetime] = None
    end_date: Optional[datetime] = None
    include_order_book: bool = True
    include_trades: bool = True

    def resolve_bounds(self) -> tuple[datetime, datetime]:
        import re
        from datetime import timedelta

        end = self.end_date or datetime.now(timezone.utc)
        if self.start_date:
            return self.start_date, end

        match = re.match(r"(\d+)([a-zA-Z]+)", self.interval)
        if not match:
            return end - timedelta(days=self.count), end

        val, unit = int(match.group(1)), match.group(2).lower()
        if unit in ["m", "min"]:
            delta = timedelta(minutes=val * self.count * 1.1)
        elif unit in ["h", "hr"]:
            delta = timedelta(hours=val * self.count * 1.5)
        elif unit in ["d", "day"]:
            delta = timedelta(days=int(val * self.count * 1.5))
        elif unit in ["w", "wk"]:
            delta = timedelta(weeks=val * self.count)
        else:
            delta = timedelta(days=self.count)

        return end - delta, end


class RateLimit(BaseModel):
    """
    A provider's declared request budget, enforced in one place
    (``quant_data.providers.throttle``): at most one call per
    ``min_interval_s``, and on a rate-limit error ``max_retries`` retries with
    exponential backoff ``backoff_s * 2**k``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_interval_s: float = Field(..., ge=0)
    max_retries: int = Field(..., ge=0)
    backoff_s: float = Field(..., ge=0)


# --- 5. Additional Domain Models ---


class FXRate(BaseModel):
    base_currency: Currency
    quote_currency: Currency
    rate_type: RateType
    rate: float = Field(..., gt=0)
    timestamp: datetime


class CorporateAction(BaseModel):
    """
    A split or dividend as the vendor reports it, in raw (as-paid) terms.

    ``ex_date``: the first session on which the shares trade without the
    entitlement. Only its calendar date in the exchange's local zone matters;
    bars on or after it are in new share units. ``ratio``: new shares per old
    share (10:1 split -> 10.0; 1:10 reverse split -> 0.1), as ``yf.Ticker.splits``
    reports it. ``amount``: cash per *old* share, before any later split.
    """

    model_config = ConfigDict(extra="forbid")

    instrument_id: str
    action_type: CorporateActionType
    ex_date: datetime
    record_date: Optional[datetime] = None
    payable_date: Optional[datetime] = None
    amount: Optional[float] = Field(None, ge=0)
    ratio: Optional[float] = Field(None, gt=0)

    @model_validator(mode="after")
    def _required_fields_per_type(self) -> "CorporateAction":
        if self.action_type is CorporateActionType.SPLIT and self.ratio is None:
            raise ValueError("A split needs a ratio (new shares per old share).")
        if self.action_type is CorporateActionType.DIVIDEND and self.amount is None:
            raise ValueError("A dividend needs an amount per share.")
        return self


class DrawdownEpisode(BaseModel):
    """A peak-to-recovery excursion below the high-water mark."""

    peak: datetime
    trough: datetime
    recovery: Optional[datetime] = Field(
        None, description="First new high after the trough; None if still underwater."
    )
    depth: float = Field(..., le=0, description="Trough drawdown as a fraction (<= 0).")
    duration_days: float = Field(
        ..., ge=0, description="Peak to recovery (or to last observation)."
    )


class PerformanceMetrics(BaseModel):
    """
    Backward-looking KPIs. Returns are decimal fractions (0.05 == 5%);
    percentage formatting is a presentation concern. Statistics that are
    undefined for the input (e.g. Sharpe on < 2 daily returns) are NaN, never 0.0.
    """

    model_config = ConfigDict(extra="forbid")

    total_return: float = Field(float("nan"), description="Cumulative TWR.")
    cagr: float = Field(float("nan"), description="Annualised TWR.")
    volatility: float = Field(float("nan"), description="Annualised volatility.")
    sharpe_ratio: float = Field(float("nan"), description="Annualised Sharpe ratio.")
    sortino_ratio: float = Field(float("nan"), description="Annualised Sortino ratio.")
    calmar_ratio: float = Field(float("nan"), description="CAGR / |max drawdown|.")
    max_drawdown: float = Field(
        float("nan"), description="Maximum peak-to-trough drawdown (<= 0)."
    )
    time_underwater_days: float = Field(
        float("nan"), description="Longest time below the high-water mark (days)."
    )
    win_rate: float = Field(
        float("nan"), description="Fraction of closed round trips with positive PnL."
    )
    total_trades: int = Field(0, description="Total filled trade executions count.")
    unpriced_obs: int = Field(
        0, description="Valuations missing (NaN), skipped and chained across."
    )


def _nan(description: str):
    return Field(float("nan"), description=description)


class BenchmarkMetrics(BaseModel):
    """
    Portfolio vs benchmark on aligned daily returns (PR 7). Fractions, NaN
    when undefined or below the minimum sample; ``n_obs`` is always reported.
    Alpha is arithmetic (daily intercept x periods per year), not a CAGR gap.
    """

    model_config = ConfigDict(extra="forbid")

    n_obs: int = Field(0, description="Aligned daily returns.")
    hac_lags: Optional[int] = Field(None, description="Newey-West lags used.")
    alpha: float = _nan("Annualised Jensen's alpha on excess returns.")
    alpha_se: float = _nan("HAC standard error of alpha (annualised).")
    alpha_ci_low: float = _nan("Lower bound of alpha's confidence interval.")
    alpha_ci_high: float = _nan("Upper bound of alpha's confidence interval.")
    beta: float = _nan("Slope on benchmark excess returns.")
    beta_se: float = _nan("HAC standard error of beta.")
    beta_ci_low: float = _nan("Lower bound of beta's confidence interval.")
    beta_ci_high: float = _nan("Upper bound of beta's confidence interval.")
    dimson_beta: float = _nan("Beta + lag-1 beta: corrects non-synchronous prices.")
    r_squared: float = _nan("Squared correlation of the daily returns.")
    up_capture: float = _nan("Geometric up-market capture ratio.")
    down_capture: float = _nan("Geometric down-market capture ratio.")
    information_ratio: float = _nan("Annualised active return / tracking error.")
    min_obs: Optional[int] = Field(
        None, description="Minimum sample used (obs); None when never computed."
    )


class ForecastEvaluation(BaseModel):
    """
    Out-of-sample check of a one-step-ahead variance forecast h_t against the
    realised squared return r_t² (PR 10). NaN below the minimum sample; ``n``
    is always reported. The squared return is a noisy proxy, so the
    Mincer-Zarnowitz R² is low by construction: judge a forecast by QLIKE
    against a baseline on the same days, and by slope / z-std near 1.
    """

    model_config = ConfigDict(extra="forbid")

    n: int = Field(0, description="Days with both a forecast and a return.")
    qlike: float = _nan("Mean QLIKE loss r²/h + ln h (lower is better).")
    mz_intercept: float = _nan("Mincer-Zarnowitz intercept (annualised variance).")
    mz_slope: float = _nan("Mincer-Zarnowitz slope of r² on h (ideal 1).")
    mz_slope_se: float = _nan("HAC standard error of the slope.")
    mz_r_squared: float = _nan("R² of the Mincer-Zarnowitz regression.")
    hac_lags: Optional[int] = Field(None, description="Newey-West lags used.")
    z_std: float = _nan(
        "RMS of standardized returns r / sqrt(h), about zero (ideal 1)."
    )


class VolForecastMetrics(BaseModel):
    """
    EWMA (RiskMetrics) volatility forecast on daily wealth-index returns and
    its out-of-sample evaluation against a rolling one-year baseline, both
    scored on the same days (PR 10). Volatilities are annualised fractions.
    """

    model_config = ConfigDict(extra="forbid")

    lam: float = _nan("EWMA decay factor (weight of yesterday's variance).")
    n_obs: int = Field(0, description="Daily returns.")
    min_obs: Optional[int] = Field(
        None, description="Minimum sample used (obs); None when never computed."
    )
    forecast_vol: float = _nan("Next-day EWMA volatility, annualised.")
    baseline_window: int = Field(0, description="Baseline window (obs, ~1 year).")
    horizon: int = Field(0, description="Realised-vol window (obs, ~1 month).")
    ewma: ForecastEvaluation = Field(default_factory=ForecastEvaluation)
    baseline: ForecastEvaluation = Field(default_factory=ForecastEvaluation)


class ForecastMetrics(BaseModel):
    """
    Out-of-sample score of a return forecast (R1): rank IC (Spearman) with its
    Newey-West SE, IC decay and the directional hit rate. NaN when undefined
    (constant predictions) or below ``min_obs`` pairs; ``n_obs`` is always set.
    """

    model_config = ConfigDict(extra="forbid")

    n_obs: int = Field(0, description="Pairs with both a prediction and a target.")
    min_obs: Optional[int] = Field(
        None, description="Minimum sample used (pairs); None when never computed."
    )
    horizon: int = Field(0, description="Forecast horizon (bars).")
    rank_ic: float = _nan("Spearman correlation of predictions and targets.")
    rank_ic_se: float = _nan("Standard error of the rank IC.")
    se_method: Literal["newey_west"] = Field(
        "newey_west", description="How rank_ic_se was computed."
    )
    hac_lags: Optional[int] = Field(None, description="Newey-West lags used.")
    hit_rate: float = _nan("Share of pairs whose signs agree (zeros left out).")
    hit_n: int = Field(0, description="Pairs scored by the hit rate.")
    ic_decay: Dict[int, float] = Field(
        default_factory=dict,
        description="Rank IC of prediction i against target i + lag, by lag.",
    )


class FoldICSummary(BaseModel):
    """
    Rank ICs across walk-forward folds (D11, D12). NaN folds are left out and
    counted in ``n_undefined``. One fold gives a mean but NaN std, SE and IR.
    """

    model_config = ConfigDict(extra="forbid")

    n_folds: int = Field(0, description="Folds with a defined IC.")
    n_undefined: int = Field(0, description="Folds whose IC was NaN.")
    mean: float = _nan("Mean fold IC.")
    median: float = _nan("Median fold IC.")
    std: float = _nan("Standard deviation of fold ICs (ddof=1).")
    se: float = _nan("Standard error of the mean fold IC.")
    se_method: Literal["fold_std"] = Field(
        "fold_std", description="SE = std(fold ICs, ddof=1) / sqrt(n_folds)."
    )
    ir: float = _nan("Mean / std of fold ICs (IC information ratio).")
    share_positive: float = _nan("Fraction of folds with a positive IC.")


Ledger.model_rebuild()

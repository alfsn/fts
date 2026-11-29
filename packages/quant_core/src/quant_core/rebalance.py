"""
Rebalancing to target weights, and the what-if simulation built on it (A1).

A rule says *when* to rebalance; ``simulate`` turns target weights, a rule,
raw daily closes and corporate actions into ordinary ledger lines
(``Transaction``), which ``ledger.replay`` values like any hand-typed ledger.
Conventions (plan A1-D1..D9):

- One currency: every target trades in the simulation's currency.
- A rebalance fills at that session's raw close, made worse by the slippage,
  and pays the commission (``quant_core.fills``, the same rules as fts's
  simulated venue). Whole shares only; what is left stays in cash.
- A trade needs a real close for every target that day; otherwise the
  rebalance waits for the next session where all of them trade.
- Dividends are cash on the ex-date and splits change the share count, both
  through ``analytics.corporate_actions`` (one home for corporate actions).

Money is in the simulation's currency; weights and rates are fractions.
"""

import math
from dataclasses import dataclass, field
from typing import Annotated, Dict, List, Literal, Mapping, Optional, Sequence, Union

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .analytics.corporate_actions import dividends_per_share, split_ratios
from .enums import Currency, OrderSide, TransactionType
from .fills import CommissionModel, SlippageModel
from .ledger import cash_change, forward_fill
from .models import CorporateAction, Transaction

WEIGHT_TOLERANCE = 1e-9
_TRADES = (TransactionType.BUY, TransactionType.SELL)
_SHARE_EPSILON = 1e-9  # 59.9999999 shares is 60, not 59


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- When to rebalance -------------------------------------------------------


class CalendarRebalance(_Rule):
    """On the first session of every month, quarter or year (and on the first
    session of the simulation)."""

    kind: Literal["calendar"] = "calendar"
    every: Literal["month", "quarter", "year"]

    def due(
        self,
        day: pd.Timestamp,
        last: Optional[pd.Timestamp],
        weights: Mapping[str, float],
        targets: Mapping[str, float],
    ) -> bool:
        if last is None:
            return True
        freq = {"month": "M", "quarter": "Q", "year": "Y"}[self.every]
        return _naive(day).to_period(freq) != _naive(last).to_period(freq)


class ThresholdRebalance(_Rule):
    """Whenever a weight is more than ``max_deviation`` (a fraction: 0.05 =
    5 points) away from its target. A target not held counts as weight 0; a
    NaN weight (unpriced) counts as a deviation."""

    kind: Literal["threshold"] = "threshold"
    max_deviation: float = Field(..., gt=0.0, lt=1.0)

    def due(
        self,
        day: pd.Timestamp,
        last: Optional[pd.Timestamp],
        weights: Mapping[str, float],
        targets: Mapping[str, float],
    ) -> bool:
        for symbol in set(weights) | set(targets):
            gap = weights.get(symbol, 0.0) - targets.get(symbol, 0.0)
            if not abs(gap) <= self.max_deviation:
                return True
        return False


RebalanceRule = Annotated[
    Union[CalendarRebalance, ThresholdRebalance], Field(discriminator="kind")
]


def _naive(stamp: pd.Timestamp) -> pd.Timestamp:
    return stamp.tz_localize(None) if stamp.tz is not None else stamp


class RebalancePlan(_Rule):
    """Target weights (each > 0, summing to at most 1: the rest is cash), when
    to go back to them, and what a trade costs. No defaults, as in ``fills``."""

    weights: Dict[str, float]
    rule: RebalanceRule
    slippage: SlippageModel
    commission: CommissionModel
    withholding: float = Field(..., ge=0.0, lt=1.0)  # tax on dividends received

    @field_validator("weights")
    @classmethod
    def _weights_are_long_only(cls, weights: Dict[str, float]) -> Dict[str, float]:
        if not weights:
            raise ValueError("weights: name at least one symbol.")
        for symbol, weight in weights.items():
            if not 0 < weight <= 1:
                raise ValueError(
                    f"weights: {symbol} is {weight}; each must be in (0, 1]."
                )
        total = sum(weights.values())
        if total > 1 + WEIGHT_TOLERANCE:
            raise ValueError(f"weights sum to {total:g}; at most 1 (no leverage).")
        return weights


# --- The simulation ----------------------------------------------------------


@dataclass
class Simulation:
    transactions: List[Transaction]  # deposit, trades, dividends: a ledger
    start: pd.Timestamp  # first session where every target has a close
    rebalance_days: List[pd.Timestamp] = field(default_factory=list)
    postponed: int = 0  # rebalances delayed by a missing close
    commission_paid: float = 0.0
    slippage_cost: float = 0.0  # Σ quantity × |fill − close|
    final_quantity: Dict[str, float] = field(default_factory=dict)
    final_cash: float = 0.0

    @property
    def trades(self) -> int:
        return sum(t.type in _TRADES for t in self.transactions)


def simulate(
    plan: RebalancePlan,
    closes: pd.DataFrame,
    actions: Mapping[str, Sequence[CorporateAction]],
    currency: Currency,
    initial_cash: float,
) -> Simulation:
    """
    Deposit ``initial_cash`` on the first session where every target has a
    close, then rebalance by ``plan`` up to the last session of ``closes``
    (raw daily closes, one column per target symbol; its index is the
    calendar). Returns the ledger lines and what they cost.
    """
    if not initial_cash > 0:
        raise ValueError(f"initial_cash must be positive, got {initial_cash}.")
    symbols = list(plan.weights)
    missing = [s for s in symbols if s not in closes.columns]
    if missing:
        raise ValueError(f"No prices for {', '.join(missing)}.")
    raw = closes[symbols].sort_index()
    if raw.empty:
        raise ValueError("No sessions in the window.")
    priced = raw.notna().all(axis=1).to_numpy()
    if not priced.any():
        raise ValueError(f"{', '.join(symbols)} never all trade on one session.")
    first = int(priced.argmax())
    raw = raw.iloc[first:]
    priced = priced[first:]
    dates = raw.index
    valued = forward_fill(raw, dates)  # weights between trades, as the replay values
    ratios = {s: split_ratios(dates, actions.get(s, ())).to_numpy() for s in symbols}
    dividends = {
        s: dividends_per_share(dates, actions.get(s, ()), plan.withholding).to_numpy()
        for s in symbols
    }

    sim = Simulation(transactions=[], start=dates[0])
    held = {s: 0.0 for s in symbols}
    cash = 0.0

    def book(line: Transaction) -> None:
        nonlocal cash
        sim.transactions.append(line)
        cash += cash_change(line)

    book(
        Transaction(
            date=dates[0].date(),
            type=TransactionType.DEPOSIT,
            currency=currency,
            amount=initial_cash,
        )
    )
    last: Optional[pd.Timestamp] = None
    waiting = False
    for i, day in enumerate(dates):
        for s in symbols:
            paid = held[s] * dividends[s][i]  # shares at the previous close
            if paid > 0:
                book(
                    Transaction(
                        date=day.date(),
                        type=TransactionType.DIVIDEND,
                        currency=currency,
                        instrument_id=s,
                        amount=paid,
                    )
                )
            held[s] = float(held[s] * ratios[s][i])
        prices = valued.iloc[i]
        worth = {s: held[s] * prices[s] if held[s] else 0.0 for s in symbols}
        value = cash + sum(worth.values())
        weights = {s: worth[s] / value for s in symbols}
        if not (waiting or plan.rule.due(day, last, weights, plan.weights)):
            continue
        if not priced[i]:
            if not waiting:
                sim.postponed += 1
            waiting = True
            continue
        for line in _rebalance(plan, raw.iloc[i], held, cash, day, currency, sim):
            book(line)
            sign = 1.0 if line.type is TransactionType.BUY else -1.0
            held[line.instrument_id] += sign * line.quantity
        sim.rebalance_days.append(day)
        last, waiting = day, False

    sim.final_quantity, sim.final_cash = dict(held), cash
    return sim


def _rebalance(
    plan: RebalancePlan,
    close: pd.Series,
    held: Mapping[str, float],
    cash: float,
    day: pd.Timestamp,
    currency: Currency,
    sim: Simulation,
) -> List[Transaction]:
    """Sells first, then the buys that cash can pay for (costs included)."""
    value = cash + sum(held[s] * close[s] for s in held)
    target = {
        s: math.floor(w * value / close[s] + _SHARE_EPSILON)
        for s, w in plan.weights.items()
    }
    lines: List[Transaction] = []

    def trade(symbol: str, side: OrderSide, quantity: float) -> Transaction:
        fill = plan.slippage.apply(side, close[symbol])
        fees = plan.commission.commission(quantity, fill)
        sim.commission_paid += fees
        sim.slippage_cost += quantity * abs(fill - close[symbol])
        return Transaction(
            date=day.date(),
            type=TransactionType.BUY if side is OrderSide.BUY else TransactionType.SELL,
            currency=currency,
            instrument_id=symbol,
            quantity=quantity,
            price=fill,
            fees=fees,
        )

    for s in plan.weights:
        if held[s] > target[s]:
            line = trade(s, OrderSide.SELL, held[s] - target[s])
            cash += cash_change(line)
            lines.append(line)

    buys = {s: target[s] - held[s] for s in plan.weights if target[s] > held[s]}
    buys = _affordable(plan, close, buys, cash)
    lines += [trade(s, OrderSide.BUY, q) for s, q in buys.items() if q > 0]
    return lines


def _affordable(
    plan: RebalancePlan, close: pd.Series, buys: Dict[str, float], cash: float
) -> Dict[str, float]:
    """Scale the buys down until slippage and commission fit in ``cash``:
    proportionally first, then one share at a time off the largest order
    (a per-order commission minimum can still tip the total over)."""

    def cost(symbol: str, quantity: float) -> float:
        if quantity <= 0:
            return 0.0
        fill = plan.slippage.apply(OrderSide.BUY, close[symbol])
        return quantity * fill + plan.commission.commission(quantity, fill)

    def total(orders: Dict[str, float]) -> float:
        return sum(cost(s, q) for s, q in orders.items())

    needed = total(buys)
    if needed <= cash:
        return buys
    scale = max(cash, 0.0) / needed
    buys = {s: float(math.floor(q * scale)) for s, q in buys.items()}
    while total(buys) > cash and any(q > 0 for q in buys.values()):
        largest = max(buys, key=lambda s: cost(s, buys[s]))
        buys[largest] -= 1
    return buys

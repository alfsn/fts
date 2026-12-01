"""Orders on IBKR (M5), via ``ib_async``. The order checks live in
``BrokerVenue``; this module only translates.

A fill at the open is an on-open order (``tif=OPG``), at the close an
on-close order (``MOC``/``LOC``): both trade in the exchange auction, which
prints the official open or close that daily vendor bars record, so live fills
match the backtest's ``fill`` price point. Our order id travels in
``Order.orderRef``."""

import math
from datetime import datetime, timezone
from typing import Callable, Optional

from ib_async import Order, Stock
from pydantic import field_validator
from quant_core.enums import Currency, OrderSide, OrderStatus, OrderType
from quant_core.fills import CommissionModel
from quant_core.models import ExecutionResult, OrderRequest
from quant_core.orders import LimitOrder, OrderPolicy
from quant_core.price_points import PricePoint

from ..broker_venue import _SHARE_EPS, BrokerVenue, Style
from .connection import IBKRConnection, account_id, connect

# ib_async's OrderStatus.DoneStates: IBKR never changes these orders again.
_DONE = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
_LIMIT_TYPES = {"LMT", "LOC"}
# US stocks priced at 1.00 or more trade in cents.
_TICK = 0.01


class IBKRVenueSpec(IBKRConnection):
    """``venue: {kind: ibkr, ...}`` in an fts task: the connection, plus the
    fill (the open or close of the next bar), the order styles, a commission
    estimate for ``buy_cost`` and the one currency the venue trades in."""

    fill: PricePoint
    order: OrderPolicy
    commission: CommissionModel
    currency: Currency

    @field_validator("fill")
    @classmethod
    def _an_auction(cls, fill: PricePoint) -> PricePoint:
        if fill.field not in ("open", "close") or fill.offset != 1:
            raise ValueError(
                "IBKR fills in the next bar's open or close auction: "
                f"{{field: open|close, offset: 1}}, not {fill.label}."
            )
        return fill


class IBKRVenue(BrokerVenue):
    """Make one with ``IBKRVenue.connect(spec)``; tests pass a fake ``ib``."""

    def __init__(self, spec: IBKRVenueSpec, ib) -> None:
        self._ib = ib
        self._spec = spec
        self._account = account_id(ib, spec)
        super().__init__(
            fill=spec.fill,
            order=spec.order,
            commission=spec.commission,
            currency=spec.currency,
        )

    @classmethod
    def connect(
        cls, spec: IBKRVenueSpec, open_ib: Callable[..., object] = connect
    ) -> "IBKRVenue":
        return cls(spec, open_ib(spec, readonly=False))

    @property
    def market_name(self) -> str:
        return "ibkr"

    @property
    def is_paper(self) -> bool:
        # IBKR paper account ids start with D (DU… for an individual).
        return self._account.startswith("D")

    def supports(self, style: Style, fill: PricePoint) -> bool:
        return fill.field in ("open", "close")

    def _held(self, instrument_id: str) -> float:
        return sum(
            float(p.position)
            for p in self._ib.positions(self._account)
            if p.contract.symbol == instrument_id
            and p.contract.secType == "STK"
            and p.contract.currency == self._spec.currency.value
        )

    def _selling(self, instrument_id: str) -> float:
        return sum(
            float(t.order.totalQuantity) - float(t.orderStatus.filled)
            for t in self._ib.openTrades()
            if t.order.action == "SELL"
            and t.order.account == self._account
            and t.contract.symbol == instrument_id
            and t.contract.secType == "STK"
            and t.contract.currency == self._spec.currency.value
        )

    def _submit(
        self,
        order_id: str,
        order: OrderRequest,
        shares: int,
        style: Style,
        limit: Optional[float],
    ) -> None:
        contract = Stock(order.instrument_id, "SMART", self._spec.currency.value)
        self._ib.qualifyContracts(contract)
        if not contract.conId:
            raise ValueError(f"IBKR doesn't know {order.instrument_id} as one stock.")
        self._ib.placeOrder(
            contract,
            ib_order(order_id, order.side, shares, self._fill, limit, self._account),
        )

    def _trade(self, order_id: str):
        self._ib.sleep(0)  # let ib_async apply the messages waiting
        for trade in self._ib.trades():
            if trade.order.orderRef == order_id:
                return trade
        raise KeyError(f"Order {order_id} not found at IBKR.")

    def _result(self, order_id: str) -> ExecutionResult:
        return result_of(order_id, self._trade(order_id), self._spec.currency)

    def _cancel(self, order_id: str) -> None:
        self._ib.cancelOrder(self._trade(order_id).order)


def ib_order(
    order_id: str,
    side: OrderSide,
    shares: int,
    fill: PricePoint,
    limit: Optional[float],
    account: str,
) -> Order:
    """The auction order for ``fill``: on-open (``tif=OPG``) or on-close."""
    action = "BUY" if side == OrderSide.BUY else "SELL"
    if fill.field == "open":
        order_type, tif = ("LMT" if limit is not None else "MKT"), "OPG"
    else:
        order_type, tif = ("LOC" if limit is not None else "MOC"), "DAY"
    order = Order(
        action=action,
        totalQuantity=shares,
        orderType=order_type,
        tif=tif,
        orderRef=order_id,
        account=account,
    )
    if limit is not None:
        order.lmtPrice = to_tick(side, limit)
    return order


def to_tick(side: OrderSide, limit: float) -> float:
    """``limit`` on the cent grid, never past the collar: a buy rounds down,
    a sell up."""
    steps = limit / _TICK
    steps = (
        math.floor(steps + 1e-9) if side == OrderSide.BUY else math.ceil(steps - 1e-9)
    )
    return round(steps * _TICK, 2)


def result_of(order_id: str, trade, currency: Currency) -> ExecutionResult:
    """IBKR's view of an order as an ``ExecutionResult``.

    Working, even partly filled → OPEN. Final with fills → FILLED for the
    shares that traded (fills are the truth), but only once every fill IBKR
    counts in the status has arrived, each with its commission report: the
    status, the executions and the commission reports are separate messages
    in no fixed order. Final with none → CANCELLED, or REJECTED for an order
    IBKR made inactive."""
    status = trade.orderStatus.status
    order_type = (
        OrderType.LIMIT if trade.order.orderType in _LIMIT_TYPES else OrderType.MARKET
    )
    fills = list(trade.fills)
    shares = sum(float(f.execution.shares) for f in fills)

    def result(state, quantity=0.0, price=0.0, fees=0.0, at=None):
        return ExecutionResult(
            order_id=order_id,
            status=state,
            filled_quantity=quantity,
            avg_price=price,
            fees=fees,
            timestamp=at or datetime.now(timezone.utc),
            order_type=order_type,
        )

    if status not in _DONE:
        return result(OrderStatus.OPEN)
    expected = float(trade.orderStatus.filled)
    if status == "Filled":
        expected = max(expected, float(trade.order.totalQuantity))
    if shares + _SHARE_EPS < expected:
        return result(OrderStatus.OPEN)  # a fill hasn't arrived yet
    if shares > 0:
        if not all(f.commissionReport.execId for f in fills):
            return result(OrderStatus.OPEN)
        for f in fills:
            if f.commissionReport.currency != currency.value:
                raise ValueError(
                    f"Order {order_id}: IBKR charged its commission in "
                    f"{f.commissionReport.currency}, the venue trades in "
                    f"{currency.value}."
                )
        price = (
            sum(float(f.execution.shares) * f.execution.price for f in fills) / shares
        )
        fees = sum(f.commissionReport.commission for f in fills)
        last = max(f.execution.time for f in fills)
        return result(OrderStatus.FILLED, shares, price, fees, last)
    if status == "Inactive":
        return result(OrderStatus.REJECTED)
    return result(OrderStatus.CANCELLED)

"""What every broker venue does the same way (M5), so a broker only
translates: paper accounts only, whole shares, no accidental shorts, the
order style from the policy, our own order id and the fee estimate for
``buy_cost``."""

import logging
import math
import uuid
from abc import abstractmethod
from datetime import datetime, timezone
from typing import Dict, Optional, Union

from quant_core.enums import Currency, OrderSide, OrderStatus
from quant_core.fills import CommissionModel
from quant_core.models import ExecutionResult, OrderRequest
from quant_core.orders import LimitOrder, MarketOrder, OrderPolicy
from quant_core.price_points import PricePoint

from .interfaces import Venue

logger = logging.getLogger(__name__)

Style = Union[MarketOrder, LimitOrder]

# Float noise from the sizer (2.9999999) must not lose a whole share.
_SHARE_EPS = 1e-9


class BrokerVenue(Venue):
    """A real broker. Subclasses implement the translation methods below;
    the order checks live here, once.

    ``commission`` is an estimate used only by ``buy_cost``: the fee booked
    is the one the broker reports."""

    def __init__(
        self,
        *,
        fill: PricePoint,
        order: OrderPolicy,
        commission: CommissionModel,
        currency: Currency,
    ) -> None:
        self._fill = fill
        self._order = order
        self._commission = commission
        self._currency = currency
        self._local: Dict[str, ExecutionResult] = {}
        # Real money is not enabled yet (M5): refuse before any order is sent.
        if not self.is_paper:
            raise ValueError(
                f"{self.market_name}: the account is not a paper account. "
                "Only paper accounts may trade for now."
            )
        for style in (order.entry, order.exit):
            if not self.supports(style, fill):
                raise ValueError(
                    f"{self.market_name} can't send a {style.kind} order filling "
                    f"at the {fill.label}."
                )

    @property
    def fill(self) -> PricePoint:
        return self._fill

    def buy_cost(self, quantity: float, price: float) -> float:
        shares = whole_shares(quantity)
        return shares * price + self._commission.commission(shares, price)

    def execute_order(self, order: OrderRequest) -> ExecutionResult:
        order_id = f"fts-{uuid.uuid4().hex[:8]}"
        shares = whole_shares(order.quantity)
        if shares < 1:
            return self._reject(order_id, f"{order.quantity} is less than one share")
        if order.side == OrderSide.SELL:
            # Sells still working (an on-open order waits for the auction)
            # already spend the position.
            held = self._held(order.instrument_id)
            selling = self._selling(order.instrument_id)
            if shares > held - selling + _SHARE_EPS:
                return self._reject(
                    order_id,
                    f"selling {shares} {order.instrument_id} but the account "
                    f"holds {held}, {selling} of it already in open sells: "
                    "that would open a short",
                )
        style = self._order.style(order.purpose)
        limit = (
            style.limit_price(order.side, order.price)
            if isinstance(style, LimitOrder)
            else None
        )
        self._submit(order_id, order, shares, style, limit)
        return self._result(order_id)

    def get_order_status(self, order_id: str) -> ExecutionResult:
        if order_id in self._local:
            return self._local[order_id]
        return self._result(order_id)

    def cancel_order(self, order_id: str) -> ExecutionResult:
        if order_id in self._local:
            return self._local[order_id]
        self._cancel(order_id)
        return self._result(order_id)

    def _reject(self, order_id: str, reason: str) -> ExecutionResult:
        result = ExecutionResult(
            order_id=order_id,
            status=OrderStatus.REJECTED,
            filled_quantity=0.0,
            avg_price=0.0,
            timestamp=datetime.now(timezone.utc),
        )
        self._local[order_id] = result
        # The engine logs the status; the reason is only known here.
        logger.warning(f"Order {order_id} refused: {reason}.")
        return result

    # --- Translation: one implementation per broker --------------------------

    @abstractmethod
    def supports(self, style: Style, fill: PricePoint) -> bool:
        """Whether the broker can send ``style`` filling at ``fill``."""

    @abstractmethod
    def _held(self, instrument_id: str) -> float:
        """The account's signed position in ``instrument_id`` now."""

    @abstractmethod
    def _selling(self, instrument_id: str) -> float:
        """Shares of ``instrument_id`` in this account's sell orders still
        working at the broker (not yet filled)."""

    @abstractmethod
    def _submit(
        self,
        order_id: str,
        order: OrderRequest,
        shares: int,
        style: Style,
        limit: Optional[float],
    ) -> None:
        """Sends ``shares`` with ``order_id`` attached, so the order can be
        found again even if this call times out."""

    @abstractmethod
    def _result(self, order_id: str) -> ExecutionResult:
        """The order's status as an ``ExecutionResult``; ``KeyError`` if the
        broker doesn't know ``order_id``."""

    @abstractmethod
    def _cancel(self, order_id: str) -> None:
        """Asks the broker to cancel ``order_id``."""


def whole_shares(quantity: float) -> int:
    """``quantity`` rounded down to whole shares."""
    return int(math.floor(quantity + _SHARE_EPS))

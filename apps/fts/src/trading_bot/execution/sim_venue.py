# src/trading_bot/execution/sim_venue.py

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, ClassVar, Dict, FrozenSet, Optional

from quant_broker.interfaces import Venue
from quant_core.enums import OrderSide
from quant_core.models import BarData
from quant_core.price_points import FillEvent, PricePoint

from ..core.enums import OrderStatus
from ..core.schemas import ExecutionResult, IngestionEngineOutput, OrderRequest
from .spec import SimVenueSpec

logger = logging.getLogger(__name__)


class SimVenue(Venue):
    """A simulated venue: an order queued on bar n fills in full at the price
    point ``fill`` (bar n + ``fill.offset``, its open or close; the run's
    fill, ``trading_bot.modeling.targets.RunFill``), made worse by
    the slippage, and pays the commission (``ExecutionResult.fees``). An
    order whose style (``spec.order``, by its purpose) doesn't fill at that
    slipped price, a limit gapped past, is CANCELLED with nothing filled, as
    an unfilled auction order is at a broker. The fill
    is stamped when that price traded (``PricePoint.time``): a close fill at
    the last instant of the bar's period. A close fill needs bars with an
    interval; a bar without one is refused when it arrives, before any order
    it could fill.

    A bar counts once: a heartbeat that brings the same bar again moves
    nothing (F1), so a live run can't fill at a bar it has already seen.

    It holds no cash or positions: the Portfolio is the only book. Make one
    with ``trading_bot.execution.build.build_venue``."""

    fill_events: ClassVar[FrozenSet[FillEvent]] = frozenset(FillEvent)

    def __init__(self, spec: SimVenueSpec, fill: PricePoint) -> None:
        self._spec = spec
        self._fill = fill
        self._market_tick_counts: Dict[str, int] = {}
        self._latest_bars: Dict[str, BarData] = {}
        self._pending_orders: Dict[str, Dict[str, Any]] = {}
        self._order_results: Dict[str, ExecutionResult] = {}

    @property
    def spec(self) -> SimVenueSpec:
        """The fill rules, as saved on the run card."""
        return self._spec

    @property
    def fill(self) -> PricePoint:
        """Where its orders fill: the run's fill."""
        return self._fill

    @property
    def market_name(self) -> str:
        return "simulated"

    @property
    def is_simulated(self) -> bool:
        return True

    def buy_cost(self, quantity: float, price: float) -> float:
        """The order's value at ``price`` made worse by the slippage, plus the
        commission. ``price`` is the price the order was sized at; the fill
        bar's price is not known yet, so a gap can still cost more."""
        slipped = self._spec.slippage.apply(OrderSide.BUY, price)
        return quantity * slipped + self._spec.commission.commission(quantity, slipped)

    def execute_order(self, order: OrderRequest) -> ExecutionResult:
        """Queues the order to fill ``fill.offset`` bars from now."""
        order_id = f"sim-{uuid.uuid4().hex[:8]}"
        current_tick = self._market_tick_counts.get(order.instrument_id, 0)
        target_tick = current_tick + self._fill.offset
        self._pending_orders[order_id] = {
            "order": order,
            "execution_tick_index": target_tick,
        }
        logger.info(
            f"[SimVenue] Queued order {order_id} ({order.side.value}) "
            f"at tick {current_tick}, scheduled to fill at tick {target_tick}."
        )
        return ExecutionResult(
            order_id=order_id,
            status=OrderStatus.OPEN,
            filled_quantity=0.0,
            avg_price=0.0,
            timestamp=datetime.now(timezone.utc),
            order_type=order.order_type,
        )

    def cancel_order(self, order_id: str) -> ExecutionResult:
        """Cancels a queued order; a filled or cancelled one keeps its result."""
        if order_id in self._pending_orders:
            self._pending_orders.pop(order_id)
            result = ExecutionResult(
                order_id=order_id,
                status=OrderStatus.CANCELLED,
                filled_quantity=0.0,
                avg_price=0.0,
                timestamp=datetime.now(timezone.utc),
            )
            self._order_results[order_id] = result
            logger.info(f"[SimVenue] Cancelled pending order {order_id}.")
            return result
        if order_id in self._order_results:
            return self._order_results[order_id]
        raise KeyError(f"Order {order_id} not found.")

    def get_order_status(self, order_id: str) -> ExecutionResult:
        if order_id in self._order_results:
            return self._order_results[order_id]
        if order_id in self._pending_orders:
            return ExecutionResult(
                order_id=order_id,
                status=OrderStatus.OPEN,
                filled_quantity=0.0,
                avg_price=0.0,
                timestamp=datetime.now(timezone.utc),
            )
        raise KeyError(f"Order {order_id} not found.")

    def on_tick(
        self, ingestion_output: IngestionEngineOutput, db: Optional[Any] = None
    ) -> None:
        """Advances each market with a new bar by one bar and fills the
        orders now due. A bar no newer than the last one moves nothing."""
        for market_data in ingestion_output.market_data:
            if market_data.recent_bars:
                instrument_id = market_data.instrument_id
                bar = market_data.recent_bars[-1]
                last = self._latest_bars.get(instrument_id)
                if last is not None and bar.timestamp <= last.timestamp:
                    continue
                if self._fill.field == "close" and not bar.interval:
                    raise ValueError(
                        f"A close fill needs bars with an interval to know when "
                        f"they end; {instrument_id}'s bar at {bar.timestamp} has "
                        "none (tick, volume and dollar bars have no fixed length)."
                    )
                self._latest_bars[instrument_id] = market_data.recent_bars[-1]
                self._market_tick_counts[instrument_id] = (
                    self._market_tick_counts.get(instrument_id, 0) + 1
                )

        for order_id in list(self._pending_orders.keys()):
            pending = self._pending_orders[order_id]
            order: OrderRequest = pending["order"]
            instrument_id = order.instrument_id
            if (
                self._market_tick_counts.get(instrument_id, 0)
                < pending["execution_tick_index"]
            ):
                continue
            bar = self._latest_bars.get(instrument_id)
            if bar is None:
                logger.warning(
                    f"Cannot fill order {order_id}: no bar for {instrument_id}"
                )
                continue

            fill = self._fill
            base_price = getattr(bar, fill.field)
            price = self._spec.slippage.apply(order.side, base_price)
            style = self._spec.order.style(order.purpose)
            if not style.fills(order.side, order.price, price):
                self._order_results[order_id] = ExecutionResult(
                    order_id=order_id,
                    status=OrderStatus.CANCELLED,
                    filled_quantity=0.0,
                    avg_price=0.0,
                    timestamp=fill.time(bar),
                    order_type=order.order_type,
                )
                self._pending_orders.pop(order_id)
                logger.info(
                    f"[SimVenue] Order {order_id} not filled: {price:.4f} is past "
                    f"its {style.kind} limit (reference {order.price:.4f})."
                )
                continue
            fees = self._spec.commission.commission(order.quantity, price)
            self._order_results[order_id] = ExecutionResult(
                order_id=order_id,
                status=OrderStatus.FILLED,
                filled_quantity=order.quantity,
                avg_price=price,
                fees=fees,
                timestamp=fill.time(bar),
                order_type=order.order_type,
            )
            self._pending_orders.pop(order_id)
            logger.info(
                f"[SimVenue] Filled order {order_id} at {price:.4f} "
                f"(base {base_price:.4f}, fees {fees:.4f}, side {order.side.value})."
            )

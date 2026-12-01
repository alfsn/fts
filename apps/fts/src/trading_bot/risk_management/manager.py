# src/trading_bot/risk_management/manager.py

import logging
from typing import Dict, Optional

from quant_broker.interfaces import Venue
from quant_core.enums import OrderPurpose, OrderSide, SignalType
from quant_core.orders import purpose_of

from ..core.schemas import (
    MarketData,
    OrderRequest,
    Portfolio,
    SizingInput,
    SizingOutput,
    TradeSignal,
)
from .abc import BaseSizingStrategy
from .portfolio import Portfolio

logger = logging.getLogger(__name__)


class RiskManager:
    """
    Coordinates sizing and risk management for trade signals.

    This class consumes signals from the Strategy Engine, uses an
    injected sizing strategy (e.g., Kelly Criterion) to calculate
    a potential order size, and then applies a set of portfolio-level
    risk checks (e.g., available balance, max allocation) before
    issuing a final OrderRequest.
    """

    def __init__(
        self,
        portfolio: Portfolio,
        sizer: BaseSizingStrategy,
        max_allocation_per_market: float = 0.25,
        max_total_positions: int = 10,
        venue: Optional[Venue] = None,
    ):
        """
        Initializes the RiskManager.

        :param portfolio: An instance of the Portfolio class to get state.
        :param sizer: A concrete implementation of BaseSizingStrategy.
        :param max_allocation_per_market: The max % of total equity to
                                          allocate to a single market.
        :param max_total_positions: The max number of concurrent
                                    open positions.
        :param venue: Where the orders go; a BUY must afford its
                      ``buy_cost`` (slippage and commission included).
                      Without one, only the order's value is checked.
        """
        self.portfolio = portfolio
        self.quantityr = sizer
        self.max_allocation_per_market = max_allocation_per_market
        self.max_total_positions = max_total_positions
        self.venue = venue
        logger.info(
            f"RiskManager initialized with sizer: {sizer.strategy_type.value}, "
            f"max_allocation: {max_allocation_per_market*100}%, "
            f"max_positions: {max_total_positions}"
        )

    def process_signal(
        self, signal: TradeSignal, market_data_map: Dict[str, MarketData]
    ) -> Optional[OrderRequest]:
        """
        Processes a single TradeSignal and returns a valid OrderRequest
        if all risk checks pass, otherwise returns None.

        :param signal: The TradeSignal from the Strategy Engine.
        :param market_data_map: The latest map of all market data.
        :return: An OrderRequest if the trade is approved, else None.
        """
        # 1. Ignore HOLD signals
        if signal.signal_type == SignalType.HOLD:
            return None

        # 2. Get current portfolio and market state
        portfolio_state = self.portfolio.get_state(market_data_map)
        market_data = market_data_map.get(signal.instrument_id)

        if not market_data:
            logger.warning(
                f"No market data for {signal.instrument_id}. " "Cannot process signal."
            )
            return None

        # 3. Handle FLAT signals (v0: exit position)
        if signal.signal_type == SignalType.FLAT:
            return self._flatten_position(signal, portfolio_state, market_data)

        # 4. Delegate to the Sizing Strategy (for BUY/SELL)
        sizing_input = SizingInput(
            signal=signal,
            market_data=market_data,
            portfolio_state=portfolio_state,
        )
        sizing_output = self.quantityr.calculate_size(sizing_input)

        # 5. Run Risk Checks
        if not self._passes_risk_checks(
            sizing_output, signal, portfolio_state, market_data_map
        ):
            return None  # Risk checks failed, (logs inside)

        # 6. All checks passed. Create the final OrderRequest.
        # We use the price calculated by the sizer (amount / shares)
        # as the limit price for the order.
        order_amount_quote = sizing_output.amount_quote
        order_shares = sizing_output.quantity_shares
        limit_price = order_amount_quote / order_shares
        order_side = (
            OrderSide.BUY if signal.signal_type == SignalType.BUY else OrderSide.SELL
        )

        held = sum(
            p.quantity
            for p in portfolio_state.positions
            if p.instrument_id == signal.instrument_id
        )
        final_order = OrderRequest(
            instrument_id=signal.instrument_id,
            side=order_side,
            quantity=order_shares,
            price=limit_price,
            # Entry or exit picks the venue's order style (M5)
            purpose=purpose_of(order_side, order_shares, held),
        )

        logger.info(
            f"RiskManager approved order for {signal.instrument_id}: "
            f"{order_side.value} {order_shares:.2f} shares "
            f"@ ${limit_price:.4f}"
        )
        return final_order

    def _flatten_position(
        self,
        signal: TradeSignal,
        portfolio_state: Portfolio,
        market_data: MarketData,
    ) -> Optional[OrderRequest]:
        """
        v0 logic: Immediately exits the full position for a given market.
        Bypasses standard sizing and risk checks as it is a mandatory exit.
        """
        # Find position for this market
        position = next(
            (
                p
                for p in portfolio_state.positions
                if p.instrument_id == signal.instrument_id
            ),
            None,
        )

        if not position or abs(position.quantity) < 1e-9:
            logger.info(f"No active position to flatten for {signal.instrument_id}")
            return None

        # If size > 0 (Long), we need to SELL. If size < 0 (Short), we need to BUY.
        side = OrderSide.SELL if position.quantity > 0 else OrderSide.BUY
        size_to_exit = abs(position.quantity)

        # For v0 exit, we use the best available price to cross the spread
        price = position.cost_basis
        if market_data.order_book is not None:
            if side == OrderSide.SELL:
                price = (
                    market_data.order_book.bids[0].price
                    if market_data.order_book.bids
                    else position.cost_basis
                )
            else:
                price = (
                    market_data.order_book.asks[0].price
                    if market_data.order_book.asks
                    else position.cost_basis
                )
        elif market_data.recent_bars:
            price = market_data.recent_bars[-1].close

        logger.info(
            f"RiskManager generating FLAT order for {signal.instrument_id}: "
            f"{side.value} {size_to_exit:.4f} shares to exit."
        )

        return OrderRequest(
            instrument_id=signal.instrument_id,
            side=side,
            quantity=size_to_exit,
            price=price,
            purpose=OrderPurpose.EXIT,
        )

    def _passes_risk_checks(
        self,
        sizing_output: SizingOutput,
        signal: TradeSignal,
        portfolio_state: Portfolio,
        market_data_map: Dict[str, MarketData],
    ) -> bool:
        """
        A helper method to run a chain of risk validation checks.
        """
        order_amount_quote = sizing_output.amount_quote
        order_shares = sizing_output.quantity_shares

        # Check 1: Sizer returned non-zero size
        if order_amount_quote <= 1e-6 or order_shares <= 1e-6:
            logger.info(
                f"Sizer returned zero size for {signal.instrument_id}. " "No order."
            )
            return False

        # Check 2: Available Balance (for BUYs), costs included
        buy_cost = (
            self.venue.buy_cost(order_shares, order_amount_quote / order_shares)
            if self.venue is not None
            else order_amount_quote
        )
        if (
            signal.signal_type == SignalType.BUY
            and buy_cost > portfolio_state.cash_balances[0].available
        ):
            logger.warning(
                f"Order for {signal.instrument_id} rejected. "
                f"Cost ${buy_cost:.2f} exceeds available "
                f"balance ${portfolio_state.cash_balances[0].available:.2f}."
            )
            return False

        # (Note: A SELL check would verify we have shares to sell,
        # but our Portfolio logic handles net positions, so this
        # balance check is the most critical pre-trade check.)

        # Check 3: Max Total Positions (if opening a new position)
        is_new_position = True
        for pos in portfolio_state.positions:
            if pos.instrument_id == signal.instrument_id:
                is_new_position = False
                break

        if (
            is_new_position
            and len(portfolio_state.positions) >= self.max_total_positions
        ):
            logger.warning(
                f"Order for {signal.instrument_id} rejected. "
                f"Would exceed max positions ({self.max_total_positions})."
            )
            return False

        # Check 4: Max Allocation per Market
        total_equity = portfolio_state.cash_balances[0].total
        if total_equity <= 0:
            logger.error("Total equity is zero or negative. Cannot trade.")
            return False

        # Find current value of all positions in this market
        current_market_value = 0.0
        pnl_map = self.portfolio.calculate_unrealized_pnl(market_data_map)
        for pos in portfolio_state.positions:
            if pos.instrument_id == signal.instrument_id:
                pnl = pnl_map.get(pos.instrument_id, 0.0)
                current_market_value += (pos.quantity * pos.cost_basis) + pnl

        new_total_allocation = current_market_value + order_amount_quote
        allocation_pct = new_total_allocation / total_equity

        if allocation_pct > self.max_allocation_per_market:
            logger.warning(
                f"Order for {signal.instrument_id} rejected. "
                f"New allocation ({allocation_pct*100:.1f}%) would "
                f"exceed max ({self.max_allocation_per_market*100:.1f}%)."
            )
            return False

        return True

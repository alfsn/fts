# src/trading_bot/execution/abc.py

"""
Abstract Base Classes for the Execution Engine (Module 4).

This file defines the abstract interface for an Execution Handler,
which is responsible for the technical implementation of placing,
canceling, and monitoring orders on a specific exchange.
"""

from abc import ABC, abstractmethod
from typing import Optional

from quant_core.price_points import PricePoint

from ..core.schemas import ExecutionResult, OrderRequest


class BaseExecutionHandler(ABC):
    """
    Abstract base class for an execution handler.

    Defines the interface for interacting with an exchange's
    trading functionality (placing, canceling, and checking orders).
    A concrete implementation will exist for each exchange (e.g.,
    PolymarketHandler) and will manage the private keys,
    transaction signing, and API communication.
    """

    @property
    @abstractmethod
    def market_name(self) -> str:
        """
        The specific market this handler is built for (e.g.,
        "polymarket" or "interactive_brokers").

        :return: A string name for the market.
        """
        pass

    @property
    def is_simulated(self) -> bool:
        """
        Indicates whether this handler is a simulation/mock (True)
        or executes real orders on a live exchange (False).
        By default, execution handlers are assumed to be live.
        """
        return False

    @property
    def fill(self) -> Optional[PricePoint]:
        """The price point a market order fills at (T1), when fts knows it:
        the simulator's ``SimVenueSpec.fill``. None for a plugin venue."""
        return None

    def venue_record(self) -> dict:
        """What the run card keeps of this venue (M4): a plugin's kind and
        class path, never its params (a broker's would hold credentials). The
        simulator overrides it with its full spec. The runner and
        ``BacktestEngine`` both save this, and the run_id includes it."""
        cls = type(self)
        return {"kind": "plugin", "class_path": f"{cls.__module__}.{cls.__qualname__}"}

    def buy_cost(self, quantity: float, price: float) -> float:
        """The cash a buy of ``quantity`` at ``price`` needs, costs included.
        The risk check and the cash held for an open buy both use it. A venue
        that knows its slippage and commission overrides it; by default only
        the order's value is known."""
        return quantity * price

    @abstractmethod
    def execute_order(self, order: OrderRequest) -> ExecutionResult:
        """
        Submits a trade order to the exchange.

        This method must handle the entire lifecycle: building the
        transaction, signing it with the bot's private key,
        and sending it to the exchange's API or smart contract.
        It should return immediately with a pending status.

        :param order: The OrderRequest object detailing the trade.
        :return: An ExecutionResult object with the immediate
                 status (e.g., PENDING or FAILED) and order_id.
        """
        pass

    @abstractmethod
    def cancel_order(self, order_id: str) -> ExecutionResult:
        """
        Attempts to cancel a previously placed open order.

        :param order_id: The unique identifier of the order to cancel
                         (as returned by execute_order).
        :return: An ExecutionResult object, ideally with the
                 status set to CANCELED or FAILED.
        """
        pass

    @abstractmethod
    def get_order_status(self, order_id: str) -> ExecutionResult:
        """
        Queries the exchange for the current status of an order.

        This is used to update the portfolio and check if
        an order has been filled, partially filled, or rejected.

        :param order_id: The unique identifier of the order.
        :return: An ExecutionResult object populated with the
                 latest status (e.g., OPEN, FILLED, FAILED).
        """
        pass

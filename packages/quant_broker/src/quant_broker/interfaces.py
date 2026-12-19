"""The three questions a broker (or a file) can answer (M5). A source
implements the ones it can: a YAML file is an account and a ledger, IBKR's API
an account and a venue."""

from abc import ABC, abstractmethod
from typing import ClassVar, FrozenSet

from quant_core.models import Account, ExecutionResult, Ledger, OrderRequest
from quant_core.price_points import FillEvent


class AccountReader(ABC):
    """What does this account hold right now? Read-only."""

    @abstractmethod
    def get_account(self) -> Account: ...


class LedgerReader(ABC):
    """What happened in this account, and when?"""

    @abstractmethod
    def get_ledger(self) -> Ledger: ...


class Venue(ABC):
    """Where orders go: send one, cancel one, ask how one went. fts's
    simulator and every broker venue implement it.

    ``fill_events`` are the fill events (F1) the venue can trade at; fts
    refuses a run whose model needs another before the venue is built. A
    venue that lists none can't run a model."""

    fill_events: ClassVar[FrozenSet[FillEvent]] = frozenset()

    @property
    @abstractmethod
    def market_name(self) -> str:
        """A short name for logs, e.g. ``"simulated"`` or ``"ibkr"``."""

    @property
    def is_simulated(self) -> bool:
        """True when no real order is ever sent."""
        return False

    @property
    def is_paper(self) -> bool:
        """True for a broker's paper (practice) account."""
        return False

    def buy_cost(self, quantity: float, price: float) -> float:
        """The cash a buy of ``quantity`` at ``price`` needs, costs included.
        The risk check and the cash held for an open buy both use it. By
        default only the order's value is known."""
        return quantity * price

    @abstractmethod
    def execute_order(self, order: OrderRequest) -> ExecutionResult:
        """Sends the order and returns at once with its first status
        (usually OPEN, or REJECTED)."""

    @abstractmethod
    def cancel_order(self, order_id: str) -> ExecutionResult:
        """Asks to cancel an open order; returns its status after asking."""

    @abstractmethod
    def get_order_status(self, order_id: str) -> ExecutionResult:
        """The order's latest status. An unknown id raises ``KeyError``."""

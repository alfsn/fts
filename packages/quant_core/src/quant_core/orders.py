"""
How an order is priced (M5): a market order, or an auction limit order that
trades at the open or close but never worse than the reference price ± a
``collar``. Entries and exits each have their own style (``OrderPolicy``).

Every style answers one question, ``fills(side, reference, price)``: would
this order fill if the auction printed ``price``? The simulator, every broker
venue and the tradeable IC call only that, so a new style (a stop, a volume
cap) is one more class with the same method.

The reference is the price the order was sized at (``OrderRequest.price``,
the last close). Rates are fractions (0.02 = 2%).
"""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from .enums import OrderPurpose, OrderSide


class _Style(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class MarketOrder(_Style):
    """Fills at whatever the auction prints."""

    kind: Literal["market"] = "market"

    def fills(self, side: OrderSide, reference: float, price: float) -> bool:
        return True


class LimitOrder(_Style):
    """Fills only at ``limit_price`` or better: a buy at most
    ``reference × (1 + collar)``, a sell at least ``reference × (1 − collar)``.
    A gap past the limit means no trade."""

    kind: Literal["limit"] = "limit"
    collar: float = Field(..., gt=0.0, lt=1.0)

    def limit_price(self, side: OrderSide, reference: float) -> float:
        if side == OrderSide.BUY:
            return reference * (1.0 + self.collar)
        return reference * (1.0 - self.collar)

    def fills(self, side: OrderSide, reference: float, price: float) -> bool:
        limit = self.limit_price(side, reference)
        return price <= limit if side == OrderSide.BUY else price >= limit


OrderStyle = Annotated[Union[MarketOrder, LimitOrder], Field(discriminator="kind")]


class OrderPolicy(_Style):
    """One style for orders that open or add to a position, one for orders
    that reduce it (e.g. limit entries, market exits: an exit always gets out
    on a gap). Both are required."""

    entry: OrderStyle
    exit: OrderStyle

    def style(self, purpose: OrderPurpose) -> Union[MarketOrder, LimitOrder]:
        return self.exit if purpose == OrderPurpose.EXIT else self.entry


def purpose_of(side: OrderSide, quantity: float, held: float) -> OrderPurpose:
    """EXIT when the order only reduces the signed position ``held`` (a sell
    of at most what is long, a buy of at most what is short); ENTRY otherwise,
    a flip included (its new position needs the entry's protection)."""
    signed = quantity if side == OrderSide.BUY else -quantity
    if held != 0 and signed * held < 0 and abs(signed) <= abs(held):
        return OrderPurpose.EXIT
    return OrderPurpose.ENTRY

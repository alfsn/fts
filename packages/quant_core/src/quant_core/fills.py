"""
How a simulated order fills (M4): which price of the fill bar, how much worse
than that price (slippage), and what the broker charges (commission).

Each rule is a small pydantic model with a ``kind`` field, so a YAML picks the
class and its fields are validated. The unions below are what a spec field
holds. Money is in the quote currency; rates are fractions (0.001 = 0.1%).

Shared by fts's simulated venue and, later, the analyser's what-if (A1).
"""

from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from .enums import OrderSide
from .models import BarData


class _Rule(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- Fill price: which price of the fill bar ---------------------------------


class NextBarOpen(_Rule):
    """The fill bar's open: the first price after the signal (default, D5)."""

    kind: Literal["next_bar_open"] = "next_bar_open"

    def price(self, bar: BarData) -> float:
        return bar.open


class NextBarClose(_Rule):
    """The fill bar's close."""

    kind: Literal["next_bar_close"] = "next_bar_close"

    def price(self, bar: BarData) -> float:
        return bar.close


FillPriceModel = Annotated[
    Union[NextBarOpen, NextBarClose], Field(discriminator="kind")
]


# --- Slippage: how much worse than the base price ----------------------------


class FlatPriceSlip(_Rule):
    """A fixed fraction against the trader on both sides: a buy pays
    ``price × (1 + fraction)``, a sell gets ``price × (1 − fraction)``."""

    kind: Literal["flat"] = "flat"
    fraction: float = Field(..., ge=0.0, lt=1.0)

    def apply(self, side: OrderSide, price: float) -> float:
        if side == OrderSide.BUY:
            return price * (1.0 + self.fraction)
        return price * (1.0 - self.fraction)


# One model today; becomes a discriminated union like the others when a
# second one arrives (a liquidity model, see the backlog).
SlippageModel = FlatPriceSlip


# --- Commission: what the broker charges per order ---------------------------


class PerShareCommission(_Rule):
    """IBKR Pro fixed pricing: ``per_share × quantity``, at least
    ``min_per_order``, at most ``max_fraction_of_value`` of the trade value.
    When that maximum is below the minimum, the maximum is charged (IBKR's
    rule: 10 shares at 0.20 pay 0.02, not 1.00).

    US stocks, read 2026-11-28 from
    https://www.interactivebrokers.com/en/pricing/commissions-stocks.php:
    per_share 0.005, min_per_order 1.00, max_fraction_of_value 0.01.
    Regulatory pass-through fees are left out."""

    kind: Literal["per_share"] = "per_share"
    per_share: float = Field(..., ge=0.0)
    min_per_order: float = Field(..., ge=0.0)
    max_fraction_of_value: float = Field(..., gt=0.0)

    def commission(self, quantity: float, price: float) -> float:
        charge = max(abs(quantity) * self.per_share, self.min_per_order)
        return min(charge, self.max_fraction_of_value * abs(quantity) * price)


class FractionOfValueCommission(_Rule):
    """A fraction of the trade value, e.g. a crypto exchange's taker fee."""

    kind: Literal["fraction_of_value"] = "fraction_of_value"
    fraction: float = Field(..., ge=0.0, lt=1.0)

    def commission(self, quantity: float, price: float) -> float:
        return self.fraction * abs(quantity) * price


CommissionModel = Annotated[
    Union[PerShareCommission, FractionOfValueCommission],
    Field(discriminator="kind"),
]

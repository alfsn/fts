# src/trading_bot/execution/spec.py
"""Where a run's orders go (M4): the ``venue:`` key of a task YAML. ``kind``
picks the venue; ``trading_bot.execution.build.build_venue`` builds it. A
broker's kind (``ibkr``) is its spec class in ``quant_broker`` (M5)."""

from typing import Annotated, Any, Dict, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator
from quant_broker.ibkr.venue import IBKRVenueSpec
from quant_core.fills import CommissionModel, SlippageModel
from quant_core.orders import OrderPolicy
from quant_core.price_points import PricePoint


class SimVenueSpec(BaseModel):
    """The simulator. An order placed on bar t fills at the run's fill (F1:
    the model's target entry, ``trading_bot.modeling.targets.run_fill``),
    made worse by ``slippage``, and pays ``commission``. ``fill_override``
    sets another fill on purpose, for a what-if run (open or close, offset
    >= 1); it is the only way to run a target no venue can trade, and the
    card records it as the fill's source. ``order`` gives the
    entry and exit styles (M5): a limit order whose slipped price is past its
    limit doesn't fill, as at a broker. Every YAML states its costs and
    order styles. Kept in full on the run card."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["simulated"]
    fill_override: Optional[PricePoint] = None
    slippage: SlippageModel
    commission: CommissionModel
    order: OrderPolicy

    @field_validator("fill_override")
    @classmethod
    def _a_market_order_can_fill_there(
        cls, fill: Optional[PricePoint]
    ) -> Optional[PricePoint]:
        if fill is None:
            return fill
        # High and low have no known time; offset 0 would trade at the price
        # the signal was computed from (T1-D3).
        if fill.field not in ("open", "close"):
            raise ValueError(
                f"A market order fills at an open or a close, not {fill.field}."
            )
        if fill.offset < 1:
            raise ValueError(
                "A fill must be at least one bar after the signal (offset >= 1)."
            )
        return fill


class PluginVenueSpec(BaseModel):
    """A handler loaded by class path (a real venue). ``params`` are untyped
    and never saved on the run card: a broker's would hold credentials."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["plugin"]
    class_path: str
    params: Dict[str, Any] = Field(default_factory=dict)

    @field_validator("class_path")
    @classmethod
    def _not_the_simulator(cls, class_path: str) -> str:
        if class_path.rsplit(".", 1)[-1] == "SimVenue":
            raise ValueError("The simulator is `kind: simulated`, not a plugin.")
        return class_path


VenueSpec = Annotated[
    Union[SimVenueSpec, PluginVenueSpec, IBKRVenueSpec], Field(discriminator="kind")
]

# src/trading_bot/execution/spec.py
"""Where a run's orders go (M4): the ``venue:`` key of a task YAML. ``kind``
picks the venue; ``trading_bot.execution.build.build_venue`` builds it."""

from typing import Annotated, Any, Dict, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator
from quant_core.fills import (
    CommissionModel,
    FillPriceModel,
    NextBarOpen,
    SlippageModel,
)


class SimVenueSpec(BaseModel):
    """The simulator. An order placed on bar t fills on bar t + ``delay_bars``
    at ``fill_price`` of that bar, made worse by ``slippage``, and pays
    ``commission``. Only the fill price has a default (next bar's open, D5):
    every YAML states its delay and its costs. Kept in full on the run card."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["simulated"]
    delay_bars: int = Field(..., ge=1)
    fill_price: FillPriceModel = Field(default_factory=NextBarOpen)
    slippage: SlippageModel
    commission: CommissionModel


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


VenueSpec = Annotated[Union[SimVenueSpec, PluginVenueSpec], Field(discriminator="kind")]

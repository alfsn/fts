# src/trading_bot/execution/spec.py
"""How simulated orders fill (M4). One spec, built into a ``SimVenue`` by
``trading_bot.execution.build.build_sim_venue`` and kept on the run card."""

from pydantic import BaseModel, ConfigDict, Field
from quant_core.fills import (
    CommissionModel,
    FillPriceModel,
    NextBarOpen,
    SlippageModel,
)


class ExecutionSpec(BaseModel):
    """An order placed on bar t fills on bar t + ``delay_bars`` at
    ``fill_price`` of that bar, made worse by ``slippage``, and pays
    ``commission``. Only the fill price has a default (next bar's open, D5):
    every YAML states its delay and its costs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    delay_bars: int = Field(..., ge=1)
    fill_price: FillPriceModel = Field(default_factory=NextBarOpen)
    slippage: SlippageModel
    commission: CommissionModel

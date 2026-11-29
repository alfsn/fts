"""The training settings every model family shares."""

from typing import List

from pydantic import BaseModel, ConfigDict, Field
from quant_core.price_points import TargetSpec


class BaseTrainerConfig(BaseModel):
    """Base configuration model that applies to all model trainers. Unknown
    fields fail (T1-D12): a misspelt hyperparameter must not be dropped."""

    model_config = ConfigDict(extra="forbid")

    lookback_period: int = Field(
        default=20, ge=1, description="Lookback window size in bars"
    )
    feature_cols: List[str] = Field(
        default_factory=lambda: ["close"],
        description="Bar attributes to use as features",
    )
    validation_split: float = Field(
        default=0.2,
        ge=0.0,
        le=0.9,
        description="Fraction of data to use for validation",
    )
    embargo_pct: float = Field(
        default=0.01,
        ge=0.0,
        le=0.1,
        description="Percentage of data to use as embargo buffer",
    )
    target: TargetSpec = Field(
        default_factory=TargetSpec.fill_to_fill,
        description="What the model predicts (T1): fill to fill, h = 1 by default",
    )

    @property
    def horizon(self) -> int:
        """Bars between the target's entry and exit."""
        return self.target.horizon

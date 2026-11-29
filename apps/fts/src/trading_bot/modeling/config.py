"""The training settings every model family shares."""

from typing import List

from pydantic import BaseModel, Field


class BaseTrainerConfig(BaseModel):
    """Base configuration model that applies to all model trainers."""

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
    horizon: int = Field(default=1, ge=1, description="Forecasting horizon")

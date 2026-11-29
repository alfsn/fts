# src/plugins/nets/spec.py

from typing import Any, Dict, List

from pydantic import Field, model_validator
from quant_core.price_points import TargetSpec
from trading_bot.core.spec_base import BaseComposableSpec
from trading_bot.core.spec_models import (
    DateRangeSpec,
    FeatureSetSpec,
    MarketSpec,
    OptunaStudySpec,
    PortfolioSpec,
)
from trading_bot.execution.spec import SimVenueSpec
from trading_bot.modeling.targets import check_target_fill


class HParamStudySpec(BaseComposableSpec):
    """
    Specification model for hyperparameter search & optimization studies.
    Composes Optuna study bounds, market selection, dataset dates, feature transformation specs,
    and Optuna search space definitions.
    """

    study: OptunaStudySpec = Field(default_factory=OptunaStudySpec)
    market: MarketSpec = Field(default_factory=MarketSpec)
    dates: DateRangeSpec = Field(default_factory=DateRangeSpec)
    features: FeatureSetSpec = Field(default_factory=FeatureSetSpec)
    target: TargetSpec = Field(
        default_factory=TargetSpec.fill_to_fill,
        description="What the model predicts (T1); fill to fill, h = 1 by default",
    )
    search_space: Dict[str, Any] = Field(
        default_factory=dict,
        description="Hyperparameter ranges and distributions for Optuna trial sampling",
    )

    @model_validator(mode="after")
    def _no_searched_feature_fields(self) -> "HParamStudySpec":
        # The trainer always reads these from `features`, so a searched value
        # would be recorded in the registry but never trained.
        pinned = sorted(set(self.search_space) & set(FeatureSetSpec.model_fields))
        if pinned:
            raise ValueError(
                f"search_space cannot tune {pinned}: they are fixed in `features`."
            )
        return self


class SweepSpec(BaseComposableSpec):
    """
    Specification model for controlled parameter sweep experiments.
    Composes market selection, feature set parameters, date ranges, sweep parameters,
    base model/training parameters, and the venue and portfolio.
    """

    sweep_name: str = Field(
        ..., description="Unique name identifier for parameter sweep"
    )
    model_type: str = Field(
        default="lstm", description="Target model architecture name"
    )
    sweep_param: str = Field(
        ..., description="Hyperparameter name to sweep across grid"
    )
    sweep_values: List[Any] = Field(
        ..., description="List of parameter values to sweep"
    )

    market: MarketSpec = Field(default_factory=MarketSpec)
    features: FeatureSetSpec = Field(default_factory=FeatureSetSpec)
    train_dates: DateRangeSpec = Field(default_factory=DateRangeSpec)
    test_dates: DateRangeSpec = Field(default_factory=DateRangeSpec)
    venue: SimVenueSpec
    portfolio: PortfolioSpec = Field(default_factory=PortfolioSpec)
    target: TargetSpec = Field(
        default_factory=TargetSpec.fill_to_fill,
        description="What the models predict (T1); fill to fill, h = 1 by default",
    )
    allow_target_mismatch: bool = Field(
        default=False,
        description="Backtest even when the venue's fill differs from the target's "
        "entry (a venue sensitivity test); recorded on the run card",
    )

    base_model_params: Dict[str, Any] = Field(
        default_factory=dict, description="Fixed non-swept model hyperparameters"
    )
    base_train_params: Dict[str, Any] = Field(
        default_factory=dict, description="Fixed non-swept training parameters"
    )

    @model_validator(mode="after")
    def _target_matches_fill(self) -> "SweepSpec":
        # Refuse a mismatch when the spec loads, not after the first model
        # has trained and been registered.
        check_target_fill(self.target, self.venue.fill, self.allow_target_mismatch)
        return self

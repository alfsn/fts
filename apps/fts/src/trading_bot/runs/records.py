# src/trading_bot/runs/records.py
"""What callers see of a run: plain Pydantic records, never ORM rows."""

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict

from ..core.enums import OrderSide

RunKind = Literal["backtest", "live"]


class _Record(BaseModel):
    # from_attributes: the store builds records straight from ORM rows
    # (model_validate), so a new column is mapped in one place, the record.
    model_config = ConfigDict(extra="forbid", frozen=True, from_attributes=True)


class RunHeader(_Record):
    """The run card."""

    run_id: str
    kind: RunKind
    strategy_name: Optional[str] = None
    instrument_id: Optional[str] = None
    initial_cash: Optional[float] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None
    # The strategy version (M3): None for runs that don't compute it (sweeps)
    strategy_line_id: Optional[str] = None
    commit: Optional[str] = None
    dirty: Optional[bool] = None
    # Where the orders went (M4): a simulated run's full SimVenueSpec, or a
    # plugin's {kind, class_path} (never its params). A plain dict, so
    # ``runs`` never imports ``execution``.
    venue: Optional[Dict[str, Any]] = None
    # The model's target against the venue's fill (T1,
    # ``trading_bot.modeling.targets.check_target_fill``)
    target_check: Optional[Dict[str, Any]] = None


class RunMarket(_Record):
    """One instrument and strategy a run made predictions for. A run can
    have several; its card only names the first."""

    run_id: str
    instrument_id: str
    strategy_name: str


class Segment(_Record):
    """Which model (and deployment) traded the run from ``start_time`` to
    ``end_time``. No times: the whole run."""

    model_id: Optional[str] = None
    deployment_id: Optional[str] = None
    start_time: Optional[datetime] = None
    end_time: Optional[datetime] = None


class EquityPoint(_Record):
    timestamp: datetime
    cash: float
    position: float
    close: float
    equity: float


class Fill(_Record):
    """One fill at the bar time it happened."""

    order_id: Optional[str] = None
    instrument_id: str
    side: OrderSide
    outcome: Optional[str] = None
    quantity: float
    fill_price: float
    fees: float = 0.0  # commission, in the quote currency
    fill_timestamp: datetime


class Prediction(_Record):
    timestamp: datetime
    instrument_id: str
    strategy_name: str
    prediction_output: Optional[str] = None
    predicted_signal: str
    confidence: float
    actual_future_return: Optional[float] = None


class RunRecord(_Record):
    """Everything saved for one run."""

    header: RunHeader
    segments: List[Segment] = []
    equity: List[EquityPoint] = []
    fills: List[Fill] = []
    predictions: List[Prediction] = []

    @property
    def model_id(self) -> Optional[str]:
        """The model of a single-segment run; None when there are several."""
        ids = {s.model_id for s in self.segments}
        return ids.pop() if len(ids) == 1 else None

    @property
    def deployment_id(self) -> Optional[str]:
        """The deployment of a single-deployment run; None when there are several."""
        ids = {s.deployment_id for s in self.segments}
        return ids.pop() if len(ids) == 1 else None

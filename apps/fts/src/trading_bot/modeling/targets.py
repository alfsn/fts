"""Where a run's orders fill (F1): read from the model, never from a venue YAML.

A model learns one move, ``target.entry`` to ``target.exit``, on bars of one
size. The run's fill is the target's entry, and ``quant_core.price_points.
fill_event`` turns it and the bar size into the event an order can trade at
(the open or close auction, or the next trade). A venue that can't do that
event is refused (``trading_bot.execution.build.build_venue``). Only the
simulator takes a ``fill_override``, for a deliberate what-if run; the card
records where the fill came from.
"""

from typing import Any, Dict, Iterable, Literal, Optional

from pydantic import BaseModel, ConfigDict
from quant_core.intervals import interval_to_timedelta
from quant_core.price_points import FillEvent, PricePoint, TargetSpec, fill_event

# The fill a run without a model uses: the next bar's open.
DEFAULT_FILL = PricePoint(field="open", offset=1)


class RunFillError(ValueError):
    """The run's fill can't be decided, or no venue can trade it."""


class RunFill(BaseModel):
    """The run's fill: the price point the simulator fills at, the bar size,
    the event a broker trades at (None only for a simulator override that has
    no event), where the fill came from, and the model's target."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fill: PricePoint
    interval: str
    event: Optional[FillEvent]
    source: Literal["model", "override", "default"]
    target: Optional[TargetSpec] = None

    def record(self) -> Dict[str, Any]:
        """What the run card keeps (``runs.target_check``)."""
        return {
            "target": self.target.label if self.target else None,
            "fill": self.fill.label,
            "interval": self.interval,
            "event": self.event.value if self.event else None,
            "source": self.source,
        }


def run_fill(
    target: Optional[TargetSpec],
    interval: str,
    override: Optional[PricePoint] = None,
) -> RunFill:
    """The fill of a run whose model predicts ``target`` on ``interval`` bars
    (no target: a run without a model, filling at ``DEFAULT_FILL``). Raises
    ``RunFillError`` when no event trades the fill, or when the target exits
    at another field than it enters (its trades couldn't capture the move),
    unless ``override`` sets the fill on purpose."""
    interval_to_timedelta(interval)  # an unknown interval fails here
    if override is not None:
        try:
            event: Optional[FillEvent] = fill_event(override, interval)
        except ValueError:
            event = None  # the simulator fills it anyway; no broker takes an override
        return RunFill(
            fill=override,
            interval=interval,
            event=event,
            source="override",
            target=target,
        )
    if target is not None and target.exit.field != target.entry.field:
        raise RunFillError(
            f"The model's target {target.label} enters at the {target.entry.field} "
            f"and exits at the {target.exit.field}: its trades fill at the "
            f"{target.entry.field} both ways, so they can't capture the move. "
            "Retrain on a target that exits at the field it enters, or set the "
            "simulator's `fill_override` for a deliberate what-if run."
        )
    fill = target.entry if target is not None else DEFAULT_FILL
    try:
        event = fill_event(fill, interval)
    except ValueError as e:
        raise RunFillError(
            f"{e} Retrain on a target with a fill event, or set the simulator's "
            "`fill_override` for a deliberate what-if run."
        ) from e
    return RunFill(
        fill=fill,
        interval=interval,
        event=event,
        source="model" if target is not None else "default",
        target=target,
    )


def resolve_run_fill(
    strategies: Iterable[Any],
    *,
    override: Optional[PricePoint] = None,
    interval: Optional[str] = None,
) -> RunFill:
    """``run_fill`` for the run's model, read from its strategies
    (``BaseStrategy.target`` and ``interval``). Two models with different
    targets or bar sizes are refused: a run has one fill. A run without a
    model must state ``interval``; one with a model may, and it must be the
    model's."""
    with_model = [s for s in strategies if s.target is not None]
    if not with_model:
        if interval is None:
            raise RunFillError(
                "A run without a model must state its bar size (`interval:` in the task)."
            )
        return run_fill(None, interval, override)
    for s in with_model:
        if s.interval is None:
            raise RunFillError(
                f"The model predicting {s.target.label} has no bar size."
            )
    # Bar sizes compare as durations: '1d' and '1D' are one size.
    models = {(s.target, interval_to_timedelta(s.interval)) for s in with_model}
    if len(models) > 1:
        labels = sorted(f"{s.target.label} on {s.interval}" for s in with_model)
        raise RunFillError(f"The run's models differ in target or bar size: {labels}.")
    target, model_interval = with_model[0].target, with_model[0].interval
    if interval is not None and interval_to_timedelta(
        interval
    ) != interval_to_timedelta(model_interval):
        raise RunFillError(
            f"The task's interval {interval} is not the model's bar size {model_interval}."
        )
    return run_fill(target, model_interval, override)

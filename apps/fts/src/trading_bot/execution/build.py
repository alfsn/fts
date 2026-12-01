# src/trading_bot/execution/build.py
"""The one place a venue is made from its spec (M4), and the one place its
run-card record is made (M5)."""

from typing import Optional, Type, overload

from quant_broker.ibkr.venue import IBKRVenue, IBKRVenueSpec
from quant_broker.interfaces import Venue
from quant_core.price_points import PricePoint

from ..config import ComponentConfig
from ..core.loader import PluginLoader
from ..modeling.targets import RunFill, RunFillError
from .sim_venue import SimVenue
from .spec import PluginVenueSpec, SimVenueSpec, VenueSpec


def fill_override(spec: VenueSpec) -> Optional[PricePoint]:
    """The simulator's ``fill_override``; None for any other venue (only
    the simulator takes one, F1-D3)."""
    return spec.fill_override if isinstance(spec, SimVenueSpec) else None


@overload
def build_venue(spec: SimVenueSpec, run_fill: RunFill) -> SimVenue: ...


@overload
def build_venue(spec: VenueSpec, run_fill: RunFill) -> Venue: ...


def build_venue(spec: VenueSpec, run_fill: RunFill) -> Venue:
    """The venue ``spec`` describes, trading at ``run_fill``: a ``SimVenue``
    for ``kind: simulated`` (given the fill's price point), a connected
    broker venue for a broker's kind (given its event), the loaded class for
    ``kind: plugin``. A venue whose class doesn't list the run's fill event is
    refused first, before a broker connects (F1-D10), and a run without a
    model runs on the simulator only (F1-D4). The runner, the backtests and
    the sweep all get theirs here."""
    if run_fill.source == "default" and not isinstance(spec, SimVenueSpec):
        raise RunFillError(
            f"A run without a model runs on the simulator only, not on a "
            f"`kind: {spec.kind}` venue."
        )
    if isinstance(spec, SimVenueSpec):
        _check_event(SimVenue, run_fill)
        return SimVenue(spec, run_fill.fill)
    if isinstance(spec, IBKRVenueSpec):
        _check_event(IBKRVenue, run_fill)
        return IBKRVenue.connect(spec, run_fill.event)
    _check_event(PluginLoader.load_class(spec.class_path), run_fill)
    handler = PluginLoader.instantiate(
        ComponentConfig(class_path=spec.class_path, params=spec.params)
    )
    if not isinstance(handler, Venue):
        raise TypeError(f"{spec.class_path} is not a Venue.")
    return handler


def _check_event(venue_class: Type, run_fill: RunFill) -> None:
    """The one check that a venue can trade the run's fill event. Only the
    simulator runs a fill with no event (an override)."""
    if run_fill.event is None and venue_class is SimVenue:
        return
    events = getattr(venue_class, "fill_events", frozenset())
    if run_fill.event not in events:
        listed = sorted(e.value for e in events) or "none"
        raise RunFillError(
            f"{venue_class.__name__} can't trade the run's fill "
            f"{run_fill.fill.label} on {run_fill.interval} bars "
            f"(event {run_fill.event.value if run_fill.event else 'none'}); "
            f"it lists {listed}."
        )


def venue_record(spec: VenueSpec, run_fill: RunFill) -> dict:
    """What the run card keeps of a venue, with the fill it traded at: the
    simulator's full spec; a broker's kind, order styles and commission
    estimate, never its connection (host, port, client id, account); a
    plugin's kind and class path, never its params (they could hold
    credentials)."""
    fill = {"fill": run_fill.fill.model_dump(mode="json")}
    if isinstance(spec, SimVenueSpec):
        return {**spec.model_dump(mode="json"), **fill}
    if isinstance(spec, PluginVenueSpec):
        return {"kind": "plugin", "class_path": spec.class_path, **fill}
    return {
        **spec.model_dump(
            mode="json", include={"kind", "order", "commission", "currency"}
        ),
        **fill,
    }

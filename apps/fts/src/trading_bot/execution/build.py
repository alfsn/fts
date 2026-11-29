# src/trading_bot/execution/build.py
"""The one place a venue is made from its spec (M4)."""

from typing import overload

from ..config import ComponentConfig
from ..core.loader import PluginLoader
from .abc import BaseExecutionHandler
from .sim_venue import SimVenue
from .spec import PluginVenueSpec, SimVenueSpec, VenueSpec


@overload
def build_venue(spec: SimVenueSpec) -> SimVenue: ...


@overload
def build_venue(spec: PluginVenueSpec) -> BaseExecutionHandler: ...


def build_venue(spec: VenueSpec) -> BaseExecutionHandler:
    """The venue ``spec`` describes: a ``SimVenue`` for ``kind: simulated``,
    the loaded class for ``kind: plugin``. The runner, the backtests and the
    sweep all get theirs here."""
    if isinstance(spec, SimVenueSpec):
        return SimVenue(spec)
    return PluginLoader.instantiate(
        ComponentConfig(class_path=spec.class_path, params=spec.params)
    )


def venue_record(spec: VenueSpec) -> dict:
    """What the run card keeps of a venue: the simulator's full spec, or a
    plugin's kind and class path (never its params)."""
    if isinstance(spec, SimVenueSpec):
        return spec.model_dump(mode="json")
    return {"kind": spec.kind, "class_path": spec.class_path}

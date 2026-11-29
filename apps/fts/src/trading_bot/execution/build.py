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
    handler = PluginLoader.instantiate(
        ComponentConfig(class_path=spec.class_path, params=spec.params)
    )
    if not isinstance(handler, BaseExecutionHandler):
        raise TypeError(f"{spec.class_path} is not a BaseExecutionHandler.")
    return handler

# src/trading_bot/execution/build.py
"""The one place a venue is made from its spec (M4), and the one place its
run-card record is made (M5)."""

from typing import overload

from quant_broker.ibkr.venue import IBKRVenue, IBKRVenueSpec
from quant_broker.interfaces import Venue

from ..config import ComponentConfig
from ..core.loader import PluginLoader
from .sim_venue import SimVenue
from .spec import PluginVenueSpec, SimVenueSpec, VenueSpec


@overload
def build_venue(spec: SimVenueSpec) -> SimVenue: ...


@overload
def build_venue(spec: VenueSpec) -> Venue: ...


def build_venue(spec: VenueSpec) -> Venue:
    """The venue ``spec`` describes: a ``SimVenue`` for ``kind: simulated``,
    a connected broker venue for a broker's kind, the loaded class for
    ``kind: plugin``. The runner, the backtests and the sweep all get theirs
    here."""
    if isinstance(spec, SimVenueSpec):
        return SimVenue(spec)
    if isinstance(spec, IBKRVenueSpec):
        return IBKRVenue.connect(spec)
    handler = PluginLoader.instantiate(
        ComponentConfig(class_path=spec.class_path, params=spec.params)
    )
    if not isinstance(handler, Venue):
        raise TypeError(f"{spec.class_path} is not a Venue.")
    return handler


def venue_record(spec: VenueSpec) -> dict:
    """What the run card keeps of a venue: the simulator's full spec; a
    broker's kind, fill, order styles and commission estimate, never its
    connection (host, port, client id, account); a plugin's kind and class
    path, never its params (they could hold credentials)."""
    if isinstance(spec, SimVenueSpec):
        return spec.model_dump(mode="json")
    if isinstance(spec, PluginVenueSpec):
        return {"kind": "plugin", "class_path": spec.class_path}
    return spec.model_dump(
        mode="json", include={"kind", "fill", "order", "commission", "currency"}
    )

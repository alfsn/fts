# src/trading_bot/execution/build.py
"""The one place a ``SimVenue`` is made (M4)."""

from .sim_venue import SimVenue
from .spec import ExecutionSpec


def build_sim_venue(spec: ExecutionSpec) -> SimVenue:
    """The simulated venue that fills orders as ``spec`` says. The runner,
    the backtests and the sweep all get theirs here."""
    return SimVenue(spec)

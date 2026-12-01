"""
Price points (T1): which price of which bar, counted from the signal bar t.

A ``PricePoint`` is a field of a bar and an offset in bars: ``{open, 1}`` is
the next bar's open. Fills and targets are both price points:

- a **fill** is where a market order trades: ``open`` or ``close``, offset
  >= 1. It is the model's target entry (F1), and ``fill_event`` turns it and
  the bar size into the event a venue trades at;
- a **target** (``TargetSpec``) is the log return from an ``entry`` point to
  an ``exit`` point, ``log(exit / entry)``; its horizon is the bars it spans.

Shared by fts's venue and trainers, and later by the analyser's what-if (A1).
"""

import math
from datetime import datetime, timedelta
from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .intervals import bar_end, interval_to_timedelta
from .models import BarData

PriceField = Literal["open", "high", "low", "close"]


class PricePoint(BaseModel):
    """A field of the bar ``offset`` bars after the signal bar."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: PriceField
    offset: int = Field(..., ge=0)

    @property
    def label(self) -> str:
        return f"{self.field}[t+{self.offset}]" if self.offset else f"{self.field}[t]"

    def time(self, bar: BarData) -> datetime:
        """When this price traded: the bar's start for ``open``; for
        ``close``, the last instant of the bar's own period (its end minus
        1 µs), so a daily close keeps its date and sorts after that bar's
        open. Not the exchange's session close: that needs a calendar. High
        and low happened at an unknown moment inside the bar, so they have
        no time."""
        if self.field == "open":
            return bar.timestamp
        if self.field == "close":
            if not bar.interval:
                raise ValueError(
                    f"A close price point needs the bar's interval to know when "
                    f"the bar ends; the bar at {bar.timestamp} has none."
                )
            return bar_end(bar.timestamp, bar.interval) - timedelta(microseconds=1)
        raise ValueError(f"A {self.field} price has no known time inside its bar.")


def _slot(point: PricePoint, late: bool) -> int:
    """``point`` on the half-bar timeline of ``TargetSpec.horizon``."""
    if point.field == "open":
        return 2 * point.offset
    if point.field == "close":
        return 2 * point.offset + 1
    return 2 * point.offset + (1 if late else 0)


class TargetSpec(BaseModel):
    """What a model predicts: ``log(exit / entry)``, on total-return prices.

    The exit is never known at the signal (offset >= 1); an entry at offset 0
    can only be the close the signal is computed from. The exit comes after
    the entry: a later bar, or the same bar from open to close (the order of
    a bar's high and low is unknown)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entry: PricePoint
    exit: PricePoint

    @model_validator(mode="after")
    def _exit_after_entry(self) -> "TargetSpec":
        if self.exit.offset < 1:
            raise ValueError(
                f"A target's exit is known at the signal: {self.exit.label}."
            )
        if self.entry.offset == 0 and self.entry.field != "close":
            raise ValueError(
                f"An entry at the signal bar can only be its close, not {self.entry.label}."
            )
        same_bar_open_to_close = (
            self.exit.offset == self.entry.offset
            and self.entry.field == "open"
            and self.exit.field == "close"
        )
        if not (self.exit.offset > self.entry.offset or same_bar_open_to_close):
            raise ValueError(
                f"A target's exit must come after its entry: {self.label}."
            )
        return self

    @property
    def horizon(self) -> int:
        """How many bars the target's return spans (purge, embargo and HAC
        lags read it), at least 1.

        Prices sit on a timeline of half-bar slots: ``open[k]`` at 2k,
        ``close[k]`` at 2k + 1, and the gap from ``close[k]`` to ``open[k+1]``
        is its own slot, whether the market closed in between or not. High
        and low are somewhere inside their bar, so they count as early as an
        entry and as late as an exit (the safe side for purging). The horizon
        is the slots spanned, in whole bars: open[1]→close[3] spans 3 bars."""
        slots = _slot(self.exit, late=True) - _slot(self.entry, late=False)
        return max(1, math.ceil(slots / 2))

    @property
    def label(self) -> str:
        return f"{self.entry.label}→{self.exit.label}"

    @classmethod
    def fill_to_fill(cls, horizon: int = 1) -> "TargetSpec":
        """The default: buy at the next open, sell at the open ``horizon``
        bars later, what a trade on the default venue captures."""
        return cls(
            entry=PricePoint(field="open", offset=1),
            exit=PricePoint(field="open", offset=1 + horizon),
        )


class FillEvent(str, Enum):
    """When an order sent at the signal can trade (F1-D5): what a venue can
    do, whatever the bar size. A broker lists the ones it supports."""

    OPEN_AUCTION = "open_auction"
    CLOSE_AUCTION = "close_auction"
    NEXT_TRADE = "next_trade"


def fill_event(point: PricePoint, interval: str) -> FillEvent:
    """The event that trades at ``point`` for a model of ``interval`` bars;
    raises with the reason when none does. An order goes out at the signal,
    so it reaches only the next event (offset 1). A daily bar's open and
    close are the exchange's auctions; a shorter bar's open is the next
    trade. An intraday close or a weekly bar has no event until the session
    calendar (S1)."""
    if point.offset != 1:
        raise ValueError(
            f"No order sent at the signal fills at {point.label}: it reaches "
            "only the next event (offset 1)."
        )
    length = interval_to_timedelta(interval)
    day = timedelta(days=1)
    if length == day and point.field == "open":
        return FillEvent.OPEN_AUCTION
    if length == day and point.field == "close":
        return FillEvent.CLOSE_AUCTION
    if length < day and point.field == "open":
        return FillEvent.NEXT_TRADE
    raise ValueError(
        f"No order fills at the {point.label} of {interval} bars: only a daily "
        "open or close (the auctions) or an intraday open (the next trade)."
    )

"""
Corporate-action maths (PR 2a).

The cache stores prices **as traded** (raw) and a list of corporate actions;
every other basis is derived on read. Two directions:

- ``unadjust_splits`` / ``unadjust_dividends`` undo a vendor's retroactive split
  adjustment so adapters can hand out raw data (Yahoo split-adjusts closes,
  volumes and dividend amounts).
- ``adjust`` turns raw closes into split-adjusted or total-return series at
  read time, CRSP-style; ``adjustment_factor`` gives the factor itself, for
  any price field (opens included).

Dates are compared as **calendar dates in the exchange's local frame**: any
time zone is dropped and the timestamp normalised before comparing. Adapters
call these functions on the vendor frame while it is still in the exchange's
zone, and the cache keys daily bars and ex-dates by that local date.
"""

from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from ..enums import CorporateActionType, PriceAdjustment
from ..models import CorporateAction

PRICE_COLUMNS = ("Open", "High", "Low", "Close")
VOLUME_COLUMN = "Volume"


def local_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Calendar dates of ``index`` in its own zone (tz dropped, normalised)."""
    index = pd.DatetimeIndex(index)
    if index.tz is not None:
        index = index.tz_localize(None)
    return index.normalize()


def local_ex_date(action: CorporateAction) -> pd.Timestamp:
    return local_dates(pd.DatetimeIndex([action.ex_date]))[0]


def _one_instrument(actions: Iterable[CorporateAction]) -> list[CorporateAction]:
    actions = list(actions)
    if len({a.instrument_id for a in actions}) > 1:
        raise ValueError("Corporate actions of more than one instrument were passed.")
    return actions


def _splits(actions: Iterable[CorporateAction]) -> list[CorporateAction]:
    return [a for a in actions if a.action_type is CorporateActionType.SPLIT]


def _dividends(actions: Iterable[CorporateAction]) -> list[CorporateAction]:
    return [a for a in actions if a.action_type is CorporateActionType.DIVIDEND]


def split_factor(
    index: pd.DatetimeIndex, actions: Sequence[CorporateAction]
) -> pd.Series:
    """
    For each date t, the product of ``ratio`` over splits with ex-date > t:
    how many of today's shares one share held at t has become. 1.0 on and
    after the last ex-date. Non-split actions are ignored.
    """
    dates = local_dates(index)
    factor = np.ones(len(dates))
    for split in _splits(_one_instrument(actions)):
        factor[dates < local_ex_date(split)] *= split.ratio
    return pd.Series(factor, index=index)


def unadjust_splits(
    df: pd.DataFrame,
    actions: Sequence[CorporateAction],
    price_columns: Sequence[str] = PRICE_COLUMNS,
    volume_column: str = VOLUME_COLUMN,
) -> pd.DataFrame:
    """
    Undo a vendor's split adjustment: raw price = adjusted x factor, raw
    volume = adjusted / factor. Columns not named are returned untouched.
    """
    factor = split_factor(df.index, actions)
    raw = df.copy()
    for column in price_columns:
        if column in raw:
            raw[column] = raw[column] * factor
    if volume_column in raw:
        raw[volume_column] = raw[volume_column] / factor
    return raw


def unadjust_dividends(
    dividends: pd.Series, actions: Sequence[CorporateAction]
) -> pd.Series:
    """Split-adjusted per-share amounts -> amounts per share as paid."""
    return dividends * split_factor(dividends.index, actions)


def adjustment_factor(
    closes: pd.Series, actions: Sequence[CorporateAction], mode: PriceAdjustment
) -> pd.Series:
    """
    The factor that turns a raw price of each bar into the requested basis:
    adjusted = raw x factor. It applies to any price of the bar (open, high,
    low, close): an open on an ex-date is already ex-dividend, and that date's
    factor leaves that dividend out.

    SPLIT: 1 / split factor. TOTAL_RETURN: that, times ``1 - D / P_prev`` for
    every price before each dividend's ex-date, where ``D`` is the dividend in
    today's share units and ``P_prev`` the split-adjusted close of the last
    session before the ex-date (what Yahoo's ``Adj Close`` does). A dividend
    with no earlier close, or with an ex-date after the last close (it would
    scale every price equally), changes nothing. ``D >= P_prev`` is a data
    error and raises. The closes are only read for ``P_prev``.
    """
    actions = _one_instrument(actions)
    if mode is PriceAdjustment.RAW:
        return pd.Series(1.0, index=closes.index)

    factor = 1.0 / split_factor(closes.index, actions).to_numpy(dtype=float)
    if mode is PriceAdjustment.SPLIT:
        return pd.Series(factor, index=closes.index)

    dates = local_dates(closes.index)
    split_adjusted = closes.to_numpy(dtype=float) * factor
    for dividend in sorted(_dividends(actions), key=local_ex_date):
        ex = local_ex_date(dividend)
        if ex > dates[-1]:
            continue
        before = dates < ex
        earlier = split_adjusted[before]
        earlier = earlier[~np.isnan(earlier)]
        if not len(earlier):
            continue
        p_prev = earlier[-1]
        d = dividend.amount / split_factor(pd.DatetimeIndex([ex]), actions).iloc[0]
        if not d < p_prev:
            raise ValueError(
                f"{dividend.instrument_id}: dividend {d} on {ex.date()} is not "
                f"below the previous close {p_prev}."
            )
        scale = 1 - d / p_prev
        factor[before] *= scale
        split_adjusted[before] *= scale
    return pd.Series(factor, index=closes.index)


def adjust(
    closes: pd.Series, actions: Sequence[CorporateAction], mode: PriceAdjustment
) -> pd.Series:
    """
    Present raw closes of one instrument in the requested basis (SPLIT or
    TOTAL_RETURN, see ``adjustment_factor``). NaN closes stay NaN.
    """
    if mode is PriceAdjustment.RAW:
        return closes.copy()
    adjusted = closes * adjustment_factor(closes, actions, mode)
    adjusted.name = closes.name
    return adjusted


def adjust_frame(
    closes: pd.DataFrame,
    actions_by_symbol: Mapping[str, Sequence[CorporateAction]],
    mode: PriceAdjustment,
) -> pd.DataFrame:
    """``adjust`` column by column; a symbol without actions is returned as is."""
    return pd.DataFrame(
        {
            symbol: adjust(closes[symbol], actions_by_symbol.get(symbol, ()), mode)
            for symbol in closes.columns
        },
        index=closes.index,
    )


def net_of_withholding(
    actions: Sequence[CorporateAction], rate: float
) -> list[CorporateAction]:
    """
    Dividends scaled by ``1 - rate`` (e.g. 0.30 US withholding on a non-US
    holder), so ``adjust(..., TOTAL_RETURN)`` reinvests what an investor
    actually receives. Splits pass through unchanged.
    """
    if not 0 <= rate < 1:
        raise ValueError(f"Withholding rate must be in [0, 1), got {rate}.")
    return [
        (
            a.model_copy(update={"amount": a.amount * (1 - rate)})
            if a.action_type is CorporateActionType.DIVIDEND
            else a
        )
        for a in actions
    ]


# --- Share counts: what a holder receives (A1) --------------------------------
# The two functions above present *prices*; these two say what happens to a
# *share count* on each session, so every app that holds shares (the ledger,
# the what-if, later fts's backtest) applies corporate actions the same way.


def _ex_position(index: pd.DatetimeIndex, action: CorporateAction) -> int | None:
    """Session of ``index`` on which ``action`` takes effect: the first one on or
    after its ex-date. None when it falls on or before the first session (already
    in the starting count) or after the last one."""
    dates = local_dates(index)
    ex = local_ex_date(action)
    if not dates[0] < ex <= dates[-1]:
        return None
    return int(dates.searchsorted(ex))


def split_ratios(
    index: pd.DatetimeIndex, actions: Sequence[CorporateAction]
) -> pd.Series:
    """
    New shares per share held at the previous close, per session: a split's
    ratio on its first session on or after the ex-date, 1.0 elsewhere (and on
    the first session). The same dates as ``split_factor``: holding q shares
    gives ``q × ratio`` on that session, so shares × raw close moves like
    ``adjust(..., SPLIT)``.
    """
    ratios = np.ones(len(index))
    for split in _splits(_one_instrument(actions)):
        position = _ex_position(index, split)
        if position is not None:
            ratios[position] *= split.ratio
    return pd.Series(ratios, index=index)


def dividends_per_share(
    index: pd.DatetimeIndex, actions: Sequence[CorporateAction], withholding: float
) -> pd.Series:
    """
    Cash per share held at the previous close, per session: each dividend's
    amount (as paid, per share at the time) net of ``withholding``, on its first
    session on or after the ex-date; 0.0 elsewhere. A holder receives
    ``shares at close t−1 × dividends_per_share[t]`` (the ex-date, not the pay
    date, which vendors rarely give). A dividend going ex with a split is paid
    per post-split share (as ``adjust`` reads it), so it is scaled by that
    session's ``split_ratios`` into the previous close's shares.
    """
    ratios = split_ratios(index, actions).to_numpy()
    amounts = np.zeros(len(index))
    for dividend in _dividends(
        net_of_withholding(_one_instrument(actions), withholding)
    ):
        position = _ex_position(index, dividend)
        if position is not None:
            amounts[position] += dividend.amount * ratios[position]
    return pd.Series(amounts, index=index)

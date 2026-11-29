"""
A model's target series (T1): the log return between two price points of a
``TargetSpec``, on total-return prices (what holding the asset earns).

The one home of the target maths: fts's trainers map their bars to
``prices`` and call ``target_returns``; they never slice a target out of the
feature matrix.
"""

from typing import Sequence

import numpy as np
import pandas as pd

from ..enums import PriceAdjustment
from ..models import CorporateAction
from ..price_points import TargetSpec
from .corporate_actions import adjustment_factor


def target_returns(
    prices: pd.DataFrame,
    target: TargetSpec,
    actions: Sequence[CorporateAction] = (),
) -> pd.Series:
    """
    For each signal bar t (the rows of ``prices``, oldest first):
    ``log(exit price of bar t + exit.offset / entry price of bar t + entry.offset)``.

    ``prices`` holds raw ``open``/``high``/``low``/``close`` columns of one
    instrument on a ``DatetimeIndex``. Each field is put on a total-return
    basis with the same per-bar factor. NaN where either bar is past the end
    or a price is missing (never filled).
    """
    factor = adjustment_factor(prices["close"], actions, PriceAdjustment.TOTAL_RETURN)

    def leg(field: str, offset: int) -> np.ndarray:
        adjusted = (prices[field] * factor).to_numpy(dtype=float)
        return pd.Series(adjusted).shift(-offset).to_numpy()

    entry = leg(target.entry.field, target.entry.offset)
    exit_ = leg(target.exit.field, target.exit.offset)
    with np.errstate(divide="ignore", invalid="ignore"):
        y = np.log(exit_ / entry)
    return pd.Series(y, index=prices.index, name=target.label)

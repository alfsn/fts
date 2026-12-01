"""T1: price points, target validation and the target series."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from quant_core.analytics import target_returns
from quant_core.enums import BarType, CorporateActionType
from quant_core.models import BarData, CorporateAction
from quant_core.price_points import PricePoint, TargetSpec

T0 = datetime(2026, 1, 5, tzinfo=timezone.utc)


def _bar(interval="1d"):
    return BarData(
        timestamp=T0,
        open=10,
        high=11,
        low=9,
        close=10.5,
        volume=1,
        bar_type=BarType.TIME,
        interval=interval,
        ticks_count=1,
        dollar_volume=10,
    )


def _point(field, offset):
    return {"field": field, "offset": offset}


def test_open_is_stamped_at_the_start_and_close_at_the_end():
    assert PricePoint(field="open", offset=1).time(_bar()) == T0
    close = PricePoint(field="close", offset=1).time(_bar())
    assert close == T0 + timedelta(days=1) - timedelta(microseconds=1)
    assert close.date() == T0.date()


def test_a_monthly_close_ends_at_the_calendar_month():
    feb = _bar(interval="1mo").model_copy(
        update={"timestamp": datetime(2026, 2, 1, tzinfo=timezone.utc)}
    )
    close = PricePoint(field="close", offset=1).time(feb)
    assert close == datetime(2026, 3, 1, tzinfo=timezone.utc) - timedelta(
        microseconds=1
    )


def test_close_needs_the_bar_interval():
    with pytest.raises(ValueError, match="interval"):
        PricePoint(field="close", offset=1).time(_bar(interval=None))


def test_high_has_no_time():
    with pytest.raises(ValueError):
        PricePoint(field="high", offset=1).time(_bar())


@pytest.mark.parametrize(
    "entry, exit_",
    [
        (_point("open", 1), _point("open", 2)),
        (_point("close", 0), _point("close", 3)),
        (_point("close", 0), _point("open", 1)),  # overnight
        (_point("open", 1), _point("close", 1)),  # intraday
        (_point("high", 1), _point("open", 2)),
    ],
)
def test_valid_targets(entry, exit_):
    TargetSpec(entry=entry, exit=exit_)


@pytest.mark.parametrize(
    "entry, exit_",
    [
        (_point("close", 0), _point("close", 0)),  # exit known at the signal
        (_point("open", 0), _point("open", 1)),  # entry before the signal
        (_point("high", 1), _point("low", 1)),  # order inside a bar unknown
        (_point("open", 2), _point("open", 1)),
        (_point("close", 1), _point("open", 1)),
    ],
)
def test_invalid_targets(entry, exit_):
    with pytest.raises(ValidationError):
        TargetSpec(entry=entry, exit=exit_)


@pytest.mark.parametrize(
    "entry, exit_, horizon",
    [
        (_point("open", 1), _point("open", 2), 1),
        (_point("open", 1), _point("close", 1), 1),  # same bar, was 0
        (_point("close", 0), _point("open", 1), 1),  # overnight
        (_point("close", 0), _point("close", 3), 3),
        (_point("open", 1), _point("close", 3), 3),  # was 2
        (_point("open", 1), _point("open", 4), 3),
    ],
)
def test_horizon_counts_the_bars_the_return_spans(entry, exit_, horizon):
    assert TargetSpec(entry=entry, exit=exit_).horizon == horizon


def test_target_spec_forbids_extra_fields():
    with pytest.raises(ValidationError):
        TargetSpec(entry=_point("open", 1), exit=_point("open", 2), horizon=1)


def _prices(n=10):
    index = pd.date_range("2026-01-05", periods=n, freq="D")
    rng = np.random.default_rng(0)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    return pd.DataFrame(
        {"open": open_, "high": close * 1.01, "low": close * 0.99, "close": close},
        index=index,
    )


@pytest.mark.parametrize("h", [1, 3])
def test_fill_to_fill_and_close_to_close(h):
    prices = _prices()
    o, c = prices["open"].to_numpy(), prices["close"].to_numpy()
    n = len(prices)

    y = target_returns(prices, TargetSpec.fill_to_fill(h)).to_numpy()
    expected = [np.log(o[t + 1 + h] / o[t + 1]) for t in range(n - 1 - h)]
    np.testing.assert_allclose(y[: n - 1 - h], expected)
    assert np.isnan(y[n - 1 - h :]).all()

    close_to_close = TargetSpec(entry=_point("close", 0), exit=_point("close", h))
    y = target_returns(prices, close_to_close).to_numpy()
    expected = [np.log(c[t + h] / c[t]) for t in range(n - h)]
    np.testing.assert_allclose(y[: n - h], expected)


def test_a_dividend_adds_to_the_target_across_its_ex_date():
    prices = _prices(4)
    ex = prices.index[2]
    dividend = CorporateAction(
        instrument_id="X",
        action_type=CorporateActionType.DIVIDEND,
        ex_date=ex,
        amount=1.0,
    )
    target = TargetSpec.fill_to_fill(1)
    raw = target_returns(prices, target)
    total = target_returns(prices, target, [dividend])
    # open[1] -> open[2] spans the ex-date: entry scaled by 1 - D / close[1]
    keep = 1 - 1.0 / prices["close"].iloc[1]
    assert total.iloc[0] == pytest.approx(raw.iloc[0] - np.log(keep))
    assert total.iloc[1] == pytest.approx(raw.iloc[1])


def test_a_missing_price_gives_nan_never_a_filled_value():
    prices = _prices(5)
    prices.iloc[2, prices.columns.get_loc("open")] = np.nan
    y = target_returns(prices, TargetSpec.fill_to_fill(1))
    assert np.isnan(y.iloc[0]) and np.isnan(y.iloc[1])
    assert not np.isnan(y.iloc[2])


def test_a_fill_event_needs_the_bar_size():
    from quant_core.price_points import FillEvent, fill_event

    open1, close1 = PricePoint(field="open", offset=1), PricePoint(
        field="close", offset=1
    )
    assert fill_event(open1, "1d") == FillEvent.OPEN_AUCTION
    assert fill_event(close1, "1D") == FillEvent.CLOSE_AUCTION
    assert fill_event(open1, "1m") == FillEvent.NEXT_TRADE
    assert fill_event(open1, "30m") == FillEvent.NEXT_TRADE
    for point, interval in [
        (close1, "1m"),  # an intraday close: no event before S1
        (open1, "1wk"),
        (PricePoint(field="open", offset=2), "1d"),
    ]:
        with pytest.raises(ValueError):
            fill_event(point, interval)

"""F1: the run's fill is read from the model's target and bar size."""

from types import SimpleNamespace

import pytest
from quant_core.price_points import FillEvent, PricePoint, TargetSpec
from trading_bot.modeling.targets import RunFillError, resolve_run_fill, run_fill

OPEN1, CLOSE1 = PricePoint(field="open", offset=1), PricePoint(field="close", offset=1)
CLOSE_TO_CLOSE = TargetSpec(entry=CLOSE1, exit=PricePoint(field="close", offset=2))


def model(target=TargetSpec.fill_to_fill(1), interval="1d"):
    return SimpleNamespace(target=target, interval=interval)


def test_the_bar_size_picks_the_event():
    assert resolve_run_fill([model()]).event == FillEvent.OPEN_AUCTION
    one_minute = resolve_run_fill([model(interval="1m")])
    assert (one_minute.event, one_minute.source) == (FillEvent.NEXT_TRADE, "model")
    crypto = resolve_run_fill([model(interval="30m")])
    assert crypto.fill == OPEN1


def test_a_target_without_an_event_needs_an_override():
    with pytest.raises(RunFillError, match="fill_override"):
        resolve_run_fill([model(CLOSE_TO_CLOSE, "1m")])
    what_if = resolve_run_fill([model(CLOSE_TO_CLOSE, "1m")], override=CLOSE1)
    assert (what_if.fill, what_if.event, what_if.source) == (CLOSE1, None, "override")


def test_a_run_has_one_bar_size():
    with pytest.raises(RunFillError, match="interval"):
        resolve_run_fill([SimpleNamespace(target=None, interval=None)])
    assert resolve_run_fill([], interval="1d").source == "default"
    with pytest.raises(RunFillError, match="differ"):
        resolve_run_fill([model(), model(interval="1h")])
    with pytest.raises(RunFillError, match="not the model's"):
        resolve_run_fill([model()], interval="1h")
    assert resolve_run_fill([model()], interval="1D").interval == "1d"


def test_a_target_exiting_at_another_field_is_refused():
    open_to_close = TargetSpec(entry=OPEN1, exit=CLOSE1)
    with pytest.raises(RunFillError, match="capture"):
        run_fill(open_to_close, "1d")

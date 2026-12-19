"""T1: the training label is the spec's target, cumulative over its horizon."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from quant_core.enums import BarType
from quant_core.price_points import PricePoint, TargetSpec
from trading_bot.core.schemas import BarData
from trading_bot.core.transforms import LogReturnTransform
from trading_bot.modeling import (
    BaseONNXModelTrainer,
    BaseTrainerConfig,
    ONNXModelMetadata,
)


class _Windows(BaseONNXModelTrainer):
    """Only the shared data prep."""

    def __init__(self, lookback):
        self.lookback_period = lookback
        self.transform = LogReturnTransform()

    def _train_to_onnx(self, historical_bars):
        return b""


def _bars(n=60):
    rng = np.random.default_rng(1)
    close = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.005, n))
    t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return [
        BarData(
            timestamp=t0 + timedelta(hours=i),
            open=o,
            high=max(o, c) * 1.01,
            low=min(o, c) * 0.99,
            close=c,
            volume=1.0,
            bar_type=BarType.TIME,
            interval="1h",
            ticks_count=1,
            dollar_volume=c,
        )
        for i, (o, c) in enumerate(zip(open_, close))
    ]


CLOSE_TO_CLOSE = lambda h: TargetSpec(  # noqa: E731
    entry=PricePoint(field="close", offset=0), exit=PricePoint(field="close", offset=h)
)


@pytest.mark.parametrize("h", [1, 3])
@pytest.mark.parametrize(
    "target, expected",
    [
        (TargetSpec.fill_to_fill, lambda o, c, t, h: np.log(o[t + 1 + h] / o[t + 1])),
        (CLOSE_TO_CLOSE, lambda o, c, t, h: np.log(c[t + h] / c[t])),
    ],
)
def test_the_label_is_the_target_over_the_whole_horizon(h, target, expected):
    # Before T1 the label was column 0 of bar t+h alone: wrong for h = 3
    bars = _bars()
    o = np.array([b.open for b in bars])
    c = np.array([b.close for b in bars])
    windows = _Windows(lookback=5)
    config = BaseTrainerConfig(lookback_period=5, target=target(h))
    X_train, y_train, X_val, y_val = windows._prepare_windows(bars, config)

    for y, signal in (
        (y_train, windows.train_signal_bars_),
        (y_val, windows.val_signal_bars_),
    ):
        np.testing.assert_allclose(y, [expected(o, c, t, h) for t in signal], rtol=1e-5)
    # The window ends on the signal bar: its last row is close[t] / close[t-1]
    t = windows.val_signal_bars_[0]
    assert X_val[0, -1, 0] == pytest.approx(np.log(c[t] / c[t - 1]), abs=1e-6)


def test_too_few_rows_for_the_target_returns_none():
    # 9 rows; a lookback of 5 and an exit 6 bars out need 11
    config = BaseTrainerConfig(lookback_period=5, target=TargetSpec.fill_to_fill(5))
    assert _Windows(lookback=5)._prepare_windows(_bars(10), config) is None


def test_a_model_file_without_a_target_is_refused():
    meta = {
        "train_start_date": "2026-01-01T00:00:00+00:00",
        "train_end_date": "2026-02-01T00:00:00+00:00",
        "lookback_period": "10",
        "horizon": "1",
        "interval": "1d",
        "val_ratio": "0.2",
    }
    with pytest.raises(ValueError, match="target"):
        ONNXModelMetadata.from_custom_metadata(meta)


def test_a_model_file_records_its_bar_size():
    # F1: the interval round-trips; a file without one (trained before F1)
    # is refused, since the fill can't be decided without it.
    meta = {
        "train_start_date": "2026-01-01T00:00:00+00:00",
        "train_end_date": "2026-02-01T00:00:00+00:00",
        "lookback_period": "10",
        "target": TargetSpec.fill_to_fill(1).model_dump_json(),
        "interval": "30m",
        "val_ratio": "0.2",
    }
    loaded = ONNXModelMetadata.from_custom_metadata(meta)
    assert loaded.interval == "30m"
    assert ONNXModelMetadata.from_custom_metadata(loaded.to_custom_metadata()) == loaded
    del meta["interval"]
    with pytest.raises(ValueError, match="interval"):
        ONNXModelMetadata.from_custom_metadata(meta)


def test_a_misspelt_trainer_setting_fails():
    with pytest.raises(ValueError):
        BaseTrainerConfig(lookback_perod=5)

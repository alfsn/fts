# tests/unit/test_event_loop.py

from unittest.mock import MagicMock

import pytest
from trading_bot.core.loop import HistoricalReplayLoop, RealTimePollingLoop, check_loop
from trading_bot.core.pipeline import TradingPipeline


@pytest.fixture
def mock_pipeline() -> MagicMock:
    """Mocks the TradingPipeline."""
    return MagicMock(spec=TradingPipeline)


def test_real_time_polling_loop_limit(mock_pipeline):
    """
    Tests that RealTimePollingLoop periodically triggers the pipeline tick
    and terminates successfully after reaching the max_ticks limit.
    """
    # Initialize with a very small sleep interval (0.01 seconds) and a limit of 2 ticks
    loop_driver = RealTimePollingLoop(interval_seconds=0.01, max_ticks=2)

    # Start loop
    loop_driver.start(pipeline=mock_pipeline)

    # Assertions: Pipeline was triggered exactly twice; the first heartbeat
    # after a (re)start records bars without trading (F1)
    calls = mock_pipeline.execute_single_tick.call_args_list
    assert [c.kwargs["trade"] for c in calls] == [False, True]


def test_historical_replay_loop(mock_pipeline):
    """
    Tests that HistoricalReplayLoop executes the pipeline tick once
    representing the data replay cycle.
    """
    from datetime import datetime, timezone

    from trading_bot.backtesting.abc import BaseBacktestDataReader

    mock_reader = MagicMock(spec=BaseBacktestDataReader)
    mock_tick = MagicMock()
    mock_tick.timestamp = datetime(2026, 5, 30, 12, 0, 0, tzinfo=timezone.utc)
    mock_reader.read_data.return_value = [mock_tick]

    loop_driver = HistoricalReplayLoop(data_reader=mock_reader)

    # Start loop
    loop_driver.start(pipeline=mock_pipeline)

    # Assertions: Pipeline tick executed once
    assert mock_pipeline.execute_single_tick.call_count == 1


def test_event_loop_run_kind_property():
    """
    Tests that loop drivers name the kind of run they drive.
    """
    polling_loop = RealTimePollingLoop(interval_seconds=0.01, max_ticks=1)
    replay_loop = HistoricalReplayLoop()

    assert polling_loop.run_kind == "live"
    assert replay_loop.run_kind == "backtest"


def test_a_loop_must_fit_the_models_bar_size():
    """F1: a heartbeat longer than the bar, or a backtest reader of another
    bar size, is refused; bar sizes compare as durations."""
    check_loop(RealTimePollingLoop(interval_seconds=60), "1m")
    with pytest.raises(ValueError, match="heartbeat"):
        check_loop(RealTimePollingLoop(interval_seconds=61), "1m")
    reader = MagicMock(interval="1D")
    check_loop(HistoricalReplayLoop(data_reader=reader), "1d")
    with pytest.raises(ValueError, match="reads 1D bars"):
        check_loop(HistoricalReplayLoop(data_reader=reader), "30m")

"""F1: a heartbeat is not a bar. Orders are checked on every heartbeat; the
strategy runs once per new finished bar."""

from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

from quant_core.enums import BarType
from test_sim_venue import DETAILS, tick
from trading_bot.core.pipeline import TradingPipeline
from trading_bot.core.schemas import BarData, IngestionEngineOutput, MarketData
from trading_bot.data_ingestion.engine import DataIngestionEngine

T0 = datetime(2026, 12, 1, 14, 30, tzinfo=timezone.utc)


def pipeline():
    strategy = MagicMock()
    strategy.process_data_tick.return_value = []
    return TradingPipeline(
        ingestion=MagicMock(),
        strategy=strategy,
        risk=MagicMock(),
        execution=MagicMock(),
        portfolio=MagicMock(),
    )


def test_the_strategy_runs_once_per_bar_and_orders_are_checked_every_heartbeat():
    p, db = pipeline(), MagicMock()
    p.execute_single_tick(db, ingestion_output=tick(0, 100.0, 100.0))
    p.execute_single_tick(db, ingestion_output=tick(0, 100.0, 100.0))
    empty = IngestionEngineOutput(timestamp=T0, market_data=[], external_data=[])
    p.execute_single_tick(db, ingestion_output=empty)
    assert p.strategy.process_data_tick.call_count == 1
    assert p.execution.on_tick.call_count == 3


def test_a_heartbeat_that_does_not_trade_still_records_the_bar():
    # A restart's first heartbeat: the bar it saw is not traded later either
    p, db = pipeline(), MagicMock()
    p.execute_single_tick(db, ingestion_output=tick(0, 100.0, 100.0), trade=False)
    p.execute_single_tick(db, ingestion_output=tick(0, 100.0, 100.0))
    assert p.strategy.process_data_tick.call_count == 0
    p.execute_single_tick(db, ingestion_output=tick(1, 100.0, 100.0))
    assert p.strategy.process_data_tick.call_count == 1


def test_ingestion_drops_the_bar_still_trading():
    def bar(stamp):
        return BarData(
            timestamp=stamp,
            open=1,
            high=1,
            low=1,
            close=1,
            volume=1,
            bar_type=BarType.TIME,
            interval="1d",
            ticks_count=1,
            dollar_volume=1,
        )

    provider = MagicMock()
    provider.get_market_data.return_value = MarketData(
        instrument_id="GGAL",
        details=DETAILS,
        recent_bars=[bar(T0 - timedelta(days=1)), bar(T0)],
    )
    engine = DataIngestionEngine(
        market_provider=provider,
        external_providers=[],
        subscriptions=[MagicMock(instrument_id="GGAL", interval="1d")],
        now=lambda: T0 + timedelta(hours=5),  # 19:30 UTC: today's bar still trades
    )
    bars = engine.fetch_all_data().market_data[0].recent_bars
    assert [b.timestamp for b in bars] == [T0 - timedelta(days=1)]

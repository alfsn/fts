from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, patch

import pytest
from quant_core.enums import (
    AssetType,
    Geography,
    OrderPurpose,
    OrderSide,
    OrderStatus,
    TransactionType,
)
from quant_core.fills import FlatPriceSlip, FractionOfValueCommission
from quant_core.models import ExecutionResult, OrderRequest, TradFiDetails
from sqlalchemy import create_engine, event, func, select
from sqlalchemy.orm import Session, sessionmaker
from trading_bot.backtesting.abc import BaseBacktestDataReader
from trading_bot.backtesting.engine import BacktestEngine
from trading_bot.backtesting.results import BacktestResult
from trading_bot.core.catalog_repository import _fill_rule
from trading_bot.core.database import ResearchBase
from trading_bot.core.performance import trade_win_rate
from trading_bot.core.pipeline import TradingPipeline
from trading_bot.core.schemas import (
    BarData,
    IngestionEngineOutput,
    Instrument,
    MarketData,
)
from trading_bot.execution.build import build_venue, venue_record
from trading_bot.execution.spec import SimVenueSpec
from trading_bot.modeling.targets import run_fill
from trading_bot.risk_management.portfolio import Portfolio
from trading_bot.runs import (
    EquityPoint,
    Fill,
    RunExistsError,
    RunHeader,
    RunIntegrityError,
    RunRecord,
    RunStore,
    SqlRunRecorder,
    delete_run,
)
from trading_bot.runs.integrity import to_transactions
from trading_bot.runs.store import load_record
from trading_bot.runs.tables import (
    RUN_TABLES,
    BacktestEquityLog,
    BacktestPredictionLog,
    OrderLog,
    RunLog,
    TradeLog,
)

# tests/unit/test_backtest_engine.py

_TRADES = (TransactionType.BUY, TransactionType.SELL)


@pytest.fixture(scope="function")
def sql_db_session() -> Session:
    """
    Creates an in-memory SQLite database session for unit testing persistence.
    """
    engine = create_engine("sqlite+pysqlite:///:memory:")
    ResearchBase.metadata.create_all(engine)
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        ResearchBase.metadata.drop_all(engine)


class DummyDataReader(BaseBacktestDataReader):
    """
    Simulated data reader yielding pre-defined ticks.
    """

    def __init__(self, instrument_id: str, ticks: list) -> None:
        self.instrument_id = instrument_id
        self.ticks = ticks

    def read_data(self):
        for tick in self.ticks:
            yield tick


def create_mock_tick(
    timestamp: datetime,
    instrument_id: str,
    close_price: float,
    with_bar: bool = True,
) -> IngestionEngineOutput:
    """
    Helper to build IngestionEngineOutput packets.
    """
    bar = BarData(
        timestamp=timestamp,
        open=close_price,
        high=close_price,
        low=close_price,
        close=close_price,
        volume=10.0,
        bar_type="time",
        ticks_count=100,
        dollar_volume=close_price * 10.0,
    )
    details = Instrument(
        instrument_id=instrument_id,
        name="Test Market",
        details=TradFiDetails(
            asset_type=AssetType.STOCK,
            geography=Geography.US,
            industry="Tech",
            currency="USD",
        ),
    )
    market_data = MarketData(
        instrument_id=instrument_id,
        details=details,
        recent_bars=[bar] if with_bar else [],
        order_book=None,
        recent_trades=[],
    )
    return IngestionEngineOutput(
        timestamp=timestamp,
        market_data=[market_data],
        external_data=[],
        bars={instrument_id: [bar]} if with_bar else {},
    )


def _fill(pipeline, db, ts, side, quantity, price, order_id, fees=0.0):
    """Trade the way ExecutionEngine does: the Portfolio applies the fill and
    the run's recorder saves exactly that fill, at the bar time."""
    order = OrderRequest(
        instrument_id=pipeline.instrument_id,
        side=side,
        quantity=quantity,
        price=price,
        purpose=OrderPurpose.ENTRY,
    )
    result = ExecutionResult(
        order_id=order_id,
        status=OrderStatus.FILLED,
        filled_quantity=quantity,
        avg_price=price,
        fees=fees,
        timestamp=ts,
    )
    pipeline.portfolio.add_open_order(order_id, order)
    applied = pipeline.portfolio.update_order_status(result)
    pipeline.execution.recorder.record_fill(db, applied, result)


# A daily run without a model: the next open (F1).
RUN = run_fill(None, "1d")


def _pipeline(portfolio, instrument_id, strategy_name="test_strat"):
    strategy = MagicMock()
    strategy.name = strategy_name
    pipeline = MagicMock(spec=TradingPipeline)
    pipeline.portfolio = portfolio
    pipeline.strategy = MagicMock(strategies=[strategy])
    pipeline.prediction_logger = MagicMock()
    pipeline.execution = MagicMock(handler=build_venue(_sim_spec(0.0), RUN))
    pipeline.instrument_id = instrument_id
    return pipeline


def test_a_backtest_refuses_a_venue_other_than_the_simulator(
    sql_db_session: Session,
):
    pipeline = _pipeline(Portfolio(initial_balance=10000.0), "AAPL")
    pipeline.execution.handler = MagicMock()
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader("AAPL", []),
        db=sql_db_session,
        run_fill=RUN,
    )
    with pytest.raises(TypeError, match="SimVenue"):
        engine.run(run_id="refused")


def test_commission_is_a_cost_and_the_card_keeps_the_fill_rules(
    sql_db_session: Session,
):
    """M4: fees leave cash on both sides, the saved fills replay with them, the
    only cash flow is the deposit, and the run card holds the SimVenueSpec."""
    spec = SimVenueSpec(
        kind="simulated",
        slippage=FlatPriceSlip(fraction=0.0),
        commission=FractionOfValueCommission(fraction=0.001),
        order={"entry": {"kind": "market"}, "exit": {"kind": "market"}},
    )
    portfolio = Portfolio(initial_balance=10000.0)
    pipeline = _pipeline(portfolio, "AAPL")
    pipeline.execution.handler = build_venue(spec, RUN)
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [create_mock_tick(t0 + timedelta(days=i), "AAPL", 100.0) for i in range(2)]

    def round_trip(db, ingestion_output):
        side = OrderSide.BUY if ingestion_output.timestamp == t0 else OrderSide.SELL
        _fill(
            pipeline,
            db,
            ingestion_output.timestamp,
            side,
            10.0,
            100.0,
            side.value,
            fees=1.0,
        )

    pipeline.execute_single_tick.side_effect = round_trip
    BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader(instrument_id="AAPL", ticks=ticks),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id="AAPL",
    ).run(
        run_id="m4_fees"
    )  # raises if the fills don't replay to the Portfolio

    assert portfolio.cash_balance == pytest.approx(10000.0 - 2.0)
    record = load_record(sql_db_session, "m4_fees", predictions=False)
    assert [f.fees for f in record.fills] == [1.0, 1.0]
    lines = to_transactions(record, "USD")
    assert [t.type for t in lines if t.type not in _TRADES] == [TransactionType.DEPOSIT]
    assert trade_win_rate(record.fills) == 0.0  # flat price, 2.00 of fees: a loss
    assert record.header.venue == {
        **spec.model_dump(mode="json"),
        "fill": {"field": "open", "offset": 1},
    }


def _sim_spec(commission):
    return SimVenueSpec(
        kind="simulated",
        slippage=FlatPriceSlip(fraction=0.0),
        commission=FractionOfValueCommission(fraction=commission),
        order={"entry": {"kind": "market"}, "exit": {"kind": "market"}},
    )


def test_runs_that_differ_only_in_costs_get_their_own_run_id_and_label(
    sql_db_session: Session,
):
    """Same model and dataset, two commissions: two runs, not one overwritten,
    and the catalog's fill-rule labels tell them apart."""
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    run_ids = []
    for commission in (0.0, 0.001):
        pipeline = _pipeline(Portfolio(initial_balance=10000.0), "AAPL")
        pipeline.execution.handler = build_venue(_sim_spec(commission), RUN)
        reader = DummyDataReader("AAPL", [create_mock_tick(t0, "AAPL", 100.0)])
        reader.dataset_sha = "abcdef123456"
        result = BacktestEngine(
            pipeline=pipeline,
            data_reader=reader,
            db=sql_db_session,
            run_fill=RUN,
            instrument_id="AAPL",
            model_id="model_1234",
        ).run()
        run_ids.append(result.run_id)
    assert run_ids[0] != run_ids[1]

    labels = {_fill_rule(venue_record(_sim_spec(c), RUN)) for c in (0.0, 0.001)}
    assert len(labels) == 2


def test_the_card_keeps_the_fill_read_from_the_model(sql_db_session: Session):
    """F1: the run card records the model's fill, bar size, event and source;
    a simulator built with another fill is refused before any row."""
    from quant_core.price_points import PricePoint, TargetSpec
    from trading_bot.modeling.targets import resolve_run_fill

    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    pipeline = _pipeline(Portfolio(initial_balance=10000.0), "AAPL")
    model = pipeline.strategy.strategies[0]
    model.target, model.interval = TargetSpec.fill_to_fill(1), "1d"
    fill = resolve_run_fill(pipeline.strategy.strategies)

    def engine(venue_fill):
        pipeline.execution.handler = build_venue(_sim_spec(0.0), venue_fill)
        reader = DummyDataReader("AAPL", [create_mock_tick(t0, "AAPL", 100.0)])
        return BacktestEngine(
            pipeline=pipeline,
            data_reader=reader,
            db=sql_db_session,
            run_fill=fill,
            instrument_id="AAPL",
        )

    close = run_fill(None, "1d", PricePoint(field="close", offset=1))
    with pytest.raises(ValueError, match="close"):
        engine(close).run(run_id="f1_refused")
    assert load_record(sql_db_session, "f1_refused", predictions=False) is None

    engine(fill).run(run_id="f1_card")
    header = load_record(sql_db_session, "f1_card", predictions=False).header
    assert header.target_check == {
        "target": "open[t+1]→open[t+2]",
        "fill": "open[t+1]",
        "interval": "1d",
        "event": "open_auction",
        "source": "model",
    }


def test_backtest_result_metrics_calculation():
    """
    Verifies that BacktestResult computes cumulative return, drawdown, and Sharpe ratio correctly.
    """
    run_id = "test_run_123"
    instrument_id = "BTC/USDT"
    strategy_name = "test_strat"

    base_time = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    record = RunRecord(
        header=RunHeader(run_id=run_id, kind="backtest", initial_cash=10000.0),
        equity=[
            EquityPoint(
                timestamp=base_time + timedelta(days=i),
                cash=e,
                position=0.0,
                close=c,
                equity=e,
            )
            for i, (e, c) in enumerate(
                [
                    (10000.0, 50000.0),
                    (10200.0, 51000.0),
                    (10100.0, 50500.0),
                    (10500.0, 52500.0),
                ]
            )
        ],
        fills=[
            Fill(
                instrument_id=instrument_id,
                side=side,
                quantity=0.1,
                fill_price=price,
                fill_timestamp=base_time + timedelta(days=day),
            )
            for side, price, day in [
                (OrderSide.BUY, 50000.0, 0),
                (OrderSide.SELL, 55000.0, 3),
            ]
        ],
    )

    result = BacktestResult(
        run_id=run_id,
        instrument_id=instrument_id,
        strategy_name=strategy_name,
        record=record,
    )

    summary = result.to_dict()

    assert summary["run_id"] == run_id
    assert summary["instrument_id"] == instrument_id
    assert summary["strategy_name"] == strategy_name
    assert summary["initial_equity"] == 10000.0
    assert summary["final_equity"] == 10500.0
    assert summary["total_return_pct"] == pytest.approx(
        5.0
    )  # (10500-10000)/10000 * 100
    assert summary["max_drawdown_pct"] == pytest.approx(
        -0.9803921
    )  # (10100-10200)/10200 * 100
    assert summary["total_trades"] == 2
    # Ensure Sharpe ratio can be calculated and is a float
    assert isinstance(summary["sharpe_ratio"], float)
    # One closed round trip, a winner: the win rate is a number (it was NaN
    # before M1, when no fill rows were ever written)
    assert result.metrics.win_rate == 1.0


def test_backtest_engine_run_flow(sql_db_session: Session):
    """
    Verifies that BacktestEngine drives the pipeline, tracks equity, cleans up logs,
    and returns a clean BacktestResult.
    """
    run_id = "test_run_engine"
    instrument_id = "BTC/USDT"
    strategy_name = "test_strat"

    # Seed mock database logs to test clear_previous_run functionality
    old_log = BacktestPredictionLog(
        run_id=run_id,
        instrument_id=instrument_id,
        strategy_name=strategy_name,
        timestamp=datetime.now(timezone.utc),
        predicted_signal="buy",
        confidence=0.8,
    )
    old_equity_log = BacktestEquityLog(
        run_id=run_id,
        timestamp=datetime.now(timezone.utc),
        cash=10000.0,
        position=0.0,
        close=50000.0,
        equity=10000.0,
    )
    sql_db_session.add_all([old_log, old_equity_log])
    sql_db_session.commit()

    assert (
        sql_db_session.query(BacktestPredictionLog).filter_by(run_id=run_id).count()
        == 1
    )
    assert sql_db_session.query(BacktestEquityLog).filter_by(run_id=run_id).count() == 1

    # A real Portfolio: the engine logs its single valuation (PR 7b)
    mock_portfolio = Portfolio(initial_balance=10000.0)
    pipeline = _pipeline(mock_portfolio, instrument_id, strategy_name)
    mock_prediction_logger = pipeline.prediction_logger
    mock_execution = pipeline.execution

    # Define historical ticks
    base_time = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)
    ticks = [
        create_mock_tick(base_time, instrument_id, 50000.0),
        create_mock_tick(base_time + timedelta(days=1), instrument_id, 51000.0),
    ]

    data_reader = DummyDataReader(instrument_id=instrument_id, ticks=ticks)

    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=data_reader,
        db=sql_db_session,
        run_fill=RUN,
        instrument_id=instrument_id,
    )

    # We will simulate portfolio state updates when execute_single_tick is run
    def simulate_pipeline_execution(db, ingestion_output):
        # Tick 1: Buy 0.1 BTC (cash = 5000.0, position = 0.1 BTC)
        # Tick 2: Cash remains 5000.0, price rises to 51000.0
        if ingestion_output.timestamp == base_time:
            _fill(pipeline, db, base_time, OrderSide.BUY, 0.1, 50000.0, "o1")

    pipeline.execute_single_tick.side_effect = simulate_pipeline_execution

    # Run the backtest and enable DB cleanup
    result = engine.run(run_id=run_id, clear_previous_run=True)

    # Assertions
    # 1. Old DB logs matching run_id were cleared
    assert (
        sql_db_session.query(BacktestPredictionLog).filter_by(run_id=run_id).count()
        == 0
    )
    # 1b. Old equity logs matching run_id were cleared, and 2 new logs were inserted
    equity_db_logs = (
        sql_db_session.query(BacktestEquityLog).filter_by(run_id=run_id).all()
    )
    assert len(equity_db_logs) == 2
    assert equity_db_logs[0].equity == 10000.0
    assert equity_db_logs[1].equity == 10100.0

    # 2. Pipeline components write through the run's recorder and session
    assert mock_prediction_logger.recorder.run_id == run_id
    assert mock_prediction_logger.db is sql_db_session
    assert mock_prediction_logger.commit is False
    assert mock_execution.recorder is mock_prediction_logger.recorder

    # 2b. The fill row carries the bar time, not the wall clock (M1)
    fill = sql_db_session.query(TradeLog).filter_by(run_id=run_id).one()
    assert fill.fill_timestamp.replace(tzinfo=timezone.utc) == base_time

    # 3. Pipeline tick was executed twice
    assert pipeline.execute_single_tick.call_count == 2

    # 4. Check compiled equity curve details
    # Tick 1: cash=5000, pos=0.1, close=50000, equity = 5000 + 0.1*50000 = 10000.0
    # Tick 2: cash=5000, pos=0.1, close=51000, equity = 5000 + 0.1*51000 = 10100.0
    curve = result.equity_curve
    assert len(curve) == 2
    assert curve[0]["equity"] == 10000.0
    assert curve[1]["equity"] == 10100.0

    # 5. Check result calculations
    assert result.initial_equity == 10000.0
    assert result.final_equity == 10100.0
    assert result.total_return_pct == pytest.approx(1.0)


def _run_engine(sql_db_session, ticks, instrument_id, buy_at):
    """Engine over ``ticks`` with a real Portfolio that buys 0.1 at ``buy_at``."""
    pipeline = _pipeline(Portfolio(initial_balance=10000.0), instrument_id)

    def buy_on_first_tick(db, ingestion_output):
        if ingestion_output.timestamp == ticks[0].timestamp:
            _fill(pipeline, db, ticks[0].timestamp, OrderSide.BUY, 0.1, buy_at, "o1")

    pipeline.execute_single_tick.side_effect = buy_on_first_tick
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader(instrument_id=instrument_id, ticks=ticks),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id=instrument_id,
    )
    return engine.run(run_id="pr7b", clear_previous_run=True)


def test_a_tick_without_a_bar_keeps_the_last_close(sql_db_session: Session):
    """PR 7b: a missing bar used to value the position at 0 (equity = cash)."""
    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [
        create_mock_tick(t0, instrument_id, 50000.0),
        create_mock_tick(t0 + timedelta(days=1), instrument_id, 51000.0),
        create_mock_tick(t0 + timedelta(days=2), instrument_id, 1.0, with_bar=False),
    ]

    result = _run_engine(sql_db_session, ticks, instrument_id, buy_at=50000.0)

    assert [p["equity"] for p in result.equity_curve] == [10000.0, 10100.0, 10100.0]
    assert [p["close"] for p in result.equity_curve] == [50000.0, 51000.0, 51000.0]
    assert result.final_equity == 10100.0  # not 5000 (cash only)


def test_ticks_before_the_first_bar_are_not_logged(sql_db_session: Session):
    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [
        create_mock_tick(t0, instrument_id, 1.0, with_bar=False),
        create_mock_tick(t0 + timedelta(days=1), instrument_id, 50000.0),
    ]

    result = _run_engine(sql_db_session, ticks, instrument_id, buy_at=50000.0)

    assert len(result.equity_curve) == 1
    assert result.equity_curve[0]["close"] == 50000.0


# --- M1: one store per run --------------------------------------------------


def test_run_tables_cover_every_table_with_a_run_id():
    """A new table with a run_id must join RUN_TABLES, or delete and reset
    would silently leave its rows behind. (``model_registry.run_id`` is the
    training run, not a backtest run.)"""
    with_run_id = {
        t.name
        for t in ResearchBase.metadata.sorted_tables
        if "run_id" in t.c and t.name != "model_registry"
    }
    assert with_run_id == {t.name for t in RUN_TABLES}


def test_a_run_lands_in_one_db_and_delete_removes_every_row(sql_db_session):
    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [
        create_mock_tick(t0, instrument_id, 50000.0),
        create_mock_tick(t0 + timedelta(days=1), instrument_id, 51000.0),
    ]
    _run_engine(sql_db_session, ticks, instrument_id, buy_at=50000.0)

    store = RunStore(sessionmaker(bind=sql_db_session.bind))
    record = store.load("pr7b")
    assert record.header.strategy_name is not None
    assert len(record.segments) == 1
    assert len(record.equity) == 2
    assert len(record.fills) == 1

    store.delete("pr7b")
    for table in RUN_TABLES:
        n = sql_db_session.scalar(
            select(func.count()).select_from(table).where(table.c.run_id == "pr7b")
        )
        assert n == 0, table.name


def test_a_missing_fill_row_fails_the_run(sql_db_session):
    """Fills are the truth (D19): a fill the Portfolio applied but the run
    didn't save makes the end-of-run replay disagree."""
    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    pipeline = _pipeline(Portfolio(initial_balance=10000.0), instrument_id)

    def buy_without_saving(db, ingestion_output):
        if ingestion_output.timestamp == t0:
            order = OrderRequest(
                instrument_id=instrument_id,
                side=OrderSide.BUY,
                quantity=0.1,
                price=50000.0,
                purpose=OrderPurpose.ENTRY,
            )
            pipeline.portfolio.add_open_order("o1", order)
            pipeline.portfolio.update_order_status(
                ExecutionResult(
                    order_id="o1",
                    status=OrderStatus.FILLED,
                    filled_quantity=0.1,
                    avg_price=50000.0,
                    timestamp=t0,
                )
            )

    pipeline.execute_single_tick.side_effect = buy_without_saving
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader(
            instrument_id, [create_mock_tick(t0, instrument_id, 50000.0)]
        ),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id=instrument_id,
    )
    with pytest.raises(RunIntegrityError):
        engine.run(run_id="missing_fill")
    # The failed run is deleted, not left behind as a wrong record
    assert RunStore(sessionmaker(bind=sql_db_session.bind)).load("missing_fill") is None


def test_a_run_that_never_prices_or_trades_returns_an_empty_result(sql_db_session):
    """No ticks: no equity, no fills. The check passes (flat, cash untouched)
    instead of crashing on a missing first timestamp, and undefined metrics are NaN."""
    import math

    pipeline = _pipeline(Portfolio(initial_balance=10000.0), "BTC/USDT")
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader("BTC/USDT", []),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id="BTC/USDT",
    )
    result = engine.run(run_id="empty")
    assert result.equity_curve == []
    assert result.record.fills == []
    assert math.isnan(result.sharpe_ratio)
    assert math.isnan(result.total_return_pct)
    assert math.isnan(result.max_drawdown_pct)


def test_a_run_id_is_never_reused_without_clearing(sql_db_session):
    """Re-running under the same run_id would add a second run's fills and
    equity to the first one's."""
    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [create_mock_tick(t0, instrument_id, 50000.0)]
    _run_engine(sql_db_session, ticks, instrument_id, buy_at=50000.0)

    pipeline = _pipeline(Portfolio(initial_balance=10000.0), instrument_id)
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader(instrument_id, ticks),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id=instrument_id,
    )
    with pytest.raises(RunExistsError):
        engine.run(run_id="pr7b")
    # The saved run is kept: only a run this call started is cleaned up
    assert RunStore(sessionmaker(bind=sql_db_session.bind)).load("pr7b") is not None


def test_a_run_that_crashes_is_deleted(sql_db_session):
    """Orders, fills and equity are committed as they happen: a strategy that
    raises halfway must not leave half a run in the catalog."""
    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [
        create_mock_tick(t0, instrument_id, 50000.0),
        create_mock_tick(t0 + timedelta(days=1), instrument_id, 51000.0),
    ]
    pipeline = _pipeline(Portfolio(initial_balance=10000.0), instrument_id)

    def buy_then_crash(db, ingestion_output):
        if ingestion_output.timestamp == t0:
            _fill(pipeline, db, t0, OrderSide.BUY, 0.1, 50000.0, "o1")
            db.commit()
        else:
            raise ValueError("strategy bug")

    pipeline.execute_single_tick.side_effect = buy_then_crash
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader(instrument_id, ticks),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id=instrument_id,
    )
    with pytest.raises(ValueError, match="strategy bug"):
        engine.run(run_id="crashed")
    for table in RUN_TABLES:
        n = sql_db_session.scalar(
            select(func.count()).select_from(table).where(table.c.run_id == "crashed")
        )
        assert n == 0, table.name


def test_delete_run_respects_foreign_keys():
    """Postgres enforces trade_logs -> order_logs; SQLite only with the pragma."""
    engine = create_engine("sqlite+pysqlite:///:memory:")
    event.listen(
        engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON")
    )
    ResearchBase.metadata.create_all(engine)
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    with Session(engine) as db:
        db.add(RunLog(run_id="r1", kind="backtest"))
        db.add(
            OrderLog(
                order_id="o1",
                run_id="r1",
                instrument_id="BTC/USDT",
                strategy_name="s",
                side=OrderSide.BUY,
                requested_quantity=1.0,
                requested_price=1.0,
                status=OrderStatus.FILLED,
            )
        )
        db.add(
            TradeLog(
                run_id="r1",
                order_id="o1",
                instrument_id="BTC/USDT",
                side=OrderSide.BUY,
                quantity=1.0,
                fill_price=1.0,
                fill_timestamp=t0,
            )
        )
        db.commit()
        delete_run(db, "r1")
        db.commit()
        assert db.scalar(select(func.count()).select_from(OrderLog)) == 0


def test_two_runs_can_reuse_an_order_id():
    """Order ids are unique within a run only: the simulator and venues use
    short ids, and every run shares one database."""
    engine = create_engine("sqlite+pysqlite:///:memory:")
    event.listen(
        engine, "connect", lambda conn, _: conn.execute("PRAGMA foreign_keys=ON")
    )
    ResearchBase.metadata.create_all(engine)
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    order = OrderRequest(
        instrument_id="BTC/USDT",
        side=OrderSide.BUY,
        quantity=1.0,
        price=1.0,
        purpose=OrderPurpose.ENTRY,
    )
    with Session(engine) as db:
        for run_id, price in (("r1", 1.0), ("r2", 2.0)):
            result = ExecutionResult(
                order_id="sim-1a2b3c4d",
                status=OrderStatus.FILLED,
                filled_quantity=1.0,
                avg_price=price,
                timestamp=t0,
            )
            db.add(RunLog(run_id=run_id, kind="backtest"))
            recorder = SqlRunRecorder(run_id=run_id, kind="backtest")
            recorder.record_order(db, order, result, "s")
            recorder.record_fill(db, order, result)
            db.commit()

        rows = db.scalars(select(OrderLog).order_by(OrderLog.run_id)).all()
        assert [(r.run_id, r.avg_fill_price) for r in rows] == [
            ("r1", 1.0),
            ("r2", 2.0),
        ]
        delete_run(db, "r1")
        db.commit()
        assert db.scalar(select(func.count()).select_from(TradeLog)) == 1
        assert db.scalar(select(func.count()).select_from(OrderLog)) == 1


@pytest.mark.parametrize(
    "exc_cls,msg",
    [
        (RuntimeError, "strategy bug"),
        (
            __import__(
                "trading_bot.modeling", fromlist=["LookaheadViolationError"]
            ).LookaheadViolationError,
            "Lookahead Guardrail Violation",
        ),
    ],
)
def test_real_pipeline_strategy_crash_and_lookahead_abort_and_delete_run(
    sql_db_session, exc_cls, msg
):
    """With a real TradingPipeline + StrategyEngine (not mocked), both strategy bugs
    and lookahead guardrail violations must abort the backtest and delete all rows."""
    from trading_bot.execution.engine import ExecutionEngine
    from trading_bot.risk_management.manager import RiskManager
    from trading_bot.risk_management.sizing.fixed_amount import FixedAmountSizer
    from trading_bot.strategy.abc import BaseStrategy
    from trading_bot.strategy.engine import StrategyEngine

    class CrashingStrategy(BaseStrategy):
        @property
        def name(self) -> str:
            return "crashing_strat"

        def evaluate(self, data):
            raise exc_cls(msg)

    instrument_id = "BTC/USDT"
    t0 = datetime(2026, 6, 1, tzinfo=timezone.utc)
    ticks = [create_mock_tick(t0, instrument_id, 50000.0)]

    portfolio = Portfolio(initial_balance=10000.0)
    venue = build_venue(
        SimVenueSpec(
            kind="simulated",
            slippage=FlatPriceSlip(fraction=0.0),
            commission=FractionOfValueCommission(fraction=0.0),
            order={"entry": {"kind": "market"}, "exit": {"kind": "market"}},
        ),
        RUN,
    )
    exec_engine = ExecutionEngine(
        execution_handler=venue,
        portfolio=portfolio,
        recorder=SqlRunRecorder(run_id="real_crash", kind="backtest"),
    )
    risk = RiskManager(
        portfolio=portfolio,
        sizer=FixedAmountSizer(default_amount_quote=1000.0),
        venue=venue,
    )
    pipeline = TradingPipeline(
        ingestion=MagicMock(),
        strategy=StrategyEngine(strategies=[CrashingStrategy()]),
        risk=risk,
        execution=exec_engine,
        portfolio=portfolio,
    )
    engine = BacktestEngine(
        pipeline=pipeline,
        data_reader=DummyDataReader(instrument_id, ticks),
        db=sql_db_session,
        run_fill=RUN,
        instrument_id=instrument_id,
    )

    with pytest.raises(exc_cls, match=msg):
        engine.run(run_id="real_crash")
    for table in RUN_TABLES:
        n = sql_db_session.scalar(
            select(func.count())
            .select_from(table)
            .where(table.c.run_id == "real_crash")
        )
        assert n == 0, table.name

# tests/test_catalog_repository.py

from datetime import datetime, timedelta, timezone

import pytest
from quant_core.enums import OrderSide, OrderStatus
from quant_data.db import Market, init_cache
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from trading_bot.core.catalog_repository import (
    BacktestCatalogRepository,
    CatalogQueryService,
    ModelCatalogRepository,
)
from trading_bot.core.database import ResearchBase
from trading_bot.core.models import ModelRegistryLog
from trading_bot.runs.tables import (
    BacktestEquityLog,
    OrderLog,
    RunLog,
    RunSegmentLog,
    TradeLog,
)


@pytest.fixture
def db_session_factory():
    engine = create_engine("sqlite:///:memory:")
    ResearchBase.metadata.create_all(engine)
    init_cache(engine)
    factory = sessionmaker(bind=engine)
    return factory


def test_model_catalog_repository_list_and_details(db_session_factory):
    repo = ModelCatalogRepository(db_session_factory)

    with db_session_factory() as session:
        m1 = ModelRegistryLog(
            model_id="model_lgb_001",
            run_id="run_101",
            model_type="LightGBM",
            instrument_id="AAPL",
            interval="1m",
            horizon=5,
            target="open[t+1]→open[t+6]",
            onnx_path="/tmp/model1.onnx",
            hyperparameters={"num_leaves": 31},
            metrics={"accuracy": 0.65, "f1": 0.62},
            status="candidate",
        )
        m2 = ModelRegistryLog(
            model_id="model_xgb_002",
            run_id="run_102",
            model_type="XGBoost",
            instrument_id="AAPL",
            interval="1m",
            horizon=5,
            target="open[t+1]→open[t+6]",
            onnx_path="/tmp/model2.onnx",
            hyperparameters={"max_depth": 6},
            metrics={"accuracy": 0.70, "f1": 0.68},
            status="production",
        )
        session.add_all([m1, m2])
        session.commit()

    # List all
    all_models = repo.list_models()
    assert len(all_models) == 2

    # Filter by status
    prod_models = repo.list_models(status="production")
    assert len(prod_models) == 1
    assert prod_models[0].model_id == "model_xgb_002"

    # Get details
    detail = repo.get_model_details("model_lgb_001")
    assert detail is not None
    assert detail.model_id == "model_lgb_001"
    assert detail.hyperparameters["num_leaves"] == 31


def test_model_promotion_demotes_prior_production(db_session_factory):
    repo = ModelCatalogRepository(db_session_factory)

    with db_session_factory() as session:
        m1 = ModelRegistryLog(
            model_id="model_lgb_001",
            model_type="LightGBM",
            instrument_id="AAPL",
            interval="1m",
            horizon=5,
            target="open[t+1]→open[t+6]",
            onnx_path="/tmp/model1.onnx",
            hyperparameters={},
            metrics={},
            status="production",
        )
        m2 = ModelRegistryLog(
            model_id="model_lgb_002",
            model_type="LightGBM",
            instrument_id="AAPL",
            interval="1m",
            horizon=5,
            target="open[t+1]→open[t+6]",
            onnx_path="/tmp/model2.onnx",
            hyperparameters={},
            metrics={},
            status="candidate",
        )
        session.add_all([m1, m2])
        session.commit()

    # Promote m2 to production
    success = repo.update_model_status("model_lgb_002", "production")
    assert success is True

    # Verify m1 is demoted to candidate and m2 is production
    m1_detail = repo.get_model_details("model_lgb_001")
    m2_detail = repo.get_model_details("model_lgb_002")

    assert m1_detail.status == "candidate"
    assert m2_detail.status == "production"


def test_backtest_catalog_repository_metrics(db_session_factory):
    repo = BacktestCatalogRepository(db_session_factory)
    now = datetime.now(timezone.utc)

    with db_session_factory() as session:
        # Populate backtest equity curve: 100 -> 110 -> 105 -> 120
        e1 = BacktestEquityLog(
            run_id="run_test",
            timestamp=now,
            cash=100.0,
            position=0.0,
            close=10.0,
            equity=100.0,
        )
        e2 = BacktestEquityLog(
            run_id="run_test",
            timestamp=now + timedelta(minutes=1),
            cash=110.0,
            position=0.0,
            close=11.0,
            equity=110.0,
        )
        e3 = BacktestEquityLog(
            run_id="run_test",
            timestamp=now + timedelta(minutes=2),
            cash=105.0,
            position=0.0,
            close=10.5,
            equity=105.0,
        )
        e4 = BacktestEquityLog(
            run_id="run_test",
            timestamp=now + timedelta(minutes=3),
            cash=120.0,
            position=0.0,
            close=12.0,
            equity=120.0,
        )

        # Order log sample
        o1 = OrderLog(
            order_id="ord_1",
            run_id="run_test",
            instrument_id="AAPL",
            strategy_name="TrendStrategy",
            side=OrderSide.BUY,
            requested_quantity=1.0,
            requested_price=10.0,
            status=OrderStatus.FILLED,
        )

        # Trade log sample
        t1 = TradeLog(
            order_id="ord_1",
            run_id="run_test",
            instrument_id="AAPL",
            side=OrderSide.BUY,
            quantity=1.0,
            fill_price=10.0,
            fill_timestamp=now + timedelta(minutes=1),
        )

        card = RunLog(
            run_id="run_test",
            kind="backtest",
            strategy_name="TrendStrategy",
            instrument_id="AAPL",
        )
        session.add_all([card, e1, e2, e3, e4, o1, t1])
        session.commit()

    runs = repo.list_runs()
    assert len(runs) == 1
    run = runs[0]
    assert run.run_id == "run_test"
    assert run.strategy_name == "TrendStrategy"
    assert run.instrument_id == "AAPL"
    assert run.metrics.total_return == pytest.approx(0.20)  # (120 - 100)/100
    assert run.metrics.max_drawdown == pytest.approx(105 / 110 - 1)
    assert run.metrics.total_trades == 1

    detail = repo.get_run_details("run_test")
    assert detail is not None
    assert len(detail.equity_curve) == 4
    assert len(detail.trades) == 1

    # The charts come from the same equity as the KPIs (W3a), so they agree.
    curves = repo.run_curves("run_test")
    assert curves.cumulative.iloc[-1] == pytest.approx(run.metrics.total_return)
    assert curves.drawdown.min() == pytest.approx(run.metrics.max_drawdown)
    assert list(curves.fills["side"]) == [OrderSide.BUY.value]

    # Compared by days since each run's own first bar, never by bar number.
    (elapsed,) = repo.compare_curves(["run_test"], align="elapsed").values()
    assert list(elapsed.index) == pytest.approx([m / 1440 for m in range(4)])


def test_catalog_query_service_summary(db_session_factory):
    service = CatalogQueryService(db_session_factory, db_session_factory)

    with db_session_factory() as session:
        m = Market(
            instrument_id="TSLA",
            name="Tesla Inc.",
            end_date=datetime.now(timezone.utc) + timedelta(days=365),
        )
        session.add(m)
        session.commit()

    summary = service.get_database_summary()
    assert summary["markets"] == 1
    assert summary["models"] == 0


def test_summary_counts_zero_after_a_cache_reset(db_session_factory):
    # quant_data.db.reset drops the cache tables; the summary reports 0.
    engine = db_session_factory.kw["bind"]
    Market.__table__.drop(engine)
    summary = CatalogQueryService(
        db_session_factory, db_session_factory
    ).get_database_summary()
    assert summary["markets"] == 0
    assert summary["bar_logs"] == 0


def test_the_model_comes_from_the_run_segment(db_session_factory):
    """M1: one database, and the linked model is the run's segment (it used
    to be guessed from the run name)."""
    now = datetime.now(timezone.utc)
    with db_session_factory() as session:
        session.add_all(
            [
                ModelRegistryLog(
                    model_id="model_001",
                    model_type="LSTM",
                    instrument_id="BTC/USDT",
                    interval="1m",
                    horizon=5,
                    target="open[t+1]→open[t+6]",
                    onnx_path="/tmp/model.onnx",
                    hyperparameters={"hidden_dim": 64},
                    metrics={},
                    status="candidate",
                ),
                RunLog(run_id="run_1", kind="backtest", instrument_id="BTC/USDT"),
                RunSegmentLog(run_id="run_1", model_id="model_001"),
                BacktestEquityLog(
                    run_id="run_1",
                    timestamp=now,
                    cash=1000.0,
                    position=0.0,
                    close=100.0,
                    equity=1000.0,
                ),
                BacktestEquityLog(
                    run_id="run_1",
                    timestamp=now + timedelta(minutes=1),
                    cash=1050.0,
                    position=0.0,
                    close=105.0,
                    equity=1050.0,
                ),
            ]
        )
        session.commit()

    service = CatalogQueryService(
        session_factory=db_session_factory, cache_session_factory=db_session_factory
    )

    runs = service.backtest_repo.list_runs()
    assert len(runs) == 1
    assert runs[0].run_id == "run_1"
    assert runs[0].model_id == "model_001"
    assert runs[0].hyperparameters == {"hidden_dim": 64}

    detail = service.backtest_repo.get_run_details("run_1")
    assert detail is not None
    assert len(detail.equity_curve) == 2

    summary = service.get_database_summary()
    assert summary["models"] == 1
    assert summary["equity_log_ticks"] == 2

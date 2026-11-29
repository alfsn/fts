# src/trading_bot/core/catalog_repository.py

"""
Repository and Query Service Layer for Quant Data Catalog & Backtest Visibility.

Provides SOLID-compliant abstractions for retrieving models, backtest runs,
computing performance metrics dynamically, and managing model promotion lifecycles.
"""

import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Literal, Optional, Sequence

import pandas as pd
from quant_core.analytics import drawdown_series, top_drawdowns, wealth_index
from quant_core.models import DrawdownEpisode
from quant_core.price_points import PricePoint
from quant_data.db import MarketDataRepository, cache_url, init_cache
from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from ..runs import RunRecord, RunStore
from .models import ModelRegistryLog
from .performance import (
    build_benchmark_metrics,
    build_performance_metrics,
    build_vol_forecast,
    close_series,
    equity_series,
)
from .schemas import (
    BacktestDetailDTO,
    BacktestRunCatalogItem,
    ModelCatalogItem,
    ModelDetailDTO,
)

TOP_DRAWDOWNS = 5


@dataclass(frozen=True)
class RunCurves:
    """The time series a run's charts draw, already computed (W3a): the UI
    only plots them. ``cumulative`` and ``drawdown`` are fractions at full
    resolution, from the same equity series as the run's KPIs."""

    cumulative: pd.Series  # growth of 1 from the first bar, minus 1
    drawdown: pd.Series  # <= 0, below the running high
    episodes: List[DrawdownEpisode]
    close: pd.Series  # the traded instrument's close; NaN where none was logged
    fills: pd.DataFrame  # fill_timestamp, side, quantity, fill_price
    predictions: (
        pd.DataFrame
    )  # timestamp, predicted_signal, confidence, actual_future_return


def _cumulative(equity: pd.Series) -> pd.Series:
    """A backtest has no external cash flows: its starting cash is in the
    first equity row, so the wealth index needs no ``cash_flows``."""
    return wealth_index(equity) - 1


class ModelCatalogRepository:
    """
    Repository for querying ModelRegistryLog entries and managing status transitions.
    """

    def __init__(self, session_factory: sessionmaker[Session]):
        self.session_factory = session_factory

    def list_models(
        self,
        model_type: Optional[str] = None,
        instrument_id: Optional[str] = None,
        status: Optional[str] = None,
    ) -> List[ModelCatalogItem]:
        """List and filter models from model_registry."""
        with self.session_factory() as session:
            stmt = select(ModelRegistryLog)

            if model_type:
                stmt = stmt.where(ModelRegistryLog.model_type == model_type)
            if instrument_id:
                stmt = stmt.where(ModelRegistryLog.instrument_id == instrument_id)
            if status:
                stmt = stmt.where(ModelRegistryLog.status == status)

            stmt = stmt.order_by(ModelRegistryLog.created_at.desc())
            records = session.scalars(stmt).all()

            items = [ModelCatalogItem.model_validate(r) for r in records]
            return items

    def get_model_details(self, model_id: str) -> Optional[ModelDetailDTO]:
        """Get detailed DTO for a specific model."""
        with self.session_factory() as session:
            stmt = select(ModelRegistryLog).where(ModelRegistryLog.model_id == model_id)
            record = session.scalar(stmt)
            if not record:
                return None

            onnx_exists = (
                os.path.exists(record.onnx_path) if record.onnx_path else False
            )

            dto = ModelDetailDTO.model_validate(record)
            dto.onnx_exists = onnx_exists
            return dto

    def update_model_status(self, model_id: str, new_status: str) -> bool:
        """
        Update model status. If new_status is 'production', demote any active production model
        matching the (model_type, instrument_id, interval, target) signature back to 'candidate'
        within an atomic transaction.
        """
        with self.session_factory() as session:
            with session.begin():
                model = session.scalar(
                    select(ModelRegistryLog).where(
                        ModelRegistryLog.model_id == model_id
                    )
                )
                if not model:
                    return False

                if new_status.lower() == "production":
                    # Demote existing production models matching signature to 'candidate'
                    stmt_demote = (
                        update(ModelRegistryLog)
                        .where(
                            ModelRegistryLog.model_type == model.model_type,
                            ModelRegistryLog.instrument_id == model.instrument_id,
                            ModelRegistryLog.interval == model.interval,
                            ModelRegistryLog.target == model.target,
                            ModelRegistryLog.status == "production",
                            ModelRegistryLog.model_id != model_id,
                        )
                        .values(
                            status="candidate", updated_at=datetime.now(timezone.utc)
                        )
                    )
                    session.execute(stmt_demote)

                model.status = new_status.lower()
                model.updated_at = datetime.now(timezone.utc)
            return True


class BacktestCatalogRepository:
    """
    Backtest runs with their KPIs. Runs are read through ``RunStore``; the
    linked model comes from the run's segment (M1), never from its name.
    """

    def __init__(self, session_factory: sessionmaker[Session]):
        self.session_factory = session_factory
        self.store = RunStore(session_factory)

    def _model(self, record: RunRecord) -> Optional[ModelRegistryLog]:
        if record.model_id is None:
            return None
        with self.session_factory() as session:
            model = session.get(ModelRegistryLog, record.model_id)
            if model is not None:
                session.expunge(model)
            return model

    def list_runs(
        self, instrument_id: Optional[str] = None, min_sharpe: Optional[float] = None
    ) -> List[BacktestRunCatalogItem]:
        """List backtest runs with dynamically calculated summary metrics."""
        scope = (
            None
            if not instrument_id or instrument_id.upper() == "ALL"
            else instrument_id
        )
        items = []
        for header in self.store.list(kind="backtest", instrument_id=scope):
            record = self.store.load(header.run_id, predictions=False)
            if record is None or not record.equity:
                continue

            metrics = build_performance_metrics(record.equity, record.fills)

            # NaN Sharpe (too short to annualise) never satisfies a minimum.
            if min_sharpe is not None and not metrics.sharpe_ratio >= min_sharpe:
                continue

            model = self._model(record)
            items.append(
                BacktestRunCatalogItem(
                    run_id=header.run_id,
                    strategy_name=header.strategy_name or "unknown",
                    instrument_id=header.instrument_id or "ALL",
                    model_id=record.model_id,
                    strategy_line_id=header.strategy_line_id,
                    deployment_id=record.deployment_id,
                    fill_rule=_fill_rule(header.venue),
                    hyperparameters=(
                        model.hyperparameters
                        if model is not None and isinstance(model.hyperparameters, dict)
                        else {}
                    ),
                    start_time=record.equity[0].timestamp,
                    end_time=record.equity[-1].timestamp,
                    metrics=metrics,
                    benchmark_metrics=build_benchmark_metrics(record.equity),
                )
            )
        return items

    def get_run_details(self, run_id: str) -> Optional[BacktestDetailDTO]:
        """Get time-series equity curves, fills and prediction logs for a run."""
        record = self.store.load(run_id)
        if record is None or not record.equity:
            return None

        return BacktestDetailDTO(
            run_id=run_id,
            strategy_name=record.header.strategy_name or "unknown",
            instrument_id=record.header.instrument_id or "ALL",
            start_time=record.equity[0].timestamp,
            end_time=record.equity[-1].timestamp,
            metrics=build_performance_metrics(record.equity, record.fills),
            benchmark_metrics=build_benchmark_metrics(record.equity),
            vol_forecast=build_vol_forecast(record.equity),
            equity_curve=[
                {**p.model_dump(), "timestamp": p.timestamp.isoformat()}
                for p in record.equity
            ],
            trades=[
                {
                    "order_id": f.order_id,
                    "instrument_id": f.instrument_id,
                    "side": f.side.value,
                    "quantity": f.quantity,
                    "fill_price": f.fill_price,
                    "fill_timestamp": f.fill_timestamp.isoformat(),
                }
                for f in record.fills
            ],
            predictions=[
                {
                    "timestamp": p.timestamp.isoformat(),
                    "instrument_id": p.instrument_id,
                    "predicted_signal": p.predicted_signal,
                    "confidence": p.confidence,
                    "actual_future_return": p.actual_future_return,
                }
                for p in record.predictions
            ],
        )

    def run_curves(self, run_id: str) -> Optional[RunCurves]:
        """The run's charts: cumulative return, drawdown, close, fills and
        predictions. None if the run doesn't exist or has no equity."""
        record = self.store.load(run_id)
        if record is None or not record.equity:
            return None
        equity = equity_series(record.equity)
        wealth = wealth_index(equity)
        fills = pd.DataFrame(
            [
                {
                    "fill_timestamp": f.fill_timestamp,
                    "side": f.side.value,
                    "quantity": f.quantity,
                    "fill_price": f.fill_price,
                }
                for f in record.fills
            ],
            columns=["fill_timestamp", "side", "quantity", "fill_price"],
        )
        predictions = pd.DataFrame(
            [
                {
                    "timestamp": p.timestamp,
                    "predicted_signal": p.predicted_signal,
                    "confidence": p.confidence,
                    "actual_future_return": p.actual_future_return,
                }
                for p in record.predictions
            ],
            columns=[
                "timestamp",
                "predicted_signal",
                "confidence",
                "actual_future_return",
            ],
        )
        return RunCurves(
            cumulative=wealth - 1,
            drawdown=drawdown_series(wealth),
            episodes=top_drawdowns(wealth, TOP_DRAWDOWNS),
            close=close_series(record.equity),
            fills=fills,
            predictions=predictions,
        )

    def compare_curves(
        self,
        run_ids: Sequence[str],
        align: Literal["calendar", "elapsed"] = "calendar",
    ) -> Dict[str, pd.Series]:
        """
        Each run's cumulative return, rebased at its own first bar, keyed by
        "run_id (strategy)". ``elapsed`` indexes each curve by days since that
        run's first bar, so runs on different dates or intervals line up by
        real time (never by bar number: a 1h run would look 24x a 1d run).
        """
        curves = {}
        for run_id in run_ids:
            record = self.store.load(run_id, predictions=False)
            if record is None or not record.equity:
                continue
            cumulative = _cumulative(equity_series(record.equity))
            if align == "elapsed":
                elapsed = (cumulative.index - cumulative.index[0]) / pd.Timedelta(
                    days=1
                )
                cumulative = pd.Series(cumulative.to_numpy(), index=elapsed)
            label = f"{run_id} ({record.header.strategy_name or 'unknown'})"
            curves[label] = cumulative
        return curves


class CatalogQueryService:
    """
    Facade service exposing high-level data catalog query APIs and database health stats.
    """

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        cache_session_factory: sessionmaker[Session],
    ):
        """``session_factory`` opens the research DB (models, runs);
        ``cache_session_factory`` the shared price cache (D18)."""
        self.session_factory = session_factory
        self.cache_session_factory = cache_session_factory
        self.model_repo = ModelCatalogRepository(session_factory)
        self.backtest_repo = BacktestCatalogRepository(session_factory)

    @classmethod
    def open(
        cls, research_url: Optional[str] = None, market_cache_url: Optional[str] = None
    ) -> "CatalogQueryService":
        """
        The catalog over fts's research DB and the shared price cache, for a
        front end that knows neither sessions nor defaults (the workbench).
        Blank means the default: ``DATABASE_URL`` (fts settings) and
        ``quant_data.db.cache_url`` (``MARKET_CACHE_URL``, else the workspace
        cache). Missing tables are created, so a fresh file opens empty.
        """
        from ..config import get_settings
        from .database import create_db_engine, init_db

        engine = create_db_engine(research_url or get_settings().DATABASE_URL)
        init_db(bind_engine=engine)
        cache_engine = create_db_engine(cache_url(market_cache_url or None))
        init_cache(cache_engine)
        return cls(sessionmaker(bind=engine), sessionmaker(bind=cache_engine))

    def get_database_summary(self) -> Dict[str, int]:
        """Retrieve total counts across core database tables."""

        def _count(session, model_cls):
            try:
                return session.scalar(select(func.count()).select_from(model_cls)) or 0
            except Exception:
                return 0

        with self.cache_session_factory() as cache_session:
            try:
                cache = MarketDataRepository(cache_session).counts()
            except SQLAlchemyError:  # cache tables dropped by a reset
                cache_session.rollback()
                cache = {"markets": 0, "bars": 0}
        with self.session_factory() as session:
            models = _count(session, ModelRegistryLog)
            production_models = (
                session.scalar(
                    select(func.count())
                    .select_from(ModelRegistryLog)
                    .where(ModelRegistryLog.status == "production")
                )
                or 0
            )

        runs = self.backtest_repo.store.counts()
        return {
            "markets": cache["markets"],
            "bar_logs": cache["bars"],
            "order_logs": runs["order_logs"],
            "trade_logs": runs["trade_logs"],
            "models": models,
            "production_models": production_models,
            "equity_log_ticks": runs["equity_log_ticks"],
            "prediction_logs": runs["prediction_logs"],
        }


def _fill_rule(venue: Optional[dict]) -> Optional[str]:
    """A short label of a simulated run's fill rules (the card's venue, M4):
    the fill's price point, slippage and commission, so runs that differ in
    any of them read differently. None for a plugin venue, which reports its
    own fills."""
    if not venue or venue.get("kind") != "simulated":
        return None
    return (
        f"{PricePoint(**venue['fill']).label} · "
        f"slippage {_rule_label(venue['slippage'])} · "
        f"commission {_rule_label(venue['commission'])}"
    )


def _rule_label(rule: dict) -> str:
    """A fill rule as its kind and fields, e.g. ``flat fraction=0.001``."""
    fields = " ".join(f"{k}={v}" for k, v in rule.items() if k != "kind")
    return f"{rule['kind']} {fields}".strip()

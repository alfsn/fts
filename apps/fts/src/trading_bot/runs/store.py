# src/trading_bot/runs/store.py
"""Read and delete side of runs (M1): the only reader of the run tables."""

from typing import Callable, Dict, List, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

from .records import (
    EquityPoint,
    Fill,
    Prediction,
    RunHeader,
    RunKind,
    RunMarket,
    RunRecord,
    Segment,
)
from .tables import (
    RUN_TABLES,
    BacktestEquityLog,
    BacktestPredictionLog,
    OrderLog,
    PredictionLog,
    RunLog,
    RunSegmentLog,
    TradeLog,
)


def load_record(
    session: Session, run_id: str, predictions: bool = True
) -> Optional[RunRecord]:
    """One run from ``session`` (sees its uncommitted rows), or None."""
    run = session.get(RunLog, run_id)
    if run is None:
        return None
    segments = session.scalars(
        select(RunSegmentLog)
        .where(RunSegmentLog.run_id == run_id)
        .order_by(RunSegmentLog.id)
    ).all()
    equity = session.scalars(
        select(BacktestEquityLog)
        .where(BacktestEquityLog.run_id == run_id)
        .order_by(BacktestEquityLog.timestamp)
    ).all()
    fills = session.scalars(
        select(TradeLog)
        .where(TradeLog.run_id == run_id)
        .order_by(TradeLog.fill_timestamp, TradeLog.id)
    ).all()
    preds = (
        session.scalars(
            select(PredictionLog)
            .where(PredictionLog.run_id == run_id)
            .order_by(PredictionLog.timestamp)
        ).all()
        if predictions
        else []
    )
    return RunRecord(
        header=RunHeader.model_validate(run),
        segments=[Segment.model_validate(s) for s in segments],
        equity=[EquityPoint.model_validate(e) for e in equity],
        fills=[Fill.model_validate(t) for t in fills],
        predictions=[Prediction.model_validate(p) for p in preds],
    )


def delete_run(session: Session, run_id: str) -> None:
    """Remove every row of the run from every run table (no commit),
    children first so no foreign key is ever left dangling."""
    for table in reversed(RUN_TABLES):
        session.execute(delete(table).where(table.c.run_id == run_id))


class RunStore:
    """Lists, loads and deletes whole runs."""

    def __init__(self, session_factory: Callable[[], Session]) -> None:
        self.session_factory = session_factory

    def list(
        self,
        kind: RunKind = "backtest",
        instrument_id: Optional[str] = None,
        strategy_line_id: Optional[str] = None,
    ) -> List[RunHeader]:
        """Run cards, newest first."""
        stmt = select(RunLog).where(RunLog.kind == kind)
        if instrument_id:
            stmt = stmt.where(RunLog.instrument_id == instrument_id)
        if strategy_line_id:
            stmt = stmt.where(RunLog.strategy_line_id == strategy_line_id)
        with self.session_factory() as session:
            runs = session.scalars(stmt.order_by(RunLog.created_at.desc())).all()
            return [RunHeader.model_validate(r) for r in runs]

    def markets(self, kind: RunKind = "backtest") -> List[RunMarket]:
        """Every (run, instrument, strategy) with predictions, newest run
        first. Read from the predictions, not the card, so a run with several
        instruments or strategies is listed under each of them."""
        stmt = (
            select(
                PredictionLog.run_id,
                PredictionLog.instrument_id,
                PredictionLog.strategy_name,
            )
            .join(RunLog, RunLog.run_id == PredictionLog.run_id)
            .where(RunLog.kind == kind)
            .group_by(
                PredictionLog.run_id,
                PredictionLog.instrument_id,
                PredictionLog.strategy_name,
                RunLog.created_at,
            )
            .order_by(
                RunLog.created_at.desc(),
                PredictionLog.run_id.desc(),
                PredictionLog.instrument_id,
                PredictionLog.strategy_name,
            )
        )
        with self.session_factory() as session:
            return [
                RunMarket(run_id=r, instrument_id=i, strategy_name=s)
                for r, i, s in session.execute(stmt)
            ]

    def load(self, run_id: str, predictions: bool = True) -> Optional[RunRecord]:
        with self.session_factory() as session:
            return load_record(session, run_id, predictions=predictions)

    def delete(self, run_id: str) -> None:
        with self.session_factory() as session:
            delete_run(session, run_id)
            session.commit()

    def counts(self) -> Dict[str, int]:
        """Row counts for the dashboard's database summary."""

        def count(session: Session, table, *where) -> int:
            stmt = select(func.count()).select_from(table).where(*where)
            return session.scalar(stmt) or 0

        with self.session_factory() as session:
            return {
                "runs": count(session, RunLog),
                "order_logs": count(session, OrderLog),
                "trade_logs": count(session, TradeLog),
                "equity_log_ticks": count(session, BacktestEquityLog),
                "prediction_logs": count(
                    session,
                    PredictionLog,
                    PredictionLog.log_type
                    == BacktestPredictionLog.__mapper__.polymorphic_identity,
                ),
            }

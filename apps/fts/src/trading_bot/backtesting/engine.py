# src/trading_bot/backtesting/engine.py

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from ..backtesting.abc import BaseBacktestDataReader
from ..core.loop import HistoricalReplayLoop
from ..core.pipeline import TradingPipeline
from ..execution.build import venue_record
from ..execution.sim_venue import SimVenue
from ..modeling.targets import check_run_targets
from ..runs import (
    EquityPoint,
    RunHeader,
    Segment,
    SqlRunRecorder,
    check_fills_match,
    delete_run,
    load_record,
)
from ..utils.run_id import generate_backtest_run_id
from .results import BacktestResult

logger = logging.getLogger(__name__)


class BacktestEngine:
    """
    Coordinates and drives a historical backtesting simulation.

    Integrates with the `HistoricalReplayLoop` to step through historical ticks,
    coordinates data flow through the `TradingPipeline`, records the portfolio
    equity state over time, and generates a structured `BacktestResult`.
    """

    def __init__(
        self,
        pipeline: TradingPipeline,
        data_reader: BaseBacktestDataReader,
        db: Session,
        instrument_id: Optional[str] = None,
        model_id: Optional[str] = None,
        allow_target_mismatch: bool = False,
    ):
        """
        Initializes the Backtest Engine.

        :param pipeline: The fully wired trading pipeline (strategy, risk, execution).
        :param data_reader: The historical data provider streaming chronological ticks.
        :param db: The one session every row of the run is written to (D16).
        :param instrument_id: Optional market identifier. If omitted, it will be inferred
                          from the data reader if possible.
        :param model_id: The model that trades the run (saved as its segment).
        :param allow_target_mismatch: Run even when the model's target does not
            start at the venue's fill (T1); the check goes on the run card.
        """
        self.pipeline = pipeline
        self.data_reader = data_reader
        self.db = db
        self.instrument_id = instrument_id or getattr(
            data_reader, "instrument_id", None
        )
        self.model_id = model_id
        self.allow_target_mismatch = allow_target_mismatch

    def _venue(self) -> SimVenue:
        """The simulator. A backtest runs only on ``SimVenue``: its spec is
        the venue's whole record (run card, run_id), and a broker or plugin
        venue could send real orders or fill by rules fts can't record."""
        venue = getattr(getattr(self.pipeline, "execution", None), "handler", None)
        if not isinstance(venue, SimVenue):
            raise TypeError(
                f"A backtest runs on the simulator (SimVenue), not on "
                f"{type(venue).__name__}."
            )
        return venue

    def _target_check(self) -> Optional[Dict[str, Any]]:
        """The model's target against the venue's fill (T1); raises
        ``TargetMismatchError`` on a mismatch that is not allowed."""
        strategy = getattr(self.pipeline, "strategy", None)
        return check_run_targets(
            getattr(strategy, "strategies", []),
            self._venue().fill,
            self.allow_target_mismatch,
        )

    def _venue_record(self) -> Dict[str, Any]:
        """The venue for the run card (M4): the simulator's spec."""
        return venue_record(self._venue().spec)

    def run(
        self, run_id: Optional[str] = None, clear_previous_run: bool = False
    ) -> BacktestResult:
        """
        Executes the backtest simulation run.

        - Writes every row of the run (card, segment, orders, fills,
          predictions, equity) to the session given at construction.
        - Deletes the previous rows of this run_id first if requested.
        - Checks that the saved fills replay to the Portfolio's final state.

        :param run_id: Unique identifier for this backtest run. Auto-generated if omitted or 'backtest_run'.
        :param clear_previous_run: If True, deletes every row of run_id before starting.
        :return: Compiled BacktestResult object.
        """
        # Before anything is written: a refused run leaves no rows
        self._venue()
        target_check = self._target_check()

        if not run_id or run_id == "backtest_run":
            dataset_sha = getattr(self.data_reader, "dataset_sha", None)
            if self.model_id and dataset_sha:
                # Fill rules are part of the run (as in the sweep): two
                # venues must not share, and overwrite, one run_id.
                venue = self._venue_record()
                run_id = generate_backtest_run_id(
                    self.model_id,
                    dataset_sha,
                    params={"venue": venue} if venue else None,
                )
            else:
                ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
                short_uid = uuid.uuid4().hex[:8]
                run_id = f"bt_adhoc_{ts}_{short_uid}"

        if clear_previous_run:
            logger.info(f"Clearing previous database rows for run_id: {run_id}")
            delete_run(self.db, run_id)
            self.db.commit()

        portfolio = self.pipeline.portfolio
        strategy_name = (
            self.pipeline.strategy.strategies[0].name
            if (self.pipeline.strategy and self.pipeline.strategy.strategies)
            else "Unknown"
        )
        recorder = SqlRunRecorder(run_id=run_id, kind="backtest")
        recorder.start(
            self.db,
            RunHeader(
                run_id=run_id,
                kind="backtest",
                strategy_name=strategy_name,
                instrument_id=self.instrument_id,
                initial_cash=portfolio.cash_balance,
                venue=self._venue_record(),
                target_check=target_check,
            ),
        )

        # Orders, fills and equity are committed as they happen, so a run that
        # crashes or fails the fills check is deleted rather than left behind
        # as a half-finished or wrong record.
        try:
            # Every component writes this run through the same recorder and session
            if getattr(self.pipeline, "prediction_logger", None):
                self.pipeline.prediction_logger.recorder = recorder
                self.pipeline.prediction_logger.db = self.db
                self.pipeline.prediction_logger.commit = False
            if getattr(self.pipeline, "execution", None):
                self.pipeline.execution.recorder = recorder

            equity_curve: List[Dict[str, Any]] = []

            def on_tick_callback(tick_data: Any) -> None:
                # Equity comes from the portfolio's single valuation (PR 7b):
                # every position at its last close, carried over missing bars.
                market_data_map = {m.instrument_id: m for m in tick_data.market_data}
                equity = portfolio.equity(market_data_map)

                pos_size = 0.0
                close_price = 0.0  # no single traded instrument: no close column
                if self.instrument_id:
                    close = portfolio.last_close(self.instrument_id)
                    if close is None:
                        return  # no price seen yet: nothing to value
                    close_price = close
                    pos = portfolio.positions.get(self.instrument_id)
                    if pos:
                        pos_size = pos.quantity

                point = EquityPoint(
                    timestamp=tick_data.timestamp,
                    cash=portfolio.cash_balance,
                    position=pos_size,
                    close=close_price,
                    equity=equity,
                )
                equity_curve.append(point.model_dump())
                recorder.record_equity(self.db, point)

            logger.info(f"Starting backtest engine simulation for run_id: {run_id}")
            loop_driver = HistoricalReplayLoop(data_reader=self.data_reader)
            loop_driver.start(self.pipeline, db=self.db, on_tick=on_tick_callback)

            start = equity_curve[0]["timestamp"] if equity_curve else None
            end = equity_curve[-1]["timestamp"] if equity_curve else None
            recorder.add_segment(
                self.db, Segment(model_id=self.model_id, start_time=start, end_time=end)
            )
            recorder.finish(self.db, start, end)
            self.db.commit()

            # Fills are the truth (D19): they must replay to the final portfolio.
            record = load_record(self.db, run_id, predictions=False)
            check_fills_match(
                record,
                positions={k: p.quantity for k, p in portfolio.positions.items()},
                cash=portfolio.cash_balance,
                currency=portfolio.quote_currency,
            )
        except Exception:
            logger.exception(f"Run {run_id} did not finish; deleting its rows.")
            self.db.rollback()
            delete_run(self.db, run_id)
            self.db.commit()
            raise

        return BacktestResult(
            run_id=run_id,
            instrument_id=self.instrument_id or "Unknown",
            strategy_name=strategy_name,
            record=record,
        )

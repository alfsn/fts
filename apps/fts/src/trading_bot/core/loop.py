# src/trading_bot/core/loop.py

import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Callable, Optional

from quant_core.intervals import interval_to_timedelta
from sqlalchemy.orm import Session

from ..backtesting.abc import BaseBacktestDataReader
from .pipeline import TradingPipeline
from .schemas import IngestionEngineOutput, MarketData, MarketDetails

logger = logging.getLogger(__name__)


class BaseEventLoop(ABC):
    """
    Abstract Base Class for driving the FTS Trading Pipeline.

    Adheres to the SOLID principles by establishing a common interface
    for running the pipeline under different scheduling models (Real-time polling,
    Websocket subscriptions, or Historical backtest replays).
    """

    @property
    @abstractmethod
    def run_kind(self) -> str:
        """The kind of run this loop drives ("live" or "backtest"), which
        picks the recorder's prediction rows."""
        pass

    @abstractmethod
    def start(self, pipeline: TradingPipeline, db: Optional[Session] = None) -> None:
        """
        Drives the event loop scheduler and runs the pipeline.

        :param pipeline: The instantiated TradingPipeline orchestration.
        :param db: The SQLAlchemy database session.
        """
        pass


class RealTimePollingLoop(BaseEventLoop):
    """
    Drives the pipeline on a real-time periodic schedule (polling).
    Uses a standard blocking time.sleep() timer mechanism.
    """

    @property
    def run_kind(self) -> str:
        return "live"

    def __init__(
        self, interval_seconds: float, max_ticks: Optional[int] = None
    ) -> None:
        """
        Initializes the polling loop.

        :param interval_seconds: The duration of the sleep interval between ticks.
        :param max_ticks: Optional threshold to limit running cycles (useful for testing).
        """
        self.interval = interval_seconds
        self.max_ticks = max_ticks
        self._running = False

    def start(self, pipeline: TradingPipeline, db: Optional[Session] = None) -> None:
        self._running = True
        tick_count = 0

        logger.info(
            f"Starting RealTimePollingLoop with interval={self.interval}s "
            f"(max_ticks={self.max_ticks if self.max_ticks is not None else 'infinite'})."
        )

        try:
            while self._running:
                logger.debug(f"Executing polling tick {tick_count + 1}...")
                start_time = time.time()
                # A restart's first heartbeat only records the newest bar, so a
                # restart can't send an order for a bar already traded (F1)
                pipeline.execute_single_tick(db, trade=tick_count > 0)
                tick_count += 1

                if self.max_ticks is not None and tick_count >= self.max_ticks:
                    logger.info(
                        "Max ticks threshold reached. Terminating polling loop."
                    )
                    break

                # Sleep until next scheduled interval, correcting for tick execution time
                elapsed = time.time() - start_time
                sleep_time = max(0.0, self.interval - elapsed)
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("Loop execution interrupted by user (KeyboardInterrupt).")
        finally:
            self._running = False
            logger.info("RealTimePollingLoop halted.")

    def stop(self) -> None:
        """Stops loop execution at the end of the current tick."""
        self._running = False


class HistoricalReplayLoop(BaseEventLoop):
    """
    Drives the pipeline sequentially over historical data ticks.
    Used for local backtesting simulation.
    """

    @property
    def run_kind(self) -> str:
        return "backtest"

    def __init__(
        self,
        data_reader: Optional[BaseBacktestDataReader] = None,
        save_backtest_report: bool = False,
        backtest_report_dir: Optional[str] = None,
    ) -> None:
        """
        Initializes the backtest replay scheduler.

        :param data_reader: Pluggable backtesting data reader that streams chronological ticks.
        :param save_backtest_report: Whether to automatically save backtest visualizations as HTML.
        :param backtest_report_dir: Directory where the exported HTML report will be saved.
        """
        self.data_reader = data_reader
        self.save_backtest_report = save_backtest_report
        self.backtest_report_dir = backtest_report_dir

    def start(
        self,
        pipeline: TradingPipeline,
        db: Optional[Session] = None,
        on_tick: Optional[Callable[[Any], None]] = None,
    ) -> None:
        logger.info("Starting HistoricalReplayLoop simulation...")

        reader = self.data_reader
        if not reader:
            logger.warning(
                "No data_reader provided to HistoricalReplayLoop. Skipping playback."
            )
            return

        # Disable immediate database commits for prediction logging to enable batch committing performance
        pred_logger = getattr(pipeline, "prediction_logger", None)
        if pred_logger:
            if hasattr(pred_logger, "commit"):
                pred_logger.commit = False
            if db is not None and hasattr(pred_logger, "db"):
                pred_logger.db = db

        # Playback each historical tick sequentially, preventing live execution/ingestion queries.
        # Historical replay fails loud on tick/strategy errors so BacktestEngine cleans up crashed runs.
        prev_raise_on_error = getattr(pipeline, "raise_on_error", None)
        if isinstance(pipeline, TradingPipeline):
            pipeline.raise_on_error = True
        tick_count = 0
        try:
            for tick_data in reader.read_data():
                logger.debug(
                    f"Replaying historical tick {tick_count + 1} at {tick_data.timestamp}..."
                )
                pipeline.execute_single_tick(db, ingestion_output=tick_data)
                if on_tick:
                    on_tick(tick_data)
                tick_count += 1
        except Exception as e:
            logger.error(
                f"Error during playback at tick {tick_count + 1}: {e}", exc_info=True
            )
            raise e
        finally:
            if (
                isinstance(pipeline, TradingPipeline)
                and prev_raise_on_error is not None
            ):
                pipeline.raise_on_error = prev_raise_on_error

        # Commit all logged signals/predictions in a single batch at the end of the replay simulation
        if db is not None:
            try:
                db.commit()
            except Exception as commit_err:
                logger.error(
                    f"Failed to batch commit backtest database logs: {commit_err}",
                    exc_info=True,
                )
                db.rollback()
                raise commit_err

        logger.info(f"HistoricalReplayLoop complete. Replayed {tick_count} ticks.")

        if self.save_backtest_report:
            logger.info("Automatically saving backtest visualization reports...")
            try:
                from ..backtesting.exporter import HTMLBacktestExporter
                from ..config import settings

                exporter = HTMLBacktestExporter(db_url=settings.DATABASE_URL)
                run_id = (
                    pipeline.prediction_logger.run_id
                    if (
                        pipeline.prediction_logger and pipeline.prediction_logger.run_id
                    )
                    else None
                )

                if not run_id:
                    logger.warning("No run_id available to export backtest reports.")
                else:
                    for instrument_id in [
                        s.instrument_id for s in pipeline.ingestion.subscriptions
                    ]:
                        for strategy in pipeline.strategy.strategies:
                            try:
                                exporter.export(
                                    instrument_id=instrument_id,
                                    strategy_name=strategy.name,
                                    run_id=run_id,
                                    output_path=self.backtest_report_dir,
                                    interval=getattr(reader, "interval", None),
                                )
                            except Exception as export_err:
                                logger.error(
                                    f"Failed to automatically export report for market={instrument_id}, "
                                    f"strategy={strategy.name}: {export_err}",
                                    exc_info=True,
                                )
            except Exception as err:
                logger.error(
                    f"Failed to initialize backtest visualization exporter: {err}",
                    exc_info=True,
                )


def check_loop(loop: BaseEventLoop, interval: str) -> None:
    """Refuses a loop that doesn't fit the model's bar size ``interval``
    (F1): a heartbeat longer than a bar (live would skip bars the backtest
    trades) or a backtest reader of another bar size. Raises ``ValueError``."""
    bar = interval_to_timedelta(interval)
    if isinstance(loop, RealTimePollingLoop) and loop.interval > bar.total_seconds():
        raise ValueError(
            f"the heartbeat ({loop.interval}s) is longer than the model's "
            f"{interval} bar: live would skip bars."
        )
    if isinstance(loop, HistoricalReplayLoop):
        reader_interval = getattr(loop.data_reader, "interval", None)
        if reader_interval and interval_to_timedelta(reader_interval) != bar:
            raise ValueError(
                f"the backtest reads {reader_interval} bars, but the model "
                f"trades {interval} bars."
            )

# src/trading_bot/core/pipeline.py

import logging
from datetime import datetime
from typing import Any, Dict, Optional

from sqlalchemy.orm import Session

from ..data_ingestion.engine import DataIngestionEngine
from ..execution.engine import ExecutionEngine
from ..modeling.metadata import LookaheadViolationError
from ..risk_management.manager import RiskManager
from ..risk_management.portfolio import Portfolio
from ..strategy.engine import StrategyEngine
from .schemas import IngestionEngineOutput

logger = logging.getLogger(__name__)


class TradingPipeline:
    """
    Coordinates and drives a single tick of the trading lifecycle.

    Adheres to the Single Responsibility Principle by only managing the
    data flow and step-by-step sequence of a tick (Ingestion -> Strategy -> Risk -> Execution).
    It has no knowledge of timing, scheduling, or loop models, which are delegated to loop drivers.
    """

    def __init__(
        self,
        ingestion: DataIngestionEngine,
        strategy: StrategyEngine,
        risk: RiskManager,
        execution: ExecutionEngine,
        portfolio: Portfolio,
        prediction_logger: Optional[Any] = None,
        raise_on_error: bool = False,
    ) -> None:
        """
        Initializes the pipeline with injected core components.
        """
        self.ingestion = ingestion
        self.strategy = strategy
        self.risk = risk
        self.execution = execution
        self.portfolio = portfolio
        self.prediction_logger = prediction_logger
        self.raise_on_error = raise_on_error
        # The newest bar the strategy has been given, per instrument (F1)
        self._seen: Dict[str, datetime] = {}

    def execute_single_tick(
        self,
        db: Optional[Session] = None,
        ingestion_output: Optional[IngestionEngineOutput] = None,
        *,
        raise_on_error: Optional[bool] = None,
        trade: bool = True,
    ) -> None:
        """
        Executes one complete pass of the trading bot pipeline.

        A heartbeat is not a bar (F1): order status is checked on every
        call, but the strategy sees only instruments whose newest bar it
        hasn't seen (data without bars always passes). In a replay every bar
        is new.

        1. Fetches all market and external data.
        2. Feeds data to the Strategy Engine to generate raw trading signals.
        3. Passes each signal to the Risk Manager for validation and sizing.
        4. Routes approved orders to the Execution Engine for fill placement.

        :param db: The optional SQLAlchemy database session.
        :param ingestion_output: Optional pre-fetched or simulated ingestion data.
        :param trade: False records the bars as seen and checks orders, but
            runs no strategy (a live loop's first heartbeat after a restart).
        """
        logger.debug("--- Starting pipeline tick ---")
        strict = self.raise_on_error if raise_on_error is None else raise_on_error
        try:
            # Step 1: Ingest Data
            if ingestion_output is None:
                ingestion_output = self.ingestion.fetch_all_data()

            # Advance execution engine state and check open orders, every heartbeat
            if db is not None:
                self.execution.on_tick(ingestion_output, db)

            fresh = [md for md in ingestion_output.market_data if self._is_new(md)]
            if not fresh or not trade:
                logger.debug("No new bar this tick.")
                return
            ingestion_output = ingestion_output.model_copy(
                update={"market_data": fresh}
            )

            # Step 2: Generate Strategy Signals
            signals = self.strategy.process_data_tick(
                ingestion_output, raise_on_error=strict
            )
            if self.prediction_logger and signals:
                self.prediction_logger.log_predictions(signals)

            if not signals:
                logger.debug("No trading signals generated this tick.")
                return

            # Step 3: Process Signals through Risk & Route for Execution
            market_data_map = {
                md.instrument_id: md for md in ingestion_output.market_data
            }
            for signal in signals:
                market_data = market_data_map.get(signal.instrument_id)
                if not market_data:
                    logger.warning(
                        f"Skipping signal for {signal.instrument_id}: no market data "
                        f"available in ingestion output."
                    )
                    continue

                # Run risk analysis and position sizing
                order_request = self.risk.process_signal(
                    signal=signal,
                    market_data_map=market_data_map,
                )

                if order_request:
                    logger.info(
                        f"Risk approved order for {signal.instrument_id} "
                        f"(size: {order_request.quantity:.4f} shares)."
                    )
                    # Step 4: Execute Order
                    self.execution.execute_order(
                        order=order_request,
                        db=db,
                        strategy_name=signal.strategy_name,
                    )
                else:
                    logger.debug(
                        f"Signal for {signal.instrument_id} rejected by risk manager."
                    )

        except LookaheadViolationError:
            raise
        except Exception as e:
            logger.error(
                f"Critical error during pipeline execution: {e}", exc_info=True
            )
            if strict:
                raise
        logger.debug("--- Finished pipeline tick ---")

    def _is_new(self, market_data: Any) -> bool:
        """Whether ``market_data`` brings a bar newer than the last one the
        strategy saw; records it. Data without bars is always new."""
        if not market_data.recent_bars:
            return True
        stamp = market_data.recent_bars[-1].timestamp
        last = self._seen.get(market_data.instrument_id)
        if last is not None and stamp <= last:
            return False
        self._seen[market_data.instrument_id] = stamp
        return True

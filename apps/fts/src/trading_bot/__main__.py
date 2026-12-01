import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from quant_core.intervals import interval_to_timedelta
from quant_core.models import MarketDataRequest
from trading_bot.config import PluginLoader, TaskConfig, settings
from trading_bot.core.database import SessionLocal, init_db, init_market_cache
from trading_bot.core.loop import (
    BaseEventLoop,
    HistoricalReplayLoop,
    RealTimePollingLoop,
)
from trading_bot.core.pipeline import TradingPipeline
from trading_bot.data_ingestion.engine import DataIngestionEngine
from trading_bot.deployment import DeploymentError, GitCodeVersion, deployment_ids
from trading_bot.execution.build import build_venue, fill_override, venue_record
from trading_bot.execution.engine import ExecutionEngine
from trading_bot.modeling.targets import RunFillError, resolve_run_fill
from trading_bot.monitoring.logger import setup_logging
from trading_bot.monitoring.prediction_logger import DatabasePredictionLogger
from trading_bot.risk_management.manager import RiskManager
from trading_bot.risk_management.portfolio import Portfolio
from trading_bot.runs import RunHeader, Segment, SqlRunRecorder
from trading_bot.strategy.engine import StrategyEngine

# src/trading_bot/__main__.py


# Setup logging
setup_logging()

logger = logging.getLogger("trading_bot.runner")


def main() -> None:
    """
    Main runner entrypoint that dynamically loads tasks from YAML,
    wires S.O.L.I.D. dependencies recursively, and drives execution.
    """
    parser = argparse.ArgumentParser(description="FTS Trading Bot Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="nets_task.yaml",
        help="Path to the task YAML configuration file",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(
            f"Configuration file not found: {args.config}. "
            "Please create it or specify a valid file path using --config."
        )
        sys.exit(1)

    logger.info(f"Loading task configuration from: {config_path}")

    # 1. Parse YAML into TaskConfig schema
    try:
        with open(config_path, "r") as f:
            raw_config = yaml.safe_load(f)
        task_config = TaskConfig(**raw_config)
    except Exception as e:
        logger.critical(f"Failed to parse task configuration: {e}", exc_info=True)
        sys.exit(1)

    logger.info(f"Successfully loaded task: '{task_config.name}'")

    # 1a. The strategy version: stable across restarts (M3)
    try:
        ids = deployment_ids(task_config, GitCodeVersion(exclude=[config_path]))
    except DeploymentError as e:
        logger.critical(f"Can't compute the deployment ID: {e}")
        sys.exit(1)
    logger.info(
        f"Deployment {ids.deployment_id} on strategy line {ids.strategy_line_id} "
        f"(commit {ids.code.commit[:12]}{', dirty' if ids.code.dirty else ''})"
    )

    # 2. Initialize Database & Register Plugin Models
    try:
        init_db(extra_models=task_config.extra_models)
        init_market_cache()
        logger.info("Databases initialized successfully.")
    except Exception as e:
        logger.critical(f"Database initialization failed: {e}", exc_info=True)
        sys.exit(1)

    # 3. Create the DB Session
    db_session = SessionLocal()

    try:
        # 4. Initialize Portfolio State. In memory only: positions are derived
        # from fills (D19), so a restarted bot starts flat until the live book (M6).
        portfolio = Portfolio(initial_balance=10000.0, quote_currency="USD")

        # 5. Dynamic Recursive Instantiation via PluginLoader
        logger.info("Initializing dynamic core and plugin components...")
        market_provider = (
            PluginLoader.instantiate(task_config.market_provider)
            if task_config.market_provider
            else None
        )

        external_providers = [
            PluginLoader.instantiate(cfg) for cfg in task_config.external_providers
        ]

        strategies = [PluginLoader.instantiate(cfg) for cfg in task_config.strategies]

        sizing_strategy = PluginLoader.instantiate(task_config.sizing_strategy)

        # The fill comes from the model (F1): its target entry and bar size.
        # Then the simulator from its fill rules, a broker (connects now, so a
        # bad port fails before anything is saved), or a handler by class
        # path; a venue that can't trade the fill's event is refused first.
        try:
            run_fill = resolve_run_fill(
                strategies,
                override=fill_override(task_config.venue),
                interval=task_config.interval,
            )
            execution_handler = build_venue(task_config.venue, run_fill)
        except RunFillError as e:
            logger.critical(f"CRITICAL CONFIG ERROR: {e}")
            sys.exit(1)
        bar = interval_to_timedelta(run_fill.interval)
        venue_name = getattr(
            task_config.venue, "class_path", execution_handler.market_name
        )

        # 6. Bind into Core Orchestration Engines

        ingestion_engine = DataIngestionEngine(
            market_provider=market_provider,
            external_providers=external_providers,
            subscriptions=[
                MarketDataRequest(instrument_id=m, interval=run_fill.interval)
                for m in task_config.market_ids
            ],
        )

        strategy_engine = StrategyEngine(strategies=strategies)

        risk_manager = RiskManager(
            portfolio=portfolio,
            sizer=sizing_strategy,
            venue=execution_handler,
        )

        # 6a. Instantiate the Configured Loop Driver (its kind names the run)
        if not task_config.loop_driver:
            logger.critical("No loop_driver component configured in task YAML!")
            sys.exit(1)

        loop_driver = PluginLoader.instantiate(task_config.loop_driver)
        if not isinstance(loop_driver, BaseEventLoop):
            logger.critical(
                f"Configured loop_driver '{task_config.loop_driver.class_path}' "
                f"must inherit from BaseEventLoop!"
            )
            sys.exit(1)

        # Safeguards, before anything is saved: a blocked run leaves no rows
        if isinstance(loop_driver, RealTimePollingLoop) and not market_provider:
            logger.critical(
                "CRITICAL CONFIG ERROR: RealTimePollingLoop is configured, "
                "but market_provider is missing! A live loop requires a market data provider."
            )
            sys.exit(1)

        # Live polls bars of the model's size; a heartbeat slower than a bar
        # would skip bars the backtest trades
        if isinstance(loop_driver, RealTimePollingLoop) and (
            loop_driver.interval > bar.total_seconds()
        ):
            logger.critical(
                f"CRITICAL CONFIG ERROR: the heartbeat ({loop_driver.interval}s) is "
                f"longer than the model's {run_fill.interval} bar: live would skip bars."
            )
            sys.exit(1)

        if isinstance(loop_driver, HistoricalReplayLoop):
            reader_interval = getattr(loop_driver.data_reader, "interval", None)
            if reader_interval and interval_to_timedelta(reader_interval) != bar:
                logger.critical(
                    f"CRITICAL CONFIG ERROR: the backtest reads {reader_interval} "
                    f"bars, but the model trades {run_fill.interval} bars."
                )
                sys.exit(1)
            if execution_handler and not getattr(
                execution_handler, "is_simulated", False
            ):
                logger.critical(
                    f"CRITICAL CONFIG ERROR: Loop driver is HistoricalReplayLoop, "
                    f"but execution handler '{venue_name}' is not simulated! "
                    f"Running a backtest with a live execution handler is blocked to prevent accidental trades."
                )
                sys.exit(1)

        # Uncommitted code can't be traced back to a commit: never trade it
        if ids.code.dirty and not getattr(execution_handler, "is_simulated", False):
            logger.critical(
                "CRITICAL CONFIG ERROR: the working tree has uncommitted changes. "
                "Commit them before running with a non-simulated execution handler."
            )
            sys.exit(1)

        # Real money is not enabled yet (M5): a broker venue must be a paper account
        if not execution_handler.is_simulated and not execution_handler.is_paper:
            logger.critical(
                f"CRITICAL CONFIG ERROR: venue '{venue_name}' is not a paper "
                "account. Only simulated and paper venues may trade for now."
            )
            sys.exit(1)

        # One recorder per session: every order, fill and prediction carries its
        # run_id. The run points at the version; the version outlives the run.
        kind = loop_driver.run_kind
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        run_id = f"{kind}_{ids.deployment_id[:8]}_{started}"
        recorder = SqlRunRecorder(run_id=run_id, kind=kind)
        recorder.start(
            db_session,
            RunHeader(
                run_id=run_id,
                kind=kind,
                initial_cash=portfolio.initial_balance,
                strategy_line_id=ids.strategy_line_id,
                commit=ids.code.commit,
                dirty=ids.code.dirty,
                venue=venue_record(task_config.venue, run_fill),
                target_check=run_fill.record(),
            ),
        )
        recorder.add_segment(
            db_session,
            Segment(model_id=ids.model_id, deployment_id=ids.deployment_id),
        )
        db_session.commit()

        execution_engine = ExecutionEngine(
            execution_handler=execution_handler,
            portfolio=portfolio,
            recorder=recorder,
        )

        # 7. Bind Unified TradingPipeline
        pipeline = TradingPipeline(
            ingestion=ingestion_engine,
            strategy=strategy_engine,
            risk=risk_manager,
            execution=execution_engine,
            portfolio=portfolio,
        )

        logger.info(
            f"Event loop starting via driver: '{task_config.loop_driver.class_path}'"
        )

        # Register the prediction logger directly on the pipeline (Composition Root)
        logger.info(f"Registering DatabasePredictionLogger for run: {run_id}")

        prediction_logger = DatabasePredictionLogger(
            db=db_session, recorder=recorder, commit=True
        )

        pipeline.prediction_logger = prediction_logger

        loop_driver.start(pipeline, db=db_session)

    except Exception as e:
        logger.critical(f"Runner encountered critical error: {e}", exc_info=True)
        sys.exit(1)
    finally:
        logger.info("Closing database connection.")
        db_session.close()
        logger.info("FTS Runner stopped.")


if __name__ == "__main__":
    main()

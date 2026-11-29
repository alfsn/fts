# src/trading_bot/core/performance.py

"""
Adapter from a saved run (``trading_bot.runs`` records) to quant_core
performance analytics. All KPI math lives in quant_core; this module only maps
the records to its inputs.
"""

from collections import defaultdict
from typing import Iterable, List

import pandas as pd
from quant_core.analytics import compute_win_rate, round_trip_pnls
from quant_core.enums import OrderSide
from quant_core.metrics import (
    compute_benchmark_metrics,
    compute_performance_metrics,
    compute_vol_forecast,
)
from quant_core.models import BenchmarkMetrics, PerformanceMetrics, VolForecastMetrics

from ..runs import EquityPoint, Fill


def _log_series(equity_records: Iterable[EquityPoint], column: str) -> pd.Series:
    records = [e for e in equity_records if e.timestamp is not None]
    return pd.Series(
        [getattr(e, column) for e in records],
        index=pd.DatetimeIndex([e.timestamp for e in records]),
        dtype=float,
    )


def equity_series(equity_records: Iterable[EquityPoint]) -> pd.Series:
    return _log_series(equity_records, "equity")


def close_series(equity_records: Iterable[EquityPoint]) -> pd.Series:
    """The traded instrument's logged close. Runs logged before PR 7b hold
    ``close = 0.0`` on ticks without a bar (and multi-instrument runs still
    log 0.0): a missing price, so it becomes NaN, never a 0 price."""
    close = _log_series(equity_records, "close")
    return close.where(close > 0)


def build_benchmark_metrics(
    equity_records: List[EquityPoint],
) -> BenchmarkMetrics:
    """
    Alpha/beta of the strategy against buy-and-hold of the instrument it
    traded (``close_series``), on daily closes, risk-free 0 (PR 7). The
    close is raw: right for crypto, wrong across an equity split.
    """
    return compute_benchmark_metrics(
        equity_series(equity_records), None, close_series(equity_records)
    ).metrics


def build_vol_forecast(equity_records: List[EquityPoint]) -> VolForecastMetrics:
    """EWMA volatility forecast of the strategy's equity, checked against the
    volatility it then realised (PR 10). Detail view only: it is not worth
    computing for every run in a catalog listing."""
    return compute_vol_forecast(equity_series(equity_records)).metrics


def trade_win_rate(trade_records: Iterable[Fill]) -> float:
    fills_by_book = defaultdict(list)
    for t in sorted(trade_records, key=lambda t: t.fill_timestamp):
        sign = 1.0 if t.side == OrderSide.BUY else -1.0
        fills_by_book[(t.instrument_id, t.outcome)].append(
            (sign * t.quantity, t.fill_price, t.fees)
        )
    pnls = [p for fills in fills_by_book.values() for p in round_trip_pnls(fills)]
    return compute_win_rate(pnls)


def build_performance_metrics(
    equity_records: List[EquityPoint], trade_records: List[Fill]
) -> PerformanceMetrics:
    metrics = compute_performance_metrics(equity_series(equity_records))
    return metrics.model_copy(
        update={
            "win_rate": trade_win_rate(trade_records),
            "total_trades": len(trade_records),
        }
    )

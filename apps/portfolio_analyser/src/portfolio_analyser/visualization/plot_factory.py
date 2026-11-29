"""Composes quant_core analytics with quant_ui charts for the backward-analytics
report (Epic 2, PR 7; volatility forecast PR 10). No maths here: every number
comes from quant_core."""

import html
from typing import List, Mapping, Optional

import pandas as pd
import plotly.graph_objects as go
from quant_core.analytics import RiskFree, drawdown_series, top_drawdowns, wealth_index
from quant_core.metrics import (
    compute_benchmark_metrics,
    compute_performance_metrics,
    compute_rolling_vols,
    compute_vol_forecast,
)
from quant_ui.plots.analytics import (
    plot_benchmark_kpi_table,
    plot_benchmark_scatter,
    plot_cumulative_returns,
    plot_risk_kpi_table,
    plot_rolling_volatility,
    plot_underwater,
    plot_vol_forecast,
    plot_vol_forecast_kpi_table,
)

ROLLING_WINDOWS = (30, 90, 252)
TOP_DRAWDOWNS = 5


def backward_analytics_figures(
    values: pd.Series,
    cash_flows: Optional[pd.Series] = None,
    benchmark: Optional[pd.Series] = None,
    benchmark_name: str = "Benchmark",
    risk_free_rate: RiskFree = 0.0,
) -> List[go.Figure]:
    """
    ``values``/``cash_flows``: the ledger replay. ``benchmark``: a total-return
    level in the same currency, on any calendar: quant_core aligns it to the
    portfolio's dates before any return is taken.
    """
    values = values.sort_index()
    wealth = wealth_index(values, cash_flows)

    figures = [
        plot_risk_kpi_table(
            compute_performance_metrics(values, cash_flows, risk_free_rate)
        )
    ]
    analysis = (
        None
        if benchmark is None
        else compute_benchmark_metrics(values, cash_flows, benchmark, risk_free_rate)
    )
    if analysis is None or analysis.wealth.empty:
        figures.append(plot_cumulative_returns(wealth - 1))
    else:
        figures.append(
            plot_cumulative_returns(
                analysis.wealth["portfolio"] - 1,
                baseline=analysis.wealth["benchmark"] - 1,
                baseline_name=benchmark_name,
            )
        )
    if analysis is not None:
        figures += [
            plot_benchmark_kpi_table(analysis.metrics, benchmark_name),
            plot_benchmark_scatter(analysis.excess, analysis.metrics, benchmark_name),
        ]
    forecast = compute_vol_forecast(values, cash_flows)
    figures += [
        plot_rolling_volatility(
            compute_rolling_vols(values, cash_flows, ROLLING_WINDOWS)
        ),
        plot_vol_forecast(forecast.frame, forecast.metrics),
        plot_vol_forecast_kpi_table(forecast.metrics),
        plot_underwater(drawdown_series(wealth), top_drawdowns(wealth, TOP_DRAWDOWNS)),
    ]
    return figures


def what_if_heading(weights: Mapping[str, float], rule) -> str:
    """The label every what-if report carries: it is a backtest, not a record."""
    mix = ", ".join(f"{symbol} {weight:.0%}" for symbol, weight in weights.items())
    cash = 1 - sum(weights.values())
    if cash > 1e-9:
        mix += f", cash {cash:.0%}"
    when = (
        f"rebalanced every {rule.every}"
        if rule.kind == "calendar"
        else f"rebalanced at a {rule.max_deviation:.0%} drift"
    )
    return f"Hypothetical backtest: {mix}, {when}"


def write_report(
    figures: List[go.Figure], path: str, heading: Optional[str] = None
) -> None:
    body = "".join(
        fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False)
        for i, fig in enumerate(figures)
    )
    if heading:
        body = (
            "<h2 style='color:#eee;font-family:sans-serif'>"
            f"{html.escape(heading)}</h2>{body}"
        )
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"<html><body style='background:#000'>{body}</body></html>")

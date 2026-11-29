"""What-if: a hypothetical backtest of target weights, the same pipeline and
charts as `portfolio-analyser what-if` (A1). Drawing only: the simulation is
`quant_core.rebalance`, called through `portfolio_analyser.review`."""

from datetime import date
from pathlib import Path

import streamlit as st
from portfolio_analyser import review
from portfolio_analyser.visualization.plot_factory import (
    backward_analytics_figures,
    what_if_heading,
)
from pydantic import ValidationError
from workbench import state

ARGS_KEY = "what_if_args"


@st.cache_data(show_spinner="Simulating (fills the price cache on first run)…")
def _what_if(path, cache, mtime, today):
    # mtime: an edited spec runs again; today: `end: null` picks up new closes
    result = review.prepare_what_if(review.load_what_if(path), cache or None)
    figures = backward_analytics_figures(
        result.values,
        result.flows,
        benchmark=result.benchmark,
        benchmark_name=result.benchmark_name,
        risk_free_rate=result.risk_free,
    )
    return result, figures


st.title("What-if backtest")
st.caption(
    "Hypothetical: target weights rebalanced on a schedule, with slippage, "
    "commission and dividends. Not a record of real trades."
)

with st.form("what_if"):
    path = st.text_input("What-if spec (YAML)", str(review.DEMO_WHAT_IF))
    submitted = st.form_submit_button("Run")

if submitted:
    st.session_state[ARGS_KEY] = (path, state.market_cache_url())

args = st.session_state.get(ARGS_KEY)
if args is None:
    st.info("Pick a spec and press **Run**. The demo 60/40 spec is filled in.")
    st.stop()

try:
    path, cache = args
    result, figures = _what_if(path, cache, Path(path).stat().st_mtime, date.today())
except (review.ReviewError, ValidationError, OSError, ValueError) as e:
    st.error(str(e))
    st.stop()

spec, sim = result.spec, result.simulation
first, last = result.period
currency = spec.currency.value
st.subheader(what_if_heading(spec.weights, spec.rule))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Rebalances", len(sim.rebalance_days))
m2.metric("Trades", sim.trades)
m3.metric(f"Commission ({currency})", f"{sim.commission_paid:,.2f}")
m4.metric(f"Slippage ({currency})", f"{sim.slippage_cost:,.2f}")
st.caption(
    f"Simulated {first.date()} → {last.date()}: {len(result.values)} valued days, "
    f"{len(result.dropped)} dropped (unpriced)."
)
for warning in result.warnings:
    st.warning(warning)

for figure in figures:
    st.plotly_chart(figure, width="stretch")

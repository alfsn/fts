"""A1: rebalance rules and the what-if simulation (weights -> ledger lines)."""

from datetime import datetime

import numpy as np
import pandas as pd
import pytest
from pydantic import ValidationError
from quant_core.enums import CorporateActionType, Currency, TransactionType
from quant_core.fills import (
    FlatPriceSlip,
    FractionOfValueCommission,
    PerShareCommission,
)
from quant_core.ledger import replay
from quant_core.models import CorporateAction
from quant_core.rebalance import (
    CalendarRebalance,
    RebalancePlan,
    ThresholdRebalance,
    simulate,
)

USD = Currency.USD
DAYS = pd.bdate_range("2024-01-02", "2024-03-29", tz="UTC")
FREE = dict(
    slippage=FlatPriceSlip(fraction=0.0),
    commission=FractionOfValueCommission(fraction=0.0),
)


def _plan(weights, rule=None, withholding=0.0, **costs):
    return RebalancePlan(
        weights=weights,
        rule=rule or CalendarRebalance(every="month"),
        withholding=withholding,
        **{**FREE, **costs},
    )


def _closes(**series):
    return pd.DataFrame(
        {k: np.broadcast_to(v, len(DAYS)).astype(float) for k, v in series.items()},
        index=DAYS,
    )


def _walk(seed, start=100.0):
    rng = np.random.default_rng(seed)
    return start * np.cumprod(1 + rng.normal(0, 0.02, len(DAYS)))


def _replay(sim, closes, actions=None):
    fx = pd.DataFrame({USD: 1.0}, index=closes.index)
    dates = closes.index[closes.index >= sim.start]
    return replay(sim.transactions, closes, fx, actions or {}, dates)


# --- rules --------------------------------------------------------------------


def test_calendar_rule_is_due_once_per_period():
    rule = CalendarRebalance(every="month")
    jan, also_jan, feb = (
        pd.Timestamp(d, tz="UTC") for d in ("2024-01-02", "2024-01-31", "2024-02-01")
    )
    assert rule.due(jan, None, {}, {})
    assert not rule.due(also_jan, jan, {}, {})
    assert rule.due(feb, jan, {}, {})
    assert not CalendarRebalance(every="quarter").due(feb, jan, {}, {})


def test_threshold_rule_counts_an_unheld_target_and_a_nan_weight():
    rule = ThresholdRebalance(max_deviation=0.05)
    day, last = pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-02")
    targets = {"A": 0.5, "B": 0.5}
    assert not rule.due(day, last, {"A": 0.53, "B": 0.47}, targets)
    assert rule.due(day, last, {"A": 0.5}, targets)  # B not held: weight 0
    assert rule.due(day, last, {"A": float("nan"), "B": 0.5}, targets)


def test_threshold_rule_invests_on_the_first_session_even_inside_the_band():
    plan = _plan({"A": 0.04, "B": 0.04}, rule=ThresholdRebalance(max_deviation=0.05))
    sim = simulate(plan, _closes(A=10.0, B=10.0), {}, USD, 10_000)
    assert sim.final_quantity == {"A": 40.0, "B": 40.0}


def test_threshold_rule_skips_a_rebalance_whole_shares_cannot_close():
    plan = _plan({"A": 0.5, "B": 0.5}, rule=ThresholdRebalance(max_deviation=0.05))
    wobble = 100.0 + (-1.0) ** np.arange(len(DAYS))  # B stays inside its band
    closes = _closes(A=600_000.0, B=wobble)  # one A costs more than the account
    sim = simulate(plan, closes, {}, USD, 10_000)
    assert sim.rebalance_days == [DAYS[0]] and sim.trades == 1


def test_plan_rejects_leverage_shorts_and_unknown_fields():
    with pytest.raises(ValidationError, match="at most 1"):
        _plan({"A": 0.7, "B": 0.4})
    with pytest.raises(ValidationError, match="in \\(0, 1\\]"):
        _plan({"A": -0.2})
    with pytest.raises(ValidationError):
        RebalancePlan.model_validate({**_plan({"A": 1.0}).model_dump(), "leverage": 2})


# --- simulate -------------------------------------------------------------------


def test_whole_shares_and_the_remainder_stays_in_cash():
    sim = simulate(
        _plan({"A": 0.6, "B": 0.3}), _closes(A=30.0, B=70.0), {}, USD, 10_000
    )

    assert sim.final_quantity == {"A": 200.0, "B": 42.0}  # 6000/30, floor(3000/70)
    assert sim.final_cash == pytest.approx(10_000 - 6000 - 42 * 70)
    assert [t.type for t in sim.transactions[:1]] == [TransactionType.DEPOSIT]


def test_buys_fit_the_cash_under_a_commission_minimum():
    ibkr = PerShareCommission(
        per_share=0.005, min_per_order=1.0, max_fraction_of_value=0.01
    )
    sim = simulate(
        _plan(
            {"A": 0.5, "B": 0.5},
            commission=ibkr,
            slippage=FlatPriceSlip(fraction=0.001),
        ),
        _closes(A=10.0, B=10.0),
        {},
        USD,
        1_000,
    )
    assert sim.final_cash >= 0
    assert sim.final_quantity == {"A": 49.0, "B": 49.0}
    assert sim.commission_paid == pytest.approx(2.0)


def test_costs_lower_the_final_value_by_exactly_what_was_booked():
    closes = _closes(A=_walk(1), B=_walk(2))
    plan = dict(weights={"A": 0.45, "B": 0.45}, rule=CalendarRebalance(every="year"))
    free = simulate(_plan(**plan), closes, {}, USD, 100_000)
    costly = simulate(
        _plan(
            **plan,
            slippage=FlatPriceSlip(fraction=0.002),
            commission=FractionOfValueCommission(fraction=0.001),
        ),
        closes,
        {},
        USD,
        100_000,
    )

    assert free.final_quantity == costly.final_quantity  # one trade, room for costs
    drag = (
        _replay(free, closes).values.iloc[-1] - _replay(costly, closes).values.iloc[-1]
    )
    assert drag == pytest.approx(costly.commission_paid + costly.slippage_cost)
    assert costly.commission_paid > 0 and costly.slippage_cost > 0


def test_the_replay_ties_out_to_the_simulation():
    closes = _closes(A=_walk(3), B=_walk(4, 50.0))
    sim = simulate(
        _plan({"A": 0.6, "B": 0.4}, rule=ThresholdRebalance(max_deviation=0.02)),
        closes,
        {},
        USD,
        50_000,
    )
    result = _replay(sim, closes)

    last = result.holdings.iloc[-1]
    assert {iid: q for (iid, _), q in last.items()} == sim.final_quantity
    assert result.cash[USD].iloc[-1] == pytest.approx(sim.final_cash)
    marked = sum(q * closes[s].iloc[-1] for s, q in sim.final_quantity.items())
    assert result.values.iloc[-1] == pytest.approx(marked + sim.final_cash)
    assert (result.flows[result.flows != 0] == 50_000).all()  # the deposit only
    assert len(sim.rebalance_days) > 1


def test_monthly_rebalances_land_on_the_first_session_of_each_month():
    sim = simulate(
        _plan({"A": 0.5, "B": 0.5}), _closes(A=_walk(5), B=_walk(6)), {}, USD, 10_000
    )
    assert [d.date().isoformat() for d in sim.rebalance_days] == [
        "2024-01-02",
        "2024-02-01",
        "2024-03-01",
    ]


def test_a_missing_close_postpones_the_rebalance_to_the_next_full_session():
    closes = _closes(A=20.0, B=20.0)
    closes.loc["2024-02-01", "B"] = np.nan
    sim = simulate(_plan({"A": 0.5, "B": 0.5}), closes, {}, USD, 10_000)

    assert sim.postponed == 1
    assert pd.Timestamp("2024-02-02", tz="UTC") in sim.rebalance_days


def test_the_start_moves_to_the_first_session_where_every_target_trades():
    closes = _closes(A=20.0, B=20.0)
    closes.iloc[:3, 1] = np.nan  # B lists on the fourth session
    sim = simulate(_plan({"A": 0.5, "B": 0.5}), closes, {}, USD, 10_000)
    assert sim.start == DAYS[3]
    assert sim.transactions[0].date == DAYS[3].date()


def _action(type_, day, **kw):
    return CorporateAction(
        instrument_id="A", action_type=type_, ex_date=datetime(2024, 1, day), **kw
    )


def test_dividends_are_cash_on_the_ex_date_net_of_withholding():
    actions = {"A": [_action(CorporateActionType.DIVIDEND, 10, amount=2.0)]}
    sim = simulate(
        _plan({"A": 1.0}, withholding=0.3), _closes(A=50.0), actions, USD, 10_000
    )
    dividends = [t for t in sim.transactions if t.type is TransactionType.DIVIDEND]
    assert [(t.date.isoformat(), t.amount) for t in dividends] == [
        ("2024-01-10", pytest.approx(200 * 2.0 * 0.7))
    ]


def test_a_split_keeps_the_value_continuous_on_raw_closes():
    raw = np.where(
        DAYS < pd.Timestamp("2024-01-10", tz="UTC"), 100.0, 25.0
    )  # 4:1 on 01-10
    actions = {"A": [_action(CorporateActionType.SPLIT, 10, ratio=4.0)]}
    closes = _closes(A=raw)
    sim = simulate(
        _plan({"A": 1.0}, rule=CalendarRebalance(every="year")),
        closes,
        actions,
        USD,
        10_000,
    )

    assert sim.final_quantity == {"A": 400.0}
    values = _replay(sim, closes, actions).values
    assert values.nunique() == 1  # no fake -75% day


def test_buys_stay_whole_after_a_split_leaves_a_fraction_held():
    split_day = pd.Timestamp("2024-01-10", tz="UTC")
    a = np.where(DAYS < split_day, 100.0, 100.0 / 1.5)  # 3:2 on 01-10
    b = np.where(DAYS < split_day, 100.0, 200.0)  # B doubles: Feb buys A
    actions = {"A": [_action(CorporateActionType.SPLIT, 10, ratio=1.5)]}
    sim = simulate(_plan({"A": 0.5, "B": 0.5}), _closes(A=a, B=b), actions, USD, 2_200)
    buys = [t for t in sim.transactions if t.type is TransactionType.BUY]
    assert any(t.instrument_id == "A" and t.date > split_day.date() for t in buys)
    assert all(t.quantity == int(t.quantity) for t in buys)

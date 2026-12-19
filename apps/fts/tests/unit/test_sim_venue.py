from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock, PropertyMock

import pytest
import yaml
from pydantic import ValidationError
from quant_broker.interfaces import Venue
from quant_core.enums import (
    AssetType,
    BarType,
    Geography,
    OrderPurpose,
    OrderSide,
    OrderStatus,
    OrderType,
    SignalType,
)
from quant_core.fills import FlatPriceSlip, FractionOfValueCommission
from quant_core.models import Instrument, TradFiDetails
from quant_core.price_points import FillEvent, PricePoint, TargetSpec
from sqlalchemy.orm import Session
from trading_bot.config import TaskConfig
from trading_bot.core.schemas import (
    BarData,
    IngestionEngineOutput,
    MarketData,
    OrderRequest,
    TradeSignal,
)
from trading_bot.execution.build import build_venue, venue_record
from trading_bot.execution.engine import ExecutionEngine
from trading_bot.execution.spec import SimVenueSpec
from trading_bot.modeling.targets import RunFillError, run_fill
from trading_bot.risk_management.manager import RiskManager
from trading_bot.risk_management.portfolio import Portfolio
from trading_bot.risk_management.sizing.fixed_percentage import (
    FixedPercentageSizer,
)
from trading_bot.runs import SqlRunRecorder

# tests/unit/test_sim_venue.py

T0 = datetime(2026, 6, 21, 10, 0, tzinfo=timezone.utc)
DETAILS = Instrument(
    instrument_id="GGAL",
    name="GGAL",
    details=TradFiDetails(
        asset_type=AssetType.STOCK,
        geography=Geography.US,
        industry="Tech",
        currency="USD",
    ),
)


# A run on 5-minute bars without a model: it fills at the next open (F1).
RUN = run_fill(None, "5m")


def model_run(interval):
    """A run whose model predicts open to open on ``interval`` bars."""
    target = TargetSpec(
        entry=PricePoint(field="open", offset=1),
        exit=PricePoint(field="open", offset=2),
    )
    return run_fill(target, interval)


def venue(offset=1, slippage=0.0, commission=0.0, field="open"):
    fill = PricePoint(field=field, offset=offset)
    return build_venue(
        SimVenueSpec(
            kind="simulated",
            fill_override=fill,
            slippage=FlatPriceSlip(fraction=slippage),
            commission=FractionOfValueCommission(fraction=commission),
            order={"entry": {"kind": "market"}, "exit": {"kind": "market"}},
        ),
        run_fill(None, "5m", fill),
    )


def tick(i, open_, close, interval="5m"):
    bar = BarData(
        timestamp=T0 + timedelta(minutes=5 * i),
        open=open_,
        high=max(open_, close) + 1,
        low=min(open_, close) - 1,
        close=close,
        volume=100.0,
        bar_type=BarType.TIME,
        interval=interval,
        ticks_count=5,
        dollar_volume=100.0 * close,
    )
    return IngestionEngineOutput(
        timestamp=bar.timestamp,
        market_data=[
            MarketData(instrument_id="GGAL", details=DETAILS, recent_bars=[bar])
        ],
        external_data=[],
        bars={"GGAL": [bar]},
    )


def order(side=OrderSide.BUY, quantity=10.0, purpose=OrderPurpose.ENTRY):
    return OrderRequest(
        instrument_id="GGAL",
        side=side,
        quantity=quantity,
        price=100.0,
        order_type=OrderType.MARKET,
        purpose=purpose,
    )


LIMITED_ENTRIES = {
    "entry": {"kind": "limit", "collar": 0.02},
    "exit": {"kind": "market"},
}


def limited(slippage=0.0):
    return build_venue(
        SimVenueSpec(
            kind="simulated",
            slippage=FlatPriceSlip(fraction=slippage),
            commission=FractionOfValueCommission(fraction=0.0),
            order=LIMITED_ENTRIES,
        ),
        RUN,
    )


@pytest.mark.parametrize(
    "next_open,slippage,status",
    [
        (101.0, 0.0, OrderStatus.FILLED),
        (103.0, 0.0, OrderStatus.CANCELLED),  # gapped past 102
        (101.5, 0.01, OrderStatus.CANCELLED),  # 101.5 slipped to 102.515: past it
    ],
)
def test_an_entry_limit_fills_only_inside_its_collar(next_open, slippage, status):
    sim = limited(slippage)
    order_id = sim.execute_order(order()).order_id
    sim.on_tick(tick(1, next_open, next_open))
    result = sim.get_order_status(order_id)
    assert result.status == status
    assert result.filled_quantity == (10.0 if status == OrderStatus.FILLED else 0.0)


def test_an_exit_uses_the_exit_style_and_gets_out_on_a_gap():
    sim = limited()
    order_id = sim.execute_order(
        order(side=OrderSide.SELL, purpose=OrderPurpose.EXIT)
    ).order_id
    sim.on_tick(tick(1, 80.0, 80.0))  # a 20% gap down
    assert sim.get_order_status(order_id).status == OrderStatus.FILLED


def test_a_broker_record_leaves_out_the_connection():
    from pydantic import TypeAdapter
    from trading_bot.execution.spec import VenueSpec

    spec = TypeAdapter(VenueSpec).validate_python(
        {
            "kind": "ibkr",
            "port": 7497,
            "client_id": 1,
            "account": "DU999",
            "currency": "USD",
            "order": LIMITED_ENTRIES,
            "commission": {"kind": "fraction_of_value", "fraction": 0.0},
        }
    )
    assert set(venue_record(spec, RUN)) == {
        "kind",
        "fill",
        "order",
        "commission",
        "currency",
    }


@pytest.mark.parametrize(
    "fill",
    [
        {"field": "close", "offset": 0},  # the close the signal was computed from
        {"field": "high", "offset": 1},  # no known time inside the bar
        {"field": "open", "offset": 0},
    ],
)
def test_a_fill_is_an_open_or_close_at_least_one_bar_later(fill):
    with pytest.raises(ValidationError):
        SimVenueSpec(
            kind="simulated",
            fill_override=fill,
            slippage=FlatPriceSlip(fraction=0.0),
            commission=FractionOfValueCommission(fraction=0.0),
            order={"entry": {"kind": "market"}, "exit": {"kind": "market"}},
        )


class FakeBroker(Venue):
    """A plugin venue for the test below."""

    market_name = "fake"
    fill_events = frozenset({FillEvent.NEXT_TRADE})

    def __init__(self, api_key):
        self.api_key = api_key

    def execute_order(self, order):
        raise NotImplementedError

    def cancel_order(self, order_id):
        raise NotImplementedError

    def get_order_status(self, order_id):
        raise NotImplementedError


def test_a_plugin_venue_is_loaded_and_its_params_stay_off_the_card():
    task = TaskConfig(
        name="plugin",
        strategies=[],
        sizing_strategy={"class_path": "x.Sizer"},
        market_ids=["GGAL"],
        venue={
            "kind": "plugin",
            "class_path": "tests.unit.test_sim_venue.FakeBroker",
            "params": {"api_key": "secret"},
        },
    )
    broker = build_venue(task.venue, model_run("5m"))
    assert broker.api_key == "secret"
    assert venue_record(task.venue, RUN) == {
        "kind": "plugin",
        "class_path": "tests.unit.test_sim_venue.FakeBroker",
        "fill": {"field": "open", "offset": 1},
    }


class SilentBroker(FakeBroker):
    """A plugin venue that lists no fill events."""

    fill_events = frozenset()


def test_a_venue_is_refused_an_event_it_does_not_list():
    # F1-D10: a plugin that lists none, or a broker missing the event, is
    # refused before it is built (IBKR would never connect).
    plugin = TaskConfig(
        name="plugin",
        strategies=[],
        sizing_strategy={"class_path": "x.Sizer"},
        market_ids=["GGAL"],
        venue={
            "kind": "plugin",
            "class_path": "tests.unit.test_sim_venue.SilentBroker",
            "params": {"api_key": "secret"},
        },
    )
    with pytest.raises(RunFillError, match="SilentBroker"):
        build_venue(plugin.venue, model_run("5m"))
    with pytest.raises(RunFillError, match="FakeBroker"):
        build_venue(
            plugin.venue.model_copy(
                update={"class_path": "tests.unit.test_sim_venue.FakeBroker"}
            ),
            model_run("1d"),  # an open auction
        )


def test_a_run_without_a_model_runs_on_the_simulator_only():
    # F1-D4: the default fill is refused by a plugin or a broker, even one
    # that lists its event.
    plugin = TaskConfig(
        name="plugin",
        strategies=[],
        sizing_strategy={"class_path": "x.Sizer"},
        market_ids=["GGAL"],
        venue={
            "kind": "plugin",
            "class_path": "tests.unit.test_sim_venue.FakeBroker",
            "params": {"api_key": "secret"},
        },
    )
    with pytest.raises(RunFillError, match="simulator only"):
        build_venue(plugin.venue, RUN)


VENUE_YAML = """
kind: simulated
fill_override: {{field: {field}, offset: 1}}
slippage: {{kind: flat, fraction: 0.0}}
commission: {{kind: fraction_of_value, fraction: 0.0}}
order: {{entry: {{kind: market}}, exit: {{kind: market}}}}
"""


@pytest.mark.parametrize(
    "field, price, stamped",
    [
        ("open", 100.0, T0 + timedelta(minutes=5)),  # bar t+1's start
        ("close", 104.0, T0 + timedelta(minutes=10, microseconds=-1)),  # its end
    ],
)
def test_yaml_fill_picks_and_stamps_the_price_of_the_next_bar(field, price, stamped):
    spec = SimVenueSpec(**yaml.safe_load(VENUE_YAML.format(field=field)))
    sim = build_venue(spec, run_fill(None, "5m", spec.fill_override))
    sim.on_tick(tick(0, 95.0, 97.0))  # the signal's bar t
    order_id = sim.execute_order(order()).order_id
    sim.on_tick(tick(1, 100.0, 104.0))  # bar t+1
    fill = sim.get_order_status(order_id)
    assert fill.status == OrderStatus.FILLED
    assert fill.avg_price == price
    assert fill.timestamp == stamped


def test_a_close_fill_refuses_a_bar_without_interval_before_any_order():
    sim = venue(field="close")
    with pytest.raises(ValueError, match="interval"):
        sim.on_tick(tick(0, 100.0, 104.0, interval=None))


def test_a_heartbeat_with_the_same_bar_moves_nothing():
    # F1: a live poll that brings the same bar again must not fill an order
    # due on the next bar at a price already seen.
    sim = venue()
    sim.on_tick(tick(0, 95.0, 97.0))
    order_id = sim.execute_order(order()).order_id
    sim.on_tick(tick(0, 95.0, 97.0))
    assert sim.get_order_status(order_id).status == OrderStatus.OPEN
    sim.on_tick(tick(1, 100.0, 104.0))
    assert sim.get_order_status(order_id).avg_price == 100.0


def test_the_offset_counts_bars():
    sim = venue(offset=2, field="close")
    order_id = sim.execute_order(order()).order_id
    sim.on_tick(tick(1, 95.0, 97.0))
    assert sim.get_order_status(order_id).status == OrderStatus.OPEN
    sim.on_tick(tick(2, 97.0, 101.0))
    fill = sim.get_order_status(order_id)
    assert fill.status == OrderStatus.FILLED
    assert fill.avg_price == 101.0
    assert fill.filled_quantity == 10.0


def test_slippage_is_against_the_trader_and_commission_is_reported():
    sim = venue(slippage=0.01, commission=0.001)
    sim.on_tick(tick(0, 95.0, 97.0))
    buy_id = sim.execute_order(order(OrderSide.BUY, 5.0)).order_id
    sim.on_tick(tick(1, 100.0, 101.0))
    buy = sim.get_order_status(buy_id)
    assert buy.avg_price == pytest.approx(101.0)
    assert buy.fees == pytest.approx(0.001 * 5.0 * 101.0)

    sell_id = sim.execute_order(order(OrderSide.SELL, 5.0)).order_id
    sim.on_tick(tick(2, 100.0, 99.0))
    assert sim.get_order_status(sell_id).avg_price == pytest.approx(99.0)


def test_cancel_before_the_fill():
    sim = venue(offset=2)
    order_id = sim.execute_order(order()).order_id
    assert sim.cancel_order(order_id).status == OrderStatus.CANCELLED
    assert sim.get_order_status(order_id).status == OrderStatus.CANCELLED


def test_execution_engine_integration():
    handler = venue()
    portfolio = MagicMock(spec=Portfolio)
    portfolio._open_orders = {}
    type(portfolio).open_orders = PropertyMock(
        side_effect=lambda: portfolio._open_orders
    )

    portfolio.update_order_status.return_value = None  # a mock applies no fill
    engine = ExecutionEngine(
        execution_handler=handler,
        portfolio=portfolio,
        recorder=SqlRunRecorder(run_id="sim_run", kind="backtest"),
    )

    buy = order()
    db_mock = MagicMock(spec=Session)

    res = engine.execute_order(buy, db=db_mock, strategy_name="test_strat")
    order_id = res.order_id

    # The engine execute_order should add order to portfolio open orders dict
    portfolio._open_orders[order_id] = buy

    # Mock check_order_status
    engine.check_order_status = MagicMock(return_value=res)

    tick1 = tick(0, 95.0, 97.0)

    # Call on_tick on engine
    engine.on_tick(tick1, db=db_mock)

    # check_order_status should be called for the open order
    engine.check_order_status.assert_called_once_with(order_id, db_mock)


def test_a_buy_must_afford_its_slippage_and_commission():
    """All-in sizing passes on the order's value alone; with the venue's costs
    it would overdraw cash, so the risk check rejects it."""
    sim = venue(slippage=0.001, commission=0.001)
    assert sim.buy_cost(10.0, 100.0) == pytest.approx(
        10.0 * 100.1 + 0.001 * 10.0 * 100.1
    )
    market = {"GGAL": tick(0, 100.0, 100.0).market_data[0]}
    signal = TradeSignal(
        instrument_id="GGAL",
        strategy_name="s",
        signal_type=SignalType.BUY,
        confidence=1.0,
    )

    def all_in(venue_):
        return RiskManager(
            portfolio=Portfolio(initial_balance=10000.0),
            sizer=FixedPercentageSizer(default_percentage=1.0),
            max_allocation_per_market=1.0,
            venue=venue_,
        )

    assert all_in(venue()).process_signal(signal, market) is not None
    assert all_in(sim).process_signal(signal, market) is None


def test_an_open_buy_holds_its_costs():
    portfolio = Portfolio(initial_balance=10000.0)
    sim = venue(slippage=0.001, commission=0.001)
    portfolio.add_open_order("o1", order(), reserve=sim.buy_cost(10.0, 100.0))
    state = portfolio.get_state({})
    assert state.cash_balances[0].available == pytest.approx(
        10000.0 - sim.buy_cost(10.0, 100.0)
    )

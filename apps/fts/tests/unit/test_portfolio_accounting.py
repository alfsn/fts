# tests/unit/test_portfolio_accounting.py

import time
from unittest.mock import MagicMock

import pytest
from quant_core.enums import OrderPurpose, OrderSide, OrderStatus
from quant_core.models import ExecutionResult, OrderRequest
from trading_bot.core.loop import RealTimePollingLoop
from trading_bot.core.pipeline import TradingPipeline
from trading_bot.risk_management.portfolio import Portfolio


def test_portfolio_accounting_long_reduce():
    """
    Verifies that reducing a Long position correctly updates the cash balance
    by transaction flows without double-counting realized P&L.
    """
    portfolio = Portfolio(initial_balance=1000.0, quote_currency="USD")

    # 1. Buy 10 shares at $100
    buy_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.BUY,
        quantity=10.0,
        price=100.0,
        purpose=OrderPurpose.ENTRY,
    )
    buy_result = ExecutionResult(
        order_id="order-1",
        status=OrderStatus.FILLED,
        filled_quantity=10.0,
        avg_price=100.0,
        timestamp=MagicMock(),
    )
    portfolio.add_open_order("order-1", buy_order)
    portfolio.update_order_status(buy_result)

    assert portfolio._cash_balance == 0.0
    assert "BTC-USD" in portfolio._positions
    assert portfolio._positions["BTC-USD"].quantity == 10.0
    assert portfolio._positions["BTC-USD"].cost_basis == 100.0

    # 2. Sell 5 shares at $120 (realized P&L should be $100, cash should be $600)
    sell_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.SELL,
        quantity=5.0,
        price=120.0,
        purpose=OrderPurpose.EXIT,
    )
    sell_result = ExecutionResult(
        order_id="order-2",
        status=OrderStatus.FILLED,
        filled_quantity=5.0,
        avg_price=120.0,
        timestamp=MagicMock(),
    )
    portfolio.add_open_order("order-2", sell_order)
    portfolio.update_order_status(sell_result)

    # Cash balance MUST be $600 (not $700, which would happen if P&L was double counted)
    assert portfolio._cash_balance == 600.0
    assert portfolio._positions["BTC-USD"].quantity == 5.0
    assert portfolio._positions["BTC-USD"].cost_basis == 100.0


def test_portfolio_accounting_short_reduce():
    """
    Verifies that buying to cover a Short position correctly updates the cash balance
    by transaction flows without double-counting realized P&L.
    """
    portfolio = Portfolio(initial_balance=1000.0, quote_currency="USD")

    # 1. Short 10 shares at $100 (SELL order)
    short_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.SELL,
        quantity=10.0,
        price=100.0,
        purpose=OrderPurpose.EXIT,
    )
    short_result = ExecutionResult(
        order_id="order-1",
        status=OrderStatus.FILLED,
        filled_quantity=10.0,
        avg_price=100.0,
        timestamp=MagicMock(),
    )
    portfolio.add_open_order("order-1", short_order)
    portfolio.update_order_status(short_result)

    assert portfolio._cash_balance == 2000.0
    assert "BTC-USD" in portfolio._positions
    assert portfolio._positions["BTC-USD"].quantity == -10.0
    assert portfolio._positions["BTC-USD"].cost_basis == 100.0

    # 2. Cover 5 shares at $80 (BUY order, realized P&L should be $100, cash should be $1600)
    cover_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.BUY,
        quantity=5.0,
        price=80.0,
        purpose=OrderPurpose.ENTRY,
    )
    cover_result = ExecutionResult(
        order_id="order-2",
        status=OrderStatus.FILLED,
        filled_quantity=5.0,
        avg_price=80.0,
        timestamp=MagicMock(),
    )
    portfolio.add_open_order("order-2", cover_order)
    portfolio.update_order_status(cover_result)

    # Cash balance MUST be $1600 (not $1700, which would happen if P&L was double counted)
    assert portfolio._cash_balance == 1600.0
    assert portfolio._positions["BTC-USD"].quantity == -5.0
    assert portfolio._positions["BTC-USD"].cost_basis == 100.0


def test_portfolio_accounting_long_flip():
    """
    Verifies that flipping a position from Long to Short correctly updates the cash
    balance by transaction flows without double-counting realized P&L.
    """
    portfolio = Portfolio(initial_balance=1000.0, quote_currency="USD")

    # 1. Buy 10 shares at $100
    buy_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.BUY,
        quantity=10.0,
        price=100.0,
        purpose=OrderPurpose.ENTRY,
    )
    buy_result = ExecutionResult(
        order_id="order-1",
        status=OrderStatus.FILLED,
        filled_quantity=10.0,
        avg_price=100.0,
        timestamp=MagicMock(),
    )
    portfolio.add_open_order("order-1", buy_order)
    portfolio.update_order_status(buy_result)

    # 2. Sell 15 shares at $120 (flips to Short of -5, cash should be $1800)
    flip_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.SELL,
        quantity=15.0,
        price=120.0,
        purpose=OrderPurpose.EXIT,
    )
    flip_result = ExecutionResult(
        order_id="order-2",
        status=OrderStatus.FILLED,
        filled_quantity=15.0,
        avg_price=120.0,
        timestamp=MagicMock(),
    )
    portfolio.add_open_order("order-2", flip_order)
    portfolio.update_order_status(flip_result)

    # Cash balance MUST be $1800 (not $2000, which would happen if P&L was double counted)
    assert portfolio._cash_balance == 1800.0
    assert portfolio._positions["BTC-USD"].quantity == -5.0
    assert portfolio._positions["BTC-USD"].cost_basis == 120.0


def test_portfolio_accounting_long_flip_to_larger_short():
    """Flipping +10 -> -15 (abs(new) > abs(old)) must take the flip branch,
    not the is_adding branch: cost_basis becomes the flip price and fees split cleanly.
    """
    portfolio = Portfolio(initial_balance=1000.0, quote_currency="USD")

    # 1. Buy 10 shares at $100 with $10 fee
    buy_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.BUY,
        quantity=10.0,
        price=100.0,
        purpose=OrderPurpose.ENTRY,
    )
    portfolio.add_open_order("order-1", buy_order)
    portfolio.update_order_status(
        ExecutionResult(
            order_id="order-1",
            status=OrderStatus.FILLED,
            filled_quantity=10.0,
            avg_price=100.0,
            fees=10.0,
            timestamp=MagicMock(),
        )
    )

    # 2. Sell 25 shares at $120 with $25 fee -> flips to -15 at cost_basis $120
    flip_order = OrderRequest(
        instrument_id="BTC-USD",
        side=OrderSide.SELL,
        quantity=25.0,
        price=120.0,
        purpose=OrderPurpose.EXIT,
    )
    portfolio.add_open_order("order-2", flip_order)
    portfolio.update_order_status(
        ExecutionResult(
            order_id="order-2",
            status=OrderStatus.FILLED,
            filled_quantity=25.0,
            avg_price=120.0,
            fees=25.0,
            timestamp=MagicMock(),
        )
    )

    assert portfolio._cash_balance == pytest.approx(2965.0)
    assert portfolio._positions["BTC-USD"].quantity == pytest.approx(-15.0)
    assert portfolio._positions["BTC-USD"].cost_basis == pytest.approx(120.0)
    # 15 of 25 shares belong to the new short lot -> $15 / 15 = $1/unit opening fee
    assert portfolio._open_fee_per_unit["BTC-USD"] == pytest.approx(1.0)


def test_real_time_polling_loop_drift_correction():
    """
    Verifies that the RealTimePollingLoop timing timing corrects for clock drift.
    """
    mock_pipeline = MagicMock(spec=TradingPipeline)

    # We define a function for execute_single_tick that simulates execution latency
    def simulate_tick_latency(*args, **kwargs):
        time.sleep(0.04)

    mock_pipeline.execute_single_tick = simulate_tick_latency

    loop_driver = RealTimePollingLoop(interval_seconds=0.1, max_ticks=2)

    start_time = time.time()
    loop_driver.start(pipeline=mock_pipeline)
    total_elapsed = time.time() - start_time

    # Since ticks execute in 0.04s, the remaining sleep time per tick should be 0.06s.
    # Total loop time for 2 ticks should be:
    # Tick 1 start -> execute (0.04s) -> sleep remaining (0.06s) -> Tick 2 start -> execute (0.04s) -> sleep remaining (0.06s) -> Stop.
    # Total expected elapsed time is exactly 0.2s.
    # If there was drift (sleeping standard 0.1s on top of tick), total time would be ~0.28s.
    # We assert that the total elapsed time is close to 0.20s (tolerating small OS scheduling differences).
    assert total_elapsed < 0.26


def test_the_quote_currency_must_be_a_quant_core_currency():
    """The ledger replay only knows quant_core's Currency values, so anything
    else is refused up front rather than at the end of a backtest."""
    from pydantic import ValidationError
    from trading_bot.core.spec_models import PortfolioSpec

    assert Portfolio(initial_balance=1.0, quote_currency="EUR").quote_currency == "EUR"
    with pytest.raises(ValueError):
        Portfolio(initial_balance=1.0, quote_currency="USDT")
    with pytest.raises(ValidationError):
        PortfolioSpec(quote_currency="USDT")

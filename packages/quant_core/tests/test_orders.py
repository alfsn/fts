import pytest
from pydantic import ValidationError
from quant_core.enums import OrderPurpose, OrderSide
from quant_core.orders import LimitOrder, MarketOrder, OrderPolicy, purpose_of

LIMIT = LimitOrder(collar=0.02)


def test_market_always_fills():
    assert MarketOrder().fills(OrderSide.BUY, 100.0, 1e9)


@pytest.mark.parametrize(
    "side,price,fills",
    [
        (OrderSide.BUY, 102.0, True),
        (OrderSide.BUY, 102.01, False),
        (OrderSide.SELL, 98.0, True),
        (OrderSide.SELL, 97.99, False),
    ],
)
def test_limit_fills_inside_the_collar_only(side, price, fills):
    assert LIMIT.fills(side, 100.0, price) is fills


def test_policy_picks_by_purpose():
    policy = OrderPolicy(entry=LIMIT, exit=MarketOrder())
    assert policy.style(OrderPurpose.ENTRY) is LIMIT
    assert isinstance(policy.style(OrderPurpose.EXIT), MarketOrder)
    with pytest.raises(ValidationError):
        OrderPolicy(entry=LIMIT)


@pytest.mark.parametrize(
    "side,quantity,held,purpose",
    [
        (OrderSide.SELL, 5, 10, OrderPurpose.EXIT),
        (OrderSide.SELL, 10, 10, OrderPurpose.EXIT),
        (OrderSide.SELL, 15, 10, OrderPurpose.ENTRY),  # a flip opens a short
        (OrderSide.BUY, 5, -5, OrderPurpose.EXIT),
        (OrderSide.BUY, 5, 10, OrderPurpose.ENTRY),
        (OrderSide.SELL, 5, 0, OrderPurpose.ENTRY),
    ],
)
def test_purpose_of(side, quantity, held, purpose):
    assert purpose_of(side, quantity, held) == purpose

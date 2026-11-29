import pytest
from quant_core.fills import PerShareCommission

# IBKR Pro fixed, US stocks (interactivebrokers.com/en/pricing/commissions-stocks.php)
IBKR_FIXED = PerShareCommission(
    per_share=0.005, min_per_order=1.00, max_fraction_of_value=0.01
)


@pytest.mark.parametrize(
    "quantity, price, expected",
    [
        (100, 25.0, 1.00),  # the minimum
        (1_000, 25.0, 5.00),  # per share
        (1_000, 0.25, 2.50),  # capped at 1% of value
        (10, 0.20, 0.02),  # the cap wins even below the minimum
    ],
)
def test_per_share_commission_matches_ibkr_examples(quantity, price, expected):
    assert IBKR_FIXED.commission(quantity, price) == pytest.approx(expected)

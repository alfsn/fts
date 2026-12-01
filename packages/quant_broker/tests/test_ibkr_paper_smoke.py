"""Against a real IBKR paper account, only when you ask for it:

    IBKR_PAPER_PORT=7497 uv run pytest packages/quant_broker/tests/test_ibkr_paper_smoke.py -s

TWS or IB Gateway must be logged in to a paper account with the API enabled.
Each order is a 1-share buy limited at 1.01 USD, so it can't fill, and is
cancelled at once. Checks what fakes can't: paper ids start with D, a
read-only session reads, IBKR accepts on-open and on-close limit orders now
(after the close they wait for the next session) and cancels them."""

import os

import pytest
from quant_broker.ibkr.connection import IBKRConnection
from quant_broker.ibkr.reader import IBKRAccountReader
from quant_broker.ibkr.venue import IBKRVenue, IBKRVenueSpec
from quant_core.enums import OrderPurpose, OrderSide, OrderStatus
from quant_core.models import OrderRequest
from quant_core.price_points import FillEvent

PORT = os.environ.get("IBKR_PAPER_PORT")
pytestmark = pytest.mark.skipif(not PORT, reason="set IBKR_PAPER_PORT to run")


def test_read_the_paper_account():
    account = IBKRAccountReader(
        IBKRConnection(kind="ibkr", port=int(PORT), client_id=91)
    ).get_account()
    print(account.model_dump_json(indent=1))


@pytest.mark.parametrize("field", ["open", "close"])
def test_place_and_cancel_an_auction_limit(field):
    spec = IBKRVenueSpec(
        kind="ibkr",
        port=int(PORT),
        client_id=92,
        order={"entry": {"kind": "limit", "collar": 0.01}, "exit": {"kind": "market"}},
        commission={"kind": "fraction_of_value", "fraction": 0.0},
        currency="USD",
    )
    event = FillEvent.OPEN_AUCTION if field == "open" else FillEvent.CLOSE_AUCTION
    venue = IBKRVenue.connect(spec, event)
    try:
        assert venue.is_paper, "not a paper account (id should start with D)"
        sent = venue.execute_order(
            OrderRequest(
                instrument_id="SPY",
                side=OrderSide.BUY,
                quantity=1,
                price=1.0,
                purpose=OrderPurpose.ENTRY,
            )
        )
        venue._ib.sleep(2)
        accepted = venue.get_order_status(sent.order_id)
        assert accepted.status == OrderStatus.OPEN, accepted
        venue.cancel_order(sent.order_id)
        venue._ib.sleep(2)
        assert venue.get_order_status(sent.order_id).status == OrderStatus.CANCELLED
    finally:
        venue._ib.disconnect()

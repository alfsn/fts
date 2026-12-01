from datetime import datetime, timezone
from types import SimpleNamespace as NS

import pytest
from quant_broker.build import (
    build_account_reader,
    build_ledger_reader,
    load_account_spec,
    load_ledger_spec,
)
from quant_broker.ibkr.connection import IBKRConnection
from quant_broker.ibkr.reader import IBKRAccountReader
from quant_broker.ibkr.venue import (
    IBKRVenue,
    IBKRVenueSpec,
    ib_order,
    result_of,
    to_tick,
)
from quant_core.enums import Currency, OrderPurpose, OrderSide, OrderStatus
from quant_core.models import OrderRequest
from quant_core.price_points import FillEvent

T0 = datetime(2026, 11, 30, 14, 30, tzinfo=timezone.utc)


# --- A fake IB: only what quant_broker calls ---------------------------------


def stock(symbol, sec_type="STK", currency="USD"):
    return NS(symbol=symbol, secType=sec_type, currency=currency, conId=0)


class FakeIB:
    def __init__(self, accounts=("DU123",), positions=(), values=()):
        self.accounts = list(accounts)
        self._positions = list(positions)
        self._values = list(values)
        self._trades = []
        self.placed = []
        self.cancelled = []
        self.readonly = None
        self.disconnected = False

    def managedAccounts(self):
        return self.accounts

    def positions(self, account=""):
        return self._positions

    def accountValues(self, account=""):
        return self._values

    def qualifyContracts(self, *contracts):
        for c in contracts:
            c.conId = 1
        return list(contracts)

    def placeOrder(self, contract, order):
        self.placed.append((contract, order))
        trade = NS(
            contract=contract,
            order=order,
            orderStatus=NS(status="Submitted", filled=0.0),
            fills=[],
        )
        self._trades.append(trade)
        return trade

    def cancelOrder(self, order):
        self.cancelled.append(order)

    def trades(self):
        return self._trades

    def openTrades(self):
        done = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}
        return [t for t in self._trades if t.orderStatus.status not in done]

    def sleep(self, seconds=0):
        pass

    def disconnect(self):
        self.disconnected = True


def opener(ib):
    def open_ib(conn, readonly):
        ib.readonly = readonly
        return ib

    return open_ib


def a_fill(shares, price, commission=1.0, exec_id="e1", currency="USD", at=T0):
    return NS(
        execution=NS(shares=shares, price=price, time=at),
        commissionReport=NS(execId=exec_id, commission=commission, currency=currency),
    )


def a_trade(status, fills=(), order_type="MKT", filled=None, total=None):
    """IBKR's view of an order; by default its status counts every fill."""
    traded = sum(f.execution.shares for f in fills)
    return NS(
        order=NS(
            orderType=order_type, totalQuantity=traded if total is None else total
        ),
        orderStatus=NS(status=status, filled=traded if filled is None else filled),
        fills=list(fills),
    )


def order(side=OrderSide.BUY, quantity=3.7, price=100.0, purpose=OrderPurpose.ENTRY):
    return OrderRequest(
        instrument_id="AAPL", side=side, quantity=quantity, price=price, purpose=purpose
    )


VENUE = {
    "kind": "ibkr",
    "client_id": 1,
    "order": {"entry": {"kind": "limit", "collar": 0.02}, "exit": {"kind": "market"}},
    "commission": {
        "kind": "per_share",
        "per_share": 0.005,
        "min_per_order": 1.0,
        "max_fraction_of_value": 0.01,
    },
    "currency": "USD",
}


def venue(ib, event=FillEvent.OPEN_AUCTION, **changes):
    spec = IBKRVenueSpec.model_validate({**VENUE, **changes})
    return IBKRVenue.connect(spec, event, opener(ib))


# --- YAML files ---------------------------------------------------------------


def test_yaml_account_and_ledger(tmp_path):
    account = tmp_path / "account.yaml"
    account.write_text(
        "kind: yaml\npositions:\n  - {instrument_id: AAPL, quantity: 10, cost_basis: 150}\n"
        "cash_balances:\n  - {currency: USD, total: 5, available: 5}\n"
    )
    ledger = tmp_path / "ledger.yaml"
    ledger.write_text(
        "kind: yaml\ntransactions:\n  - {date: 2024-01-02, type: deposit, currency: USD, amount: 100}\n"
    )
    got = build_account_reader(load_account_spec(account)).get_account()
    assert got.positions[0].quantity == 10 and got.cash_balances[0].total == 5
    assert (
        len(build_ledger_reader(load_ledger_spec(ledger)).get_ledger().transactions)
        == 1
    )


def test_a_ledger_field_in_an_account_file_is_refused(tmp_path):
    path = tmp_path / "account.yaml"
    path.write_text("kind: yaml\ntransactions: []\n")
    with pytest.raises(ValueError):
        load_account_spec(path)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_account_spec(tmp_path / "nope.yaml")


# --- IBKR reader ------------------------------------------------------------------


def test_reader_maps_positions_and_cash_and_skips_the_base_total():
    ib = FakeIB(
        positions=[NS(contract=stock("AAPL"), position=10.0, avgCost=150.5)],
        values=[
            NS(tag="NetLiquidation", currency="USD", value="2000"),
            NS(tag="CashBalance", currency="USD", value="495.0"),
            NS(tag="CashBalance", currency="EUR", value="10.0"),
            NS(tag="CashBalance", currency="BASE", value="506.0"),
        ],
    )
    account = IBKRAccountReader(
        IBKRConnection(kind="ibkr", client_id=2), opener(ib)
    ).get_account()
    assert ib.readonly is True and ib.disconnected
    assert account.base_currency == Currency.USD
    (p,) = account.positions
    assert (p.instrument_id, p.quantity, p.cost_basis, p.current_price) == (
        "AAPL",
        10.0,
        150.5,
        None,
    )
    assert {c.currency: c.total for c in account.cash_balances} == {
        Currency.USD: 495.0,
        Currency.EUR: 10.0,
    }


@pytest.mark.parametrize(
    "contract,qty", [(stock("SPY 250117C", "OPT"), 1.0), (stock("AAPL"), -5.0)]
)
def test_reader_refuses_what_it_cant_value(contract, qty):
    ib = FakeIB(
        positions=[NS(contract=contract, position=qty, avgCost=1.0)],
        values=[NS(tag="NetLiquidation", currency="USD", value="1")],
    )
    with pytest.raises(ValueError, match="Only long stock"):
        IBKRAccountReader(
            IBKRConnection(kind="ibkr", client_id=2), opener(ib)
        ).get_account()
    assert ib.disconnected


def test_several_accounts_need_one_named():
    ib = FakeIB(accounts=["DU1", "DU2"])
    with pytest.raises(ValueError, match="set `account`"):
        venue(ib)


# --- BrokerVenue checks (on IBKR) -----------------------------------------------


def test_rounds_down_to_whole_shares_and_uses_the_entry_limit():
    ib = FakeIB()
    result = venue(ib).execute_order(order(quantity=3.7, price=100.0))
    assert result.status == OrderStatus.OPEN
    _, sent = ib.placed[0]
    assert (sent.totalQuantity, sent.orderType, sent.tif, sent.lmtPrice) == (
        3,
        "LMT",
        "OPG",
        102.0,
    )
    assert sent.orderRef == result.order_id and sent.account == "DU123"


def test_exit_uses_the_exit_style():
    ib = FakeIB(positions=[NS(contract=stock("AAPL"), position=5.0, avgCost=1.0)])
    venue(ib).execute_order(
        order(side=OrderSide.SELL, quantity=5, purpose=OrderPurpose.EXIT)
    )
    _, sent = ib.placed[0]
    assert (sent.action, sent.orderType, sent.tif) == ("SELL", "MKT", "OPG")


def test_less_than_a_share_and_shorts_are_rejected_without_calling_ibkr():
    ib = FakeIB(positions=[NS(contract=stock("AAPL"), position=2.0, avgCost=1.0)])
    v = venue(ib)
    tiny = v.execute_order(order(quantity=0.6))
    short = v.execute_order(
        order(side=OrderSide.SELL, quantity=3, purpose=OrderPurpose.EXIT)
    )
    assert tiny.status == short.status == OrderStatus.REJECTED
    assert v.get_order_status(short.order_id).status == OrderStatus.REJECTED
    assert ib.placed == []


def test_close_fill_sends_on_close_orders():
    ib = FakeIB(positions=[NS(contract=stock("AAPL"), position=5.0, avgCost=1.0)])
    v = venue(ib, FillEvent.CLOSE_AUCTION)
    v.execute_order(order())
    v.execute_order(order(side=OrderSide.SELL, quantity=5, purpose=OrderPurpose.EXIT))
    assert [o.orderType for _, o in ib.placed] == ["LOC", "MOC"]


def test_only_a_paper_account_can_trade():
    assert venue(FakeIB(accounts=["DU1"])).is_paper
    with pytest.raises(ValueError, match="paper"):
        venue(FakeIB(accounts=["U1"]))


def test_open_sells_count_against_the_position():
    ib = FakeIB(positions=[NS(contract=stock("AAPL"), position=10.0, avgCost=1.0)])
    v = venue(ib)
    sell = order(side=OrderSide.SELL, quantity=10, purpose=OrderPurpose.EXIT)
    assert v.execute_order(sell).status == OrderStatus.OPEN
    assert v.execute_order(sell).status == OrderStatus.REJECTED
    assert len(ib.placed) == 1


def test_a_venue_yaml_states_no_fill():
    # F1: the fill comes from the model; an old YAML's `fill:` is an error.
    with pytest.raises(ValueError, match="fill"):
        IBKRVenueSpec.model_validate({**VENUE, "fill": {"field": "open", "offset": 1}})


def test_unknown_order_and_cancel():
    ib = FakeIB()
    v = venue(ib)
    with pytest.raises(KeyError):
        v.get_order_status("fts-nope")
    sent = v.execute_order(order())
    v.cancel_order(sent.order_id)
    assert ib.cancelled[0].orderRef == sent.order_id


def test_buy_cost_counts_whole_shares_and_the_commission_estimate():
    assert venue(FakeIB()).buy_cost(3.7, 100.0) == 3 * 100.0 + 1.0


def test_limits_round_inside_the_collar():
    assert to_tick(OrderSide.BUY, 102.019) == 102.01
    assert to_tick(OrderSide.SELL, 97.981) == 97.99


def test_ib_order_market_on_open():
    sent = ib_order("fts-1", OrderSide.BUY, 2, FillEvent.OPEN_AUCTION, None, "DU1")
    assert (sent.orderType, sent.tif) == ("MKT", "OPG")


def test_ib_order_next_trade_is_a_day_order():
    # F1: an intraday model trades at the next trade, not an auction.
    market = ib_order("fts-1", OrderSide.BUY, 2, FillEvent.NEXT_TRADE, None, "DU1")
    limit = ib_order("fts-1", OrderSide.BUY, 2, FillEvent.NEXT_TRADE, 10.0, "DU1")
    assert (market.orderType, market.tif) == ("MKT", "DAY")
    assert (limit.orderType, limit.tif, limit.lmtPrice) == ("LMT", "DAY", 10.0)


# --- Status mapping ------------------------------------------------------------------


def test_working_and_partly_filled_orders_are_open():
    assert (
        result_of("x", a_trade("Submitted", [a_fill(1, 10.0)]), Currency.USD).status
        == OrderStatus.OPEN
    )


def test_a_fill_waits_for_its_commission():
    late = a_fill(2, 10.0, exec_id="")
    assert (
        result_of("x", a_trade("Filled", [late]), Currency.USD).status
        == OrderStatus.OPEN
    )


@pytest.mark.parametrize(
    "status,filled,total", [("Filled", 0.0, 100), ("Cancelled", 100.0, 150)]
)
def test_final_waits_for_every_fill_ibkr_counted(status, filled, total):
    got = result_of(
        "x",
        a_trade(status, [a_fill(60, 10.0)], filled=filled, total=total),
        Currency.USD,
    )
    assert got.status == OrderStatus.OPEN


def test_filled_books_what_traded_with_real_fees_and_time():
    later = datetime(2026, 11, 30, 14, 31, tzinfo=timezone.utc)
    fills = [a_fill(1, 10.0, 1.0, "e1"), a_fill(3, 11.0, 0.5, "e2", at=later)]
    got = result_of("x", a_trade("Filled", fills), Currency.USD)
    assert (
        got.status,
        got.filled_quantity,
        got.avg_price,
        got.fees,
        got.timestamp,
    ) == (
        OrderStatus.FILLED,
        4.0,
        10.75,
        1.5,
        later,
    )


def test_cancelled_after_a_partial_fill_books_the_shares():
    got = result_of("x", a_trade("Cancelled", [a_fill(2, 10.0)]), Currency.USD)
    assert (got.status, got.filled_quantity) == (OrderStatus.FILLED, 2.0)


@pytest.mark.parametrize(
    "status,expected",
    [
        ("Cancelled", OrderStatus.CANCELLED),
        ("ApiCancelled", OrderStatus.CANCELLED),
        ("Inactive", OrderStatus.REJECTED),
    ],
)
def test_final_without_fills(status, expected):
    assert result_of("x", a_trade(status), Currency.USD).status == expected


def test_a_commission_in_another_currency_raises():
    with pytest.raises(ValueError, match="commission"):
        result_of(
            "x", a_trade("Filled", [a_fill(1, 10.0, currency="EUR")]), Currency.USD
        )

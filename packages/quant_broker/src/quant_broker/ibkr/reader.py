"""IBKR holdings, read-only (M5): long stock and ETF positions and cash per
currency. Anything else stops the read: valuing an option or a bond as shares
would be wrong, and a silent skip would understate the account."""

from datetime import datetime, timezone
from typing import Callable, List

from quant_core.enums import Currency
from quant_core.models import Account, CashBalance, Position

from ..interfaces import AccountReader
from .connection import IBKRConnection, account_id, connect

# IBKR's cash rows include an all-currency total in the base currency.
_TOTAL_ROW = "BASE"


class IBKRAccountReader(AccountReader):
    """Connects, reads, disconnects; it never sends an order. The connection
    is not read-only at IBKR (see ``connect``). ``current_price`` is left empty: the analyser values every
    holding at its own as-of close, never at IBKR's live mark."""

    def __init__(
        self, conn: IBKRConnection, open_ib: Callable[..., object] = connect
    ) -> None:
        self._conn = conn
        self._open_ib = open_ib

    def get_account(self) -> Account:
        ib = self._open_ib(self._conn, readonly=True)
        try:
            account = account_id(ib, self._conn)
            return Account(
                timestamp=datetime.now(timezone.utc),
                base_currency=_base_currency(ib.accountValues(account)),
                positions=_positions(ib.positions(account)),
                cash_balances=_cash(ib.accountValues(account)),
            )
        finally:
            ib.disconnect()


def _currency(code: str, what: str) -> Currency:
    try:
        return Currency(code)
    except ValueError:
        raise ValueError(
            f"{what} is in {code}, which quant_core doesn't know."
        ) from None


def _base_currency(values) -> Currency:
    for v in values:
        if v.tag == "NetLiquidation" and v.currency not in ("", _TOTAL_ROW):
            return _currency(v.currency, "The account's base currency")
    raise ValueError("IBKR sent no NetLiquidation value: base currency unknown.")


def _positions(items) -> List[Position]:
    refused = [
        f"{p.contract.symbol} ({p.contract.secType}, {p.position:g})"
        for p in items
        if p.contract.secType != "STK" or p.position < 0
    ]
    if refused:
        raise ValueError(
            "Only long stock and ETF positions can be valued; the account also "
            f"holds: {', '.join(refused)}."
        )
    return [
        Position(
            instrument_id=p.contract.symbol,
            currency=_currency(p.contract.currency, p.contract.symbol),
            quantity=float(p.position),
            cost_basis=float(p.avgCost),
            current_price=None,
        )
        for p in items
        if p.position != 0
    ]


def _cash(values) -> List[CashBalance]:
    rows = []
    for v in values:
        if v.tag != "CashBalance" or v.currency == _TOTAL_ROW:
            continue
        total = float(v.value)
        rows.append(
            CashBalance(
                currency=_currency(v.currency, "Cash"), total=total, available=total
            )
        )
    return rows

"""Accounts and ledgers written by hand as YAML (M5): each file says
``kind: yaml``. An account holds ``positions`` and ``cash_balances``; a ledger
holds ``transactions`` (and optionally the owner's ``benchmark``)."""

from typing import Literal

from quant_core.models import Account, Ledger

from .interfaces import AccountReader, LedgerReader


class YamlAccount(Account):
    """An account file: what it holds, typed by hand."""

    kind: Literal["yaml"]


class YamlLedger(Ledger):
    """A ledger file: its transactions, typed by hand."""

    kind: Literal["yaml"]


class YamlAccountReader(AccountReader):
    def __init__(self, spec: YamlAccount) -> None:
        self._spec = spec

    def get_account(self) -> Account:
        return Account.model_validate(self._spec.model_dump(exclude={"kind"}))


class YamlLedgerReader(LedgerReader):
    def __init__(self, spec: YamlLedger) -> None:
        self._spec = spec

    def get_ledger(self) -> Ledger:
        return Ledger.model_validate(self._spec.model_dump(exclude={"kind"}))

"""The one place an account or ledger file becomes a reader (M5). Each file
names its source with ``kind:``; a new source adds its spec class to the union
and a branch here."""

from pathlib import Path
from typing import Annotated, Union

import yaml
from pydantic import Field, TypeAdapter

from .ibkr.connection import IBKRConnection
from .ibkr.reader import IBKRAccountReader
from .interfaces import AccountReader, LedgerReader
from .yaml_file import YamlAccount, YamlAccountReader, YamlLedger, YamlLedgerReader

AccountSpec = Annotated[Union[YamlAccount, IBKRConnection], Field(discriminator="kind")]
# One source today; a discriminated union when a broker gives history (Flex).
LedgerSpec = YamlLedger


def _read(path: Union[str, Path]) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path} is empty or not a YAML mapping.")
    return data


def load_account_spec(path: Union[str, Path]) -> Union[YamlAccount, IBKRConnection]:
    """An account file, checked against its ``kind``'s spec."""
    return TypeAdapter(AccountSpec).validate_python(_read(path))


def load_ledger_spec(path: Union[str, Path]) -> YamlLedger:
    """A ledger file, checked against its ``kind``'s spec."""
    return TypeAdapter(LedgerSpec).validate_python(_read(path))


def build_account_reader(spec: Union[YamlAccount, IBKRConnection]) -> AccountReader:
    if isinstance(spec, YamlAccount):
        return YamlAccountReader(spec)
    return IBKRAccountReader(spec)


def build_ledger_reader(spec: YamlLedger) -> LedgerReader:
    return YamlLedgerReader(spec)

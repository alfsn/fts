"""How to reach IBKR (M5): TWS or IB Gateway running on this machine with the
API enabled. The API has no password (the TWS login is the authentication), so
these settings hold no secret; the account id is private, so a file that names
it belongs in ``private/``."""

from typing import Literal, Optional

from ib_async import IB
from pydantic import BaseModel, ConfigDict, Field


class IBKRConnection(BaseModel):
    """``kind: ibkr``. Port 7497 is TWS's paper default (7496 live; IB Gateway
    4002 paper, 4001 live). Each process needs its own ``client_id``."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: Literal["ibkr"]
    host: str = "127.0.0.1"
    port: int = 7497
    client_id: int
    account: Optional[str] = Field(
        None, description="Needed when the login manages several accounts"
    )
    timeout: float = Field(10.0, gt=0)


def connect(conn: IBKRConnection, readonly: bool) -> IB:
    """A connected ``IB``. ``readonly`` only tells ib_async not to fetch open
    and completed orders when it connects; it does not make IBKR refuse
    orders. Only TWS/IB Gateway's "Read-Only API" setting does that."""
    ib = IB()
    ib.connect(
        conn.host,
        conn.port,
        clientId=conn.client_id,
        timeout=conn.timeout,
        readonly=readonly,
        account=conn.account or "",
    )
    return ib


def account_id(ib, conn: IBKRConnection) -> str:
    """The account to use: the configured one, or the login's only one."""
    managed = list(ib.managedAccounts())
    if conn.account is not None:
        if conn.account not in managed:
            raise ValueError(
                "The configured IBKR account is not managed by this login."
            )
        return conn.account
    if len(managed) != 1:
        raise ValueError(
            f"This IBKR login manages {len(managed)} accounts: set `account`."
        )
    return managed[0]

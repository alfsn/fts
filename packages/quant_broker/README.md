# quant_broker

The only code that talks to a broker (M5). Three small interfaces
(`quant_broker.interfaces`), one question each; a source implements the ones it can:

| Interface | Question | YAML file | IBKR (`ib_async`) |
|---|---|---|---|
| `AccountReader.get_account()` | What do I hold now? | `kind: yaml` | `kind: ibkr`, read-only |
| `LedgerReader.get_ledger()` | What happened, and when? | `kind: yaml` | not yet (the API keeps days) |
| `Venue` | Send, cancel, check orders | — | `IBKRVenue`, paper accounts only |

- **Files with a `kind:`.** `build.load_account_spec(path)` / `load_ledger_spec(path)` check a file
  against its kind's spec (unknown fields are rejected); `build_account_reader` /
  `build_ledger_reader` turn it into a reader. The analyser uses these (`--account`, `--ledger`).
- **Order venues.** `BrokerVenue` does what every broker does the same way, once: whole shares
  (rounded down; under one share is refused), no sell larger than the broker's position (no
  accidental shorts), the entry or exit order style from `quant_core.orders`, and our own order id.
  A broker subclass only translates (`_submit`, `_result`, `_cancel`, `_held`, `supports`,
  `is_paper`). fts builds one from its `venue:` key (`kind: ibkr`).
- **IBKR fills in the auction.** A fill at the next open is an on-open order (`tif=OPG`), at the
  next close an on-close order (`MOC` / `LOC`), so live fills land on the official open or close
  that daily bars record, as the backtest assumes. Fills are booked once IBKR has sent the
  commission for each; a final order with some fills is booked for the shares that traded.
- **No secrets.** The IBKR API trusts the TWS / IB Gateway login, so its settings hold none. A
  broker that needs a token names the environment variable that holds it.

## Adding a broker

1. A subpackage (`quant_broker/<broker>/`), the only place that imports the broker's library.
2. Its settings spec with `kind: <broker>`, added to `build.AccountSpec` (and a reader branch).
3. For orders: a `BrokerVenue` subclass and a `<Broker>VenueSpec`, added to fts's `VenueSpec`
   union and `build_venue`.
4. An import-linter rule keeping its library inside its subpackage (see the root `pyproject.toml`).

## Tests

`uv run pytest packages/quant_broker` uses a fake `IB`. Against a real paper account (TWS or
IB Gateway running, API enabled):

```bash
IBKR_PAPER_PORT=7497 uv run pytest packages/quant_broker/tests/test_ibkr_paper_smoke.py -s
```

It reads the account and places, then cancels, one 1-share buy limited at 1.01 USD (it can't
fill), once on-open and once on-close.

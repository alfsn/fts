# private/

Your own files that must never reach git. Everything in this folder except this
README is ignored (`.gitignore`: `private/*`, `!private/README.md`).

Put here:

- **Client accounts and ledgers** for the portfolio analyser: real holdings and
  transactions (`kind: yaml` files), e.g.
  `portfolio-analyser client-review --account private/juan_account.yaml --ledger private/juan_ledger.yaml`.
- **Broker settings that name your account**, e.g. a `kind: ibkr` account file
  or an fts venue file with your IBKR account id.

Not here:

- **Secrets** (API tokens, passwords). They live in environment variables; a
  settings file only names the variable that holds them.
- **Examples.** Working examples are committed in each app's `examples/` folder:
  copy one here and edit it.
- **Databases.** `*.db` files are already ignored wherever they are, and their
  locations have one default each (`quant_data.db.cache`, fts's settings).

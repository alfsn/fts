from pathlib import Path

import click
from portfolio_analyser import review
from quant_core.models import MissingFXRateError


@click.group()
def cli():
    """Portfolio Analyser CLI"""
    pass


def _source_options(ledger_required):
    """`--account`, `--ledger` and `--db-url` (M5): where the holdings and the
    history come from, and the price cache."""

    def decorate(command):
        for option in reversed(
            [
                click.option(
                    "--account",
                    "account_path",
                    required=True,
                    help="Account file: `kind: yaml` (positions, cash) or a "
                    "broker's settings (`kind: ibkr`). See examples/.",
                ),
                click.option(
                    "--ledger",
                    "ledger_path",
                    # No explicit default: click 8.5 counts default=None as
                    # a value, and `required` would never fire.
                    required=ledger_required,
                    help="Ledger file (`kind: yaml`, transactions), reconciled "
                    "against the account's holdings."
                    + ("" if ledger_required else " Optional."),
                ),
                click.option(
                    "--db-url",
                    envvar="MARKET_CACHE_URL",
                    default=None,
                    help="Market-data cache URL (default: the workspace cache shared "
                    "with fts, quant_data.db.cache_url)",
                ),
            ]
        ):
            command = option(command)
        return command

    return decorate


def _load(account_path, ledger_path):
    try:
        return review.load_portfolio(account_path, ledger_path)
    except Exception as e:
        raise click.ClickException(f"Error reading the account or ledger: {e}") from e


@cli.command()
@_source_options(ledger_required=False)
def analyze(account_path, ledger_path, db_url):
    """Analyze an account's holdings, valued at the latest market close."""
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table

    console = Console()
    console.print(f"[bold blue]Analyzing the account in {account_path}...[/bold blue]")

    portfolio = _load(account_path, ledger_path)

    closes, actions = review.prepare_history(portfolio, db_url)
    console.print(history_table(review.history_rows(portfolio, closes)))
    try:
        snapshot = review.build_snapshot(portfolio, closes, actions)
    except review.QuantityBreakError as e:
        _print_breaks(console, e.breaks)
        raise click.ClickException(str(e))
    except MissingFXRateError as e:
        console.print(f"[bold red]FX error:[/bold red] {e}")
        return
    except ValueError as e:
        console.print(f"[bold red]Price error:[/bold red] {e}")
        return
    as_of = snapshot.as_of
    console.print(f"Valued at market close {as_of.date()}")
    if snapshot.ars_per_usd is not None:
        console.print(
            f"FX ARS: {snapshot.ars_per_usd:,.2f} per USD (CCL, close {as_of.date()})"
        )
    if snapshot.breaks is not None:
        _print_breaks(console, snapshot.breaks)

    # Print Cash Balances
    cash_table = Table(
        title="Cash Balances", show_header=True, header_style="bold green"
    )
    cash_table.add_column("Currency")
    cash_table.add_column("Total", justify="right")
    cash_table.add_column("Available", justify="right")
    cash_table.add_column(f"Value in {portfolio.base_currency.value}", justify="right")

    for row in review.cash_rows(snapshot):
        cash_table.add_row(
            row.currency,
            f"{row.total:,.2f}",
            f"{row.available:,.2f}",
            f"{row.value_in_base:,.2f}",
        )
    console.print(cash_table)

    # Print Positions
    pos_table = Table(
        title="Open Positions", show_header=True, header_style="bold yellow"
    )
    pos_table.add_column("Instrument")
    pos_table.add_column("Currency")
    pos_table.add_column("Quantity", justify="right")
    pos_table.add_column("Cost Basis", justify="right")
    pos_table.add_column(f"Close {as_of.date()}", justify="right")
    pos_table.add_column(f"Value in {portfolio.base_currency.value}", justify="right")

    for row in review.position_rows(snapshot):
        pos_table.add_row(
            row.instrument_id,
            row.currency,
            f"{row.quantity:,.4f}",
            f"{row.cost_basis:,.2f}",
            f"{row.close:,.2f}",
            f"{row.value_in_base:,.2f}",
        )
    console.print(pos_table)

    console.print(
        Panel(
            f"[bold white]Total Portfolio Value ({portfolio.base_currency.value}):[/bold white] [bold green]${snapshot.total_value:,.2f}[/bold green]",
            expand=False,
        )
    )


def history_table(rows):
    from rich.table import Table

    table = Table(title="Daily History", show_header=True, header_style="bold cyan")
    for col in ("Symbol", "First", "Last", "Bars"):
        table.add_column(col)
    for row in rows:
        if row.bars == 0:
            table.add_row(f"[red]{row.symbol}[/red]", "-", "-", "[red]missing[/red]")
        else:
            table.add_row(
                row.symbol, str(row.first.date()), str(row.last.date()), str(row.bars)
            )
    return table


@cli.command()
@_source_options(ledger_required=True)
@click.option(
    "--benchmark",
    "benchmark_symbol",
    default=None,
    help="Benchmark symbol in USD (default: the ledger's `benchmark:`, else SPY).",
)
@click.option(
    "--risk-free-rate",
    type=float,
    default=None,
    help="Annual risk-free rate as a fraction (0.04). Default: daily 13-week "
    "T-bill (^IRX); required when the base currency is not USD.",
)
@click.option(
    "--dividend-withholding",
    type=click.FloatRange(0, 1, max_open=True),
    default=0.0,
    show_default=True,
    help="Tax withheld on the benchmark's dividends (0.30 for a non-US holder).",
)
@click.option(
    "--start",
    type=click.DateTime(["%Y-%m-%d"]),
    default=None,
    help="First day of the review window; returns start from the last close "
    "before it. Default: the first ledger day.",
)
@click.option(
    "--end",
    type=click.DateTime(["%Y-%m-%d"]),
    default=None,
    help="Last day of the review window. Default: the valuation date.",
)
def client_review(
    account_path,
    ledger_path,
    db_url,
    benchmark_symbol,
    risk_free_rate,
    dividend_withholding,
    start,
    end,
):
    """Client review dashboard from the ledger, valued at market, against a
    total-return benchmark (PR 2b, PR 7), over an optional date window (W2)."""
    from portfolio_analyser.visualization.plot_factory import (
        backward_analytics_figures,
        write_report,
    )
    from rich.console import Console

    console = Console()
    console.print(
        f"[bold blue]Generating the client review of {ledger_path}...[/bold blue]"
    )
    portfolio = _load(account_path, ledger_path)

    try:
        result = review.prepare_review(
            portfolio,
            db_url,
            benchmark_symbol=benchmark_symbol,
            risk_free_rate=risk_free_rate,
            withholding=dividend_withholding,
            start=start,
            end=end,
        )
    except review.ReviewError as e:
        if e.breaks is not None:
            _print_breaks(console, e.breaks)
        raise click.ClickException(str(e))
    except (MissingFXRateError, ValueError) as e:
        raise click.ClickException(str(e))

    _print_breaks(console, result.snapshot.breaks)
    for warning in result.warnings:
        console.print(f"[yellow]{warning}[/yellow]")
    output_file = f"client_review_{Path(ledger_path).stem}.html"
    write_report(
        backward_analytics_figures(
            result.values,
            result.flows,
            benchmark=result.benchmark,
            benchmark_name=result.benchmark_name,
            risk_free_rate=result.risk_free,
        ),
        output_file,
    )
    first, last = result.period
    console.print(
        f"Valued from {first.date()} to {last.date()}: "
        f"{len(result.values)} valued days, {len(result.dropped)} dropped."
    )
    console.print(f"Client review dashboard generated at {output_file}")


@cli.command("what-if")
@click.option(
    "--spec",
    "spec_path",
    default=str(review.DEMO_WHAT_IF),
    show_default=True,
    help="What-if YAML: weights, rule, slippage, commission, window (A1).",
)
@click.option(
    "--db-url",
    envvar="MARKET_CACHE_URL",
    default=None,
    help="Market-data cache URL (default: the workspace cache shared "
    "with fts, quant_data.db.cache_url)",
)
def what_if(spec_path, db_url):
    """Backtest target weights: rebalance on a schedule, pay slippage and
    commission, book dividends, and report like client-review (A1)."""

    from portfolio_analyser.visualization.plot_factory import (
        backward_analytics_figures,
        what_if_heading,
        write_report,
    )
    from pydantic import ValidationError
    from rich.console import Console

    console = Console()
    try:
        spec = review.load_what_if(spec_path)
    except (OSError, ValidationError, review.ReviewError) as e:
        raise click.ClickException(f"Bad what-if spec {spec_path}: {e}")
    heading = what_if_heading(spec.weights, spec.rule)
    console.print(f"[bold blue]{heading}[/bold blue]")
    try:
        result = review.prepare_what_if(spec, db_url)
    except (review.ReviewError, ValueError) as e:
        raise click.ClickException(str(e))

    for warning in result.warnings:
        console.print(f"[yellow]{warning}[/yellow]")
    sim = result.simulation
    first, last = result.period
    currency = spec.currency.value
    console.print(
        f"Simulated from {first.date()} to {last.date()}: "
        f"{len(sim.rebalance_days)} rebalances, "
        f"{sim.trades} trades, "
        f"{len(result.dropped)} unvalued days dropped."
    )
    console.print(
        f"Costs: commission {sim.commission_paid:,.2f} {currency}, "
        f"slippage {sim.slippage_cost:,.2f} {currency}."
    )
    output_file = f"what_if_{Path(spec_path).stem}.html"
    write_report(
        backward_analytics_figures(
            result.values,
            result.flows,
            benchmark=result.benchmark,
            benchmark_name=result.benchmark_name,
            risk_free_rate=result.risk_free,
        ),
        output_file,
        heading=heading,
    )
    console.print(f"What-if report generated at {output_file}")


def _print_breaks(console, breaks):
    """Quantity breaks stop the run (the use case raises); cash breaks are
    warnings (D7)."""
    for line in breaks.describe().splitlines():
        style = "bold red" if line.startswith("quantity") else "yellow"
        console.print(f"[{style}]{line}[/{style}]")
    if breaks.ok:
        suffix = " (cash breaks are warnings)" if breaks.cash else ""
        console.print(f"[green]Reconciliation: OK[/green]{suffix}")


if __name__ == "__main__":
    cli()

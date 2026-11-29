"""`what-if` (A1): target weights -> quant_core.rebalance -> ledger replay ->
the client-review figures, labelled as a hypothetical backtest."""

import pytest
from click.testing import CliRunner
from portfolio_analyser import review
from portfolio_analyser.main import cli
from pydantic import ValidationError
from quant_data.providers import YFinanceMarketDataProvider
from test_analyze import _stub_get_bars

SPEC = """\
currency: USD
initial_cash: 10000
start: 2024-01-01
end: 2024-06-30
weights: {AAA: 0.5, BBB: 0.3}
rule: {kind: calendar, every: month}
slippage: {kind: flat, fraction: 0.001}
commission: {kind: fraction_of_value, fraction: 0.001}
withholding: 0.0
benchmark: {symbol: SPY, currency: USD}
risk_free_rate: 0.04
"""
MARKET = {"AAA": 10.0, "BBB": 20.0, "SPY": 500.0}


@pytest.fixture
def stub_yahoo(monkeypatch):
    monkeypatch.setattr(YFinanceMarketDataProvider, "get_bars", _stub_get_bars(MARKET))
    monkeypatch.setattr(YFinanceMarketDataProvider, "rate_limit", None)
    monkeypatch.setattr(
        YFinanceMarketDataProvider, "get_corporate_actions", lambda self, s: []
    )


def _spec(tmp_path, text=SPEC):
    path = tmp_path / "mix.yaml"
    path.write_text(text)
    return path


def test_what_if_writes_a_labelled_report(stub_yahoo, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(
        cli,
        ["what-if", "--spec", str(_spec(tmp_path)), "--db-url", "sqlite://"],
        terminal_width=200,
    )

    assert result.exit_code == 0, result.output
    assert "Hypothetical backtest: AAA 50%, BBB 30%, cash 20%" in result.output
    assert "6 rebalances" in result.output  # Jan..Jun, first session of each
    html = (tmp_path / "what_if_mix.html").read_text(encoding="utf-8")
    assert "Hypothetical backtest" in html and "Risk KPIs" in html
    assert "SPY (total return, gross dividends)" in html


def test_the_only_flow_is_the_opening_deposit(stub_yahoo, tmp_path):
    result = review.prepare_what_if(review.load_what_if(_spec(tmp_path)), "sqlite://")

    flows = result.flows[result.flows != 0]
    assert flows.tolist() == [10_000.0]
    assert flows.index[0] == result.values.index[0]
    # Flat prices: the value only ever loses the costs that were booked.
    sim = result.simulation
    lost = 10_000 - result.values.iloc[-1]
    assert lost == pytest.approx(sim.commission_paid + sim.slippage_cost)


def test_the_demo_spec_loads():
    spec = review.load_what_if(review.DEMO_WHAT_IF)
    assert sum(spec.weights.values()) == pytest.approx(1.0)


def test_a_spec_with_an_unknown_field_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        review.load_what_if(_spec(tmp_path, SPEC + "leverage: 2\n"))


def test_a_non_usd_what_if_needs_a_risk_free_rate(tmp_path):
    spec = review.load_what_if(
        _spec(
            tmp_path,
            SPEC.replace("currency: USD\n", "currency: ARS\n").replace(
                "risk_free_rate: 0.04", "risk_free_rate: null"
            ),
        )
    )
    with pytest.raises(review.ReviewError, match="T-bill"):
        review.prepare_what_if(spec, "sqlite://")

"""Run the whole model over the recorded fixtures and render a markdown report.

This is the artifact the E2E suite produces. It is committed at
`__snapshots__/valuation_report.md` and diffed on every run, so any change in
behaviour anywhere between the JSON fixture and the fair value per share shows
up as a reviewable text diff rather than a green checkmark.

Deliberately not a pickle or a JSON blob: the point of the artifact is that a
human can read it and notice that Apple is suddenly worth $400.
"""

from __future__ import annotations

from typing import List, Optional

from dcf.assumptions import ASSUMPTIONS
from dcf.caveats import Caveat, CaveatKind
from dcf.data import CompanyData, DataFetchError, build_company_data
from dcf.money import currency_prefix
from dcf.market import fetch_risk_free_rate
from dcf.valuation import Valuation, run_valuation
from dcf.wacc import DEFAULT_EQUITY_RISK_PREMIUM

from tests.e2e import replay

# Pinned, not fetched: the recorded source's Treasury quote, run through the
# same parsing the app uses. It was the real rate on the day the fixtures were
# recorded.
E2E_RISK_FREE, _ = fetch_risk_free_rate(replay.RecordedSource())


class TickerResult:
    """One ticker's trip through the model, or the error that stopped it.

    The numbers all live on `valuation`, the same object the app renders; the
    report is a valuation with no overrides, so nothing is recomputed here.
    """

    def __init__(self, symbol: str):
        self.symbol = symbol
        self.recorded_at: Optional[str] = None
        self.error: Optional[str] = None
        self.company: Optional[CompanyData] = None
        self.valuation: Optional[Valuation] = None


def evaluate(symbol: str) -> TickerResult:
    row = TickerResult(symbol)
    tk = replay.load(symbol)
    row.recorded_at = tk.recorded_at

    try:
        company = build_company_data(symbol, tk)
    except DataFetchError as e:
        row.error = str(e)
        return row

    row.company = company
    row.valuation = run_valuation(company, E2E_RISK_FREE)
    return row


def evaluate_all() -> List[TickerResult]:
    return [evaluate(s) for s in replay.available()]


def _pct(x: Optional[float], digits: int = 1) -> str:
    return "—" if x is None else f"{x:.{digits}f}%"


def _money(x: Optional[float], currency: Optional[str] = None) -> str:
    return "—" if x is None else f"{currency_prefix(currency)}{x:,.2f}"


def _say(caveat: Caveat) -> str:
    """The report's wording for each caveat: one line, after the ticker."""
    kind = caveat.kind
    if kind is CaveatKind.QUOTE_FALLBACK:
        return (
            f": Yahoo's company info did not answer ({caveat.subject}), so "
            "shares, debt and cash come from the balance sheet and the price "
            "from the last close. Sector, beta and name are unavailable, so "
            "the wrong-sector check could not run."
        )
    if kind is CaveatKind.SHARES_FALLBACK:
        return (
            f": Yahoo's company info had no share count ({caveat.subject}), "
            "so shares come from the balance sheet. The price is still Yahoo's."
        )
    if kind is CaveatKind.WRONG_SECTOR:
        return (
            f" is in {caveat.subject}, where a free-cash-flow DCF "
            "is the wrong tool. The app flags it and values it anyway."
        )
    if kind is CaveatKind.DEFAULT_CLAMPED:
        return (
            f": the `{caveat.subject}` default was clamped to fit its "
            "slider range, so the model is not valuing the company its own "
            "history describes."
        )
    if kind is CaveatKind.NO_IMPLIED_GROWTH:
        return (
            ": the reverse DCF found no revenue growth rate "
            "in its search range that reproduces the market price, and "
            "returned nothing rather than guessing."
        )
    if kind is CaveatKind.DEBT_UNREPORTED:
        return (
            ": Yahoo did not report total debt for this ticker. Net debt "
            "counts it as zero, which overstates equity value if the company "
            "borrows."
        )
    if kind is CaveatKind.CASH_UNREPORTED:
        return (
            ": Yahoo did not report cash for this ticker. Net debt counts it "
            "as zero, which understates equity value if the company holds "
            "cash."
        )
    if kind is CaveatKind.NEGATIVE_MARGIN:
        return (
            ": historical operating margin is negative, so the valuation may come "
            "out not meaningful unless the margin assumption is adjusted."
        )
    if kind is CaveatKind.NEGATIVE_TERMINAL_FCF:
        return (
            ": free cash flow in the final projection year is negative, so "
            "the terminal value is negative and drives the answer."
        )
    if kind is CaveatKind.NEGATIVE_EQUITY:
        return (
            ": equity value is zero or negative, so the value per share and "
            "the gap to market are not meaningful."
        )
    if kind is CaveatKind.WACC_NOT_DERIVED:
        return f": WACC could not be derived, so the generic default is used. {caveat.subject}"
    if kind is CaveatKind.DEBT_COST_UNKNOWN:
        return (
            ": debt is reported but its cost is not, so the WACC is the cost "
            "of equity alone and understates the cost of capital."
        )
    if kind is CaveatKind.US_RATE_FOR_FOREIGN_CURRENCY:
        return (
            ": the default discount rate is built on the US 10-year Treasury, but this "
            f"company's figures are in {caveat.subject}. The WACC and the fair "
            "value are therefore only indicative."
        )
    raise ValueError(f"no wording for {kind}")


def render(rows: List[TickerResult]) -> str:
    out: List[str] = []
    out.append("# Valuation report")
    out.append("")
    out.append(
        "Generated by `pytest tests/e2e`. Every number below comes from replaying "
        "recorded Yahoo Finance responses through the full model — data layer, "
        "CAPM, and the DCF engine — with no slider touched."
    )
    out.append("")
    out.append(
        f"Risk-free rate pinned at {E2E_RISK_FREE * 100:.2f}%, equity risk premium "
        f"at {DEFAULT_EQUITY_RISK_PREMIUM * 100:.2f}%, terminal growth "
        f"{ASSUMPTIONS['terminal_growth'].fallback:.2f}%, "
        f"{ASSUMPTIONS['projection_years'].fallback}-year projection."
    )
    out.append("")
    out.append(
        "To change this file, re-record the fixtures "
        "(`python tests/e2e/record.py`) and regenerate "
        "(`E2E_UPDATE_SNAPSHOT=1 pytest tests/e2e`). Read the diff before "
        "committing it."
    )
    out.append("")

    priced = [r for r in rows if r.error is None]
    failed = [r for r in rows if r.error is not None]

    out.append("## Valued")
    out.append("")
    out.append(
        "| Ticker | Recorded | Beta | WACC | Hist. growth | Market | Model | Gap | TV share | Implied growth |"
    )
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(priced, key=lambda r: r.company.beta or 0):
        company = r.company
        v = r.valuation
        beta = "—" if company.beta is None else f"{company.beta:.2f}"
        wacc = _pct(v.inputs.wacc * 100, 2) + ("" if v.wacc is not None else " *(default)*")
        hist = _pct(
            None if company.historical_revenue_growth is None
            else company.historical_revenue_growth * 100
        )
        implied = (
            "**none found**"
            if v.implied is None or v.implied.rate is None
            else _pct(v.implied.rate * 100)
        )
        gap = None if v.upside is None else v.upside * 100
        tv_share = None if v.tv_share is None else v.tv_share * 100
        out.append(
            f"| {r.symbol} | {r.recorded_at} | {beta} | {wacc} | {hist} | "
            f"{_money(company.current_price, company.currency)} | "
            f"{'not meaningful' if v.verdict == 'not_meaningful' else _money(v.result.fair_value_per_share, company.currency)} | "
            f"{_pct(gap)} | {_pct(tv_share)} | {implied} |"
        )
    out.append("")

    notes: List[str] = []
    for r in sorted(priced, key=lambda r: r.symbol):
        for caveat in r.valuation.caveats:
            notes.append(f"- **{r.symbol}**{_say(caveat)}")

    if notes:
        out.append("## Notes")
        out.append("")
        out.extend(notes)
        out.append("")

    if failed:
        out.append("## Not valued")
        out.append("")
        for r in sorted(failed, key=lambda r: r.symbol):
            out.append(f"- **{r.symbol}**: {r.error}")
        out.append("")

    return "\n".join(out)

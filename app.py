"""DCF Calculator — Streamlit UI."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dcf.assumptions import ASSUMPTIONS, seed_inputs, seeded_wacc_pct
from dcf.data import (
    FALLBACK_RISK_FREE_RATE,
    CompanyData,
    DataFetchError,
    describe_failure,
)
from dcf.market import (
    fetch_company_data,
    fetch_risk_free_rate,
    forget_dead_quote,
    load_source,
    quote_is_known_dead,
    remember_dead_quote,
    source_spec,
)
from dcf.caveats import Caveat, CaveatKind
from dcf.money import currency_prefix
from dcf.valuation import run_valuation

st.set_page_config(
    page_title="DCF Calculator",
    page_icon="$",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----- styling -------------------------------------------------------------

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1400px;
    }
    #MainMenu, footer, header [data-testid="stToolbar"] {
        visibility: hidden;
    }
    h1 {
        font-size: 2rem !important;
        font-weight: 600 !important;
        letter-spacing: -0.02em;
    }
    h2, h3 {
        font-weight: 600 !important;
        letter-spacing: -0.01em;
    }
    [data-testid="stMetric"] {
        background: #15181c;
        padding: 1rem 1.25rem;
        border-radius: 10px;
        border: 1px solid #23262c;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.6rem !important;
        font-weight: 600 !important;
    }
    [data-testid="stMetricLabel"] {
        opacity: 0.65;
    }
    div[data-testid="stMetricDelta"] {
        font-size: 0.85rem !important;
    }
    .stPlotlyChart {
        background: transparent;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Shared Plotly layout for the dark theme
_PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#e6e8eb", family="sans-serif"),
    margin=dict(l=10, r=10, t=40, b=10),
    xaxis=dict(gridcolor="#23262c", zerolinecolor="#23262c"),
    yaxis=dict(gridcolor="#23262c", zerolinecolor="#23262c"),
)


# The market-data source is chosen once per run (live unless DCF_MARKET_SOURCE
# names another). Its spec is an argument so that a cached answer from one
# source is never served for another.
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_fetch(ticker: str, source: str) -> CompanyData:
    company = fetch_company_data(load_source(), ticker)
    if company.quote_fallback or company.shares_fallback:
        # A Yahoo blip must not be served to everyone for an hour. Streamlit
        # does not cache a raised exception, so hand the result out through one.
        raise _DegradedFetch(company)
    return company


class _DegradedFetch(Exception):
    """A usable but degraded company (no live quote or share count): shown to
    this user, never cached."""

    def __init__(self, company: CompanyData):
        super().__init__("degraded company data")
        self.company = company


def _fetch(ticker: str, source: str) -> CompanyData:
    try:
        return _cached_fetch(ticker, source)
    except _DegradedFetch as degraded:
        return degraded.company


class _QuoteNotLive(Exception):
    """The Treasury quote was dead or garbage, so there is nothing to cache."""


# Only a live rate is cached. Streamlit does not cache a raised exception, so a
# dead quote makes the next rerun retry instead of pinning the fallback for an
# hour.
@st.cache_data(ttl=3600, show_spinner=False)
def _cached_live_risk_free(source: str) -> float:
    rate, is_live = fetch_risk_free_rate(load_source())
    if not is_live:
        raise _QuoteNotLive
    return rate


def _risk_free(source: str) -> tuple[float, bool]:
    if quote_is_known_dead(source):
        return FALLBACK_RISK_FREE_RATE, False
    try:
        rate = _cached_live_risk_free(source)
    except _QuoteNotLive:
        remember_dead_quote(source)
        return FALLBACK_RISK_FREE_RATE, False
    forget_dead_quote(source)
    return rate, True


# Set once a company is loaded: "$" for USD or an unknown currency, else the
# code ("JPY "). Every money figure below goes through it.
_PREFIX = "$"


def _price(x: float) -> str:
    return f"{_PREFIX}{x:,.2f}"


def _format_money(x: float) -> str:
    if x is None:
        return "—"
    abs_x = abs(x)
    sign = "-" if x < 0 else ""
    if abs_x >= 1e12:
        return f"{sign}{_PREFIX}{abs_x / 1e12:.2f}T"
    if abs_x >= 1e9:
        return f"{sign}{_PREFIX}{abs_x / 1e9:.2f}B"
    if abs_x >= 1e6:
        return f"{sign}{_PREFIX}{abs_x / 1e6:.2f}M"
    return f"{sign}{_PREFIX}{abs_x:,.0f}"


def _format_pct(x):
    if x is None:
        return "—"
    return f"{x * 100:.1f}%"


# ----- sidebar: ticker -----------------------------------------------------

with st.sidebar:
    st.markdown("### Ticker")
    ticker_input = st.text_input(
        "Stock symbol",
        value="AAPL",
        max_chars=10,
        label_visibility="collapsed",
        placeholder="AAPL",
    ).strip().upper()
    load_clicked = st.button("Load financials", width="stretch", type="primary")


# ----- main ----------------------------------------------------------------

st.title("DCF Valuation")
st.caption("Two-stage discounted cash flow model · live financials from Yahoo Finance")

if "company" not in st.session_state:
    st.session_state.company = None

if load_clicked and ticker_input:
    try:
        with st.spinner(f"Fetching {ticker_input}..."):
            st.session_state.company = _fetch(ticker_input, source_spec())
    except DataFetchError as e:
        st.session_state.company = None
        st.error(str(e))
    except Exception as e:
        st.session_state.company = None
        st.error(f"Unexpected error fetching {ticker_input}: {describe_failure(e)}")

company: CompanyData | None = st.session_state.company

if company is None:
    st.info("Enter a ticker in the sidebar and click **Load financials** to begin.")
    st.stop()

# No symbol at all when the currency is unverified: a "$" would assert one.
_PREFIX = "" if company.currency_unverified else currency_prefix(company.currency)


# ----- sidebar: assumptions (only after a company is loaded) ----------------

with st.sidebar:
    st.markdown("---")
    st.markdown("### Assumptions")
    st.caption(
        f"Pre-filled with {company.ticker}'s 4-year historical averages where available. "
        "Drag any slider to test your own thesis."
    )

    # Defaults and bounds both come from dcf/assumptions.py, so this page and
    # the E2E valuation report start from the same inputs by construction.
    risk_free, rf_is_live = _risk_free(source_spec())
    seed = seed_inputs(company, risk_free, ASSUMPTIONS["erp"].fallback / 100)
    seeded = seed.inputs

    values: dict[str, float] = {}
    # Every slider restarts from its seed when a different company is loaded.
    new_company = st.session_state.get("seeded_for") != company.ticker
    st.session_state["seeded_for"] = company.ticker

    def _slider(key: str, default: float, seeded_from_data: bool = True) -> float:
        spec = ASSUMPTIONS[key]
        kwargs = {} if spec.format is None else {"format": spec.format}
        help_text = spec.help if seeded_from_data else spec.help_unseeded
        if help_text:
            kwargs["help"] = help_text
        # The slider keeps one widget identity (its key) and the seed is
        # written into session state, instead of being passed as a default
        # that changes under the widget -- Streamlit treats a changed default
        # as a new widget and drops the person's value.
        widget_key = f"slider_{key}"
        seeded_key = f"seeded_{key}"
        if (
            new_company
            or widget_key not in st.session_state
            or st.session_state[widget_key] == st.session_state.get(seeded_key)
        ):
            # A new company, or a slider the person has not moved off the
            # last seed: (re)start it from this seed. A moved slider is theirs.
            st.session_state[widget_key] = default
        st.session_state[seeded_key] = default
        values[key] = st.slider(
            spec.label, spec.lo, spec.hi, step=spec.step, key=widget_key, **kwargs
        )
        return values[key]

    def _seeded_default(spec) -> float:
        # A history-backed assumption opens on its clamped historical average;
        # everything else opens on its fallback.
        if spec.history:
            return getattr(seeded, spec.key) * 100
        return spec.fallback

    for spec in ASSUMPTIONS.values():
        if spec.group == "operating":
            _slider(spec.key, _seeded_default(spec))

    # Filled in once the valuation has found its caveats, below.
    clamped_notice = st.container()

    st.markdown("---")
    st.markdown("##### Discount rate & terminal value")

    for spec in ASSUMPTIONS.values():
        if spec.group != "discount":
            continue
        if spec.key == "wacc":
            # The derived figure seeds the slider rather than replacing it.
            # WACC is the most consequential input in the model, so the user
            # keeps the final say -- but the starting point is computed
            # instead of a round 9%. It depends on the premium chosen above.
            erp_seed = seed_inputs(company, risk_free, values["erp"] / 100)
            _slider(
                "wacc", seeded_wacc_pct(erp_seed.wacc), seeded_from_data=bool(erp_seed.wacc)
            )
            if erp_seed.wacc:
                st.caption(f"Derived: **{erp_seed.wacc.wacc * 100:.2f}%**")
            else:
                st.caption(f"Not derived — {erp_seed.wacc_reason}")
        else:
            _slider(spec.key, spec.fallback)

    revenue_growth = values["revenue_growth"]
    erp_pct = values["erp"]
    wacc = values["wacc"]
    terminal_growth = values["terminal_growth"]


# ----- the valuation ---------------------------------------------------------

try:
    valuation = run_valuation(company, risk_free, values)
except ValueError as e:
    st.error(f"Invalid assumptions: {e}")
    st.stop()

result = valuation.result
wacc_breakdown = valuation.wacc


# ----- caveats -----------------------------------------------------------------
# The valuation run finds them; this is the one place the page words them, and
# each is shown where the reader is looking at the thing it qualifies.


def _signed_pct(x: float) -> str:
    return f"{'−' if x < 0 else '+'}{abs(x) * 100:.0f}%"


def _say(caveat: Caveat) -> str:
    kind = caveat.kind
    if kind is CaveatKind.QUOTE_FALLBACK:
        return (
            f"Yahoo Finance's company-info request didn't answer "
            f"({caveat.subject}), so shares outstanding, total debt and cash "
            "come from the latest balance sheet and the current price is the "
            "last close in the price history. The name, sector and beta are "
            "unavailable: the check for sectors where a DCF is the wrong tool "
            "could not run."
        )
    if kind is CaveatKind.SHARES_FALLBACK:
        return (
            f"Yahoo Finance's company info had a quote but no share count "
            f"({caveat.subject}), so shares outstanding come from the latest "
            "balance sheet. The price is still Yahoo's."
        )
    if kind is CaveatKind.CURRENCY_UNVERIFIED:
        return (
            "Currency unverified: Yahoo's company info is the only place that "
            "says which currency the financial statements are in, and it did "
            "not answer. If this company reports in a different currency than "
            "its price is quoted in (an ADR such as TSM), every figure below "
            "is wrong by the exchange rate. Amounts are shown without a "
            "currency symbol for that reason. Check the filings before "
            "trusting the value."
        )
    if kind is CaveatKind.WRONG_SECTOR:
        return (
            f"DCF is unreliable for {caveat.subject.lower()} companies. "
            "Banks should be valued using equity DCF or P/B; "
            "REITs using FFO or NAV."
        )
    if kind is CaveatKind.DEBT_UNREPORTED:
        return (
            "Yahoo did not report total debt for this ticker. Net debt below "
            "counts it as zero, which overstates equity value if the company "
            "borrows."
        )
    if kind is CaveatKind.CASH_UNREPORTED:
        return (
            "Yahoo did not report cash for this ticker. Net debt below counts "
            "it as zero, which understates equity value if the company holds "
            "cash."
        )
    if kind is CaveatKind.NEGATIVE_MARGIN:
        return (
            "Historical operating margin is negative. "
            "Unless you adjust the margin assumption, the valuation may come out not meaningful."
        )
    if kind is CaveatKind.NEGATIVE_TERMINAL_FCF:
        return (
            "Free cash flow in the final projection year is negative, so the "
            "terminal value is negative and drags the whole valuation down. "
            "Check margin, capex and D&A."
        )
    if kind is CaveatKind.NEGATIVE_EQUITY:
        return (
            "Equity value is zero or negative under these assumptions, so a "
            "value per share and an upside against the price are not "
            "meaningful. Check margin, capex, D&A and net debt."
        )
    if kind is CaveatKind.WACC_NOT_DERIVED:
        return (
            f"WACC could not be derived for {company.ticker} — {caveat.subject} "
            f"The model is using the **{wacc:.2f}%** set in the sidebar."
        )
    if kind is CaveatKind.DEBT_COST_UNKNOWN:
        return (
            f"{company.ticker} carries {_format_money(company.total_debt)} of debt, but "
            "no interest expense was reported, so its cost could not be established. "
            "The figure above is the cost of equity only, which understates WACC for "
            "a leveraged company."
        )
    if kind is CaveatKind.NO_IMPLIED_GROWTH:
        low, high = valuation.implied.search_range
        return (
            f"No revenue growth rate between {_signed_pct(low)} and "
            f"{_signed_pct(high)} reproduces the current "
            "price under the other assumptions. Try adjusting margin, WACC, or "
            "terminal growth."
        )
    if kind is CaveatKind.DEFAULT_CLAMPED:
        raise ValueError("clamped defaults are worded together, see _say_clamped")
    raise ValueError(f"no wording for {kind}")


def _say_clamped(caveats) -> str:
    keys = {c.subject for c in caveats}
    names = ", ".join(spec.label for key, spec in ASSUMPTIONS.items() if key in keys)
    return (
        f"{company.ticker}'s historical average for {names} falls outside the "
        "slider's range, so the default was clamped to the nearest bound. "
        "The model is not using the figure the history actually shows."
    )


clamped = valuation.caveats_of(CaveatKind.DEFAULT_CLAMPED)
if clamped:
    with clamped_notice:
        st.info(_say_clamped(clamped))


# ----- company header ------------------------------------------------------

header_left, header_right = st.columns([3, 1])
with header_left:
    if company.name == company.ticker:
        st.subheader(company.ticker)
    else:
        st.subheader(f"{company.ticker} · {company.name}")
    if company.sector or company.industry:
        st.caption(f"{company.sector} · {company.industry}")
with header_right:
    if company.current_price:
        st.metric("Current price", _price(company.current_price))

for kind in (
    CaveatKind.QUOTE_FALLBACK,
    CaveatKind.SHARES_FALLBACK,
    CaveatKind.CURRENCY_UNVERIFIED,
    CaveatKind.DEBT_UNREPORTED,
    CaveatKind.CASH_UNREPORTED,
    CaveatKind.WRONG_SECTOR,
    CaveatKind.NEGATIVE_MARGIN,
    CaveatKind.NEGATIVE_TERMINAL_FCF,
    CaveatKind.NEGATIVE_EQUITY,
):
    for caveat in valuation.caveats_of(kind):
        st.warning(_say(caveat))


# ----- valuation summary ---------------------------------------------------

st.markdown("### Valuation")

fair_value = result.fair_value_per_share
current = company.current_price or 0.0
upside = valuation.upside

if valuation.verdict == "undervalued":
    verdict = f"▲ {upside * 100:.1f}% undervalued"
elif valuation.verdict == "overvalued":
    verdict = f"▼ {abs(upside) * 100:.1f}% overvalued"
elif valuation.verdict == "fair":
    verdict = f"≈ Fairly valued ({upside * 100:+.1f}%)"
elif valuation.verdict == "not_meaningful":
    verdict = None
else:
    verdict = "Current price unavailable"

v1, v2, v3 = st.columns(3)
if valuation.verdict == "not_meaningful":
    v1.metric("Fair value / share", "Not meaningful")
else:
    v1.metric(
        "Fair value / share", _price(fair_value), verdict if current > 0 else None
    )
v2.metric("Current price", _price(current) if current > 0 else "—")
v3.metric(
    "Implied upside",
    f"{upside * 100:+.1f}%" if upside is not None else "—",
)
st.caption(
    "A model's output from public data and your assumptions, not investment "
    "advice or a price target."
)

e1, e2, e3 = st.columns(3)
e1.metric("Enterprise value", _format_money(result.enterprise_value))
e2.metric("Equity value", _format_money(result.equity_value))
e3.metric("Net debt", _format_money(company.net_debt))


# ----- cost of capital -----------------------------------------------------

st.markdown("### Cost of capital")

if wacc_breakdown is None:
    st.info(_say(valuation.caveats_of(CaveatKind.WACC_NOT_DERIVED)[0]))
else:
    b = wacc_breakdown
    st.caption(
        "Built from CAPM rather than assumed. WACC discounts every projected "
        "cash flow and sets the terminal value denominator, so it moves the "
        "answer more than any other input — it is worth seeing where it comes from."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Cost of equity",
        f"{b.cost_of_equity * 100:.2f}%",
        f"{risk_free * 100:.2f}% risk-free + {company.beta:.2f}β × {erp_pct:.2f}%",
        delta_color="off",
    )
    if b.cost_of_debt_after_tax is not None:
        c2.metric(
            "Cost of debt (after tax)",
            f"{b.cost_of_debt_after_tax * 100:.2f}%",
            f"{b.cost_of_debt_pretax * 100:.2f}% pre-tax",
            delta_color="off",
        )
    else:
        c2.metric("Cost of debt (after tax)", "—")
    c3.metric(
        "Weights",
        f"{b.weight_equity * 100:.1f}% / {b.weight_debt * 100:.1f}%",
        "equity / debt",
        delta_color="off",
    )

    used_note = (
        "matches the slider"
        if abs(wacc - b.wacc * 100) < 0.01
        else f"you have overridden it to {wacc:.2f}%"
    )
    st.caption(
        f"Weighted average: **{b.wacc * 100:.2f}%** — {used_note}. "
        f"Risk-free rate is the 10-year Treasury"
        + (
            f" at {risk_free * 100:.2f}%."
            if rf_is_live
            else f", which could not be fetched, so a {risk_free * 100:.2f}% fallback is in use."
        )
    )

    for caveat in valuation.caveats_of(CaveatKind.DEBT_COST_UNKNOWN):
        st.warning(_say(caveat))

    with st.expander("Why this is an estimate"):
        st.markdown(
            """
**Cost of debt is backward-looking.** It divides reported interest expense by
total debt, which gives the average rate the company is *already* paying, not
the marginal rate it would pay to borrow today. Those diverge once rates move.
The marginal rate is the theoretically correct input and is not disclosed.

**The equity risk premium is not observable.** It is an assumption about future
returns. The slider exists because your view is as legitimate as the default.

**Beta is backward-looking too.** It is regressed on historical returns, so it
describes how the stock *has* moved, not how it will.

None of this makes a derived WACC worse than a guessed one — it makes the
guess visible.
            """
        )


# ----- year-by-year projection table ---------------------------------------

st.markdown("### Free cash flow projection")

table = pd.DataFrame(
    {
        "Year": [f"Year {p.year}" for p in result.projections],
        "Revenue": [_format_money(p.revenue) for p in result.projections],
        "EBIT": [_format_money(p.ebit) for p in result.projections],
        "NOPAT": [_format_money(p.nopat) for p in result.projections],
        "+ D&A": [_format_money(p.da) for p in result.projections],
        "− Capex": [_format_money(-p.capex) for p in result.projections],
        "− ΔWC": [_format_money(-p.delta_wc) for p in result.projections],
        "FCF": [_format_money(p.fcf) for p in result.projections],
        "Discount factor": [p.discount_factor for p in result.projections],
        "PV(FCF)": [_format_money(p.pv_fcf) for p in result.projections],
    }
)

st.dataframe(
    table,
    hide_index=True,
    width="stretch",
    column_config={
        "Discount factor": st.column_config.NumberColumn(format="%.4f"),
    },
)

s1, s2, s3 = st.columns(3)
s1.metric("Sum of PV(FCF)", _format_money(result.sum_pv_fcf))
s2.metric("Terminal value", _format_money(result.terminal_value))
s3.metric("PV of terminal value", _format_money(result.pv_terminal_value))

tv_share_text = (
    ""
    if valuation.tv_share is None
    else f"Terminal value contributes {valuation.tv_share * 100:.0f}% of enterprise "
    "value — the higher this share, the more your valuation depends on "
    "assumptions about the distant future."
)
st.caption(
    f"Terminal value computed via Gordon Growth: "
    f"FCF × (1 + g) / (WACC − g), with g = {terminal_growth:.2f}% and WACC = {wacc:.2f}%. "
    + tv_share_text
)


# ----- FCF chart -----------------------------------------------------------

st.markdown("### Cash flow visualization")

years = [f"Year {p.year}" for p in result.projections]
fcfs = [p.fcf for p in result.projections]
pv_fcfs = [p.pv_fcf for p in result.projections]

fcf_fig = go.Figure()
fcf_fig.add_bar(
    x=years,
    y=fcfs,
    name="Undiscounted FCF",
    marker_color="#1f3a5f",
    hovertemplate="%{x}<br>FCF: " + _PREFIX + "%{y:,.0f}<extra></extra>",
)
fcf_fig.add_bar(
    x=years,
    y=pv_fcfs,
    name="Present value",
    marker_color="#3b82f6",
    hovertemplate="%{x}<br>PV: " + _PREFIX + "%{y:,.0f}<extra></extra>",
)
fcf_fig.update_layout(
    barmode="overlay",
    bargap=0.25,
    title=dict(text="Free cash flow vs. present value", font=dict(size=14)),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=320,
    **_PLOT_LAYOUT,
)
fcf_fig.update_traces(opacity=0.95)
st.plotly_chart(fcf_fig, width="stretch")


# ----- reverse DCF ---------------------------------------------------------

if valuation.implied is not None:
    st.markdown("### Reverse DCF")
    st.caption(
        "Instead of asking *what is this stock worth?*, ask *what growth rate "
        "would the market need to see to justify the current price?* All other "
        "assumptions above are held fixed."
    )

    implied = valuation.implied.rate

    r1, r2, r3 = st.columns(3)
    r1.metric("Current price", _price(company.current_price))
    if implied is None:
        r2.metric("Implied revenue growth", "—")
        r3.metric("Your assumption", f"{revenue_growth:.1f}%")
        st.caption(_say(valuation.caveats_of(CaveatKind.NO_IMPLIED_GROWTH)[0]))
    else:
        implied_pct = implied * 100
        delta = implied_pct - revenue_growth
        r2.metric(
            "Implied revenue growth",
            f"{implied_pct:.1f}%",
            f"{delta:+.1f} pp vs. your assumption",
            delta_color="off",
        )
        hist = company.historical_revenue_growth
        if hist is not None:
            r3.metric("Historical (4-yr avg)", f"{hist * 100:.1f}%")
        else:
            r3.metric("Your assumption", f"{revenue_growth:.1f}%")

        gap = valuation.implied.gap_vs_history
        if valuation.implied.reading == "optimistic":
            interp = (
                f"The market is pricing in growth **{gap * 100:.1f} pp above** the "
                "4-year historical average — an optimistic take that assumes "
                "the business accelerates."
            )
        elif valuation.implied.reading == "pessimistic":
            interp = (
                f"The market is pricing in growth **{abs(gap) * 100:.1f} pp below** "
                "the 4-year historical average — a pessimistic take that "
                "assumes the business decelerates."
            )
        elif valuation.implied.reading == "in_line":
            interp = (
                "The market's implied growth is roughly in line with the "
                "4-year historical average."
            )
        else:
            interp = None
        if interp:
            st.caption(interp)


# ----- sensitivity heatmap -------------------------------------------------

st.markdown("### Sensitivity analysis")
st.caption(
    "Fair value per share across a grid of WACC and terminal growth assumptions. "
    "If small moves change the answer drastically, your valuation is fragile."
)

wacc_grid = valuation.sensitivity.wacc
g_grid = valuation.sensitivity.terminal_growth

heatmap_z = np.array(valuation.sensitivity.fair_value)
text = np.where(
    np.isnan(heatmap_z),
    "—",
    np.vectorize(lambda v: f"{_PREFIX}{v:,.0f}" if not np.isnan(v) else "—")(heatmap_z),
)

heatmap = go.Figure(
    data=go.Heatmap(
        z=heatmap_z,
        x=[f"{g * 100:.1f}%" for g in g_grid],
        y=[f"{w * 100:.2f}%" for w in wacc_grid],
        text=text,
        texttemplate="%{text}",
        textfont=dict(size=11),
        colorscale="Blues",
        showscale=False,
        hovertemplate="WACC %{y} · g %{x}<br>Fair value: %{text}<extra></extra>",
    )
)
heatmap.update_layout(
    title=dict(text="Fair value per share (WACC × terminal growth)", font=dict(size=14)),
    xaxis=dict(title="Terminal growth", side="top"),
    yaxis=dict(title="WACC", autorange="reversed"),
    height=380,
    **{k: v for k, v in _PLOT_LAYOUT.items() if k not in ("xaxis", "yaxis")},
)
st.plotly_chart(heatmap, width="stretch")


# ----- methodology expander ------------------------------------------------

with st.expander("Methodology"):
    st.markdown(
        """
**Two-stage discounted cash flow.** Free cash flow to the firm (FCFF) is
projected explicitly for the next *N* years using assumptions on the left.
Beyond year *N*, a Gordon Growth terminal value captures all remaining cash
flows in perpetuity. Everything is discounted to today at the weighted
average cost of capital.

```
FCFF_t  = NOPAT_t + D&A_t − Capex_t − ΔWC_t
NOPAT_t = Revenue_t × operating margin × (1 − tax rate)
EV      = Σ FCFF_t / (1 + WACC)^t  +  TV / (1 + WACC)^N
TV      = FCFF_{N+1} / (WACC − g_terminal)
Equity  = EV − net debt
Price   = Equity / shares outstanding
```

**Limitations.** DCFs are unreliable for banks (no meaningful FCF — those
are flagged at load), REITs (use FFO/NAV instead), and very early-stage
companies (no historical signal). Even where the model applies, terminal
value typically dominates enterprise value, so the answer is sensitive to
small changes in WACC and terminal growth — see the sensitivity grid above.
        """
    )

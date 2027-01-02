# Goals

A Streamlit app that values a company from its real financials and works backwards from the market price to the growth that would justify it, so the gap between the two is visible. [from repo: README.md]

## Success looks like
- Typing a ticker and pressing Load gives a fair value per share, and the reverse solve shows the implied growth against historical growth. [from repo: README.md]
- The valuation engine matches a hand-computed textbook answer (`test_textbook_case_matches_hand_computed_answer`). [from repo: AGENTS.md]
- Every failure path (bad ticker, bank-shaped company, non-USD, Yahoo refusing data, dead Treasury quote) ends in a message a person can act on, not a crash or a guessed number. [from repo: AGENTS.md journeys]
- Tests never touch the network; the daily live Yahoo check stays green against a datacenter IP. [from repo: AGENTS.md]
- `LIMITATIONS.md` numbers match what the app produces; any change that moves one updates it in the same PR. [from repo]
- The live app at dcf-calculator-issac.streamlit.app loads after every merge to main. [inferred from the 2026-11-10 ImportError note]

## Subsystems
- Engine (`dcf/engine.py`, `dcf/valuation.py`, `dcf/wacc.py`): `tests/test_engine.py`, `tests/test_wacc.py` via `pytest`.
- Data and market (`dcf/data.py`, `dcf/market.py`): `tests/test_data.py`, the offline guard (`tests/test_offline_guard.py`), and `pytest -m live` daily in `.github/workflows/live.yml`.
- UI seeding (`dcf/assumptions.py`, `app.py`): `tests/test_app.py` (Streamlit AppTest).
- End to end journeys: `tests/e2e/test_journeys.py` and the reviewable snapshot `tests/e2e/__snapshots__/valuation_report.md`.
- CI: `.github/workflows/tests.yml` runs `pytest -v` on Python 3.11, 3.12 and 3.13.

## Not goals
- No unit tests written after the code; E2E first. [from repo: AGENTS.md]
- Not a model for banks or other companies the DCF shape does not fit (flagged, not valued). [from repo: LIMITATIONS.md]

## Decisions (Issac, 2026-12-31)

- Purpose: a portfolio piece, not a product for real users. Clarity of the valuation gap matters more than fair-value accuracy.
- A failing daily live check should page you, not just turn a GitHub run red.

## Still open

- Target share of tickers that value without a caveat: none set.

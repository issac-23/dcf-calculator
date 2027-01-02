# AGENTS.md rules: which could be a check

Audited AGENTS.md (no CLAUDE.md here). Nothing was implemented. No git hooks are installed in this repo; CI is `.github/workflows/tests.yml` (pytest only) and `live.yml`.

| Rule | Enforceable by | Exists already? | Suggested check |
|---|---|---|---|
| Tests never touch the network | autouse fixture | Yes: `tests/offline_guard.py`, `tests/test_offline_guard.py` | none |
| Live tests carry `@pytest.mark.live` and are skipped by default | pytest.ini | Yes: `addopts = -m "not live"` | none |
| E2E snapshot regenerated and diffed against the committed copy | test | Yes: `test_the_valuation_report_matches_the_committed_snapshot` | none |
| Engine checked against a hand-computed textbook case | test | Yes: `tests/test_engine.py` | none |
| `dcf/` has no Streamlit and no I/O beyond `data.py` | import test or lint | No: `dcf/market.py` imports pandas/os, `valuation.py` numpy; nothing guards Streamlit/requests | test that parses `dcf/*.py` imports and rejects `streamlit` (and network libs outside `data.py`/`market.py`) |
| Missing data is `None`, never `0.0` | grep/AST test | No, and already bent: `dcf/data.py` `default=0.0` for total cash and `or 0.0` for debt (documented, with a DEBT_UNREPORTED caveat) | AST test that lists allowed `0.0` fallbacks so new ones fail |
| UI-input logic lives in `dcf/assumptions.py`, not `app.py` | review only; weak grep | No | none practical |
| Update LIMITATIONS.md when a quoted number changes | test | No | test that its fixture-backed rows (JNJ, AAPL, TSLA) equal the snapshot values |
| "Eight journeys" count in prose | test | No, and stale: `test_journeys.py` now has 9 journeys plus the snapshot test | test that counts journeys against the number in AGENTS.md, or drop the number |
| Reboot Streamlit Cloud after new `dcf` imports | cannot (manual) | n/a | none |
| Never write unit tests after the code; list failure modes first | none (process) | n/a | keep as prose |
| Prefer E2E; adding a ninth journey is a decision | none (process) | n/a | keep as prose |

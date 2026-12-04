"""Phase 10 — full system integration.

Wires every phase into one deterministic pipeline and exposes reusable
evaluation helpers. This package is the single integration point used by
the Streamlit frontend (app.py), the CLI scripts and the test suite, so
all callers share identical behaviour.
"""

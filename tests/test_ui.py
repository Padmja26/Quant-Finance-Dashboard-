"""Headless UI interaction tests (Streamlit AppTest)."""
from pathlib import Path
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def run(page, setup=None):
    at = AppTest.from_file(APP, default_timeout=180)
    at.session_state["nav"] = page
    at.run()
    if setup:
        setup(at); at.run()
    return at


def ok(at):
    assert not at.exception, [str(e.value)[:300] for e in at.exception]


def test_demo_banner_persistent():
    at = run("Overview")
    ok(at)
    assert any("DEMO DATA" in m.value for m in at.markdown)


def test_weekly_and_short_lookback():
    def s(at):
        at.session_state["settings"]["freq"] = "Weekly"; at.session_state["settings"]["lookback"] = "3Y (756d)"
    for p in ["Overview", "Risk Analytics", "Portfolio Optimization", "Monte Carlo Simulation", "Investment Insights"]:
        ok(run(p, s))


def test_var_confidence_change():
    def s(at): at.session_state["settings"]["var_conf"] = 0.99; at.session_state["settings"]["var_method"] = "cornish-fisher"
    ok(run("Risk Analytics", s))


def test_black_litterman_views_and_long_short():
    def s(at):
        at.session_state["views"] = [dict(kind="relative", q=0.05, confidence=0.6, asset_a="AURM", asset_b="BNKA", sector=None),
                                     dict(kind="sector_vs_bench", q=-0.04, confidence=0.5, asset_a=None, asset_b=None, sector="Financials"),
                                     dict(kind="absolute", q=0.12, confidence=0.4, asset_a="PHRM", asset_b=None, sector=None)]
    at = run("Portfolio Optimization", s); ok(at)
    at.selectbox(key="op_mode").select("Long/short").run(); ok(at)
    at.selectbox(key="op_src").select("Black–Litterman posterior").run(); ok(at)


def test_infeasible_constraints_handled():
    at = run("Portfolio Optimization")
    at.number_input(key="op_max").set_value(5.0).run(); ok(at)
    assert any("Infeasible" in e.value for e in at.error)


def test_empty_portfolio_does_not_crash():
    def s(at):
        from quantlib import data as dt
        at.session_state["holdings"] = dt.empty_holdings(); at.session_state["prices"] = pd.DataFrame(); at.session_state["source"] = "MANUAL"
    ok(run("Overview", s))


def test_holding_without_price_history():
    def s(at):
        h = at.session_state["holdings"].copy()
        h.loc[len(h)] = dict(ticker="NEWCO", name="NewCo", sector="IT", asset_class="Equity", quantity=100.0, avg_price=50.0,
                             purchase_date="", avg_daily_volume=float("nan"), price_override=55.0)
        at.session_state["holdings"] = h
    at = run("Overview", s); ok(at)
    assert any("NEWCO" in w.value for w in at.warning)


def test_stress_custom_and_replay_lists():
    at = run("Stress Testing")
    ok(at)
    at.radio(key="sx_cat").set_value("Historical-stylized").run(); ok(at)


def test_kelly_fraction_options():
    at = run("Position Sizing — Kelly")
    at.radio(key="k_fr").set_value("Full (1×)").run(); ok(at)
    at.toggle(key="k_joint").set_value(True).run(); ok(at)

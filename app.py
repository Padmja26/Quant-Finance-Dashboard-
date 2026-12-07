"""Quantitative Portfolio Risk & Management Dashboard — Streamlit entry point.

Run:  streamlit run app.py
"""
import streamlit as st

st.set_page_config(page_title="Portfolio Risk Terminal", page_icon="◼", layout="wide",
                   initial_sidebar_state="expanded")

from quantlib import data as dt  # noqa: E402
from ui import theme, state  # noqa: E402
from ui.views import (overview, holdings, risk_view, garch_view, regimes_view, optimization_view,  # noqa: E402
                      kelly_view, stress_view, montecarlo_view, insights_view, data_view)

theme.inject()
state.init()

PAGES = {
    "Overview": overview, "Portfolio Holdings": holdings, "Risk Analytics": risk_view,
    "Volatility & GARCH": garch_view, "Market Regimes": regimes_view, "Portfolio Optimization": optimization_view,
    "Position Sizing — Kelly": kelly_view, "Stress Testing": stress_view,
    "Monte Carlo Simulation": montecarlo_view, "Investment Insights": insights_view,
    "Data & Settings": data_view,
}

with st.sidebar:
    st.markdown("### ◼ PORTFOLIO RISK TERMINAL")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="nav")
    st.divider()
    st.segmented_control("Detail level", ["Basic", "Quant"], key="view_mode",
                         help="Basic: plain-language explanations and key numbers. Quant: formulas, parameters, "
                              "diagnostics and methodology expanded by default.")
    if st.session_state.get("view_mode") is None:
        st.session_state.view_mode = "Basic"
    with st.expander("Global assumptions", expanded=False):
        prices = st.session_state.prices
        cols = list(prices.columns) if len(prices.columns) else ["BENCH"]
        state.sel("Benchmark", "benchmark", cols, "sb", help="Series in the price file used as the benchmark.")
        state.numin("Risk-free rate (% p.a.)", "rf", "sb", scale=100.0, min_value=0.0, max_value=25.0, step=0.25,
                    format="%.2f")
        state.sel("Return frequency", "freq", ["Daily", "Weekly", "Monthly"], "sb")
        state.sel("Lookback", "lookback", list(state.LOOKBACKS), "sb")
        state.numin("Cash balance", "cash", "sb", min_value=0.0, step=10000.0, format="%.0f")
    st.caption("Analytics are historical and PRO-FORMA (today's weights applied to history). "
               "Not investment advice.")

# ---- persistent data-provenance banners
ss = st.session_state
if ss.source == "DEMO":
    st.markdown("<div class='demo-banner'>DEMO DATA — synthetic fictional companies and simulated prices. "
                "Not real market information. Replace via Data &amp; Settings.</div>", unsafe_allow_html=True)
if len(ss.prices):
    stale, last, age = dt.staleness(ss.prices)
    msg = f"Source: {state.source_label()} · prices through {last.date()}"
    if stale:
        msg += f" · ⚠ STALE: {age} business days old"
    st.markdown(f"<div class='src-banner'>{msg}</div>", unsafe_allow_html=True)

if ss.holdings.empty or ss.prices.empty:
    st.warning("No portfolio loaded. Go to Data & Settings to upload holdings and prices, or reload the demo data.")
    data_view.render(None)
else:
    ctx = state.get_ctx()
    PAGES[page].render(ctx)

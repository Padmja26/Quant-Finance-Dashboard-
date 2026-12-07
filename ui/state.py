"""Session state, settings widgets and cached service wrappers."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

from quantlib import data as dt, garch as gm, regimes as rg
from quantlib.portfolio import Settings, build_context
from quantlib.insights import DEFAULT_LIMITS
from quantlib.stress import DEFAULT_SENS

ROOT = Path(__file__).resolve().parents[1]
LOOKBACKS = {"3M (63d)": 63, "6M (126d)": 126, "1Y (252d)": 252, "2Y (504d)": 504, "3Y (756d)": 756, "All": None}

DEFAULT_SETTINGS = dict(benchmark="BENCH", rf=0.06, freq="Daily", lookback="2Y (504d)", var_conf=0.95,
                        var_method="historical", cash=500_000.0, currency="₹")


def load_demo():
    h, _ = dt.parse_holdings(ROOT / "data" / "sample_holdings.csv")
    p, _ = dt.parse_prices(ROOT / "data" / "sample_prices.csv")
    st.session_state.holdings = h
    st.session_state.prices = p
    st.session_state.source = "DEMO"
    st.session_state.source_detail = "Synthetic sample dataset (data/sample_*.csv) — fictional companies and simulated prices"
    st.session_state.settings = dict(DEFAULT_SETTINGS)
    st.session_state.reports = []


def init():
    if "holdings" not in st.session_state:
        load_demo()
    ss = st.session_state
    ss.setdefault("view_mode", "Basic")
    ss.setdefault("limits", dict(DEFAULT_LIMITS))
    ss.setdefault("sens", DEFAULT_SENS.copy())
    ss.setdefault("views", [])           # Black-Litterman views
    ss.setdefault("custom_scenarios", [])
    ss.setdefault("reports", [])


def settings_obj() -> Settings:
    s = st.session_state.settings
    p = st.session_state.prices
    bench = s["benchmark"] if s["benchmark"] in p.columns else (
        "BENCH" if "BENCH" in p.columns else s["benchmark"])
    return Settings(benchmark=bench, rf=float(s["rf"]), freq=s["freq"], lookback=LOOKBACKS[s["lookback"]],
                    var_conf=float(s["var_conf"]), var_method=s["var_method"], cash=float(s["cash"]),
                    currency=s["currency"])


# ---- widgets bound to settings (safe to render on multiple pages with different key prefixes)
def _sync(key, value):
    st.session_state[key] = value


def sel(label, field, options, prefix, fmt=None, help=None, horizontal=False):
    key = f"{prefix}_{field}"
    cur = st.session_state.settings[field]
    if cur not in options:
        cur = options[0]
    _sync(key, cur)
    def cb():
        st.session_state.settings[field] = st.session_state[key]
    return st.selectbox(label, options, key=key, on_change=cb, format_func=fmt or str, help=help)


def numin(label, field, prefix, scale=1.0, **kw):
    """Number input storing value/scale in settings (e.g. percentage shown, decimal stored)."""
    key = f"{prefix}_{field}"
    _sync(key, float(st.session_state.settings[field]) * scale)
    def cb():
        st.session_state.settings[field] = st.session_state[key] / scale
    return st.number_input(label, key=key, on_change=cb, **kw)


# ---- cached heavy computations
@st.cache_data(show_spinner=False, max_entries=8)
def ctx_cached(holdings: pd.DataFrame, prices: pd.DataFrame, s: Settings):
    return build_context(holdings, prices, s)


def get_ctx():
    return ctx_cached(st.session_state.holdings, st.session_state.prices, settings_obj())


@st.cache_data(show_spinner="Fitting GARCH(1,1)…", max_entries=32)
def garch_cached(r: pd.Series, dist: str, horizon: int):
    return gm.fit_garch(r, dist, horizon=horizon)


@st.cache_data(show_spinner="Estimating GARCH forecasts…", max_entries=8)
def garch_table_cached(rets: pd.DataFrame, horizon: int):
    return gm.forecast_vol_table(rets, horizon)


@st.cache_data(show_spinner="Fitting Markov regime-switching model…", max_entries=16)
def regime_cached(r: pd.Series, k: int, switching_mean: bool, ppy: int, rf: float):
    return rg.fit_regimes(r, k, switching_mean, ppy, rf)


def source_label() -> str:
    return {"DEMO": "DEMO DATA (synthetic)", "UPLOADED": "UPLOADED (manual CSV)",
            "MANUAL": "MANUAL ENTRY"}.get(st.session_state.source, st.session_state.source)

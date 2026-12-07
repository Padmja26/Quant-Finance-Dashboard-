"""Module 11 — Data & Settings."""
import pandas as pd
import streamlit as st

from quantlib import data as dt
from quantlib.insights import DEFAULT_LIMITS
from .. import theme as T, state

LIMIT_LABELS = {"max_position": "Max single position (weight)", "max_sector": "Max sector weight", "max_var": "Max VaR (1 period)",
                "max_dd_alert": "Drawdown alert level", "beta_lo": "Beta lower bound", "beta_hi": "Beta upper bound",
                "top3_risk": "Top-3 risk-share alert", "avg_corr": "Avg correlation alert", "liq_days": "Max days to liquidate",
                "vol_target": "Volatility target (ann.)"}


def render(ctx):
    st.title("Data & Settings")
    ss = st.session_state
    st.markdown(f"**Current dataset:** {state.source_label()} — {ss.get('source_detail', '')}")
    if ss.source == "DEMO":
        st.error("Synthetic demo data is loaded. Upload your own holdings and prices below to replace it. Synthetic and real data are never mixed silently.")
    t = st.tabs(["Upload / replace", "Manual entry", "Data quality", "Risk limits", "Reset & templates"])
    with t[0]:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### Holdings CSV")
            up = c1.file_uploader("ticker, quantity, avg_price (+ optional name, sector, asset_class, purchase_date, avg_daily_volume, price_override)", type="csv", key="d_h")
            if up and st.button("Load holdings", type="primary", key="d_hb"):
                new, rep = dt.parse_holdings(up)
                for e in rep.errors: st.error(e)
                for w in rep.warnings: st.warning(w)
                if rep.ok:
                    ss.holdings = new; ss.source = "UPLOADED"; ss.source_detail = f"Holdings: {up.name}"; ss.reports = rep.warnings; st.rerun()
        with c2:
            st.markdown("#### Price history CSV")
            up2 = c2.file_uploader("Wide (Date, TICKER1, …, BENCHMARK) or long (date, ticker, close)", type="csv", key="d_p")
            o = st.columns(3)
            ff = o[0].number_input("Max forward-fill (days)", 0, 20, 5, key="d_ff", help="Longer gaps stay missing — never silently filled.")
            adj = o[1].checkbox("Auto-adjust suspected splits", False, key="d_adj")
            mode = o[2].radio("Mode", ["Replace", "Merge"], horizontal=True, key="d_pm")
            if up2 and st.button("Load prices", type="primary", key="d_pb"):
                new, rep = dt.parse_prices(up2, max_ffill=int(ff), auto_adjust_splits=adj)
                for e in rep.errors: st.error(e)
                for w in rep.warnings[:15]: st.warning(w)
                for i in rep.info[:10]: st.caption(i)
                if rep.ok:
                    if mode == "Merge" and len(ss.prices):
                        ss.prices = dt.merge_prices(ss.prices, new)
                        ss.source = "UPLOADED"; ss.source_detail = f"Prices merged from {up2.name} (check provenance if mixing with demo data)"
                    else:
                        ss.prices = new; ss.source = "UPLOADED"; ss.source_detail = f"Prices: {up2.name}"
                    ss.reports = rep.warnings; st.rerun()
        st.caption("No API credentials are required. Prices are assumed split/dividend-ADJUSTED. Live feeds are not bundled; add a loader in `quantlib/data.py` if desired.")
    with t[1]:
        st.markdown("#### Add a position")
        c = st.columns(5)
        tk = c[0].text_input("Ticker", key="m_tk").strip().upper(); nm = c[1].text_input("Name", key="m_nm")
        sc = c[2].text_input("Sector", key="m_sc"); q = c[3].number_input("Quantity", 0.0, step=1.0, key="m_q"); ap = c[4].number_input("Avg price", 0.0, key="m_ap")
        pov = st.number_input("Price override (optional, used if the ticker has no price history)", 0.0, key="m_pov")
        if st.button("Add position", key="m_add"):
            if not tk or q <= 0 or ap <= 0: st.error("Ticker, quantity>0 and avg price>0 are required.")
            else:
                row = pd.DataFrame([dict(ticker=tk, name=nm, sector=sc, quantity=q, avg_price=ap, price_override=pov or float("nan"))])
                ss.holdings, _ = dt.parse_holdings(pd.concat([ss.holdings, row], ignore_index=True))
                if ss.source == "DEMO": ss.source = "MANUAL"; ss.source_detail = "Demo holdings + manual additions (MIXED — check)"
                st.rerun()
        st.caption("Edit or delete existing positions in Portfolio Holdings → Edit positions.")
    with t[2]:
        _quality(ctx)
    with t[3]:
        st.caption("Policy limits used for alerts and Insights. These are your committee's thresholds, not recommendations.")
        c = st.columns(2); i = 0
        for k_, lab in LIMIT_LABELS.items():
            ss.limits[k_] = c[i % 2].number_input(lab, value=float(ss.limits[k_]), step=0.01, format="%.3f", key=f"lim_{k_}"); i += 1
        if st.button("Reset limits to defaults"): ss.limits = dict(DEFAULT_LIMITS); st.rerun()
        st.markdown("#### Other settings")
        c = st.columns(3)
        c[0].selectbox("Currency symbol", ["₹", "$", "€", "£"], index=["₹", "$", "€", "£"].index(ss.settings["currency"]) if ss.settings["currency"] in ["₹", "$", "€", "£"] else 0,
                       key="cur_sel", on_change=lambda: ss.settings.__setitem__("currency", ss.cur_sel))
        c[1].caption("Benchmark, risk-free rate, frequency, lookback and cash: sidebar → Global assumptions.")
    with t[4]:
        c = st.columns(3)
        if c[0].button("Reload DEMO data"): state.load_demo(); st.rerun()
        if c[1].button("Start with empty portfolio"):
            ss.holdings = dt.empty_holdings(); ss.prices = pd.DataFrame(); ss.source = "MANUAL"; ss.source_detail = "Empty"; st.rerun()
        c[2].download_button("Export holdings (CSV)", ss.holdings.to_csv(index=False), "holdings_export.csv")
        d = st.columns(2)
        d[0].download_button("Holdings template", dt.holdings_template(), "holdings_template.csv", "text/csv")
        d[1].download_button("Prices template", dt.prices_template(), "prices_template.csv", "text/csv")
        st.markdown("#### Data structure")
        st.code("holdings.csv : ticker*, quantity*, avg_price*, name, sector, asset_class, purchase_date, avg_daily_volume, price_override\n"
                "prices.csv   : Date, <TICKER_1>, <TICKER_2>, …, <BENCHMARK>   (adjusted close, one column per series)\n(* required)", language="text")


def _quality(ctx):
    ss = st.session_state
    p = ss.prices
    if p.empty:
        st.info("No price data loaded."); return
    stale, last, age = dt.staleness(p)
    k = st.columns(4); k[0].metric("Series", p.shape[1]); k[1].metric("Dates", p.shape[0]); k[2].metric("Last date", str(last.date())); k[3].metric("Age (business days)", age)
    if stale: st.warning("Price data is stale.")
    cov = pd.DataFrame({"First": p.apply(lambda s: s.first_valid_index()), "Last": p.apply(lambda s: s.last_valid_index()),
                        "Missing %": p.isna().mean(), "Obs": p.notna().sum()})
    st.dataframe(cov, width="stretch", column_config={"Missing %": st.column_config.NumberColumn(format="percent")})
    rep = dt.validate_holdings_vs_prices(ss.holdings, p, ctx.settings.benchmark if ctx else "BENCH")
    for w in rep.warnings + ss.get("reports", []): st.warning(w)
    if ctx:
        for w in ctx.warnings: st.warning(w)
    st.caption("Dates are aligned on the intersection for covariance/correlation; rows with gaps are dropped (counted in warnings). Returns are never computed across a gap.")

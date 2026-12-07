"""Module 2 — Portfolio Holdings."""
import numpy as np
import pandas as pd
import streamlit as st

from quantlib import data as dt, risk as rk
from quantlib.returns import compute_returns
from .. import theme as T, charts as ch, state


def _enriched(ctx, with_garch: bool) -> pd.DataFrame:
    h = ctx.holdings.copy()
    if with_garch and len(ctx.daily_full) >= 250:
        f = state.garch_table_cached(ctx.daily_full.tail(1260), 20)
        h["fcst_vol"] = h["ticker"].map(f)
    else:
        h["fcst_vol"] = np.nan
    return h


def render(ctx):
    st.title("Portfolio Holdings")
    T.legend()
    cur = ctx.settings.currency
    ss = st.session_state

    c = st.columns([2, 2, 1.4, 1.6])
    q = c[0].text_input("Search ticker / company", "", key="h_search")
    sectors = sorted(ctx.holdings["sector"].unique())
    sec = c[1].multiselect("Sector filter", sectors, key="h_sec")
    with_garch = c[2].toggle("GARCH forecast vol", True, help="Fits GARCH(1,1) per holding on daily returns (cached). Model estimate.")
    c[3].download_button("Export holdings (CSV)", ctx.holdings.drop(columns=["in_risk"], errors="ignore").to_csv(index=False),
                         "holdings_export.csv", "text/csv", width="stretch")

    h = _enriched(ctx, with_garch)
    view = h.copy()
    if q:
        view = view[view.ticker.str.contains(q, case=False) | view.name.str.contains(q, case=False)]
    if sec:
        view = view[view.sector.isin(sec)]
    tbl = pd.DataFrame({
        "Ticker": view.ticker, "Company": view.name, "Sector": view.sector,
        "Quantity": view.quantity, "Avg price": view.avg_price, "Price": view.price,
        "Market value": view.market_value, "Weight": view.weight, "Unrealised P&L": view.pnl,
        "P&L %": view.pnl_pct, "Daily": view.daily_ret, "Hist. vol": view.hist_vol,
        "Fcst vol (GARCH)": view.fcst_vol, "Beta": view.beta, "Risk contrib.": view.risk_pct,
        "Liquidity": view.liquidity,
    }).reset_index(drop=True)
    P = st.column_config.NumberColumn
    cfg = {
        "Quantity": P("Quantity [input]", format="%,.0f"), "Avg price": P("Avg price [input]", format="%,.2f"),
        "Price": P("Price [actual]", format="%,.2f", help="Last price in the uploaded price data, or your override."),
        "Market value": P("Mkt value [actual]", format="%,.0f"), "Weight": P("Weight", format="percent"),
        "Unrealised P&L": P(format="%,.0f"), "P&L %": P(format="percent"), "Daily": P("Daily [actual]", format="percent"),
        "Hist. vol": P("Hist. vol [actual]", format="percent", help="Annualised, over the lookback window and frequency in Global assumptions."),
        "Fcst vol (GARCH)": P("Fcst vol [model]", format="percent", help="Average GARCH(1,1) forecast volatility over the next 20 trading days, annualised."),
        "Beta": P("Beta [model]", format="%.2f"), "Risk contrib.": P("Risk contrib. [model]", format="percent",
                  help="Share of total portfolio volatility (Euler decomposition) — not the same as weight."),
        "Liquidity": st.column_config.TextColumn("Liquidity [input]", help="Days to exit at 20% of average daily volume: High ≤1d, Medium ≤5d, Low >5d."),
    }
    sel = st.dataframe(tbl, width="stretch", hide_index=True, column_config=cfg, on_select="rerun",
                       selection_mode="single-row", key="h_table", height=min(60 + 35 * len(tbl), 560))
    st.caption(f"{len(tbl)} of {len(h)} holdings · {cur} · click a row for detail. Search icon / column headers inside the table also sort and filter.")

    rows = sel.selection.rows if sel and sel.selection else []
    if rows:
        _detail(ctx, tbl.loc[rows[0], "Ticker"], h)

    st.markdown("## Edit & import")
    t1, t2, t3 = st.tabs(["Edit positions", "Import CSV", "Update prices"])
    with t1:
        st.caption("Edit quantities, average cost and metadata; add or delete rows; optional price override "
                   "(used instead of the last price in the data). Click **Apply** to update all analytics.")
        base = ss.holdings[dt.HOLD_COLUMNS].copy()
        ed = st.data_editor(base, num_rows="dynamic", width="stretch", key="h_editor", column_config={
            "ticker": st.column_config.TextColumn("Ticker", required=True),
            "quantity": P("Quantity", min_value=0.0, format="%,.0f"), "avg_price": P("Avg price", min_value=0.0, format="%.2f"),
            "avg_daily_volume": P("Avg daily volume", min_value=0.0, format="%,.0f"),
            "price_override": P("Price override", min_value=0.0, format="%.2f"),
            "purchase_date": st.column_config.TextColumn("Purchase date (YYYY-MM-DD)")})
        if st.button("Apply changes", type="primary", key="h_apply"):
            new = dt.normalise_holdings(ed)
            new = new[(new.quantity > 0) & (new.avg_price > 0)]
            if new.ticker.duplicated().any():
                st.error("Duplicate tickers — please merge them.")
            else:
                ss.holdings = new.reset_index(drop=True)
                if ss.source == "DEMO":
                    ss.source = "MANUAL"; ss.source_detail = "Demo holdings edited manually"
                st.rerun()
        rep = dt.validate_holdings_vs_prices(ss.holdings, ss.prices, ctx.settings.benchmark)
        for w in rep.warnings:
            st.warning(w)
    with t2:
        up = st.file_uploader("Holdings CSV (required: ticker, quantity, avg_price)", type="csv", key="h_up")
        mode = st.radio("Mode", ["Replace all holdings", "Append / aggregate"], horizontal=True, key="h_up_mode")
        if up and st.button("Import holdings", key="h_import"):
            new, rep = dt.parse_holdings(up)
            for e in rep.errors: st.error(e)
            for w in rep.warnings: st.warning(w)
            if rep.ok:
                if mode.startswith("Append") and len(ss.holdings):
                    new, _ = dt.parse_holdings(pd.concat([ss.holdings, new]))
                ss.holdings = new; ss.source = "UPLOADED"; ss.source_detail = f"Holdings file: {up.name}"
                st.success(f"Imported {len(new)} holdings."); st.rerun()
        st.download_button("Download holdings template", dt.holdings_template(), "holdings_template.csv", "text/csv")
    with t3:
        st.caption("Upload a price CSV (wide: Date + one column per ticker, or long: date,ticker,close). New data overrides overlapping dates/tickers.")
        up = st.file_uploader("Price CSV", type="csv", key="h_px_up")
        if up and st.button("Merge prices", key="h_px_merge"):
            new, rep = dt.parse_prices(up)
            for e in rep.errors: st.error(e)
            for w in rep.warnings[:8]: st.warning(w)
            if rep.ok:
                ss.prices = dt.merge_prices(ss.prices, new)
                ss.source = "UPLOADED" if ss.source != "DEMO" else "MANUAL"
                ss.source_detail = f"Prices merged from {up.name}" if ss.source != "DEMO" else "Demo data + merged uploaded prices (MIXED — check sources)"
                st.success(f"Merged {new.shape[1]} series."); st.rerun()
        st.info("Tip: for a single quick update, use the *Price override* column in Edit positions.")


def _detail(ctx, t: str, h: pd.DataFrame):
    st.markdown(f"## {t} — detail")
    row = h[h.ticker == t].iloc[0]
    prices = st.session_state.prices
    cur = ctx.settings.currency
    st.caption(f"{row['name']} · {row['sector']} · price source: {row['price_source']}")
    if t not in prices.columns:
        st.warning("No price history for this holding — only valuation is available."); return
    p = prices[t].dropna()
    r = p.pct_change().dropna()
    b = ctx.settings.benchmark
    k = st.columns(6)
    k[0].metric("Price", f"{cur}{row['price']:,.2f}"); k[1].metric("Unrealised P&L", T.pct(row["pnl_pct"]), T.money(row["pnl"], cur))
    k[2].metric("Hist. vol", T.pct(row["hist_vol"])); k[3].metric("Beta", T.num(row["beta"]))
    k[4].metric("Risk share", T.pct(row["risk_pct"]), f"weight {row['weight']:.1%}", delta_color="off")
    k[5].metric("Max drawdown (full)", T.pct(rk.max_drawdown(r)))
    c1, c2 = st.columns(2)
    d = pd.DataFrame({t: p / p.iloc[0] * 100})
    if b in prices.columns:
        bp = prices[b].reindex(p.index).dropna(); d[b] = bp / bp.iloc[0] * 100
    c1.plotly_chart(ch.lines(d, 300, ".0f", title="Price vs benchmark (=100)"), width="stretch")
    c2.plotly_chart(ch.drawdown_fig({t: rk.drawdown_series(r)}, 300), width="stretch")
    c3, c4 = st.columns(2)
    rv = r.rolling(21).std() * np.sqrt(252)
    c3.plotly_chart(ch.lines(pd.DataFrame({"21d realised vol": rv}), 280, ".0%", title="Rolling volatility"), width="stretch")
    if b in prices.columns:
        br = prices[b].pct_change()
        rb = (r.rolling(126).cov(br) / br.rolling(126).var()).dropna()
        c4.plotly_chart(ch.lines(pd.DataFrame({"126d rolling beta": rb}), 280, ".2f", title="Rolling beta"), width="stretch")
    if t in ctx.corr.columns:
        cc = ctx.corr[t].drop(t).sort_values()
        st.plotly_chart(ch.hbar(cc, 300, ".2f", title=f"Correlation of {t} with other holdings", color=T.C["blue"]), width="stretch")
    pdte = pd.to_datetime(row["purchase_date"], errors="coerce")
    if pd.notna(pdte) and b in prices.columns:
        s0 = p[p.index >= pdte]; b0 = prices[b].dropna(); b0 = b0[b0.index >= pdte]
        if len(s0) > 20 and len(b0) > 20:
            ret, bret = row["price"] / s0.iloc[0] - 1, b0.iloc[-1] / b0.iloc[0] - 1
            st.info(f"Since purchase date {pdte.date()}: price return {ret:+.1%} vs benchmark {bret:+.1%} → excess {ret - bret:+.1%} "
                    "(price-only; excludes dividends and position-size changes).")

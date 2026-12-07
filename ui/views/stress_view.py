"""Module 8 — Stress testing."""
import numpy as np
import pandas as pd
import streamlit as st

from quantlib import stress as sx, risk as rk
from quantlib.portfolio import proforma_series
from .. import theme as T, charts as ch

BADGE = {"Historical-stylized": "HISTORICAL · STYLIZED", "Historical-replay": "HISTORICAL · REPLAY OF YOUR DATA",
         "Hypothetical": "HYPOTHETICAL", "Custom": "CUSTOM"}


def render(ctx):
    st.title("Stress Testing")
    T.explain("Three kinds of scenario are kept separate: **replays** of actual moves in your uploaded data, **stylized historical** episodes (approximate round-number "
              "magnitudes you can edit), and **hypothetical** shocks. None of them is a forecast, and none is an observed outcome of this portfolio.")
    ss = st.session_state; cur = ctx.settings.currency; prices = ss.prices
    h = ctx.holdings
    # ---- replay & custom builders
    with st.expander("Build a scenario: replay your data window, or create a custom shock"):
        t1, t2 = st.tabs(["Historical replay (actual data)", "Custom shock"])
        with t1:
            c = st.columns(4)
            kind = c[0].selectbox("Window", ["Worst 5 days", "Worst 20 days", "Worst 60 days", "Custom dates"], key="sx_wk")
            basis = c[1].selectbox("Worst by", ["Portfolio (pro-forma)", f"Benchmark ({ctx.settings.benchmark})"], key="sx_wb")
            if kind == "Custom dates":
                d0 = c[2].date_input("Start", prices.index[-252] if len(prices) > 252 else prices.index[0], key="sx_d0")
                d1 = c[3].date_input("End", prices.index[-1], key="sx_d1")
                win = (pd.Timestamp(d0), pd.Timestamp(d1))
            else:
                k = int(kind.split()[1])
                s_ = pd.Series(ctx.daily_full.values @ ctx.w.values, index=ctx.daily_full.index) if basis.startswith("Port") else ctx.bench_daily_full
                w = sx.worst_window(s_, k) if s_ is not None else None
                win = (w[0], w[1]) if w else None
                if w: c[2].metric("Window", f"{w[0].date()} → {w[1].date()}", f"{w[2]:+.1%}", delta_color="off")
            if win and st.button("Add replay scenario", key="sx_add_r"):
                ss.custom_scenarios.append(sx.Scenario(f"Replay {win[0].date()} → {win[1].date()}", "Historical-replay", replay=win,
                                                       note="Actual price changes of each holding in your data over this window, applied to today's positions."))
                st.rerun()
        with t2:
            c = st.columns(5)
            nm = c[0].text_input("Name", "My scenario", key="sx_nm")
            mk = c[1].number_input("Market %", -80.0, 50.0, 0.0, 1.0, key="sx_mk") / 100
            rb = c[2].number_input("Rates bp", -300.0, 500.0, 0.0, 25.0, key="sx_rb")
            fx = c[3].number_input("INR depreciation %", -20.0, 30.0, 0.0, 1.0, key="sx_fx")
            oil = c[4].number_input("Oil %", -50.0, 100.0, 0.0, 5.0, key="sx_oil")
            secs = sorted(h.sector.unique())
            sd = st.data_editor(pd.DataFrame({"Sector": secs, "Extra shock %": 0.0}), hide_index=True, disabled=["Sector"], key="sx_sec", width="stretch")
            if st.button("Add custom scenario", key="sx_add_c"):
                ss.custom_scenarios.append(sx.Scenario(nm, "Custom", mk, {r.Sector: r["Extra shock %"] / 100 for _, r in sd.iterrows() if r["Extra shock %"] != 0},
                                                       rb, fx, oil, "User-defined.")); st.rerun()
    with st.expander("Sector sensitivities to rates / INR / oil (ASSUMPTIONS — editable, not estimated from data)"):
        st.caption("Per +100bp rates, per +5% INR depreciation, per +20% oil: percentage price impact by sector. Defaults are illustrative judgement; edit to reflect your view.")
        known = sorted(set(h.sector) | set(ss.sens.index))
        ss.sens = st.data_editor(ss.sens.reindex(known).fillna(0.0), key="sx_sens", width="stretch",
                                 column_config={c: st.column_config.NumberColumn(format="percent") for c in ss.sens.columns})
    scen = sx.preset_scenarios() + ss.custom_scenarios
    cat = st.radio("Scenario type", ["All"] + list(BADGE), horizontal=True, key="sx_cat")
    scen_f = [s for s in scen if cat in ("All", s.category)]
    if not scen_f:
        st.info("No scenarios in this category yet."); return
    name = st.selectbox("Scenario", [s.name for s in scen_f], key="sx_pick")
    sc = next(s for s in scen_f if s.name == name)
    r = sx.run_scenario(sc, h, ctx.betas, ctx.total_value, ss.sens, prices, ctx.settings.benchmark)
    st.markdown(f"**{BADGE[sc.category]}** — {sc.note}" if sc.note else f"**{BADGE[sc.category]}**")
    for n in r["notes"]: st.caption("⚠ " + n)
    k = st.columns(5)
    k[0].metric("Estimated portfolio P&L", T.money(r["pnl"], cur), T.pct(r["pnl_pct_total"]))
    k[1].metric("Value after scenario", T.compact_money(r["value_after"], cur))
    k[2].metric("Benchmark move", T.pct(r["bench"]) if r["bench"] is not None else "n/a",
                help="Shown where the scenario has a market component (market shock or replay window).")
    if r["bench"] is not None:
        k[3].metric("Portfolio vs benchmark", f"{r['pnl_pct_total'] - r['bench']:+.1%}", help="Portfolio P&L % of total value minus benchmark move.", delta_color="off")
    k[4].metric("Cash (unshocked)", T.compact_money(ctx.cash, cur))
    c1, c2 = st.columns(2)
    stk = r["stocks"]
    c1.plotly_chart(ch.hbar(stk.set_index("ticker")["pnl"], 380, ",.0f", title=f"Loss by stock ({cur})", colors=[T.C["red"] if v < 0 else T.C["green"] for v in stk.sort_values("pnl")["pnl"]]), width="stretch")
    sec = r["sector"]
    c2.plotly_chart(ch.hbar(sec["pnl"], 380, ",.0f", title=f"Loss by sector ({cur})", colors=[T.C["red"] if v < 0 else T.C["green"] for v in sec.sort_values("pnl")["pnl"]]), width="stretch")
    st.dataframe(stk, hide_index=True, width="stretch", column_config={"market_value": st.column_config.NumberColumn("Market value", format="%,.0f"),
        "impact": st.column_config.NumberColumn("Impact", format="percent"), "pnl": st.column_config.NumberColumn("P&L", format="%,.0f"),
        "value_after": st.column_config.NumberColumn("Value after", format="%,.0f"), "share_of_pnl": st.column_config.NumberColumn("Share of total P&L", format="percent")})
    # ---- all-scenario comparison
    st.markdown("### All scenarios")
    rows = []
    for s in scen:
        x = sx.run_scenario(s, h, ctx.betas, ctx.total_value, ss.sens, prices, ctx.settings.benchmark)
        rows.append(dict(Scenario=s.name, Type=BADGE[s.category], **{"Portfolio P&L": x["pnl"], "% of total value": x["pnl_pct_total"],
                         "Benchmark": x["bench"] if x["bench"] is not None else np.nan}))
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={"Portfolio P&L": st.column_config.NumberColumn(format="%,.0f"),
        "% of total value": st.column_config.NumberColumn(format="percent"), "Benchmark": st.column_config.NumberColumn(format="percent")})
    # ---- observed
    st.markdown("### Actually observed outcomes (for contrast — not scenarios)")
    m = ctx.metrics
    pr = pd.Series(ctx.daily_full.values @ ctx.w.values, index=ctx.daily_full.index)
    w1, w20 = sx.worst_window(pr, 1), sx.worst_window(pr, 20)
    o = st.columns(4)
    o[0].metric("Unrealised P&L vs cost (actual)", T.money(float(h.pnl.sum()), cur), T.pct(float(h.pnl.sum() / h.cost.sum())), delta_color="off")
    o[1].metric("Worst day (pro-forma)", T.pct(w1[2]), str(w1[0].date()), delta_color="off")
    o[2].metric("Worst 20 days (pro-forma)", T.pct(w20[2]), f"{w20[0].date()} →", delta_color="off")
    o[3].metric("Max drawdown (pro-forma, window)", T.pct(m["mdd"]), delta_color="off")
    T.method_box("Stress testing",
        "Current positions, estimated betas, sector shock/sensitivity assumptions, or actual price windows from your data.",
        "Linear impact: ΔPᵢ=βᵢ·M + sector add-on + sector sensitivity × rate/FX/oil shock; positions are not changed during the scenario; cash is unaffected.",
        "Hypothetical/stylized: formula above, floored at −100%. Replay: price(end)/price(start)−1 for each holding in the chosen window. "
        "Portfolio P&L = Σ market value × impact, expressed as % of total value including cash.",
        "Look at which names and sectors drive the loss, not only the total.",
        "Stylized magnitudes are approximations chosen for illustration; betas rise and correlations spike in real crashes, so linear scaling understates tail losses; "
        "sector sensitivities are assumptions; replays are limited to the history you uploaded.",
        formula=r"\Delta P_i=\beta_i M+S_{sec(i)}+\rho_{sec(i)}\tfrac{\Delta r}{100}+\varphi_{sec(i)}\tfrac{FX}{5}+\omega_{sec(i)}\tfrac{Oil}{20}")

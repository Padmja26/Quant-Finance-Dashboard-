"""Module 1 — Portfolio Overview."""
import numpy as np
import pandas as pd
import streamlit as st

from quantlib import risk as rk, insights as ins
from quantlib.portfolio import day_change, proforma_series, sector_table
from .. import theme as T, charts as ch, state


def _compound(r: pd.Series, freq: str) -> pd.Series:
    if freq == "Daily":
        return r
    rule = {"Weekly": "W-FRI", "Monthly": "ME"}[freq]
    g = r.resample(rule)
    return g.apply(lambda x: (1 + x).prod() - 1)[g.count() > 0]


def render(ctx):
    st.title("Portfolio Overview")
    s, m, cur = ctx.settings, ctx.metrics, ctx.settings.currency
    for w in ctx.warnings:
        st.warning(w)
    if not m:
        st.error("Not enough aligned price history for risk analytics. Check Data & Settings.")
        return
    h = ctx.holdings
    day_pnl, day_ret = day_change(h)
    b_day = float(st.session_state.prices[s.benchmark].pct_change().iloc[-1]) if s.benchmark in st.session_state.prices else np.nan
    unreal = float(h["pnl"].sum()); cost = float(h["cost"].sum())
    has_b = "beta" in m

    # ---------------- KPI cards
    r1 = st.columns(5)
    T.metric(r1[0], "Portfolio value", T.compact_money(ctx.total_value, cur), f"{T.money(day_pnl, cur)} today",
             help="Market value of all holdings (current price × quantity) plus cash.")
    T.metric(r1[1], "Invested capital", T.compact_money(ctx.invested, cur), f"{ctx.invested / ctx.total_value:.1%} of portfolio",
             help="Current market value of equity positions (cost basis shown in Holdings).", neutral=True)
    T.metric(r1[2], "Cash balance", T.compact_money(ctx.cash, cur), f"{ctx.cash / ctx.total_value:.1%} of portfolio",
             help="User-entered. Treated as a zero-return, zero-risk asset in historical analytics.", neutral=True)
    T.metric(r1[3], "Total return (unrealised)", T.pct(unreal / cost if cost else np.nan), f"{T.money(unreal, cur)} vs cost",
             help="(Market value − purchase cost) / purchase cost, from the average prices you entered. Excludes dividends and realised gains.")
    T.metric(r1[4], "Daily return", T.pct(day_ret, 2),
             (f"{(day_ret - b_day) * 1:+.2%} vs benchmark" if np.isfinite(b_day) else None),
             help="Last-day change in the value of the equity book, from last-day price moves.")
    r2 = st.columns(5)
    bv = lambda k: m.get(k, np.nan)  # noqa: E731
    T.metric(r2[0], "Volatility (ann.)", T.pct(m["vol"]), (f"{m['vol'] - bv('b_vol'):+.1%} vs bench {T.pct(bv('b_vol'))}" if has_b else None),
             inverse=True, help="Annualised standard deviation of pro-forma portfolio returns. Higher = larger typical swings.")
    T.metric(r2[1], "Sharpe ratio", T.num(m["sharpe"]), (f"{m['sharpe'] - bv('b_sharpe'):+.2f} vs bench {T.num(bv('b_sharpe'))}" if has_b else None),
             help="Excess return over the risk-free rate per unit of volatility. Above 1 is generally good; negative means the period lost to cash.")
    T.metric(r2[2], "Max drawdown", T.pct(m["mdd"]), (f"{m['mdd'] - bv('b_mdd'):+.1%} vs bench {T.pct(bv('b_mdd'))}" if has_b else None),
             help="Largest peak-to-trough fall of the pro-forma portfolio in the lookback window.")
    T.metric(r2[3], "Beta", T.num(m.get("beta", np.nan)), (f"{m['beta'] - 1:+.2f} vs 1.00" if has_b else None),
             inverse=True, neutral=True, help="Sensitivity to the benchmark: 1.2 means a 10% benchmark fall implies ≈12% portfolio fall (historically).")
    T.metric(r2[4], f"VaR {s.var_conf:.0%} (1 period)", T.pct(m["var"], 2),
             (f"{m['var'] - bv('b_var'):+.2%} vs bench {T.pct(bv('b_var'), 2)}" if has_b else None), inverse=True,
             help=f"Loss exceeded on only {1 - s.var_conf:.0%} of {s.freq.lower()} periods ({s.var_method}). ≈ {T.money(m['var_amt'], cur)} on today's value.")
    T.explain("Sharpe, volatility, VaR and drawdown are computed on the pro-forma series: today's weights applied to the aligned price history "
              f"({s.freq.lower()} returns, {s.lookback or 'all'} day lookback). Deltas compare with benchmark {s.benchmark}.",
              "σ=√(wᵀΣw)·√ppy; Sharpe=(mean excess)/(sd)·√ppy; VaR on 1 period; see Risk Analytics for formulas.")

    # ---------------- performance
    st.markdown("## Performance")
    if ctx.daily_full.empty:
        st.info("No history available.")
    else:
        prices = st.session_state.prices
        c = st.columns([1.1, 1.1, 1.6, 1.2])
        rng = c[0].radio("Range", ["1M", "3M", "6M", "1Y", "3Y", "All"], index=3, horizontal=True, key="perf_range")
        freq = c[1].radio("Frequency", ["Daily", "Weekly", "Monthly"], horizontal=True, key="perf_freq")
        mode = c[2].radio("View", ["Normalized (=100)", "Cumulative return", "Portfolio value", "Period return"],
                          horizontal=True, key="perf_mode")
        cb = c[3].selectbox("Chart benchmark", list(prices.columns), index=list(prices.columns).index(s.benchmark)
                            if s.benchmark in prices.columns else 0, key="perf_bench")
        pr, _ = proforma_series(ctx, "Daily")
        bd = prices[cb].pct_change(fill_method=None).reindex(pr.index)
        pr_f, bd_f = _compound(pr, freq), _compound(bd.fillna(0.0), freq)
        off = {"1M": 1, "3M": 3, "6M": 6, "1Y": 12, "3Y": 36}.get(rng)
        if off:
            start = pr_f.index[-1] - pd.DateOffset(months=off)
            pr_f, bd_f = pr_f[pr_f.index > start], bd_f[bd_f.index > start]
        if mode == "Period return":
            fig = ch.grouped_bars(pd.DataFrame({"Portfolio (pro-forma)": pr_f, cb: bd_f}), 320, ".1%",
                                  colors=[T.C["blue"], T.C["amber"]])
            fig.update_xaxes(type="date")
        else:
            ip, ib = (1 + pr_f).cumprod(), (1 + bd_f).cumprod()
            if mode == "Normalized (=100)":
                d = pd.DataFrame({"Portfolio (pro-forma)": ip * 100, cb: ib * 100}); yf, yt = ".1f", "Index"
            elif mode == "Cumulative return":
                d = pd.DataFrame({"Portfolio (pro-forma)": ip - 1, cb: ib - 1}); yf, yt = ".0%", None
            else:
                v0 = ctx.total_value / ip.iloc[-1]
                d = pd.DataFrame({"Portfolio (pro-forma)": ip * v0, cb: ib * v0}); yf, yt = ",.0f", f"Value ({cur})"
            fig = ch.lines(d, 340, yf, yt, colors={"Portfolio (pro-forma)": T.C["blue"], cb: T.C["amber"]})
        st.plotly_chart(fig, width="stretch")
        st.caption("Pro-forma: current holdings and weights applied to history (no transaction history is assumed). "
                   "Benchmark shown for the same dates; the 'Value' view restates both from today's portfolio value.")

    # ---------------- allocation
    st.markdown("## Allocation")
    a1, a2, a3 = st.tabs(["By stock (treemap)", "By sector", "Asset class & cash"])
    inv = h[h.market_value > 0]
    with a1:
        rows = [dict(label="Portfolio", parent="", value=ctx.total_value, color=0.0)]
        for sec, g in inv.groupby("sector"):
            rows.append(dict(label=sec, parent="Portfolio", value=g.market_value.sum(),
                             color=float(g.pnl.sum() / g.cost.sum()) if g.cost.sum() else 0.0))
            for r in g.itertuples():
                rows.append(dict(label=r.ticker, parent=sec, value=r.market_value, color=float(r.pnl_pct)))
        if ctx.cash > 0:
            rows.append(dict(label="Cash", parent="Portfolio", value=ctx.cash, color=0.0))
        st.plotly_chart(ch.treemap(pd.DataFrame(rows)), width="stretch")
        st.caption("Size = market value; colour = unrealised P&L % (red loss, green gain).")
    with a2:
        sec = sector_table(ctx)
        c1, c2 = st.columns([1, 1.2])
        labels = list(sec.index) + (["Cash"] if ctx.cash > 0 else [])
        vals = list(sec.market_value) + ([ctx.cash] if ctx.cash > 0 else [])
        c1.plotly_chart(ch.donut(labels, vals), width="stretch")
        t = sec.copy()
        t.columns = ["Market value", "Weight", "# holdings"] + (["Risk share"] if "risk_pct" in sec else [])
        c2.dataframe(t, width="stretch", column_config={
            "Market value": st.column_config.NumberColumn(format="%,.0f"), "Weight": st.column_config.NumberColumn(format="percent"),
            "Risk share": st.column_config.NumberColumn(format="percent", help="Share of portfolio volatility (not weight).")})
    with a3:
        ac = inv.groupby("asset_class").market_value.sum()
        if ctx.cash > 0:
            ac["Cash"] = ctx.cash
        st.plotly_chart(ch.donut(list(ac.index), list(ac.values), 300), width="stretch")
        st.caption("Asset class is a user-supplied column (default 'Equity'); this version models equities and cash only.")

    # ---------------- risk snapshot
    st.markdown("## Risk snapshot")
    rc = ctx.rc
    cA, cB, cC = st.columns(3)
    cA.markdown("**Top 5 risk contributors**")
    t = rc.sort_values("pct", ascending=False).head(5)[["pct", "weight"]]
    t.columns = ["Risk share", "Weight"]
    cA.dataframe(t, width="stretch", column_config={k: st.column_config.NumberColumn(format="percent") for k in t.columns})
    cB.markdown("**Top 5 holdings by weight**")
    t = inv.sort_values("weight", ascending=False).head(5).set_index("ticker")[["weight", "risk_pct"]]
    t.columns = ["Weight", "Risk share"]
    cB.dataframe(t, width="stretch", column_config={k: st.column_config.NumberColumn(format="percent") for k in t.columns})
    cC.markdown("**Highest-volatility holdings**")
    t = rc.sort_values("vol_asset", ascending=False).head(5)[["vol_asset", "weight"]]
    t.columns = ["Ann. vol", "Weight"]
    cC.dataframe(t, width="stretch", column_config={k: st.column_config.NumberColumn(format="percent") for k in t.columns})
    cD, cE, cF = st.columns(3)
    avgc = (ctx.corr.sum() - 1) / max(len(ctx.corr) - 1, 1)
    cD.markdown("**Highest-correlation holdings** (avg corr to others)")
    cD.dataframe(avgc.sort_values(ascending=False).head(5).rename("Avg corr").to_frame(), width="stretch",
                 column_config={"Avg corr": st.column_config.NumberColumn(format="%.2f")})
    dd = pd.Series({t_: float(rk.drawdown_series(ctx.ret[t_]).iloc[-1]) for t_ in ctx.ret.columns})
    cE.markdown("**Largest current drawdowns** (holding level)")
    cE.dataframe(dd.sort_values().head(5).rename("Drawdown").to_frame(), width="stretch",
                 column_config={"Drawdown": st.column_config.NumberColumn(format="percent")})
    cF.markdown("**Risk warnings**")
    items = [i for i in ins.generate(ctx, st.session_state.limits) if i.category in ("Critical risk", "Warning")]
    if items:
        for i in items[:5]:
            cF.markdown(("🔴 " if i.category == "Critical risk" else "🟠 ") + f"**{i.title}** — {i.metric}")
    else:
        cF.success("No limit breaches detected.")
    st.markdown("**Automated summary** <span class='small-muted'>(generated from the calculated figures above)</span>", unsafe_allow_html=True)
    st.markdown(f"<div class='summary-box'>{ins.summary_text(ctx)}</div>", unsafe_allow_html=True)

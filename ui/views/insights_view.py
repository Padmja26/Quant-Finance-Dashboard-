"""Module 10 — Investment Insights (+ committee report)."""
import numpy as np
import pandas as pd
import streamlit as st

from quantlib import insights as ins, optimization as op, kelly as ky, risk as rk, garch as gm, report
from quantlib.data import staleness
from .. import theme as T, charts as ch, state
from .garch_view import series_options


@st.cache_data(show_spinner=False, max_entries=4)
def _opt_summary(ret, w_cur, sectors, max_w, ppy):
    cov = op.ledoit_wolf_cov(ret, ppy)
    cons = op.Constraints(max_w=max_w, sector_labels=np.array(sectors, dtype=object), max_sector=0.4, w0=w_cur)
    w, ok, _ = op.min_variance(cov, cons)
    if w is None: return None
    cur_vol = float(np.sqrt(w_cur @ cov.values @ w_cur)); mv = float(np.sqrt(w @ cov.values @ w))
    d = pd.Series(w - w_cur, index=cov.index)
    big = d.abs().sort_values(ascending=False).head(3).index
    return dict(cur_vol=cur_vol, mv_vol=mv, vol_gain=cur_vol - mv, turnover=float(0.5 * np.abs(w - w_cur).sum()),
                moves=", ".join(f"{t} {d[t]:+.1%}" for t in big))


def compute(ctx, extra=True):
    L = st.session_state.limits
    g = rgm = opt = kov = None
    if extra and len(ctx.risk_tickers) >= 3:
        opts = series_options(ctx)
        try:
            pr = opts["Portfolio (pro-forma)"]; gg = state.garch_cached(pr, "normal", 20)
            g = ("Portfolio", gg, float(pr.tail(252).std() * np.sqrt(252)))
        except Exception: pass  # noqa: BLE001
        try:
            bn = next((k for k in opts if k.startswith("Benchmark")), "Portfolio (pro-forma)")
            rgm = (bn, state.regime_cached(opts[bn].dropna(), 2, True, 252, ctx.settings.rf))
        except Exception: pass  # noqa: BLE001
        w_cur = (ctx.w / ctx.w.sum()).values
        opt = _opt_summary(ctx.ret, w_cur, tuple(ctx.sectors.astype(str)), max(L["max_position"] * 2, 0.2), ctx.ppy)
        try:
            cov = op.ledoit_wolf_cov(ctx.ret, ctx.ppy); mu = op.shrunk_mu(ctx.ret, ctx.ppy, 0.5)
            full = pd.Series(ky.kelly_multi(mu.values, cov.values, ctx.settings.rf), index=cov.index)
            over = [(t, float(ctx.w[t]), float(max(full[t], 0))) for t in cov.index if ctx.w[t] > max(full[t], 0) and ctx.w[t] > 0.02]
            kov = sorted(over, key=lambda x: x[1] - x[2], reverse=True) or None
        except Exception: pass  # noqa: BLE001
    stale = staleness(st.session_state.prices)
    stale = (stale[1], stale[2]) if stale[0] else None
    return ins.generate(ctx, L, g, rgm, opt, kov, stale)


def render(ctx):
    st.title("Investment Insights")
    T.explain("Every statement below is generated from calculated figures (limits are editable in Data & Settings). Insights highlight risk and allocation questions for discussion; "
              "they never instruct to buy or sell.")
    items = compute(ctx)
    cats = st.multiselect("Show categories", ins.CATS, default=ins.CATS, key="ins_cats")
    cnt = pd.Series([i.category for i in items]).value_counts()
    k = st.columns(4)
    for col, cname in zip(k, ins.CATS): col.metric(cname, int(cnt.get(cname, 0)))
    for i in items:
        if i.category in cats: T.insight_card(i)
    # ---- limits table
    st.markdown("## Risk limit status")
    L = st.session_state.limits; m = ctx.metrics; h = ctx.holdings
    if m:
        sw = h[h.market_value > 0].groupby("sector").weight.sum()
        rows = [("Max single position", L["max_position"], float(h.weight.max())), ("Max sector weight", L["max_sector"], float(sw.max())),
                (f"VaR {ctx.settings.var_conf:.0%} (1 period)", L["max_var"], m["var"]), ("Current drawdown", L["max_dd_alert"], -m["current_dd"]),
                ("Top-3 risk share", L["top3_risk"], float(ctx.rc.pct.sort_values(ascending=False).head(3).sum())),
                ("Annual volatility vs target", L["vol_target"], m["vol"]), ("Portfolio beta (upper)", L["beta_hi"], m.get("beta", np.nan))]
        t = pd.DataFrame(rows, columns=["Limit", "Threshold", "Actual"])
        t["Status"] = np.where(t.Actual > t.Threshold, "BREACH", "OK")
        st.dataframe(t, hide_index=True, width="stretch", column_config={"Threshold": st.column_config.NumberColumn(format="%.3f"), "Actual": st.column_config.NumberColumn(format="%.3f")})
    # ---- scorecard
    st.markdown("## Decision scorecard (are selections adding value?)")
    sc = ins.decision_scorecard(ctx, st.session_state.prices)
    if sc is None:
        st.info("Add a `purchase_date` per holding (Holdings → Edit positions or CSV) to see price return since purchase vs the benchmark over the same period.")
    else:
        sc["Hit"] = sc.Excess > 0
        wavg = float(np.average(sc.Excess, weights=sc.MV))
        k = st.columns(3)
        k[0].metric("Holdings beating benchmark since purchase", f"{sc.Hit.mean():.0%}", f"{int(sc.Hit.sum())}/{len(sc)}", delta_color="off")
        k[1].metric("Value-weighted excess return", T.pct(wavg)); k[2].metric("Median excess", T.pct(float(sc.Excess.median())))
        st.plotly_chart(ch.hbar(sc.set_index("Ticker").Excess, 340, ".0%", title="Excess price return vs benchmark since purchase",
                                colors=[T.C["green"] if v > 0 else T.C["red"] for v in sc.sort_values("Excess").Excess]), width="stretch")
        st.caption("Price-only, ignores dividends, sizing changes and holding-period differences. It covers only positions still held (survivorship bias: sold losers are absent) "
                   "and with few positions the hit rate is statistically weak.")
    m = ctx.metrics
    if "ab_alpha" in m:
        st.caption(f"Pro-forma (hindsight) alpha of today's mix vs {ctx.settings.benchmark}: {m['ab_alpha']:+.1%} p.a., t = {m['ab_t_alpha']:.1f}, IR {m['ir']:.2f}.")
    # ---- report
    st.markdown("## Committee report")
    html = report.build_html(ctx, items, state.source_label(), ins.summary_text(ctx))
    c = st.columns(2)
    c[0].download_button("Download committee report (HTML)", html, "committee_report.html", "text/html", width="stretch")
    c[1].download_button("Download insights (CSV)", pd.DataFrame([i.__dict__ for i in items]).to_csv(index=False), "insights.csv", "text/csv", width="stretch")
    st.caption("The HTML report is self-contained (charts load Plotly from a CDN when opened online); print it to PDF from the browser.")

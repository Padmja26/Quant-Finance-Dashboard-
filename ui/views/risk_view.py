"""Module 3 — Portfolio Risk Analytics."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlib import risk as rk
from .. import theme as T, charts as ch, state


def render(ctx):
    st.title("Portfolio Risk Analytics")
    s, m = ctx.settings, ctx.metrics
    if not m:
        st.error("Not enough aligned history."); return
    c = st.columns(5)
    with c[0]: state.sel("VaR confidence", "var_conf", [0.95, 0.99], "rk", fmt=lambda x: f"{x:.0%}")
    with c[1]: state.sel("VaR method", "var_method", ["historical", "parametric", "cornish-fisher"], "rk")
    with c[2]: state.numin("Risk-free (% p.a.)", "rf", "rk", scale=100.0, min_value=0.0, max_value=25.0, step=0.25, format="%.2f")
    with c[3]: state.sel("Return frequency", "freq", ["Daily", "Weekly", "Monthly"], "rk")
    with c[4]: state.sel("Lookback", "lookback", list(state.LOOKBACKS), "rk")
    st.caption(f"Sample: {len(ctx.ret)} {s.freq.lower()} observations, {ctx.ret.index[0].date()} → {ctx.ret.index[-1].date()} · "
               f"{len(ctx.risk_tickers)} holdings aligned on common dates · pro-forma weights.")
    tabs = st.tabs(["A · Risk metrics", "B · Risk decomposition", "C · Correlation", "D · Drawdowns"])
    with tabs[0]: _metrics(ctx)
    with tabs[1]: _decomp(ctx)
    with tabs[2]: _corr(ctx)
    with tabs[3]: _dd(ctx)


def _metrics(ctx):
    s, m = ctx.settings, ctx.metrics
    hb = "beta" in m
    rows = [
        ("Volatility (per period)", m["period_vol"], np.nan, "pct2", "Typical size of one period's move (std dev)."),
        ("Volatility (annualised)", m["vol"], m.get("b_vol", np.nan), "pct", "Per-period vol × √(periods per year)."),
        ("Beta", m.get("beta", np.nan), 1.0 if hb else np.nan, "num", "Sensitivity to the benchmark."),
        ("Sharpe ratio", m["sharpe"], m.get("b_sharpe", np.nan), "num", "Excess return per unit of total risk."),
        ("Sortino ratio", m["sortino"], m.get("b_sortino", np.nan), "num", "Like Sharpe but penalises only downside moves."),
        ("Max drawdown", m["mdd"], m.get("b_mdd", np.nan), "pct", "Worst peak-to-trough fall."),
        ("Calmar ratio", m["calmar"], m.get("b_calmar", np.nan), "num", "Annualised return ÷ |max drawdown|."),
        (f"VaR {s.var_conf:.0%} ({s.var_method})", m["var"], m.get("b_var", np.nan), "pct2", "Loss exceeded in only (1−conf.) of periods."),
        (f"CVaR / ES {s.var_conf:.0%}", m["cvar"], m.get("b_cvar", np.nan), "pct2", "Average loss in those worst periods."),
        ("Tracking error", m.get("te", np.nan), np.nan, "pct", "Volatility of returns relative to the benchmark."),
        ("Information ratio", m.get("ir", np.nan), np.nan, "num", "Active return per unit of tracking error."),
        ("CAGR (pro-forma)", m["cagr"], m.get("b_cagr", np.nan), "pct", "Geometric annualised return."),
    ]
    f = {"pct": T.pct, "pct2": lambda x: T.pct(x, 2), "num": T.num}
    df = pd.DataFrame([{"Metric": a, "Portfolio": f[k](b), f"Benchmark ({s.benchmark})": f[k](c_), "Meaning": d}
                       for a, b, c_, k, d in rows])
    st.dataframe(df, hide_index=True, width="stretch", height=35 * len(df) + 38)
    st.caption(f"VaR/ES are 1-{s.freq.lower()}-period losses as a fraction of portfolio value (≈ {T.money(m['var_amt'], s.currency)} VaR and "
               f"{T.money(m['cvar_amt'], s.currency)} ES today). Positive numbers = losses.")
    c1, c2 = st.columns(2)
    # return distribution with VaR / ES
    pr = ctx.port_ret
    fig = go.Figure(go.Histogram(x=pr, nbinsx=60, marker_color=T.C["blue"], opacity=0.8, name="Returns"))
    fig.add_vline(x=-m["var"], line_color=T.C["amber"], line_dash="dash", annotation_text=f"VaR {m['var']:.2%}")
    fig.add_vline(x=-m["cvar"], line_color=T.C["red"], line_dash="dash", annotation_text=f"ES {m['cvar']:.2%}", annotation_position="bottom left")
    ch.style(fig, 320, False, "Distribution of pro-forma portfolio returns", yfmt=None)
    fig.update_xaxes(tickformat=".1%"); fig.update_layout(hovermode="closest")
    c1.plotly_chart(fig, width="stretch")
    meth = pd.DataFrame({"Historical": [m["var_hist"], m["cvar_hist"]], "Parametric (normal)": [m["var_param"], m["cvar_param"]],
                         "Cornish-Fisher": [m["var_cf"], m["cvar_cf"]]}, index=["VaR", "ES"])
    c2.plotly_chart(ch.grouped_bars(meth.T, 320, ".2%", f"VaR and ES by method ({s.var_conf:.0%})",
                                    [T.C["amber"], T.C["red"]]), width="stretch")
    st.caption(f"Skew {m['skew']:.2f}, excess kurtosis {m['kurt']:.2f}. If the Gaussian figures sit well below historical/Cornish-Fisher, "
               "returns have fatter tails than a normal distribution and Gaussian VaR understates risk.")
    if T.is_quant():
        st.markdown("**Quant detail**")
        q = pd.DataFrame({"Value": {
            "VaR 99% (selected method)": m["var99"], "ES 99%": m["cvar99"],
            f"VaR {s.var_conf:.0%} scaled to 10 periods (√t, Gaussian only)": m["var_param"] * np.sqrt(10),
            "Jensen alpha (ann.)": m.get("ab_alpha", np.nan), "Alpha t-stat": m.get("ab_t_alpha", np.nan),
            "R² vs benchmark": m.get("ab_r2", np.nan), "Mean period return": float(pr.mean()),
            "Downside deviation (per period)": rk.downside_deviation(pr, s.rf, ctx.ppy)}})
        st.dataframe(q, width="stretch")
    T.method_box("Risk metrics",
        "Pro-forma portfolio returns (today's weights × aligned asset returns), benchmark returns, risk-free rate.",
        "Weights constant over the sample; cash earns 0%; returns are simple; annualisation by √ppy for volatility and ×ppy for mean "
        "excess return; the sample is representative of the future.",
        "Sharpe = (mean(r) − rf/ppy) / sd(r) · √ppy. Sortino replaces sd by downside deviation √mean(min(r − rf/ppy, 0)²). "
        "Max drawdown = min(W_t / max_{s≤t} W_s − 1). Calmar = CAGR / |MDD|. Beta = Cov(r, r_b)/Var(r_b). Tracking error = sd(r − r_b)·√ppy. "
        "VaR: historical = empirical (1−c) quantile; parametric = −(μ + z·σ); Cornish-Fisher adjusts z for skew & kurtosis. "
        "ES = mean loss beyond VaR.",
        "Higher Sharpe/Sortino/Calmar are better; lower volatility, drawdown, VaR and ES are better.",
        "Backward-looking; a calm sample understates risk. VaR says nothing about how bad losses beyond it can be (ES helps). "
        "Short windows → noisy estimates. Pro-forma ≠ realised history of the actual portfolio.",
        formula=r"\mathrm{Sharpe}=\frac{\bar r - r_f}{\sigma}\sqrt{ppy},\quad \mathrm{VaR}_c=-Q_{1-c}(r),\quad \mathrm{ES}_c=-E[r\mid r\le Q_{1-c}]")


def _decomp(ctx):
    rc = ctx.rc.copy()
    s = ctx.settings
    rc["w_inv"] = rc.weight / rc.weight.sum()
    rc["ratio"] = rc.pct / rc.w_inv
    t = pd.DataFrame({"Weight (of total)": rc.weight, "Ann. vol": rc.vol_asset, "Marginal contrib. (MCR)": rc.mcr,
                      "Component contrib. (CCR)": rc.ccr, "% of portfolio vol": rc.pct, "Risk ÷ weight": rc.ratio, "Sector": rc.sector})
    t = t.sort_values("% of portfolio vol", ascending=False)
    P = st.column_config.NumberColumn
    st.dataframe(t, width="stretch", column_config={
        "Weight (of total)": P(format="percent"), "Ann. vol": P(format="percent"), "Marginal contrib. (MCR)": P(format="%.3f",
        help="Δ portfolio vol per unit Δ weight: (Σw)ᵢ/σ_p"), "Component contrib. (CCR)": P(format="percent", help="wᵢ·MCRᵢ — sums to portfolio vol."),
        "% of portfolio vol": P(format="percent"), "Risk ÷ weight": P(format="%.2f", help=">1: contributes more risk than its share of capital.")})
    st.caption(f"CCRs sum to the portfolio volatility of {ctx.metrics['model_vol']:.2%} (check: {rc.ccr.sum():.2%}). "
               "A stock's share of risk is NOT its share of capital.")
    c1, c2 = st.columns(2)
    cmp_ = pd.DataFrame({"Share of invested capital": rc.w_inv, "Share of portfolio risk": rc.pct}).sort_values("Share of portfolio risk", ascending=False)
    c1.plotly_chart(ch.grouped_bars(cmp_, 330, ".0%", "Capital share vs risk share", [T.C["muted"], T.C["red"]]), width="stretch")
    sr = ctx.sector_rc.copy()
    sr["w_inv"] = sr.weight / sr.weight.sum()
    c2.plotly_chart(ch.grouped_bars(sr[["w_inv", "pct"]].rename(columns={"w_inv": "Share of invested capital", "pct": "Share of portfolio risk"}),
                                    330, ".0%", "By sector", [T.C["muted"], T.C["red"]]), width="stretch")
    # factor view
    w = ctx.w.values
    c3, c4 = st.columns(2)
    if "beta" in ctx.metrics and ctx.bench_ret is not None:
        mv = float(ctx.bench_ret.var(ddof=1) * ctx.ppy)
        sp = rk.systematic_split(w, ctx.betas.values, ctx.cov.values, mv)
        c3.plotly_chart(ch.donut(["Systematic (market beta)", "Idiosyncratic / sector-specific"],
                                 [sp["systematic_var"], sp["idio_var"]], 300, "Factor view: share of portfolio variance",
                                 [T.C["blue"], T.C["amber"]]), width="stretch")
        c3.caption(f"Single-factor split vs {s.benchmark}: market exposure explains {sp['systematic_share']:.0%} of variance. "
                   "Only a market factor is supported; sector contribution is shown in the chart above.")
    dr = rk.diversification_ratio(w, ctx.cov.values)
    k = c4.columns(3)
    k[0].metric("Diversification ratio", f"{dr:.2f}", help="Weighted-average stock volatility ÷ portfolio volatility. 1 = no diversification benefit.")
    k[1].metric("Effective # of positions", f"{rk.effective_n(w):.1f}", help="1/Σw² — the number of equal-sized positions with the same concentration.")
    k[2].metric("Effective # of risk bets", f"{rk.effective_n(rc.pct.values.clip(0)):.1f}", help="Same measure applied to risk shares.")
    c4.caption("If effective risk bets is far below the number of holdings, a few names drive portfolio risk.")
    T.method_box("Risk decomposition",
        "Current weights wᵢ (of total value, cash excluded from the vector) and the annualised sample covariance matrix Σ.",
        "Risk is measured as portfolio volatility σ_p = √(wᵀΣw); covariance is stable over the horizon of interest.",
        "Euler decomposition: MCRᵢ = (Σw)ᵢ/σ_p; CCRᵢ = wᵢ·MCRᵢ; ΣᵢCCRᵢ = σ_p; %ᵢ = CCRᵢ/σ_p. Sector contribution = sum of CCR in the sector. "
        "Systematic variance = (wᵀβ)²·σ_m².",
        "A 'Risk ÷ weight' above 1 flags holdings that add more risk than their capital share.",
        "Covariance is estimated with error and varies by window; negative CCR means the holding currently reduces portfolio risk.",
        formula=r"\sigma_p=\sqrt{w^\top\Sigma w},\; \mathrm{CCR}_i=w_i\frac{(\Sigma w)_i}{\sigma_p},\; \sum_i \mathrm{CCR}_i=\sigma_p")


def _corr(ctx):
    daily = ctx.daily_full
    c = st.columns([3, 1.3, 1.3])
    pick = c[0].multiselect("Holdings", list(daily.columns), default=list(daily.columns), key="corr_pick")
    win = c[1].selectbox("Window (trading days)", ["60", "126", "252", "504", "All"], index=3, key="corr_win")
    thr = c[2].slider("High-correlation threshold", 0.4, 0.95, 0.7, 0.05, key="corr_thr")
    if len(pick) < 2:
        st.info("Select at least two holdings."); return
    d = daily[pick] if win == "All" else daily[pick].tail(int(win))
    corr = d.corr()
    st.plotly_chart(ch.heatmap(corr, -1, 1, 440 if len(pick) > 8 else 360, title=f"Pairwise correlation ({len(d)} daily observations)"), width="stretch")
    avg = rk.avg_pairwise_corr(corr)
    st.caption(f"Average pairwise correlation: **{avg:.2f}**. Daily returns on common dates. Blue = negative, red = strongly positive.")
    a, b = st.columns(2)
    hp = rk.high_corr_pairs(corr, thr)
    a.markdown(f"**Highly correlated pairs (≥ {thr:.2f})**")
    if len(hp):
        a.dataframe(hp, hide_index=True, width="stretch", column_config={"Correlation": st.column_config.NumberColumn(format="%.2f")})
    else:
        a.success("No pairs above the threshold.")
    w = ctx.w / ctx.w.sum()
    dv = rk.diversifier_table(corr, w)
    b.markdown("**Diversification contribution** (lowest average correlation first)")
    b.dataframe(dv, hide_index=True, width="stretch", column_config={"Avg corr to others": st.column_config.NumberColumn(format="%.2f"),
                                                                    "Weight": st.column_config.NumberColumn(format="percent")})
    st.markdown("### Rolling correlation")
    r1, r2 = st.columns([1, 3])
    rw = r1.selectbox("Rolling window", [30, 60, 126, 252], index=1, key="corr_roll")
    mode = r1.radio("Show", ["Average pairwise", "Specific pair"], key="corr_roll_mode")
    if mode == "Average pairwise":
        if len(daily) > rw + 5:
            r2.plotly_chart(ch.lines(rk.rolling_avg_corr(daily[pick], rw).to_frame(), 300, ".2f"), width="stretch")
    else:
        pa = r1.selectbox("Asset A", pick, 0, key="rc_a"); pb = r1.selectbox("Asset B", pick, min(1, len(pick) - 1), key="rc_b")
        if pa != pb and len(daily) > rw + 5:
            r2.plotly_chart(ch.lines(daily[pa].rolling(rw).corr(daily[pb]).dropna().rename(f"{pa}/{pb}").to_frame(), 300, ".2f"), width="stretch")
    T.method_box("Correlation analysis", "Aligned daily simple returns of selected holdings.",
        "Linear dependence is adequate; sample correlation approximates the future.",
        "Pearson correlation of returns over the chosen window; rolling versions use a trailing window (no look-ahead).",
        "Pairs near +1 move together (little diversification); near 0 or negative diversify.",
        "Correlations are unstable, estimated with noise, and rise sharply in market stress (tail dependence is not captured).")


def _dd(ctx):
    pr, br = ctx.port_ret, ctx.bench_ret
    m = ctx.metrics
    k = st.columns(4)
    k[0].metric("Current drawdown", T.pct(m["current_dd"]), help="Distance below the running peak today.")
    k[1].metric("Maximum drawdown", T.pct(m["mdd"]))
    if "b_mdd" in m:
        k[2].metric("Benchmark current DD", T.pct(m["b_current_dd"])); k[3].metric("Benchmark max DD", T.pct(m["b_mdd"]))
    d = {"Portfolio": rk.drawdown_series(pr)}
    if br is not None and br.notna().sum() > 10:
        d[ctx.settings.benchmark] = rk.drawdown_series(br.dropna())
    st.plotly_chart(ch.drawdown_fig(d, 320), width="stretch")
    ep = rk.drawdown_episodes(pr)
    if len(ep):
        e = ep.copy()
        e["Status"] = np.where(e["Recovery"].isna(), "Underwater", "Recovered")
        st.markdown("**Largest drawdown episodes** (periods = return periods at the selected frequency)")
        st.dataframe(e, hide_index=True, width="stretch", column_config={
            "Depth": st.column_config.NumberColumn(format="percent"), "Peak": st.column_config.DateColumn(), "Trough": st.column_config.DateColumn(),
            "Recovery": st.column_config.DateColumn()})
        uw = e[e.Status == "Underwater"]
        if len(uw):
            r = uw.iloc[0]
            st.warning(f"Currently underwater since {r.Peak.date()} — {int(r['Periods to trough'] + (len(pr) - 1 - pr.index.get_loc(r.Trough)))} periods without a new high.")
    T.method_box("Drawdown analysis", "Pro-forma portfolio return series.", "Peaks are measured within the lookback window only.",
        "Wealth index W_t = Π(1+r); drawdown = W_t/max W − 1; an episode runs from a peak to the next new high.",
        "Depth shows severity, 'periods to recover' shows how long capital stayed impaired.",
        "Window-dependent: a short window cannot show earlier, deeper drawdowns.")

"""Module 9 — Monte Carlo simulation."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlib import montecarlo as mc, optimization as op, garch as gm
from .. import theme as T, charts as ch, state

METHODS = {"Normal (multivariate)": "normal", "Fat-tailed (Student-t)": "student_t", "Historical block bootstrap": "bootstrap"}


@st.cache_data(show_spinner="Simulating…", max_entries=16)
def _sim(method, V, days, n, mu, sig, nu, hist, seed, thr):
    return mc.simulate(method, V, days, n, mu, sig, nu, hist, seed, 60, thr)


def render(ctx):
    st.title("Monte Carlo Simulation")
    if ctx.ret.empty:
        st.error("No return history."); return
    s = ctx.settings; w = ctx.w.values; V = ctx.total_value
    pr_d = pd.Series(ctx.daily_full.values @ w, index=ctx.daily_full.index)
    c = st.columns(5)
    hz = c[0].selectbox("Horizon", list(mc.HORIZONS), index=3, key="mc_hz")
    n = c[1].select_slider("Simulations", [1000, 2000, 5000, 10000, 20000, 50000], 10000, key="mc_n")
    meths = c[2].multiselect("Methods", list(METHODS), default=list(METHODS)[:2], key="mc_m")
    thr = c[3].slider("Drawdown breach level", 5, 60, 20, 5, key="mc_dd") / 100
    nu = c[4].slider("t d.o.f. ν", 3, 15, 5, 1, key="mc_nu", help="Lower = fatter tails.")
    d = st.columns(3)
    drift = d[0].selectbox("Expected return", ["Shrunk historical", "Zero excess (= risk-free)", "Manual"], key="mc_drift")
    volsrc = d[1].selectbox("Volatility", ["Historical (lookback)", "EWMA (current)", "GARCH forecast", "Manual"], key="mc_vol")
    cov = ctx.cov
    mu_assets = op.shrunk_mu(ctx.ret, ctx.ppy, 0.5)
    w_cash = ctx.cash / V
    if drift == "Shrunk historical":
        mu_p = float(w @ mu_assets.values + w_cash * s.rf)
    elif drift == "Zero excess (= risk-free)":
        mu_p = s.rf
    else:
        mu_p = d[2].number_input("Portfolio expected return % p.a.", -30.0, 60.0, 8.0, 0.5, key="mc_mu") / 100
    hist_vol = float(np.sqrt(w @ cov.values @ w))
    sig = hist_vol
    try:
        if volsrc == "EWMA (current)": sig = float(gm.ewma_vol(pr_d, s.ewma_lambda).iloc[-1])
        elif volsrc == "GARCH forecast":
            g = state.garch_cached(pr_d, "normal", 20); sig = float(np.sqrt(np.mean(g.forecast_daily_vol ** 2)))
        elif volsrc == "Manual": sig = d[2].number_input("Volatility % p.a.", 1.0, 100.0, hist_vol * 100, 0.5, key="mc_sig") / 100
    except Exception as e:  # noqa: BLE001
        st.warning(f"{volsrc} unavailable ({e}); using historical volatility.")
    days = mc.HORIZONS[hz]
    st.caption(f"Assumptions: start value {T.money(V, s.currency)} (incl. cash) · expected return {mu_p:.1%} p.a. · volatility {sig:.1%} p.a. · {days} trading days · "
               "constant current weights (daily rebalanced), cash earns the risk-free rate in the drift, no flows/costs/taxes. Normal/t methods have no volatility clustering.")
    if not meths:
        st.info("Select at least one method."); return
    res = {}
    for m_ in meths:
        try:
            res[m_] = _sim(METHODS[m_], V, days, n, mu_p, sig, float(nu), pr_d.values, 123, thr)
        except Exception as e:  # noqa: BLE001
            st.warning(f"{m_}: {e}")
    if not res: return
    rows = {}
    for m_, r in res.items():
        S = r.stats
        rows[m_] = {"Expected terminal value": S["mean"], "Median": S["median"], "5th pct": S["p5"], "25th pct": S["p25"], "75th pct": S["p75"],
                    "95th pct": S["p95"], "P(loss)": S["prob_loss"], f"P(drawdown ≥ {thr:.0%})": S["prob_dd"], "VaR 95% (terminal)": S["var95"], "ES 95% (terminal)": S["es95"]}
    tb = pd.DataFrame(rows).T
    st.dataframe(tb, width="stretch", column_config={c_: st.column_config.NumberColumn(format="%,.0f" if "pct" in c_ or "value" in c_ or "Median" in c_ or "V" in c_ and "(" in c_ else "percent")
                                                     for c_ in tb})
    first = list(res)[0]
    a, b = st.columns(2)
    fig = go.Figure()
    for i, (m_, r) in enumerate(res.items()):
        fig.add_trace(go.Histogram(x=r.terminal, nbinsx=80, histnorm="probability", name=m_, opacity=0.55, marker_color=T.SEQ[i]))
    fig.add_vline(x=V, line_dash="dash", line_color=T.C["muted"], annotation_text="start")
    ch.style(fig, 340, True, f"Distribution of ending portfolio value ({hz})"); fig.update_layout(barmode="overlay", hovermode="closest")
    fig.update_xaxes(tickformat=",.0f"); a.plotly_chart(fig, width="stretch")
    r0 = res[first]
    f2 = go.Figure()
    x = r0.band_t
    for lo, hi, al in [(0, 4, 0.15), (1, 3, 0.3)]:
        f2.add_trace(go.Scatter(x=x, y=r0.bands[hi], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        f2.add_trace(go.Scatter(x=x, y=r0.bands[lo], fill="tonexty", fillcolor=f"rgba(76,154,255,{al})", line=dict(width=0), name="5–95%" if lo == 0 else "25–75%"))
    for j in range(min(25, len(r0.paths_sample))):
        f2.add_trace(go.Scatter(x=np.arange(days + 1), y=r0.paths_sample[j], line=dict(width=0.6, color="rgba(157,167,179,0.35)"), showlegend=False, hoverinfo="skip"))
    f2.add_trace(go.Scatter(x=x, y=r0.bands[2], name="Median", line=dict(color=T.C["amber"], width=2)))
    ch.style(f2, 340, True, f"Sample paths and percentile fan — {first}"); f2.update_xaxes(title="Trading days"); f2.update_yaxes(tickformat=",.0f")
    b.plotly_chart(f2, width="stretch")
    if "Fat-tailed (Student-t)" in res and "Normal (multivariate)" in res:
        rn, rt = res["Normal (multivariate)"].stats, res["Fat-tailed (Student-t)"].stats
        st.markdown(f"**Normal vs fat tails.** Same mean and volatility; the t-distribution (ν={nu}) puts the 5th percentile at {T.compact_money(rt['p5'], s.currency)} vs "
                    f"{T.compact_money(rn['p5'], s.currency)} and the drawdown-breach probability at {rt['prob_dd']:.1%} vs {rn['prob_dd']:.1%}. "
                    "Over long horizons, i.i.d. fat tails mostly wash out in terminal values — the difference shows up more in drawdowns.")
    st.markdown(f"**Reading the result ({first}).** Under these assumptions there is a {r0.stats['prob_loss']:.0%} chance of ending below today's value over {hz}, "
                f"a 90% range of {T.compact_money(r0.stats['p5'], s.currency)} to {T.compact_money(r0.stats['p95'], s.currency)}, and a {r0.stats['prob_dd']:.0%} chance of a ≥{thr:.0%} drawdown on the way.")
    T.method_box("Monte Carlo simulation",
        "Weights, covariance, expected return and volatility (selectable source), horizon, simulation count, ν, number of seeds fixed at 123 for reproducibility.",
        "Daily i.i.d. returns; constant weights; with constant weights the portfolio return is a linear combination of asset returns, so normal/t simulation at portfolio level "
        "equals the full multivariate simulation (t uses common chi-square mixing, scaled to equal variance). No parameter uncertainty or volatility clustering.",
        "Normal: r=μ/252+σ/√252·z. Student-t: z=t_ν·√((ν−2)/ν). Bootstrap: 10-day blocks sampled from historical pro-forma returns, optionally re-centred on the chosen drift. "
        "Value path = V₀·Π(1+r). Drawdown per path vs running peak.",
        "Percentiles describe the spread of outcomes if the assumptions held; the median is not a forecast.",
        "Outputs are only as good as μ and σ; a 1-year simulation of a 2-year estimated mean is weakly informative; real crises show clustering and jumps that normal/t i.i.d. omit; the bootstrap inherits the sample's drift unless re-centred.",
        formula=r"V_T=V_0\prod_{t=1}^{T}(1+r_t),\; r_t\sim\mathcal N(\mu/252,\sigma^2/252)")

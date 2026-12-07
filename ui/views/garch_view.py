"""Module 4 — Volatility & GARCH."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlib import garch as gm
from .. import theme as T, charts as ch, state


def series_options(ctx):
    """Daily return series available for modelling (no synthetic substitution)."""
    d = {}
    if not ctx.daily_full.empty:
        d["Portfolio (pro-forma)"] = pd.Series(ctx.daily_full.values @ ctx.w.values, index=ctx.daily_full.index)
        for t in ctx.daily_full.columns:
            d[t] = ctx.daily_full[t]
    if ctx.bench_daily_full is not None:
        d[f"Benchmark ({ctx.settings.benchmark})"] = ctx.bench_daily_full
    return d


def render(ctx):
    st.title("Volatility & GARCH")
    opts = series_options(ctx)
    if not opts:
        st.error("No return history."); return
    c = st.columns([2, 1.2, 1.2, 1.2, 1.2])
    name = c[0].selectbox("Series", list(opts), key="g_series")
    dist = c[1].selectbox("Innovations", ["normal", "t"], key="g_dist", help="Student-t allows fat tails.")
    hz = c[2].selectbox("Forecast horizon (days)", [1, 5, 10, 20], index=3, key="g_hz")
    lam = c[3].slider("EWMA λ", 0.80, 0.99, 0.94, 0.01, key="g_lam")
    hw = c[4].selectbox("Historical window", [21, 63, 126], key="g_hw")
    r = opts[name].dropna()
    st.caption(f"GARCH is always fitted on DAILY returns ({len(r)} observations, {r.index[0].date()} → {r.index[-1].date()}) "
               "regardless of the global frequency setting.")
    try:
        g = state.garch_cached(r, dist, max(hz, 20))
    except Exception as e:  # noqa: BLE001
        st.warning(f"GARCH could not be estimated: {e}")
        return
    hv = gm.hist_vol(r, hw); ew = gm.ewma_vol(r, lam); cv = g.cond_vol
    hist_1y = float(r.tail(252).std() * np.sqrt(252))
    # --- KPIs
    k = st.columns(5)
    k[0].metric("GARCH vol (now)", T.pct(cv.iloc[-1]), help="Model-estimated annualised conditional volatility today.")
    k[1].metric(f"Forecast ({hz}d avg)", T.pct(g.horizon_vol[hz]))
    k[2].metric("Hist. 1Y realised", T.pct(hist_1y))
    k[3].metric("EWMA", T.pct(ew.iloc[-1]))
    k[4].metric("Long-run vol", T.pct(g.long_run_vol), help="√(ω/(1−α−β)) annualised; undefined if non-stationary.")
    # --- main chart
    fig = go.Figure()
    show = r.index[-756:]
    for s_, nm, col in [(hv, f"Historical {hw}d", T.C["muted"]), (ew, f"EWMA λ={lam:.2f}", T.C["amber"]), (cv, "GARCH conditional", T.C["blue"])]:
        s_ = s_.reindex(show).dropna()
        fig.add_trace(go.Scatter(x=s_.index, y=s_, name=nm, line=dict(width=1.5, color=col)))
    fut = pd.bdate_range(r.index[-1] + pd.Timedelta(days=1), periods=hz)
    fig.add_trace(go.Scatter(x=fut, y=g.forecast_hi[:hz], line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=fut, y=g.forecast_lo[:hz], fill="tonexty", fillcolor="rgba(76,154,255,0.2)", line=dict(width=0),
                             name="90% simulation band"))
    fig.add_trace(go.Scatter(x=fut, y=g.forecast_daily_vol[:hz], name="GARCH forecast", line=dict(width=2, dash="dot", color=T.C["blue"])))
    if np.isfinite(g.long_run_vol):
        fig.add_hline(y=g.long_run_vol, line_dash="dash", line_color=T.C["green"], annotation_text="GARCH long-run")
    ch.style(fig, 380, True, "Annualised volatility: historical vs EWMA vs GARCH (last 3 years) and forecast", yfmt=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("The band reflects innovation uncertainty given the fitted parameters (1,000 simulations); parameter-estimation uncertainty is not included.")

    cA, cB = st.columns(2)
    # clustering
    rr = r.reindex(show)
    f2 = go.Figure()
    f2.add_trace(go.Bar(x=rr.index, y=rr, marker_color=T.C["blue"], name="Return"))
    f2.add_trace(go.Scatter(x=rr.index, y=2 * cv.reindex(show) / np.sqrt(252), line=dict(color=T.C["red"], width=1), name="+2σ (GARCH)"))
    f2.add_trace(go.Scatter(x=rr.index, y=-2 * cv.reindex(show) / np.sqrt(252), line=dict(color=T.C["red"], width=1), showlegend=False))
    ch.style(f2, 320, True, "Volatility clustering: returns with ±2σ GARCH band", yfmt=".1%")
    cA.plotly_chart(f2, width="stretch")
    sq = (r ** 2); acf = [sq.autocorr(l) for l in range(1, 21)]
    f3 = go.Figure(go.Bar(x=list(range(1, 21)), y=acf, marker_color=T.C["amber"]))
    bound = 1.96 / np.sqrt(len(r)); f3.add_hline(y=bound, line_dash="dash", line_color=T.C["muted"]); f3.add_hline(y=-bound, line_dash="dash", line_color=T.C["muted"])
    ch.style(f3, 320, False, "Autocorrelation of squared returns (bars beyond dashed lines = clustering)", yfmt=".2f")
    f3.update_xaxes(title="Lag (days)")
    cB.plotly_chart(f3, width="stretch")
    st.caption(f"ARCH-LM test p-value = {g.arch_lm_p:.4f} → " + ("significant volatility clustering." if g.arch_lm_p < 0.05 else "weak evidence of clustering."))

    # forecast table + params
    a, b = st.columns(2)
    a.markdown("**Forecast (annualised, average over horizon)**")
    a.dataframe(pd.DataFrame({"Horizon (days)": list(g.horizon_vol), "GARCH forecast": list(g.horizon_vol.values())}),
                hide_index=True, width="stretch", column_config={"GARCH forecast": st.column_config.NumberColumn(format="percent")})
    b.markdown("**Estimated parameters**")
    b.dataframe(g.params, width="stretch", column_config={"Estimate": st.column_config.NumberColumn(format="%.6f"),
                "Std err": st.column_config.NumberColumn(format="%.6f"), "t-stat": st.column_config.NumberColumn(format="%.2f"),
                "p-value": st.column_config.NumberColumn(format="%.4f")})
    (st.success if g.stationary else st.error)(f"Stationarity: {g.stationary_reason}  (α+β = {g.persistence:.4f}; "
                                              f"half-life of a shock ≈ {g.half_life:.1f} days)")
    for n in g.notes + ([] if g.converged else []):
        st.warning(n)
    if T.is_quant():
        st.markdown("**Model diagnostics**")
        st.dataframe(g.diagnostics, hide_index=True, width="stretch", column_config={"p-value": st.column_config.NumberColumn(format="%.4f")})
        st.caption(f"Log-likelihood {g.loglik:.1f} · AIC {g.aic:.1f} · BIC {g.bic:.1f} · obs {g.nobs} · converged: {g.converged}. "
                   "Fitted on returns×100; ω shown in decimal² units.")
    st.markdown("### Interpretation")
    for line in gm.interpret(g, hist_1y, float(ew.iloc[-1]), name):
        st.markdown(f"- {line}")
    # cross-asset ranking
    st.markdown("### Which assets carry the most volatility risk?")
    if len(ctx.daily_full) >= 250:
        ft = state.garch_table_cached(ctx.daily_full.tail(1260), 20)
        h1 = ctx.daily_full.tail(252).std() * np.sqrt(252)
        rk_ = pd.DataFrame({"GARCH 20d forecast": ft, "Realised 1Y": h1, "Weight": ctx.w})
        rk_["Forecast ÷ realised"] = rk_["GARCH 20d forecast"] / rk_["Realised 1Y"]
        rk_["Vol contribution (w×σ_f)"] = rk_["Weight"] * rk_["GARCH 20d forecast"]
        st.dataframe(rk_.sort_values("Vol contribution (w×σ_f)", ascending=False), width="stretch", column_config={
            "GARCH 20d forecast": st.column_config.NumberColumn(format="percent"), "Realised 1Y": st.column_config.NumberColumn(format="percent"),
            "Weight": st.column_config.NumberColumn(format="percent"), "Forecast ÷ realised": st.column_config.NumberColumn(format="%.2f"),
            "Vol contribution (w×σ_f)": st.column_config.NumberColumn(format="percent")})
        st.caption("Forecast ÷ realised > 1 means the model expects higher volatility than the trailing year. Holdings where the fit failed show blank.")
    T.method_box("GARCH(1,1), EWMA and historical volatility",
        "Daily simple returns of the selected series (minimum 250 observations).",
        "Returns have constant mean; conditional variance follows σ²ₜ=ω+αε²ₜ₋₁+βσ²ₜ₋₁; innovations Normal or Student-t; no leverage effect (asymmetry) is modelled.",
        "Quasi-maximum-likelihood via the `arch` package. Forecast: E[σ²ₜ₊ₕ]=σ̄²+(α+β)ʰ⁻¹(σ²ₜ₊₁−σ̄²), σ̄²=ω/(1−α−β). EWMA: σ²ₜ=λσ²ₜ₋₁+(1−λ)r²ₜ₋₁. "
        "Historical: rolling sample standard deviation.",
        "Conditional vol above its long-run level implies expected mean reversion downward, and vice-versa. Persistence α+β near 1 = shocks fade slowly.",
        "Forecasts are statistical estimates, not certainties. Parameters change with the sample; GARCH cannot anticipate jumps from news; no asymmetry; "
        "the uncertainty band excludes parameter uncertainty.",
        formula=r"\sigma_t^2=\omega+\alpha\,\varepsilon_{t-1}^2+\beta\,\sigma_{t-1}^2")

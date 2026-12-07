"""Module 5 — Market Regimes (Markov switching)."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlib import regimes as rg
from .. import theme as T, charts as ch, state
from .garch_view import series_options

COLS = [T.C["green"], T.C["amber"], T.C["red"]]


def render(ctx):
    st.title("Market Regimes")
    opts = series_options(ctx)
    if not opts:
        st.error("No return history."); return
    names = list(opts)
    default = next((i for i, n in enumerate(names) if n.startswith("Benchmark")), 0)
    c = st.columns([2, 1, 1.4, 1.2])
    name = c[0].selectbox("Series", names, index=default, key="rg_series")
    n_obs = len(opts[name].dropna())
    k = c[1].selectbox("Regimes", [2, 3], key="rg_k", help="3 regimes need ≥ 750 observations.")
    sw = c[2].toggle("Allow regime-specific mean", True, key="rg_mean")
    r = opts[name].dropna()
    st.caption(f"Fitted on {n_obs} daily returns ({r.index[0].date()} → {r.index[-1].date()}). Regimes are ordered by estimated variance; "
               "volatility ordering is a label, not a statement about direction.")
    if k == 3 and n_obs < rg.MIN_OBS_3:
        st.warning(f"A 3-regime model needs ≥ {rg.MIN_OBS_3} observations; only {n_obs} available."); return
    try:
        rr = state.regime_cached(r, k, sw, 252, ctx.settings.rf)
    except Exception as e:  # noqa: BLE001
        st.warning(f"Regime model could not be estimated: {e}"); return
    for n in rr.notes: st.warning(n)
    hi = rr.labels[-1]
    kp = st.columns(2 + k)
    kp[0].metric("Most likely regime now", rr.current.idxmax(), f"{rr.current.max():.0%} probability", delta_color="off",
                 help="Filtered probability (uses only data up to today — no look-ahead).")
    kp[1].metric(f"P({hi})", f"{rr.current[hi]:.0%}")
    for i, l in enumerate(rr.labels):
        kp[2 + i].metric(f"Expected duration: {l}", f"{rr.durations[l]:.0f} days", help="1/(1−pᵢᵢ) from the transition matrix.")
    cum = (1 + r).cumprod()
    fig = go.Figure(go.Scatter(x=cum.index, y=cum, line=dict(color=T.C["text"], width=1.3), name="Cumulative growth of 1"))
    ch.regime_shading(fig, rr.hard, rr.labels, COLS[:k] if k == 2 and False else ([COLS[0], COLS[2]] if k == 2 else COLS))
    ch.style(fig, 340, False, "Historical regime classification (smoothed, full-sample) — green low-vol" + (", amber medium, red high-vol" if k == 3 else ", red high-vol"))
    st.plotly_chart(fig, width="stretch")
    a, b = st.columns(2)
    fp = go.Figure()
    cols = [COLS[0], COLS[2]] if k == 2 else COLS
    for i, l in enumerate(rr.labels):
        fp.add_trace(go.Scatter(x=rr.filtered.index, y=rr.filtered[l], stackgroup="p", name=l, line=dict(width=0.5, color=cols[i])))
    ch.style(fp, 300, True, "Regime probabilities (filtered — no look-ahead)", yfmt=".0%")
    a.plotly_chart(fp, width="stretch")
    b.plotly_chart(ch.heatmap(rr.P, 0, 1, 300, ".1%", [[0, "#1C2128"], [1, T.C["blue"]]], "Transition probabilities (row = from, column = to)"), width="stretch")
    s = rr.stats
    cmp_ = pd.DataFrame({"Ann. return": s["Ann. return (arith)"], "Ann. volatility": s["Ann. volatility"]})
    c1, c2 = st.columns(2)
    c1.plotly_chart(ch.grouped_bars(cmp_, 300, ".0%", "Realised return and volatility by regime", [T.C["green"], T.C["red"]]), width="stretch")
    c2.markdown("**Regime characteristics (realised, by most-likely classification)**")
    show = s.copy(); show["Return character"] = [rg.drift_text(s.loc[l], l) for l in s.index]
    c2.dataframe(show, width="stretch", column_config={"Share of time": st.column_config.NumberColumn(format="percent"),
        "Ann. return (arith)": st.column_config.NumberColumn(format="percent"), "Ann. volatility": st.column_config.NumberColumn(format="percent"),
        "Sharpe (ann.)": st.column_config.NumberColumn(format="%.2f"), "Worst period": st.column_config.NumberColumn(format="percent"),
        "Avg realised run": st.column_config.NumberColumn(format="%.1f"), "t-stat of mean": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Return character is tested separately from volatility: a high-volatility regime is only called negative-drift if its mean return is statistically "
               "distinguishable from zero (|t| ≥ 1.65).")
    st.markdown("### Interpretation")
    for line in rg.interpret(rr, name): st.markdown(f"- {line}")
    nxt = rr.next_probs
    st.markdown(f"- One-period-ahead probabilities: " + ", ".join(f"{l} {nxt[l]:.0%}" for l in rr.labels) + ".")
    if T.is_quant():
        st.markdown("**Fitted model parameters**")
        st.dataframe(rr.model_params, width="stretch")
        st.caption(f"Log-likelihood {rr.loglik:.1f}; converged: {rr.converged}. Parameters are per daily return in % units.")
    T.method_box("Markov regime switching",
        "Daily returns of the selected series (≥250 obs for 2 regimes; ≥750 for 3).",
        "Returns are Normal within each regime with regime-specific mean and variance; the regime follows a first-order Markov chain with constant transition probabilities.",
        "Maximum likelihood with the Hamilton filter (statsmodels MarkovRegression, 30 random starts). Filtered probabilities use data to t only (used for 'now'). "
        "Smoothed probabilities use the full sample (used for the historical timeline, therefore NOT valid for backtesting). Regimes sorted by variance.",
        "Probabilities near 50% = the model is unsure; high persistence (pᵢᵢ near 1) = long regimes.",
        "Regimes are statistical constructs; results are sensitive to sample, start values and number of regimes; transition probabilities are assumed constant; "
        "short regimes may reflect outliers; no guarantee of out-of-sample usefulness.",
        formula=r"r_t=\mu_{S_t}+\sigma_{S_t}\varepsilon_t,\quad P(S_t=j\mid S_{t-1}=i)=p_{ij}")

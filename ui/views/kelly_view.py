"""Module 7 — Kelly Criterion & position sizing."""
import numpy as np
import pandas as pd
import streamlit as st

from quantlib import kelly as ky, optimization as op
from .. import theme as T, charts as ch


def _warn():
    st.warning("**Kelly sizing is an input-sensitive heuristic, not a trading instruction.** Full Kelly assumes your expected return and volatility are exactly right. "
               "Expected returns are estimated with a very large standard error (σ/√years), so Kelly allocations can be extreme and swing wildly with small input changes. "
               "Practitioners use fractional Kelly (¼–½) plus hard position limits.")


def render(ctx):
    st.title("Position Sizing — Kelly Criterion")
    _warn()
    tabs = st.tabs(["Portfolio holdings", "Single asset (manual)", "Discrete bet"])
    with tabs[0]: _holdings(ctx)
    with tabs[1]: _single(ctx)
    with tabs[2]: _discrete(ctx)
    T.method_box("Kelly criterion",
        "Expected return μ, covariance Σ, risk-free rate r (or win probability p and payoff b for a discrete bet), current weights, position cap.",
        "Log-wealth maximisation; returns i.i.d.; μ and Σ are known exactly; continuous rebalancing; no costs; borrowing/short limits applied as constraints.",
        "Continuous: f* = Σ⁻¹(μ−r); single asset (μ−r)/σ². Growth g(f)=r+fᵀ(μ−r)−½fᵀΣf. Fraction c scales f*. Discrete: f*=(bp−(1−p))/b. "
        "Drawdown odds (diffusion approx.): P(ever falling to x of capital)=x^(2/c−1).",
        "Full Kelly maximises long-run growth but with severe volatility; half-Kelly captures ~75% of the growth with far smaller drawdowns. Above 2× Kelly, growth is negative.",
        "Extreme sensitivity to μ; ignores parameter uncertainty, fat tails, liquidity and correlation instability; joint Kelly with correlated assets can recommend large offsetting positions.",
        formula=r"f^*=\Sigma^{-1}(\mu-r),\qquad g(f)=r+f^\top(\mu-r)-\tfrac12 f^\top\Sigma f")


def _holdings(ctx):
    if len(ctx.risk_tickers) < 2:
        st.info("Need at least two holdings with history."); return
    tk = ctx.risk_tickers; rf = ctx.settings.rf; ppy = ctx.ppy
    c = st.columns([1.8, 1.4, 1.2, 1.2, 1.2])
    fr_lab = c[0].radio("Kelly fraction", ["Full (1×)", "Half (½)", "Quarter (¼)", "Custom"], index=1, horizontal=True, key="k_fr")
    fr = {"Full (1×)": 1.0, "Half (½)": 0.5, "Quarter (¼)": 0.25}.get(fr_lab)
    if fr is None: fr = c[1].slider("Custom fraction", 0.05, 1.5, 0.35, 0.05, key="k_cust")
    cap = c[2].number_input("Max position %", 1.0, 100.0, 10.0, 1.0, key="k_cap") / 100
    joint = c[3].toggle("Joint (multi-asset)", False, key="k_joint", help="Uses the covariance matrix; otherwise each stock is sized independently.")
    shr = c[4].slider("μ shrinkage", 0.0, 1.0, 0.5, 0.05, key="k_shr")
    mu = op.shrunk_mu(ctx.ret, ppy, shr)
    st.markdown("**Expected returns** — override any estimate (blank = use shrunk historical)")
    ov = st.data_editor(pd.DataFrame({"Ticker": tk, "Estimated μ": mu.values, "Override μ": np.nan}), hide_index=True, key="k_ov", width="stretch",
                        disabled=["Ticker", "Estimated μ"], column_config={"Estimated μ": st.column_config.NumberColumn(format="percent"),
                        "Override μ": st.column_config.NumberColumn("Override μ (decimal, e.g. 0.12)", format="%.3f")})
    mu = pd.Series(np.where(ov["Override μ"].notna(), ov["Override μ"], ov["Estimated μ"]), index=tk)
    cov = op.ledoit_wolf_cov(ctx.ret, ppy)
    cur = ctx.w.copy()
    tbl = ky.position_table(tk, mu, cov, rf, cur, fr, cap, joint)
    max_inv = st.slider("Max total invested %", 20, 100, 100, 5, key="k_inv") / 100
    tot = tbl["Suggested (capped)"].sum()
    if tot > max_inv:
        tbl["Suggested (capped)"] *= max_inv / tot
        tbl["Suggested − current"] = tbl["Suggested (capped)"] - tbl["Current"]
        st.caption(f"Capped suggestions summed to {tot:.0%}; scaled to {max_inv:.0%}.")
    show = tbl.drop(columns=["Excess/σ²"]) if joint else tbl
    P = st.column_config.NumberColumn
    st.dataframe(show, width="stretch", column_config={c_: P(format="percent") for c_ in show})
    full = tbl["Full Kelly"].values
    sug = tbl["Suggested (capped)"].values
    gr = {"Current allocation": ky.growth_rate(cur.values, mu.values, cov.values, rf),
          "Suggested (capped)": ky.growth_rate(sug, mu.values, cov.values, rf),
          f"{fr:.2f}× Kelly (uncapped)": ky.growth_rate(np.clip(fr * full, 0, None), mu.values, cov.values, rf),
          "Full Kelly (uncapped, long-only)": ky.growth_rate(np.clip(full, 0, None), mu.values, cov.values, rf)}
    vol = {"Current allocation": np.sqrt(cur.values @ cov.values @ cur.values), "Suggested (capped)": np.sqrt(sug @ cov.values @ sug),
           f"{fr:.2f}× Kelly (uncapped)": np.sqrt(np.clip(fr * full, 0, None) @ cov.values @ np.clip(fr * full, 0, None)),
           "Full Kelly (uncapped, long-only)": np.sqrt(np.clip(full, 0, None) @ cov.values @ np.clip(full, 0, None))}
    gdf = pd.DataFrame({"Expected log growth (p.a.)": gr, "Volatility": vol,
                        "Gross exposure": {"Current allocation": cur.sum(), "Suggested (capped)": sug.sum(),
                                           f"{fr:.2f}× Kelly (uncapped)": np.clip(fr * full, 0, None).sum(), "Full Kelly (uncapped, long-only)": np.clip(full, 0, None).sum()}})
    st.dataframe(gdf, width="stretch", column_config={c_: st.column_config.NumberColumn(format="percent") for c_ in gdf})
    st.caption("Growth is E[log wealth] per year under YOUR inputs, remainder in cash at the risk-free rate. Full-Kelly gross exposure above 100% implies leverage.")
    over = tbl[(tbl["Current"] > tbl["Full Kelly"].clip(lower=0)) & (tbl["Current"] > 0)]
    if len(over):
        st.warning("Current weight exceeds full Kelly (under these inputs) for: " + ", ".join(over.index) + ". Revisit the expected-return assumption before concluding anything.")
    yrs = len(ctx.ret) / ppy
    se = pd.Series({t: ky.mu_standard_error(float(np.sqrt(cov.loc[t, t])), yrs) for t in tk})
    sens = pd.DataFrame({"μ − 1 SE → Kelly": [ky.kelly_single(mu[t] - se[t], np.sqrt(cov.loc[t, t]), rf) for t in tk],
                         "Kelly at μ": [ky.kelly_single(mu[t], np.sqrt(cov.loc[t, t]), rf) for t in tk],
                         "μ + 1 SE → Kelly": [ky.kelly_single(mu[t] + se[t], np.sqrt(cov.loc[t, t]), rf) for t in tk],
                         "SE of μ": se.values}, index=tk)
    st.markdown("**Sensitivity to the expected-return estimate** (single-asset Kelly)")
    st.dataframe(sens, width="stretch", column_config={c_: st.column_config.NumberColumn(format="percent") for c_ in sens})
    st.caption(f"With {yrs:.1f} years of data, the standard error of each stock's mean return is typically {se.median():.0%} per year — larger than most plausible edges. "
               "Look how far Kelly moves within ±1 SE.")
    if T.is_quant():
        c = ky.drawdown_hit_prob
        st.dataframe(pd.DataFrame({"Fraction of Kelly": [0.25, 0.5, 1.0, 1.5], "P(ever lose 50%)": [c(f, 0.5) for f in (0.25, 0.5, 1.0, 1.5)],
                                   "P(ever lose 30%)": [c(f, 0.7) for f in (0.25, 0.5, 1.0, 1.5)]}), hide_index=True,
                     column_config={"P(ever lose 50%)": st.column_config.NumberColumn(format="percent"), "P(ever lose 30%)": st.column_config.NumberColumn(format="percent")})
        st.caption("Diffusion approximation with exactly-known parameters; true odds are worse when μ is overestimated.")


def _single(ctx):
    c = st.columns(5); rf = ctx.settings.rf
    mu = c[0].number_input("Expected return % p.a.", -50.0, 100.0, 12.0, 0.5, key="ks_mu") / 100
    sg = c[1].number_input("Volatility % p.a.", 1.0, 150.0, 25.0, 1.0, key="ks_sg") / 100
    cur = c[2].number_input("Current allocation %", 0.0, 200.0, 10.0, 1.0, key="ks_cur") / 100
    cap = c[3].number_input("Max allocation %", 1.0, 200.0, 15.0, 1.0, key="ks_cap") / 100
    fr = c[4].slider("Kelly fraction", 0.1, 1.5, 0.5, 0.05, key="ks_fr")
    f = ky.kelly_single(mu, sg, rf); sug = min(max(fr * f, 0), cap)
    k = st.columns(5)
    k[0].metric("Full Kelly", T.pct(f)); k[1].metric(f"{fr:.2f}× Kelly", T.pct(fr * f)); k[2].metric("Suggested (capped)", T.pct(sug))
    k[3].metric("Current − suggested", T.pct(cur - sug), delta_color="off")
    k[4].metric("Growth at suggested", T.pct(ky.growth_rate(np.array([sug]), np.array([mu]), np.array([[sg ** 2]]), rf), 2))
    g = lambda x: ky.growth_rate(np.array([x]), np.array([mu]), np.array([[sg ** 2]]), rf)  # noqa: E731
    xs = np.linspace(0, max(2.2 * max(f, 0.05), cur * 1.2, 0.3), 80)
    d = pd.DataFrame({"Expected log growth": [g(x) for x in xs]}, index=xs)
    fig = ch.lines(d, 300, ".1%", title="Growth rate vs allocation (peak = full Kelly; past 2× it falls below the risk-free rate)")
    fig.update_xaxes(tickformat=".0%"); fig.add_vline(x=cur, line_dash="dash", line_color=T.C["amber"], annotation_text="current")
    if f > 0: fig.add_vline(x=f, line_dash="dot", line_color=T.C["green"], annotation_text="full Kelly")
    st.plotly_chart(fig, width="stretch")
    if f <= 0: st.info("Expected return does not exceed the risk-free rate: Kelly allocation is zero.")
    else: st.caption(f"Chance of ever losing 50% of this position's capital at {fr:.2f}× Kelly (diffusion approx.): {ky.drawdown_hit_prob(fr, 0.5):.1%}.")


def _discrete(ctx):
    c = st.columns(4)
    p = c[0].slider("Win probability", 0.05, 0.95, 0.55, 0.01, key="kd_p"); b = c[1].number_input("Payoff ratio b (win per 1 risked)", 0.1, 20.0, 1.0, 0.1, key="kd_b")
    cur = c[2].number_input("Current stake % of capital", 0.0, 100.0, 5.0, 1.0, key="kd_cur") / 100
    fr = c[3].slider("Kelly fraction", 0.1, 1.0, 0.5, 0.05, key="kd_fr")
    f = ky.kelly_discrete(p, b); st_ = max(fr * f, 0)
    g = lambda x: p * np.log(1 + b * x) + (1 - p) * np.log(1 - x) if 0 <= x < 1 else float("nan")  # noqa: E731
    k = st.columns(4); k[0].metric("Full Kelly stake", T.pct(max(f, 0))); k[1].metric("Fractional stake", T.pct(st_))
    k[2].metric("Growth/bet at fractional", T.pct(g(st_), 2)); k[3].metric("Growth/bet at current", T.pct(g(cur), 2))
    if f <= 0: st.info("No edge: p·b ≤ 1−p, so Kelly says do not bet.")
    st.caption("Probability and payoff are strategy-level inputs from you (e.g., a trade-idea hit rate) — they are not estimated by this app.")

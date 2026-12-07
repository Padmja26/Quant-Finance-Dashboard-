"""Module 6 — Portfolio Optimization & Black–Litterman."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from quantlib import optimization as op, blacklitterman as bl, risk as rk
from .. import theme as T, charts as ch, state


def _constraints(ctx, w0) -> op.Constraints:
    c = st.columns(6)
    mode = c[0].selectbox("Mode", ["Long-only", "Long/short"], key="op_mode")
    mn = c[1].number_input("Min weight %", 0.0, 20.0, 0.0, 0.5, key="op_min", disabled=mode != "Long-only") / 100
    mx = c[2].number_input("Max weight %", 1.0, 100.0, 20.0, 1.0, key="op_max") / 100
    ms = c[3].number_input("Max sector %", 5.0, 100.0, 40.0, 5.0, key="op_sec") / 100
    use_to = c[4].checkbox("Limit turnover", False, key="op_to_on")
    to = c[5].number_input("Max one-way turnover %", 1.0, 100.0, 30.0, 5.0, key="op_to", disabled=not use_to) / 100
    ls = mode == "Long/short"
    extra = st.columns(2) if ls else []
    msh = extra[0].number_input("Max short per name %", 0.0, 50.0, 10.0, 1.0, key="op_short") / 100 if ls else 0.1
    gross = extra[1].number_input("Max gross exposure %", 100.0, 300.0, 150.0, 10.0, key="op_gross") / 100 if ls else 1.5
    return op.Constraints(min_w=mn, max_w=mx, long_only=not ls, max_short=msh, max_gross=gross,
                          sector_labels=ctx.sectors.values, max_sector=ms, max_turnover=to if use_to else None, w0=w0)


def _views_objs():
    return [bl.View(**v) for v in st.session_state.views]


def render(ctx):
    st.title("Portfolio Optimization & Black–Litterman")
    T.explain("Optimisation works on the equity sleeve (weights sum to 100%; cash is held outside). Expected returns are the weakest input, so they are "
              "shrunk toward the cross-sectional average and weights are bounded to avoid extreme allocations.")
    tickers = ctx.risk_tickers
    if len(tickers) < 3:
        st.warning("At least three holdings with price history are needed."); return
    s = ctx.settings; ppy = ctx.ppy; rf = s.rf
    w_cur = (ctx.w / ctx.w.sum()).values
    a = st.columns([1.6, 1, 1.5, 1.5])
    src = a[0].selectbox("Expected-return source", ["Shrunk historical", "Black–Litterman posterior"], key="op_src")
    shr = a[1].slider("Shrinkage", 0.0, 1.0, 0.5, 0.05, key="op_shr", help="0 = raw historical means; 1 = every asset gets the average return.")
    covm = a[2].selectbox("Covariance", ["Ledoit-Wolf shrinkage", "Sample"], key="op_cov")
    cov = op.ledoit_wolf_cov(ctx.ret, ppy) if covm.startswith("Ledoit") else ctx.cov
    cons = _constraints(ctx, w_cur)
    issue = op.feasibility_issue(len(tickers), cons)
    if issue:
        st.error(issue); return

    # ---- BL machinery (parameters from BL tab, with defaults)
    delta = st.session_state.get("bl_delta", 2.5); tau = st.session_state.get("bl_tau", 0.05)
    mk = st.session_state.get("bl_mkt", "Current portfolio")
    w_mkt = w_cur if mk == "Current portfolio" else np.full(len(tickers), 1 / len(tickers))
    pi = bl.equilibrium_returns(cov, w_mkt, delta)
    views = _views_objs()
    try:
        P, Q, cf = bl.build_PQ(views, list(tickers), ctx.sectors, w_mkt, rf)
        post = bl.posterior(pi, cov, P, Q, cf, tau)
    except Exception as e:  # noqa: BLE001
        st.error(f"Black–Litterman views invalid: {e}"); views = []; P = Q = cf = np.zeros(0); post = bl.posterior(pi, cov, np.zeros((0, len(tickers))), np.zeros(0), np.zeros(0), tau)
    mu_hist = op.shrunk_mu(ctx.ret, ppy, shr)
    mu_bl = post["mu"] + rf
    mu = mu_hist if src == "Shrunk historical" else mu_bl
    mu = pd.Series(mu.values, index=tickers)

    tabs = st.tabs(["Compare portfolios", "Black–Litterman"])
    with tabs[0]:
        W = {"Current": w_cur, "Equal-weight": np.full(len(tickers), 1 / len(tickers))}
        flags = []
        for nm, fn in [("Minimum variance", lambda: op.min_variance(cov, cons)), ("Maximum Sharpe", lambda: op.max_sharpe(mu, cov, rf, cons)),
                       ("Risk parity", lambda: op.risk_parity(cov, cons)),
                       ("Black–Litterman", lambda: op.mean_variance_utility(post["mu"].values, cov.values, delta, cons))]:
            w, ok, msg = fn()
            if w is None:
                flags.append(f"{nm}: {msg}"); continue
            if not ok: flags.append(f"{nm}: optimiser did not fully converge ({msg}).")
            W[nm] = w
        for f in flags: st.warning(f)
        if "Black–Litterman" in W and not views:
            st.caption("Black–Litterman portfolio shown with NO views = reverse-optimised equilibrium under your constraints (add views in the next tab).")
        cmp_ = op.compare_portfolios(W, mu, cov, ctx.ret, rf, ppy, ctx.sectors)
        st.dataframe(cmp_, width="stretch", column_config={
            "Expected return": st.column_config.NumberColumn(format="percent"), "Volatility": st.column_config.NumberColumn(format="percent"),
            "Sharpe": st.column_config.NumberColumn(format="%.2f"), "Max drawdown (in-sample)": st.column_config.NumberColumn(format="percent"),
            "Eff. # names": st.column_config.NumberColumn(format="%.1f"), "Max weight": st.column_config.NumberColumn(format="percent"),
            "Top-3 risk share": st.column_config.NumberColumn(format="percent")})
        st.caption(f"Expected returns come from: **{src}** (annual). Max drawdown is in-sample with constant weights — it flatters optimised portfolios. "
                   "Sharpe uses the same μ for all portfolios, so differences reflect weights only.")
        # frontier
        ef = op.efficient_frontier(mu.values, cov.values, cons, 25)
        fig = go.Figure()
        if len(ef): fig.add_trace(go.Scatter(x=ef.vol, y=ef.ret, mode="lines", name="Efficient frontier (constrained)", line=dict(color=T.C["muted"], width=2)))
        fig.add_trace(go.Scatter(x=np.sqrt(np.diag(cov.values)), y=mu.values, mode="markers+text", text=tickers, textposition="top center",
                                 name="Individual stocks", marker=dict(color=T.C["grid"], size=7, line=dict(color=T.C["muted"], width=1)), textfont=dict(size=9, color=T.C["muted"])))
        for i, (nm, w) in enumerate(W.items()):
            st_ = op.portfolio_stats(w, mu.values, cov.values, rf)
            fig.add_trace(go.Scatter(x=[st_["vol"]], y=[st_["ret"]], mode="markers", name=nm, marker=dict(size=13, symbol="diamond", color=T.SEQ[i % len(T.SEQ)], line=dict(color="white", width=1))))
        ch.style(fig, 400, True, "Efficient frontier", yfmt=".0%"); fig.update_xaxes(tickformat=".0%", title="Volatility"); fig.update_layout(hovermode="closest")
        st.plotly_chart(fig, width="stretch")
        c1, c2 = st.columns(2)
        pick = c1.multiselect("Weights to compare", list(W), default=["Current", "Minimum variance", "Maximum Sharpe"] if "Maximum Sharpe" in W else ["Current"], key="op_pick")
        if pick:
            wd = pd.DataFrame({p: W[p] for p in pick}, index=tickers)
            c1.plotly_chart(ch.grouped_bars(wd, 340, ".0%", "Portfolio weights"), width="stretch")
            sd = pd.DataFrame({p: pd.Series(W[p], index=tickers).groupby(ctx.sectors.values).sum() for p in pick})
            c2.plotly_chart(ch.grouped_bars(sd, 340, ".0%", "Sector allocation"), width="stretch")
            rcd = pd.DataFrame({p: pd.Series(rk.risk_decomposition(W[p], cov.values)["pct"], index=tickers) for p in pick})
            st.plotly_chart(ch.grouped_bars(rcd, 300, ".0%", "Risk contribution (share of portfolio volatility)"), width="stretch")
        with st.expander("Weight table & turnover vs current"):
            full = pd.DataFrame(W, index=tickers)
            st.dataframe(full, width="stretch", column_config={c: st.column_config.NumberColumn(format="percent") for c in full})
            st.dataframe(pd.Series({k: 0.5 * np.abs(v - w_cur).sum() for k, v in W.items()}, name="One-way turnover vs current").to_frame(),
                         width="stretch", column_config={"One-way turnover vs current": st.column_config.NumberColumn(format="percent")})
        T.method_box("Mean-variance optimisation, risk parity",
            "Annual expected returns μ (shrunk historical or BL posterior), annual covariance Σ (Ledoit-Wolf or sample), constraints.",
            "Investor cares about mean and variance; Σ and μ estimated from the lookback window are the true parameters (they are not).",
            "SciPy SLSQP. Min-variance: min wᵀΣw. Max-Sharpe: max (μᵀw−r_f)/√(wᵀΣw). Risk parity: min Σᵢ(RCᵢ−1/n)². Constraints: Σw=1, per-name bounds, sector cap, "
            "turnover (via auxiliary variables), gross cap for long/short. Frontier = min-variance for target returns. μ shrinkage: (1−λ)μ̂+λ·mean(μ̂).",
            "Compare risk and diversification first; treat expected-return-based portfolios as hypotheses.",
            "Optimisers amplify estimation error (error maximisation); in-sample metrics overstate future results; no transaction costs, taxes or liquidity limits; "
            "SLSQP may find local optima for non-convex objectives.",
            formula=r"\min_w\; w^\top\Sigma w\ \ \text{s.t. } \textstyle\sum w=1,\; w_{\min}\le w_i\le w_{\max}")
    with tabs[1]:
        _bl_tab(ctx, cov, pi, post, views, P, Q, cf, cons, delta, tau, w_mkt)


def _bl_tab(ctx, cov, pi, post, views, P, Q, cf, cons, delta, tau, w_mkt):
    tickers = list(ctx.risk_tickers); rf = ctx.settings.rf
    st.markdown("### 1 · Equilibrium prior")
    a = st.columns(3)
    a[0].slider("Risk aversion δ", 1.0, 6.0, 2.5, 0.1, key="bl_delta", help="Higher δ → larger implied returns for a given risk. 2.5 is a common default.")
    a[1].slider("Uncertainty scale τ", 0.01, 0.25, 0.05, 0.01, key="bl_tau", help="Scales the uncertainty of the prior; smaller τ → views move the prior less.")
    a[2].selectbox("'Market' portfolio", ["Current portfolio", "Equal weight"], key="bl_mkt",
                   help="No market caps are available, so the equilibrium portfolio is a proxy.")
    if st.session_state.settings["benchmark"] in st.session_state.prices.columns and ctx.bench_ret is not None:
        d_est = bl.implied_risk_aversion(ctx.bench_ret.dropna(), rf, ctx.ppy)
        st.caption(f"For reference, δ implied by the benchmark over the lookback is {d_est:.1f} (clamped to 1–10); short samples make this unstable.")
    st.markdown("### 2 · Your views")
    t_ = st.columns([1.6, 1.4, 1.4, 1, 1.2, 0.8])
    kinds = {"Asset A outperforms asset B": "relative", "Asset A absolute return": "absolute",
             "Sector outperforms the portfolio": "sector_vs_bench", "Sector absolute return": "sector_abs"}
    kd = t_[0].selectbox("View type", list(kinds), key="bl_kind"); kind = kinds[kd]
    secs = sorted(set(ctx.sectors.values))
    A = B = SEC = None
    if kind in ("relative", "absolute"):
        A = t_[1].selectbox("Asset A", tickers, key="bl_a")
        if kind == "relative": B = t_[2].selectbox("Asset B", [x for x in tickers if x != A], key="bl_b")
    else:
        SEC = t_[1].selectbox("Sector", secs, key="bl_s")
    q = t_[3].number_input("Return % p.a.", -50.0, 50.0, 5.0, 0.5, key="bl_q", help="Outperformance (relative views) or total return (absolute views), annualised.") / 100
    cfd = t_[4].slider("Confidence", 0.05, 0.95, 0.5, 0.05, key="bl_c")
    if t_[5].button("Add view", key="bl_add", type="primary"):
        st.session_state.views.append(dict(kind=kind, q=q, confidence=cfd, asset_a=A, asset_b=B, sector=SEC)); st.rerun()
    st.caption("Examples: *A outperforms B by 5%* → relative, +5%. *IT outperforms the portfolio by 3%* → sector-vs-portfolio, +3%. "
               "*Financials underperform* → sector-vs-portfolio with a negative return. Confidence 5% ≈ ignore, 95% ≈ near-certain.")
    for i, v in enumerate(views):
        c1, c2 = st.columns([8, 1]); c1.markdown(f"**View {i + 1}** — {v.describe()} · confidence {v.confidence:.0%}")
        if c2.button("Remove", key=f"bl_del{i}"): st.session_state.views.pop(i); st.rerun()
    if not views:
        st.info("No views yet — the posterior equals the equilibrium prior.")
    st.markdown("### 3 · Results")
    free = cons
    w_prior, ok0, _ = op.mean_variance_utility(pi.values, cov.values, delta, cons)
    w_post, ok1, _ = op.mean_variance_utility(post["mu"].values, cov.values, delta, cons)
    if w_prior is None or w_post is None:
        st.error("Optimisation infeasible under current constraints."); return
    tbl = pd.DataFrame({"Prior π (total)": pi + rf, "Posterior μ (total)": post["mu"] + rf}, index=tickers)
    tbl["Shift"] = tbl["Posterior μ (total)"] - tbl["Prior π (total)"]
    tbl["Weight: prior"] = w_prior; tbl["Weight: BL"] = w_post; tbl["Δ weight"] = w_post - w_prior
    tbl["Weight: current"] = (ctx.w / ctx.w.sum()).values
    st.dataframe(tbl, width="stretch", column_config={c: st.column_config.NumberColumn(format="percent" if "eight" in c or c in ("Shift",) or "π" in c or "μ" in c else "%.2f") for c in tbl})
    st.caption("Returns are annual and include the risk-free rate. 'Weight: prior' = constrained optimum using equilibrium returns only; 'Weight: BL' adds your views under the same constraints.")
    if len(views):
        vd = bl.view_diagnostics(views, P, Q, pi, post["mu"], cf, rf)
        st.dataframe(vd, hide_index=True, width="stretch", column_config={c: st.column_config.NumberColumn(format="percent") for c in vd.columns[1:]})
        st.markdown("**How your views influenced the allocation**")
        for line in bl.explain_influence(views, vd, pd.Series(w_prior, index=tickers), pd.Series(w_post, index=tickers)):
            st.markdown(f"- {line}")
    wd = pd.DataFrame({"Prior (no views)": w_prior, "Black–Litterman": w_post, "Current": (ctx.w / ctx.w.sum()).values}, index=tickers)
    st.plotly_chart(ch.grouped_bars(wd, 340, ".0%", "Weights", [T.C["muted"], T.C["blue"], T.C["amber"]]), width="stretch")
    if T.is_quant():
        st.markdown("**Quant detail** — view matrix P, Q and Ω")
        if len(views):
            st.dataframe(pd.DataFrame(P, columns=tickers, index=[f"View {i+1}" for i in range(len(views))]), width="stretch")
            st.dataframe(pd.DataFrame({"Q (excess/relative)": Q, "Confidence": cf, "Ω_kk": np.diag(post["omega"])}), width="stretch")
        st.caption(f"τ = {tau}, δ = {delta}.")
    T.method_box("Black–Litterman",
        "Covariance Σ, equilibrium ('market') weights, risk aversion δ, scale τ, views (P, Q) and confidences.",
        "Equilibrium returns are those that make the market portfolio optimal; views are noisy signals combined with the prior in Bayesian fashion; confidence maps to view variance Ωₖₖ=(1/cₖ−1)·pₖ(τΣ)pₖᵀ.",
        "π=δΣw_mkt; μ_BL=π+τΣPᵀ(PτΣPᵀ+Ω)⁻¹(Q−Pπ). Absolute views are converted to excess returns (Q−r_f). Sector views use within-sector weights proportional to the 'market' weights; "
        "sector-vs-portfolio uses (sector weights − market weights). Final weights maximise μ_BLᵀw−(δ/2)wᵀΣw subject to your constraints.",
        "Compare the posterior with the prior: only the assets touched by your views (and correlated ones) move. Low confidence = small shift.",
        "'Market' weights are a proxy (no market caps); results depend on δ, τ and the confidence mapping; views are assumed independent; constraints can dominate when views are strong.",
        formula=r"\mu_{BL}=\pi+\tau\Sigma P^\top(P\tau\Sigma P^\top+\Omega)^{-1}(Q-P\pi)")

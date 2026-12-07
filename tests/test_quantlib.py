"""Numerical sanity tests for the model layer. Run:  pytest -q"""
import io
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quantlib import risk as rk, optimization as op, blacklitterman as bl, kelly, montecarlo as mc, stress
from quantlib import garch, regimes, data as dt
from quantlib.portfolio import Settings, build_context, proforma_series
from quantlib.returns import resample_prices

rng = np.random.default_rng(0)


@pytest.fixture(scope="module")
def ctx():
    h, _ = dt.parse_holdings("data/sample_holdings.csv")
    p, _ = dt.parse_prices("data/sample_prices.csv")
    return build_context(h, p, Settings(cash=500_000)), h, p


# ---------------------------------------------------------------- risk metrics
def test_var_cvar_historical():
    r = pd.Series(np.linspace(-0.05, 0.05, 1001))
    v, c = rk.var_cvar(r, 0.95)
    assert v == pytest.approx(0.045, abs=1e-3) and c > v


def test_parametric_var_matches_formula():
    r = pd.Series(rng.normal(0.0005, 0.01, 200_000))
    v, c = rk.var_cvar(r, 0.99, "parametric")
    assert v == pytest.approx(-(0.0005 - 2.3263 * 0.01), abs=5e-4)
    assert c > v
    vh, ch = rk.var_cvar(r, 0.99, "historical")
    assert vh == pytest.approx(v, abs=1e-3) and ch == pytest.approx(c, abs=1.5e-3)


def test_cornish_fisher_reduces_to_normal_for_gaussian():
    r = pd.Series(rng.normal(0, 0.01, 300_000))
    assert rk.var_cvar(r, 0.99, "cornish-fisher")[0] == pytest.approx(rk.var_cvar(r, 0.99, "parametric")[0], abs=3e-4)


def test_max_drawdown_known():
    r = pd.Series([0.1, -0.2, 0.05, -0.1, 0.3], index=pd.bdate_range("2024-01-01", periods=5))
    w = np.cumprod(1 + r.values); peak = np.maximum.accumulate(np.concatenate([[1], w]))[1:]
    assert rk.max_drawdown(r) == pytest.approx((w / peak - 1).min())
    ep = rk.drawdown_episodes(r)
    assert ep.loc[0, "Depth"] == pytest.approx(rk.max_drawdown(r))


def test_sharpe_annualisation():
    r = pd.Series(rng.normal(0.001, 0.01, 5000))
    assert rk.sharpe(r, 0.0, 252) == pytest.approx(r.mean() / r.std() * np.sqrt(252))
    assert rk.ann_vol(r, 252) == pytest.approx(r.std() * np.sqrt(252))


def test_beta_and_alpha():
    m = pd.Series(rng.normal(0, 0.01, 3000)); e = pd.Series(rng.normal(0, 0.004, 3000))
    p = 0.0002 + 1.3 * m + e
    ab = rk.alpha_beta(p, m, 0.0, 252)
    assert ab["beta"] == pytest.approx(1.3, abs=0.05) and ab["alpha"] == pytest.approx(0.0002 * 252, abs=0.03)
    assert rk.beta(p, m) == pytest.approx(ab["beta"], abs=1e-6)


def test_risk_decomposition_sums_to_vol():
    A = rng.normal(size=(500, 6)); cov = np.cov(A, rowvar=False) * 252
    w = rng.dirichlet(np.ones(6))
    d = rk.risk_decomposition(w, cov)
    assert d["ccr"].sum() == pytest.approx(d["vol"]) and d["pct"].sum() == pytest.approx(1.0)
    # numerical derivative check: MCR_i = d sigma / d w_i
    eps = 1e-6
    for i in range(6):
        w2 = w.copy(); w2[i] += eps
        num = (np.sqrt(w2 @ cov @ w2) - d["vol"]) / eps
        assert d["mcr"][i] == pytest.approx(num, rel=1e-3)


def test_weight_not_equal_risk_share(ctx):
    c = ctx[0]
    assert not np.allclose(c.rc["pct"].values, (c.rc["weight"] / c.rc["weight"].sum()).values, atol=0.01)
    assert c.rc["pct"].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- portfolio context
def test_context_vol_consistency(ctx):
    c = ctx[0]
    assert c.metrics["vol"] == pytest.approx(c.metrics["model_vol"], rel=1e-9)   # series vol == sqrt(w'Σw)
    assert c.metrics["beta"] == pytest.approx(float(c.betas.values @ c.w.values), rel=1e-9)
    assert c.holdings["weight"].sum() + c.cash / c.total_value == pytest.approx(1.0)


def test_alignment_uses_common_dates(ctx):
    c = ctx[0]
    assert not c.ret.isna().any().any() and len(c.ret) <= 504


def test_weekly_frequency_changes_ppy(ctx):
    _, h, p = ctx
    c = build_context(h, p, Settings(cash=0, freq="Weekly", lookback=756))
    assert c.ppy == 52 and c.metrics["vol"] == pytest.approx(c.port_ret.std() * np.sqrt(52))


def test_no_lookahead_in_resample():
    idx = pd.bdate_range("2024-01-01", periods=30); s = pd.DataFrame({"A": np.arange(1, 31.0)}, index=idx)
    w = resample_prices(s, "Weekly")
    assert all(v in s["A"].values for v in w["A"].values)  # period-end observed values only


# ---------------------------------------------------------------- data layer
def test_parse_holdings_validation():
    csv = "ticker,qty,avg_cost\naaa,10,5\naaa,10,7\nbbb,-5,3\nccc,x,2\n"
    df, rep = dt.parse_holdings(io.StringIO(csv))
    assert list(df.ticker) == ["AAA"] and df.quantity.iloc[0] == 20 and df.avg_price.iloc[0] == pytest.approx(6.0)
    assert len(rep.warnings) >= 2


def test_parse_holdings_missing_cols():
    _, rep = dt.parse_holdings(io.StringIO("foo,bar\n1,2\n"))
    assert rep.errors


def test_parse_prices_flags_gap_and_split():
    idx = pd.bdate_range("2024-01-01", periods=60)
    a = np.linspace(100, 110, 60); a[30:] = a[30:] / 2   # 2:1 split
    b = np.linspace(50, 55, 60).astype(float); b[10:20] = np.nan  # gap of 10 -> only 5 ffilled
    csv = pd.DataFrame({"Date": idx, "A": a, "B": b}).to_csv(index=False)
    p, rep = dt.parse_prices(io.StringIO(csv))
    assert any("split" in w for w in rep.warnings) and any("gap" in w for w in rep.warnings)
    p2, rep2 = dt.parse_prices(io.StringIO(csv), auto_adjust_splits=True)
    assert abs(p2["A"].pct_change().abs().max()) < 0.05
    assert p.B.iloc[10:15].notna().all() and p.B.iloc[16:20].isna().all()   # no silent long fill


# ---------------------------------------------------------------- optimisation
@pytest.fixture(scope="module")
def mv(ctx):
    c = ctx[0]; return op.ledoit_wolf_cov(c.ret, 252), op.shrunk_mu(c.ret, 252, 0.5), c


def test_constraints_respected(mv):
    cov, mu, c = mv
    w0 = (c.w / c.w.sum()).values
    cons = op.Constraints(min_w=0.02, max_w=0.15, sector_labels=c.sectors.values, max_sector=0.35, w0=w0, max_turnover=0.25)
    for w, ok, _ in (op.min_variance(cov, cons), op.max_sharpe(mu, cov, 0.06, cons), op.risk_parity(cov, cons)):
        assert w.sum() == pytest.approx(1, abs=1e-6)
        assert w.min() >= 0.02 - 1e-6 and w.max() <= 0.15 + 1e-6
        sec = pd.Series(w).groupby(c.sectors.values).sum()
        assert sec.max() <= 0.35 + 1e-6
        assert 0.5 * np.abs(w - w0).sum() <= 0.25 + 1e-5


def test_minvar_beats_equal_weight(mv):
    cov, _, _ = mv
    w, ok, _ = op.min_variance(cov, op.Constraints(max_w=1.0))
    n = len(cov); eq = np.full(n, 1 / n)
    assert w @ cov.values @ w <= eq @ cov.values @ eq + 1e-12


def test_risk_parity_equalises_contributions(mv):
    cov, _, _ = mv
    w, ok, _ = op.risk_parity(cov, op.Constraints(max_w=1.0))
    pct = rk.risk_decomposition(w, cov.values)["pct"]
    assert np.abs(pct - 1 / len(w)).max() < 2e-3


def test_max_sharpe_dominates_minvar_in_sharpe(mv):
    cov, mu, _ = mv
    c = op.Constraints(max_w=0.3)
    a = op.portfolio_stats(op.max_sharpe(mu, cov, 0.06, c)[0], mu.values, cov.values, 0.06)["sharpe"]
    b = op.portfolio_stats(op.min_variance(cov, c)[0], mu.values, cov.values, 0.06)["sharpe"]
    assert a >= b - 1e-9


def test_efficient_frontier_monotone(mv):
    cov, mu, _ = mv
    ef = op.efficient_frontier(mu.values, cov.values, op.Constraints(max_w=0.3), 12)
    assert (np.diff(ef["vol"]) >= -1e-6).all() and (np.diff(ef["ret"]) >= -1e-9).all()


def test_infeasible_detected():
    assert op.feasibility_issue(5, op.Constraints(max_w=0.1)) is not None


# ---------------------------------------------------------------- Black-Litterman
def test_bl_no_views_recovers_market_weights(mv):
    cov, _, c = mv
    wm = (c.w / c.w.sum()).values
    pi = bl.equilibrium_returns(cov, wm, 2.5)
    post = bl.posterior(pi, cov, np.zeros((0, len(wm))), np.zeros(0), np.zeros(0))
    free = op.Constraints(long_only=False, max_short=10, max_w=10, max_gross=100)
    w, ok, _ = op.mean_variance_utility(post["mu"].values, cov.values, 2.5, free)
    assert np.abs(w - wm).max() < 1e-4


def test_bl_high_confidence_matches_view(mv):
    cov, _, c = mv
    wm = (c.w / c.w.sum()).values; t = list(cov.index)
    pi = bl.equilibrium_returns(cov, wm, 2.5)
    v = [bl.View("relative", 0.05, 0.99, t[0], t[3])]
    P, Q, cf = bl.build_PQ(v, t, c.sectors, wm, 0.06)
    post = bl.posterior(pi, cov, P, Q, cf, 0.05)
    assert (P @ post["mu"].values)[0] == pytest.approx(0.05, abs=2e-3)
    low = bl.build_PQ([bl.View("relative", 0.05, 0.01, t[0], t[3])], t, c.sectors, wm, 0.06)
    post_low = bl.posterior(pi, cov, low[0], low[1], low[2], 0.05)
    assert abs((P @ post_low["mu"].values)[0] - P[0] @ pi.values) < 0.01   # ignorable view barely moves prior


def test_bl_sector_view_rows_sum(mv):
    cov, _, c = mv
    wm = (c.w / c.w.sum()).values
    P, Q, _ = bl.build_PQ([bl.View("sector_vs_bench", 0.03, 0.5, sector="IT")], list(cov.index), c.sectors, wm, 0.06)
    assert P.sum() == pytest.approx(0, abs=1e-12)


# ---------------------------------------------------------------- Kelly
def test_kelly_formulas():
    assert kelly.kelly_single(0.10, 0.20, 0.02) == pytest.approx(0.08 / 0.04)
    assert kelly.kelly_discrete(0.6, 1.0) == pytest.approx(0.2)
    mu = np.array([0.1, 0.12]); cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    f = kelly.kelly_multi(mu, cov, 0.02)
    g = lambda x: kelly.growth_rate(x, mu, cov, 0.02)  # noqa: E731
    assert g(f) >= g(f * 0.8) and g(f) >= g(f * 1.2)       # Kelly maximises growth
    assert g(2 * f) == pytest.approx(0.02, abs=1e-6)       # 2x Kelly -> growth equals rf
    assert kelly.drawdown_hit_prob(1.0, 0.5) == pytest.approx(0.5)


# ---------------------------------------------------------------- Monte Carlo
def test_mc_matches_theory():
    mu, sg, T = 0.08, 0.16, 252
    for m in ("normal", "student_t"):
        r = mc.simulate(m, 100.0, T, 40_000, mu, sg, nu=5, seed=1)
        lr = np.log(r.terminal / 100.0)
        assert lr.std() == pytest.approx(sg, rel=0.05)
        assert r.stats["mean"] == pytest.approx(100 * (1 + mu / 252) ** 252, rel=0.01)
    rt = mc.simulate("student_t", 100.0, T, 40_000, mu, sg, nu=4, seed=1)
    rn = mc.simulate("normal", 100.0, T, 40_000, mu, sg, seed=1)
    assert stats.kurtosis(np.log(rt.terminal)) >= stats.kurtosis(np.log(rn.terminal)) - 0.2


def test_mc_bootstrap_runs():
    h = rng.normal(0.0004, 0.01, 800)
    r = mc.simulate("bootstrap", 100.0, 126, 2000, 0.08, 0.15, hist_returns=h, seed=3)
    assert r.terminal.shape == (2000,) and 0 <= r.stats["prob_loss"] <= 1


# ---------------------------------------------------------------- GARCH / regimes
def _sim_garch(n=3000, om=2e-6, a=0.08, b=0.90, seed=5):
    g = np.random.default_rng(seed); v = om / (1 - a - b); r = np.empty(n)
    for t in range(n):
        e = np.sqrt(v) * g.standard_normal(); r[t] = e; v = om + a * e * e + b * v
    return pd.Series(r, index=pd.bdate_range("2010-01-01", periods=n))


def test_garch_recovers_parameters():
    res = garch.fit_garch(_sim_garch(), "normal", horizon=20, sims=200)
    p = res.params
    assert p.loc["α", "Estimate"] == pytest.approx(0.08, abs=0.03)
    assert p.loc["β", "Estimate"] == pytest.approx(0.90, abs=0.04)
    assert res.stationary and 0.9 < res.persistence < 1.0
    assert res.long_run_vol == pytest.approx(np.sqrt(2e-6 / 0.02 * 252), rel=0.25)
    assert len(res.forecast_daily_vol) == 20 and (res.forecast_lo <= res.forecast_hi).all()


def test_garch_insufficient_data_raises():
    with pytest.raises(ValueError):
        garch.fit_garch(pd.Series(rng.normal(0, 0.01, 100)))


def test_ewma_recursion():
    r = pd.Series(rng.normal(0, 0.01, 500)); e = garch.ewma_vol(r, 0.94)
    assert len(e) == 500 and e.min() > 0


def test_regime_model_separates_vol_states():
    g = np.random.default_rng(1); T = 1500; s = np.zeros(T, int)
    for t in range(1, T):
        s[t] = g.random() < (0.03 if s[t - 1] == 0 else 0.92) if False else (1 - s[t - 1] if g.random() < (0.02 if s[t - 1] == 0 else 0.06) else s[t - 1])
    r = pd.Series(np.where(s == 0, g.normal(0.0006, 0.007, T), g.normal(-0.001, 0.022, T)), index=pd.bdate_range("2015-01-01", periods=T))
    rr = regimes.fit_regimes(r, 2)
    acc = ((rr.hard.values == 1) == (s == 1)).mean()
    assert acc > 0.9 and rr.model_params["σ annualised"].iloc[1] > 1.8 * rr.model_params["σ annualised"].iloc[0]
    assert np.allclose(rr.P.sum(axis=1), 1) and rr.current.sum() == pytest.approx(1)


# ---------------------------------------------------------------- stress
def test_stress_market_shock_equals_beta_weighted_loss(ctx):
    c = ctx[0]
    r = stress.run_scenario(stress.Scenario("m", "Hypothetical", market=-0.2), c.holdings, c.betas, c.total_value, stress.DEFAULT_SENS)
    beta_p = float((c.betas * c.w).sum())
    assert r["pnl_pct_total"] == pytest.approx(-0.2 * beta_p, rel=1e-6)
    assert r["stocks"]["pnl"].sum() == pytest.approx(r["pnl"]) and r["stocks"]["share_of_pnl"].sum() == pytest.approx(1)


def test_stress_replay_uses_actual_data(ctx):
    c, h, p = ctx
    a, b, _ = stress.worst_window(c.daily_full.dot(c.w), 20)
    r = stress.run_scenario(stress.Scenario("replay", "Historical-replay", replay=(a, b)), c.holdings, c.betas, c.total_value,
                            stress.DEFAULT_SENS, prices=p, benchmark="BENCH")
    assert r["pnl"] < 0 and r["bench"] is not None

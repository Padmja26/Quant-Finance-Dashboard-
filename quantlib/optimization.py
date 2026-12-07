"""Constrained portfolio optimisation (SciPy SLSQP).

All weights refer to the EQUITY SLEEVE (fully invested, Σw = 1). Cash is handled outside.
Inputs mu / cov are ANNUAL arithmetic expected returns and annual covariance.

Supported constraints: per-name min/max, long-only or long/short with a gross-exposure cap,
sector cap, and one-way turnover limit vs. current weights. Non-smooth |·| terms are handled with
auxiliary variables so the problem remains smooth for SLSQP.

Estimation-error guards: shrunk expected returns, Ledoit-Wolf covariance, weight bounds.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf

from . import risk as rk


@dataclass
class Constraints:
    min_w: float = 0.0
    max_w: float = 0.25
    long_only: bool = True
    max_short: float = 0.10
    max_gross: float = 1.5
    sector_labels: np.ndarray | None = None
    max_sector: float = 1.0
    max_turnover: float | None = None      # one-way (½Σ|Δw|)
    w0: np.ndarray | None = None


def ledoit_wolf_cov(returns: pd.DataFrame, ppy: int) -> pd.DataFrame:
    lw = LedoitWolf().fit(returns.values)
    return pd.DataFrame(lw.covariance_ * ppy, index=returns.columns, columns=returns.columns)


def shrunk_mu(returns: pd.DataFrame, ppy: int, shrink: float = 0.5) -> pd.Series:
    """Historical mean shrunk toward the cross-sectional average (reduces estimation error)."""
    mu = returns.mean() * ppy
    return (1 - shrink) * mu + shrink * mu.mean()


def feasibility_issue(n: int, c: Constraints) -> str | None:
    lo = c.min_w if c.long_only else -c.max_short
    if n * lo > 1 + 1e-9:
        return f"Infeasible: {n} holdings × min weight {lo:.1%} exceeds 100%."
    if n * c.max_w < 1 - 1e-9:
        return f"Infeasible: {n} holdings × max weight {c.max_w:.1%} is below 100%."
    if c.sector_labels is not None and c.max_sector < 1:
        k = len(set(c.sector_labels))
        if k * c.max_sector < 1 - 1e-9:
            return f"Infeasible: {k} sectors × max sector weight {c.max_sector:.0%} is below 100%."
    return None


def _build(n, c: Constraints, extra_ineq=None):
    use_to = c.max_turnover is not None and c.w0 is not None
    use_gr = not c.long_only
    nz = n + (n if use_to else 0) + (n if use_gr else 0)
    lo = c.min_w if c.long_only else -c.max_short
    bounds = [(lo, c.max_w)] * n
    if use_to:
        bounds += [(0, 2)] * n
    if use_gr:
        bounds += [(0, 3)] * n
    A_eq, b_eq, A_in, b_in = [], [], [], []   # A_in z + b_in >= 0 style: store (a, b) with a·z + b >= 0
    row = np.zeros(nz); row[:n] = 1
    A_eq.append(row); b_eq.append(-1.0)  # a·z + b = 0
    if c.sector_labels is not None and c.max_sector < 1:
        for s in sorted(set(c.sector_labels)):
            a = np.zeros(nz); a[:n] = -(np.asarray(c.sector_labels) == s).astype(float)
            A_in.append(a); b_in.append(c.max_sector)
    off = n
    if use_to:
        for i in range(n):
            a = np.zeros(nz); a[off + i] = 1; a[i] = -1; A_in.append(a); b_in.append(c.w0[i])
            a = np.zeros(nz); a[off + i] = 1; a[i] = 1; A_in.append(a); b_in.append(-c.w0[i])
        a = np.zeros(nz); a[off:off + n] = -1; A_in.append(a); b_in.append(2 * c.max_turnover)
        off += n
    if use_gr:
        for i in range(n):
            a = np.zeros(nz); a[off + i] = 1; a[i] = -1; A_in.append(a); b_in.append(0.0)
            a = np.zeros(nz); a[off + i] = 1; a[i] = 1; A_in.append(a); b_in.append(0.0)
        a = np.zeros(nz); a[off:off + n] = -1; A_in.append(a); b_in.append(c.max_gross)
    for a_n, b in (extra_ineq or []):
        a = np.zeros(nz); a[:n] = a_n; A_in.append(a); b_in.append(b)
    cons = []
    for a, b in zip(A_eq, b_eq):
        cons.append({"type": "eq", "fun": lambda z, a=a, b=b: a @ z + b, "jac": lambda z, a=a: a})
    if A_in:
        A = np.array(A_in); B = np.array(b_in)
        cons.append({"type": "ineq", "fun": lambda z: A @ z + B, "jac": lambda z: A})
    return nz, bounds, cons, use_to, use_gr


def _start_vectors(n, c: Constraints, w_seed):
    starts = [np.full(n, 1 / n)]
    if c.w0 is not None:
        starts.append(np.asarray(c.w0, float))
    if w_seed is not None:
        starts.append(np.asarray(w_seed, float))
    return starts


def _solve(obj, grad, n, c: Constraints, extra_ineq=None, seeds=None):
    nz, bounds, cons, use_to, use_gr = _build(n, c, extra_ineq)
    best, best_val = None, np.inf
    for w_init in _start_vectors(n, c, seeds):
        w_init = np.clip(w_init, bounds[0][0], bounds[0][1])
        z0 = np.zeros(nz); z0[:n] = w_init
        off = n
        if use_to:
            z0[off:off + n] = np.abs(w_init - c.w0); off += n
        if use_gr:
            z0[off:off + n] = np.abs(w_init)
        f = lambda z: obj(z[:n])  # noqa: E731
        def g(z):
            gg = np.zeros(nz); gg[:n] = grad(z[:n]) if grad else 0; return gg
        res = minimize(f, z0, jac=g if grad else None, bounds=bounds, constraints=cons, method="SLSQP",
                       options={"maxiter": 800, "ftol": 1e-12})
        w = res.x[:n]
        feas = abs(w.sum() - 1) < 1e-5 and np.all(w >= bounds[0][0] - 1e-6) and np.all(w <= c.max_w + 1e-6)
        if feas and res.fun < best_val:
            best, best_val = res, res.fun
    if best is None:
        return None, False, "No feasible solution found — loosen constraints."
    return best.x[:n], bool(best.success), best.message


def min_variance(cov, c: Constraints):
    S = np.asarray(cov)
    return _solve(lambda w: w @ S @ w, lambda w: 2 * S @ w, len(S), c)


def max_sharpe(mu, cov, rf, c: Constraints):
    S, m = np.asarray(cov), np.asarray(mu)
    def f(w):
        s = np.sqrt(max(w @ S @ w, 1e-14)); return -(m @ w - rf) / s
    def g(w):
        s = np.sqrt(max(w @ S @ w, 1e-14)); ex = m @ w - rf
        return -(m / s - ex * (S @ w) / s ** 3)
    mv, _, _ = min_variance(cov, c)
    return _solve(f, g, len(S), c, seeds=mv)


def mean_variance_utility(mu, cov, delta, c: Constraints):
    S, m = np.asarray(cov), np.asarray(mu)
    return _solve(lambda w: -(m @ w - 0.5 * delta * w @ S @ w), lambda w: -(m - delta * S @ w),
                  len(S), c)


def risk_parity(cov, c: Constraints):
    S = np.asarray(cov); n = len(S)
    iv = 1 / np.sqrt(np.diag(S)); iv = iv / iv.sum()
    def f(w):
        v = w @ S @ w
        if v <= 1e-14:
            return 1e3
        rc = w * (S @ w) / v
        return float(((rc - 1 / n) ** 2).sum())
    return _solve(f, None, n, c, seeds=iv)


def efficient_frontier(mu, cov, c: Constraints, npts: int = 30):
    S, m = np.asarray(cov), np.asarray(mu); n = len(S)
    wmv, _, _ = min_variance(cov, c)
    wmx, _, _ = _solve(lambda w: -(m @ w), lambda w: -m, n, c)
    if wmv is None or wmx is None:
        return pd.DataFrame(columns=["ret", "vol"])
    r_lo, r_hi = m @ wmv, m @ wmx
    rows = []
    for t in np.linspace(r_lo, r_hi, npts):
        w, ok, _ = _solve(lambda w: w @ S @ w, lambda w: 2 * S @ w, n, c, extra_ineq=[(m, -t)], seeds=wmv)
        if w is not None:
            rows.append((float(m @ w), float(np.sqrt(w @ S @ w))))
    return pd.DataFrame(rows, columns=["ret", "vol"])


def portfolio_stats(w, mu, cov, rf) -> dict:
    w = np.asarray(w); v = float(np.sqrt(w @ np.asarray(cov) @ w)); r = float(np.asarray(mu) @ w)
    return dict(ret=r, vol=v, sharpe=(r - rf) / v if v > 0 else np.nan)


def compare_portfolios(weights: dict, mu: pd.Series, cov: pd.DataFrame, rets: pd.DataFrame, rf: float,
                       ppy: int, sectors: pd.Series) -> pd.DataFrame:
    rows = []
    for name, w in weights.items():
        w = np.asarray(w, float)
        st = portfolio_stats(w, mu.values, cov.values, rf)
        pr = pd.Series(rets.values @ w, index=rets.index)
        dec = rk.risk_decomposition(w, cov.values)
        rows.append(dict(Portfolio=name, **{"Expected return": st["ret"], "Volatility": st["vol"],
                         "Sharpe": st["sharpe"], "Max drawdown (in-sample)": rk.max_drawdown(pr),
                         "Eff. # names": rk.effective_n(w), "Max weight": float(np.max(w)),
                         "Top-3 risk share": float(np.sort(dec["pct"])[::-1][:3].sum())}))
    return pd.DataFrame(rows).set_index("Portfolio")

"""Risk calculations. All functions take simple returns at a given frequency (ppy = periods/year).

Conventions
-----------
* Volatility annualised by sqrt(ppy). Mean return annualised arithmetically (x ppy) for Sharpe/Sortino,
  geometrically for CAGR / Calmar.
* VaR / CVaR are returned as POSITIVE loss fractions of portfolio value over ONE return period.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats


def ann_vol(r: pd.Series, ppy: int) -> float:
    return float(r.std(ddof=1) * np.sqrt(ppy))


def sharpe(r: pd.Series, rf: float, ppy: int) -> float:
    ex = r - rf / ppy
    sd = ex.std(ddof=1)
    return float(ex.mean() / sd * np.sqrt(ppy)) if sd > 0 else float("nan")


def downside_deviation(r: pd.Series, rf: float, ppy: int) -> float:
    d = np.minimum(r - rf / ppy, 0.0)
    return float(np.sqrt((d ** 2).mean()))


def sortino(r: pd.Series, rf: float, ppy: int) -> float:
    dd = downside_deviation(r, rf, ppy)
    return float((r.mean() - rf / ppy) / dd * np.sqrt(ppy)) if dd > 0 else float("nan")


def cagr(r: pd.Series, ppy: int) -> float:
    r = r.dropna()
    tot = float((1 + r).prod())
    return tot ** (ppy / len(r)) - 1 if len(r) and tot > 0 else float("nan")


def drawdown_series(r: pd.Series) -> pd.Series:
    w = (1 + r).cumprod()
    w = pd.concat([pd.Series([1.0], index=[r.index[0] - pd.Timedelta(days=1)]), w])
    return (w / w.cummax() - 1).iloc[1:]


def max_drawdown(r: pd.Series) -> float:
    return float(drawdown_series(r).min())


def calmar(r: pd.Series, ppy: int) -> float:
    mdd = abs(max_drawdown(r))
    return cagr(r, ppy) / mdd if mdd > 0 else float("nan")


def beta(r: pd.Series, rb: pd.Series) -> float:
    d = pd.concat([r, rb], axis=1).dropna()
    v = d.iloc[:, 1].var(ddof=1)
    return float(d.iloc[:, 0].cov(d.iloc[:, 1]) / v) if v > 0 else float("nan")


def alpha_beta(r: pd.Series, rb: pd.Series, rf: float, ppy: int) -> dict:
    """Jensen's alpha via OLS on excess returns; t-stat uses classical OLS standard errors."""
    d = pd.concat([r, rb], axis=1).dropna()
    y = d.iloc[:, 0].values - rf / ppy
    x = d.iloc[:, 1].values - rf / ppy
    n = len(y)
    if n < 20:
        return dict(alpha=np.nan, beta=np.nan, t_alpha=np.nan, r2=np.nan)
    X = np.column_stack([np.ones(n), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    s2 = res @ res / (n - 2)
    cov = s2 * np.linalg.inv(X.T @ X)
    r2 = 1 - (res @ res) / (((y - y.mean()) ** 2).sum())
    return dict(alpha=float(coef[0] * ppy), beta=float(coef[1]),
                t_alpha=float(coef[0] / np.sqrt(cov[0, 0])), r2=float(r2))


def tracking_error(r: pd.Series, rb: pd.Series, ppy: int) -> float:
    d = (r - rb).dropna()
    return float(d.std(ddof=1) * np.sqrt(ppy))


def information_ratio(r: pd.Series, rb: pd.Series, ppy: int) -> float:
    d = (r - rb).dropna()
    sd = d.std(ddof=1)
    return float(d.mean() / sd * np.sqrt(ppy)) if sd > 0 else float("nan")


# ----------------------------------------------------------------------------- VaR / ES
def var_cvar(r: pd.Series, conf: float = 0.95, method: str = "historical") -> tuple[float, float]:
    """Return (VaR, CVaR/ES) as positive loss fractions over one period.

    historical      : empirical quantile / tail mean
    parametric      : Gaussian with sample mean/sd
    cornish-fisher  : Gaussian quantile adjusted for sample skew & excess kurtosis
    """
    r = r.dropna()
    a = 1 - conf
    if method == "historical":
        q = np.quantile(r, a)
        tail = r[r <= q]
        return float(-q), float(-tail.mean()) if len(tail) else float(-q)
    mu, sd = r.mean(), r.std(ddof=1)
    z = stats.norm.ppf(a)
    if method == "parametric":
        var = -(mu + z * sd)
        es = -(mu - sd * stats.norm.pdf(z) / a)
        return float(var), float(es)
    if method == "cornish-fisher":
        s, k = stats.skew(r), stats.kurtosis(r)  # excess
        zc = z + (z ** 2 - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s ** 2 / 36
        var = -(mu + zc * sd)
        # ES via numerical integration of the CF quantile function over the tail
        us = np.linspace(1e-4, a, 400)
        zs = stats.norm.ppf(us)
        zcs = zs + (zs ** 2 - 1) * s / 6 + (zs ** 3 - 3 * zs) * k / 24 - (2 * zs ** 3 - 5 * zs) * s ** 2 / 36
        es = -(mu + sd * np.trapezoid(zcs, us) / (a - 1e-4))
        return float(var), float(max(es, var))
    raise ValueError(method)


def drawdown_episodes(r: pd.Series, top: int = 8) -> pd.DataFrame:
    """Peak→trough→recovery table (counts in return periods)."""
    w = (1 + r).cumprod()
    w = pd.concat([pd.Series([1.0], index=[r.index[0] - pd.Timedelta(days=1)]), w])
    peak = w.cummax()
    dd = w / peak - 1
    eps, in_dd, p_i = [], False, 0
    idx = w.index
    for i in range(1, len(w)):
        if dd.iloc[i] < 0 and not in_dd:
            in_dd, p_i = True, i - 1
        elif dd.iloc[i] == 0 and in_dd:
            seg = dd.iloc[p_i:i]
            t_i = p_i + int(np.argmin(seg.values))
            eps.append((idx[p_i], idx[t_i], idx[i], float(dd.iloc[t_i]), t_i - p_i, i - t_i))
            in_dd = False
    if in_dd:
        seg = dd.iloc[p_i:]
        t_i = p_i + int(np.argmin(seg.values))
        eps.append((idx[p_i], idx[t_i], pd.NaT, float(dd.iloc[t_i]), t_i - p_i, np.nan))
    out = pd.DataFrame(eps, columns=["Peak", "Trough", "Recovery", "Depth", "Periods to trough",
                                     "Periods to recover"])
    if out.empty:
        return out
    out["Total periods"] = out["Periods to trough"] + out["Periods to recover"]
    return out.sort_values("Depth").head(top).reset_index(drop=True)


# ----------------------------------------------------------------------------- decomposition
def risk_decomposition(w: np.ndarray, cov: np.ndarray) -> dict:
    """Euler decomposition of portfolio volatility.

    MCR_i = (Σw)_i / σ_p ;  CCR_i = w_i · MCR_i ;  Σ_i CCR_i = σ_p ;  pct_i = CCR_i / σ_p
    `cov` must be on the same horizon as the volatility you want back (e.g. annualised).
    """
    w = np.asarray(w, float)
    sw = cov @ w
    var = float(w @ sw)
    sigma = np.sqrt(max(var, 0.0))
    if sigma == 0:
        z = np.zeros_like(w)
        return dict(vol=0.0, mcr=z, ccr=z, pct=z)
    mcr = sw / sigma
    ccr = w * mcr
    return dict(vol=sigma, mcr=mcr, ccr=ccr, pct=ccr / sigma)


def systematic_split(w: np.ndarray, betas: np.ndarray, cov: np.ndarray, mkt_var: float) -> dict:
    """Single-factor split of portfolio variance: systematic = (w'β)² σ_m², rest idiosyncratic."""
    tot = float(w @ cov @ w)
    sys_ = float((w @ betas) ** 2 * mkt_var)
    sys_ = min(sys_, tot)
    return dict(total_var=tot, systematic_var=sys_, idio_var=tot - sys_,
                systematic_share=sys_ / tot if tot > 0 else np.nan)


def diversification_ratio(w: np.ndarray, cov: np.ndarray) -> float:
    vols = np.sqrt(np.diag(cov))
    s = np.sqrt(w @ cov @ w)
    return float(w @ vols / s) if s > 0 else float("nan")


def effective_n(weights: np.ndarray) -> float:
    w = np.abs(np.asarray(weights, float))
    s = w.sum()
    if s == 0:
        return float("nan")
    w = w / s
    return float(1 / (w ** 2).sum())


# ----------------------------------------------------------------------------- correlation
def avg_pairwise_corr(corr: pd.DataFrame | np.ndarray) -> float:
    c = np.asarray(corr)
    n = c.shape[0]
    if n < 2:
        return float("nan")
    return float((c.sum() - n) / (n * (n - 1)))


def rolling_avg_corr(rets: pd.DataFrame, window: int) -> pd.Series:
    vals, idx = [], []
    a = rets.values
    for i in range(window, len(rets) + 1):
        c = np.corrcoef(a[i - window:i], rowvar=False)
        vals.append(avg_pairwise_corr(c))
        idx.append(rets.index[i - 1])
    return pd.Series(vals, index=idx, name="Avg pairwise correlation")


def high_corr_pairs(corr: pd.DataFrame, thr: float = 0.7) -> pd.DataFrame:
    rows = []
    cols = corr.columns
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            if corr.iloc[i, j] >= thr:
                rows.append((cols[i], cols[j], float(corr.iloc[i, j])))
    return pd.DataFrame(rows, columns=["A", "B", "Correlation"]).sort_values(
        "Correlation", ascending=False).reset_index(drop=True)


def diversifier_table(corr: pd.DataFrame, w: pd.Series) -> pd.DataFrame:
    """Avg correlation of each holding to the others and to the rest-of-portfolio."""
    out = []
    for t in corr.columns:
        others = [c for c in corr.columns if c != t]
        avg = float(corr.loc[t, others].mean()) if others else np.nan
        out.append((t, avg, float(w.get(t, 0.0))))
    df = pd.DataFrame(out, columns=["Ticker", "Avg corr to others", "Weight"])
    return df.sort_values("Avg corr to others").reset_index(drop=True)

"""Kelly criterion helpers.

Continuous (log-utility) Kelly for risky assets with excess return μ−r and covariance Σ:
    f* = Σ⁻¹ (μ − r)                         (single asset: (μ−r)/σ²)
Growth rate at allocation f:  g(f) = r + fᵀ(μ−r) − ½ fᵀΣf
Discrete bet (win prob p, win b per unit staked, lose 1):   f* = (b·p − (1−p)) / b
Under the diffusion approximation, betting a fraction c of Kelly, the probability of EVER falling to
x·(initial capital) is x^(2/c − 1)  (Thorp). All figures assume the inputs are TRUE parameters — they
are not; μ is estimated with a very large standard error (σ/√years).
"""
from __future__ import annotations
import numpy as np
import pandas as pd


def kelly_single(mu: float, sigma: float, rf: float) -> float:
    return (mu - rf) / sigma ** 2 if sigma > 0 else float("nan")


def kelly_discrete(p: float, b: float) -> float:
    return (b * p - (1 - p)) / b if b > 0 else float("nan")


def kelly_multi(mu: np.ndarray, cov: np.ndarray, rf: float, ridge: float = 1e-8) -> np.ndarray:
    n = len(mu)
    return np.linalg.solve(cov + ridge * np.eye(n), np.asarray(mu) - rf)


def growth_rate(f: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float) -> float:
    f = np.asarray(f, float)
    return float(rf + f @ (np.asarray(mu) - rf) - 0.5 * f @ cov @ f)


def drawdown_hit_prob(fraction_of_kelly: float, x: float = 0.5) -> float:
    """P(ever falling to x of starting capital) at `fraction_of_kelly` of full Kelly (diffusion approx.)."""
    c = fraction_of_kelly
    if c <= 0:
        return 0.0
    e = 2 / c - 1
    return float(min(1.0, x ** e)) if e > 0 else 1.0


def mu_standard_error(sigma: float, years: float) -> float:
    return sigma / np.sqrt(max(years, 1e-9))


def position_table(tickers, mu: pd.Series, cov: pd.DataFrame, rf: float, current_w: pd.Series,
                   fraction: float, cap: float, joint: bool, long_only: bool = True) -> pd.DataFrame:
    sig = pd.Series(np.sqrt(np.diag(cov.values)), index=cov.index)
    single = pd.Series({t: kelly_single(mu[t], sig[t], rf) for t in tickers})
    full = pd.Series(kelly_multi(mu[tickers].values, cov.loc[tickers, tickers].values, rf), index=tickers) \
        if joint else single
    frac = fraction * full
    if long_only:
        frac = frac.clip(lower=0)
    sugg = frac.clip(upper=cap) if long_only else frac.clip(-cap, cap)
    df = pd.DataFrame({"Exp. return": mu[tickers], "Volatility": sig[tickers], "Excess/σ²": single,
                       "Full Kelly": full, "Fractional Kelly": frac, "Max permitted": cap,
                       "Suggested (capped)": sugg, "Current": current_w.reindex(tickers).fillna(0.0)})
    df["Suggested − current"] = df["Suggested (capped)"] - df["Current"]
    return df

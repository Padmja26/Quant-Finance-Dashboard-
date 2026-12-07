"""Monte Carlo simulation of portfolio value.

Portfolio is held at constant (daily-rebalanced) weights. With constant weights the portfolio return is
a linear combination of asset returns, so simulating the multivariate normal / multivariate Student-t
asset returns is distributionally identical to simulating the portfolio return directly with
μ_p = wᵀμ and σ_p² = wᵀΣw (for the t: same common chi-square mixing, scaled to match variance).
Methods:
  normal      : iid Gaussian daily returns
  student_t   : iid Student-t (ν d.o.f.) scaled to the same variance → fat tails, same σ
  bootstrap   : stationary block bootstrap from historical portfolio returns (keeps empirical tails
                and, with blocks, some volatility clustering; uses the historical drift)
Not modelled: volatility clustering in normal/t modes, drift uncertainty, cash flows, costs, taxes.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd

HORIZONS = {"1 month": 21, "3 months": 63, "6 months": 126, "1 year": 252, "3 years": 756, "5 years": 1260}


@dataclass
class MCResult:
    method: str
    days: int
    terminal: np.ndarray
    paths_sample: np.ndarray       # (n_sample, days+1) values
    stats: dict
    max_dd: np.ndarray
    band_t: np.ndarray = None      # time index (days) for bands
    bands: np.ndarray = None       # (5, len(band_t)) percentiles 5/25/50/75/95 of value


def _daily_returns(method, n_sims, days, mu_d, sig_d, rng, nu=5, hist: np.ndarray | None = None, block=10):
    if method == "normal":
        return mu_d + sig_d * rng.standard_normal((n_sims, days))
    if method == "student_t":
        if nu <= 2:
            raise ValueError("Student-t d.o.f. must exceed 2 for finite variance.")
        z = rng.standard_t(nu, (n_sims, days)) * np.sqrt((nu - 2) / nu)
        return mu_d + sig_d * z
    if method == "bootstrap":
        if hist is None or len(hist) < 2 * block:
            raise ValueError("Not enough history for bootstrap.")
        n = len(hist); nb = int(np.ceil(days / block))
        starts = rng.integers(0, n - block + 1, (n_sims, nb))
        idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_sims, -1)[:, :days]
        r = hist[idx]
        return r + (mu_d - hist.mean()) if mu_d is not None else r
    raise ValueError(method)


def simulate(method: str, w_value: float, days: int, n_sims: int, mu_annual: float | None, sigma_annual: float,
             nu: float = 5, hist_returns: np.ndarray | None = None, seed: int = 123, n_paths_show: int = 60,
             dd_threshold: float = 0.2, demean_bootstrap: bool = False) -> MCResult:
    rng = np.random.default_rng(seed)
    mu_d = None if (method == "bootstrap" and not demean_bootstrap) else (mu_annual or 0.0) / 252
    if method == "bootstrap" and demean_bootstrap:
        mu_d = (mu_annual or 0.0) / 252
    sig_d = sigma_annual / np.sqrt(252)
    r = _daily_returns(method, n_sims, days, mu_d, sig_d, rng, nu, hist_returns)
    r = np.clip(r, -0.99, None)
    growth = np.cumprod(1 + r, axis=1)
    paths = np.concatenate([np.ones((n_sims, 1)), growth], axis=1)
    peak = np.maximum.accumulate(paths, axis=1)
    mdd = (paths / peak - 1).min(axis=1)
    term = w_value * paths[:, -1]
    q = np.percentile(term, [5, 25, 50, 75, 95])
    stats = dict(p5=q[0], p25=q[1], median=q[2], p75=q[3], p95=q[4], mean=float(term.mean()),
                 prob_loss=float((term < w_value).mean()),
                 prob_dd=float((mdd <= -dd_threshold).mean()), dd_threshold=dd_threshold,
                 var95=float(w_value - q[0]), es95=float(w_value - term[term <= q[0]].mean()),
                 start=w_value)
    show = w_value * paths[:n_paths_show]
    bt = np.unique(np.linspace(0, days, min(days + 1, 120)).astype(int))
    bands = w_value * np.percentile(paths[:, bt], [5, 25, 50, 75, 95], axis=0)
    return MCResult(method, days, term, show, stats, mdd, bt, bands)

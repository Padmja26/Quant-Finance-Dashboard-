"""Volatility models: rolling historical, EWMA (RiskMetrics) and GARCH(1,1) via the `arch` package.

GARCH(1,1):  σ²_t = ω + α ε²_{t-1} + β σ²_{t-1},   r_t = μ + ε_t,   ε_t = σ_t z_t
Fitting is by (quasi) maximum likelihood with Normal or Student-t innovations. Returns are
scaled by 100 inside the optimiser for numerical stability and converted back for output.
Nothing here is synthesised: if the data are insufficient or the fit fails, an error is raised.
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch

MIN_OBS = 250
TD = 252  # GARCH is always run on DAILY returns


def hist_vol(r: pd.Series, window: int = 21) -> pd.Series:
    return r.rolling(window).std(ddof=1) * np.sqrt(TD)


def ewma_vol(r: pd.Series, lam: float = 0.94, seed_obs: int = 30) -> pd.Series:
    """σ²_t = λ σ²_{t-1} + (1-λ) r²_{t-1}; seeded with the variance of the first `seed_obs` returns.
    Value at index t uses information up to t-1 for the *forecast*; we report the filtered value
    including r_t (i.e. the estimate available at the close of day t)."""
    x = r.dropna().values
    v = np.empty(len(x))
    v[0] = np.var(x[:seed_obs], ddof=1) if len(x) > seed_obs else np.var(x, ddof=1)
    for t in range(1, len(x)):
        v[t] = lam * v[t - 1] + (1 - lam) * x[t - 1] ** 2
    # filtered estimate at t including r_t
    f = lam * v + (1 - lam) * x ** 2
    return pd.Series(np.sqrt(f * TD), index=r.dropna().index, name="EWMA vol")


@dataclass
class GarchResult:
    dist: str
    params: pd.DataFrame            # estimate, std err, t, p (decimal units for omega)
    persistence: float
    half_life: float
    long_run_vol: float             # annualised
    stationary: bool
    stationary_reason: str
    cond_vol: pd.Series             # annualised
    std_resid: pd.Series
    diagnostics: pd.DataFrame
    loglik: float
    aic: float
    bic: float
    converged: bool
    nobs: int
    forecast_daily_vol: np.ndarray  # annualised, per day 1..H
    forecast_lo: np.ndarray
    forecast_hi: np.ndarray
    horizon_vol: dict               # {h: annualised avg vol over h days}
    arch_lm_p: float
    notes: list


def fit_garch(returns: pd.Series, dist: str = "normal", horizon: int = 20, sims: int = 1000,
              seed: int = 7) -> GarchResult:
    from arch import arch_model
    r = returns.dropna()
    if len(r) < MIN_OBS:
        raise ValueError(f"GARCH needs at least {MIN_OBS} daily observations; only {len(r)} available.")
    if r.std() == 0:
        raise ValueError("Return series has zero variance.")
    y = r * 100
    am = arch_model(y, mean="Constant", vol="GARCH", p=1, q=1, dist=dist, rescale=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = am.fit(disp="off", show_warning=False)
    notes = []
    converged = bool(res.convergence_flag == 0)
    if not converged:
        notes.append("Optimiser reported non-convergence — treat estimates with caution.")
    p = res.params
    om, a, b = float(p["omega"]), float(p["alpha[1]"]), float(p["beta[1]"])
    pers = a + b
    stationary = (om > 0) and (a >= 0) and (b >= 0) and (pers < 1)
    reason = ("ω>0, α,β≥0 and α+β<1 → covariance-stationary; variance mean-reverts."
              if stationary else "Conditions ω>0, α,β≥0, α+β<1 violated → NOT covariance-stationary; "
              "long-run variance undefined and forecasts do not mean-revert.")
    lr_var = om / (1 - pers) if stationary else np.nan
    half = np.log(0.5) / np.log(pers) if 0 < pers < 1 else np.inf
    names = {"mu": "μ (mean, daily)", "omega": "ω", "alpha[1]": "α", "beta[1]": "β", "nu": "ν (t d.o.f.)"}
    tab = pd.DataFrame({"Estimate": p, "Std err": res.std_err, "t-stat": res.tvalues, "p-value": res.pvalues})
    tab.loc["omega", ["Estimate", "Std err"]] = tab.loc["omega", ["Estimate", "Std err"]] / 1e4  # → decimal²
    tab.loc["mu", ["Estimate", "Std err"]] = tab.loc["mu", ["Estimate", "Std err"]] / 100
    tab.index = [names.get(i, i) for i in tab.index]
    cv = res.conditional_volatility / 100 * np.sqrt(TD)
    sr = res.std_resid.dropna()
    # diagnostics
    lb1 = acorr_ljungbox(sr, lags=[10, 20], return_df=True)
    lb2 = acorr_ljungbox(sr ** 2, lags=[10, 20], return_df=True)
    jb = stats.jarque_bera(sr)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        arch_lm = het_arch(r.values - r.mean(), nlags=10)[1]
    diag = pd.DataFrame([
        ("Ljung-Box, std. residuals (10 lags)", float(lb1["lb_pvalue"].iloc[0]), "No remaining autocorrelation in mean"),
        ("Ljung-Box, std. residuals (20 lags)", float(lb1["lb_pvalue"].iloc[1]), "No remaining autocorrelation in mean"),
        ("Ljung-Box, squared std. residuals (10 lags)", float(lb2["lb_pvalue"].iloc[0]), "No remaining ARCH effects"),
        ("Ljung-Box, squared std. residuals (20 lags)", float(lb2["lb_pvalue"].iloc[1]), "No remaining ARCH effects"),
        ("Jarque-Bera, std. residuals", float(jb.pvalue), "Residuals ≈ Normal"),
    ], columns=["Test", "p-value", "Null hypothesis (p>0.05 = not rejected)"])
    diag["Result"] = np.where(diag["p-value"] > 0.05, "pass", "reject")
    if arch_lm > 0.05:
        notes.append(f"ARCH-LM test p={arch_lm:.3f}: little evidence of volatility clustering in this series, "
                     "so GARCH adds limited value.")
    if dist == "normal" and jb.pvalue < 0.05:
        notes.append("Standardised residuals are non-normal; Student-t innovations may fit better.")
    if pers > 0.995:
        notes.append("Persistence is very close to 1 (near-integrated volatility) — long-horizon forecasts are fragile.")
    # forecasts
    H = int(horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fa = res.forecast(horizon=H, method="analytic", reindex=False)
        var_path = fa.variance.values[-1]
        try:
            fs = res.forecast(horizon=H, method="simulation", simulations=sims, reindex=False,
                              random_state=np.random.RandomState(seed))
            sv = fs.simulations.variances[-1]  # (sims, H)
            lo = np.sqrt(np.percentile(sv, 5, axis=0))
            hi = np.sqrt(np.percentile(sv, 95, axis=0))
        except Exception:  # noqa: BLE001
            lo = hi = np.sqrt(var_path)
            notes.append("Simulation-based uncertainty band unavailable.")
    f_daily = np.sqrt(var_path) / 100 * np.sqrt(TD)
    lo, hi = lo / 100 * np.sqrt(TD), hi / 100 * np.sqrt(TD)
    hz = {h: float(np.sqrt(var_path[:h].mean()) / 100 * np.sqrt(TD)) for h in (1, 5, 10, 20) if h <= H}
    return GarchResult(
        dist=dist, params=tab, persistence=pers, half_life=half,
        long_run_vol=float(np.sqrt(lr_var) / 100 * np.sqrt(TD)) if stationary else np.nan,
        stationary=stationary, stationary_reason=reason, cond_vol=cv, std_resid=sr, diagnostics=diag,
        loglik=float(res.loglikelihood), aic=float(res.aic), bic=float(res.bic), converged=converged,
        nobs=int(res.nobs), forecast_daily_vol=f_daily, forecast_lo=lo, forecast_hi=hi, horizon_vol=hz,
        arch_lm_p=float(arch_lm), notes=notes)


def forecast_vol_table(returns: pd.DataFrame, horizon: int = 20) -> pd.Series:
    """Annualised average GARCH forecast vol over `horizon` days, per column; NaN where a fit fails."""
    out = {}
    for c in returns.columns:
        try:
            g = fit_garch(returns[c], "normal", horizon=horizon, sims=50)
            out[c] = float(np.sqrt(np.mean(g.forecast_daily_vol ** 2)))
        except Exception:  # noqa: BLE001
            out[c] = np.nan
    return pd.Series(out)


def interpret(g: GarchResult, hist_1y: float, ewma_now: float, label: str) -> list[str]:
    """Plain-language statements computed from the fitted numbers."""
    cur = float(g.cond_vol.iloc[-1])
    prev = float(g.cond_vol.iloc[-21]) if len(g.cond_vol) > 21 else np.nan
    f20 = g.horizon_vol.get(20, np.nan)
    out = [f"{label}: GARCH conditional volatility is {cur:.1%} annualised today, versus {hist_1y:.1%} "
           f"realised over the last 252 days and {ewma_now:.1%} on the EWMA estimate."]
    if np.isfinite(prev):
        chg = cur / prev - 1
        out.append(f"Conditional volatility has {'risen' if chg > 0 else 'fallen'} {abs(chg):.0%} over the last "
                   "20 trading days — " + ("volatility is increasing." if chg > 0.05 else
                   "volatility is decreasing." if chg < -0.05 else "broadly stable."))
    if g.stationary:
        d = f20 / g.long_run_vol - 1
        out.append(f"The model's long-run volatility is {g.long_run_vol:.1%}. The 20-day forecast ({f20:.1%}) is "
                   f"{abs(d):.0%} {'above' if d > 0 else 'below'} that level and is expected to drift back toward "
                   f"it (shock half-life ≈ {g.half_life:.0f} days).")
    else:
        out.append("The fitted model is not stationary, so there is no meaningful long-run volatility anchor.")
    return out

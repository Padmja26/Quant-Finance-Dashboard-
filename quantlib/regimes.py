"""Markov regime-switching model (statsmodels MarkovRegression).

Model:   r_t = μ_{S_t} + σ_{S_t} ε_t,   S_t ∈ {0..k-1} follows a first-order Markov chain.
Regimes are SORTED by estimated variance (0 = lowest volatility). Volatility ordering is a
statistical label only: whether a regime has positive or negative drift is reported separately
from realised data and tested for significance — a high-volatility regime is not automatically 'bearish'.
Current-regime probabilities use FILTERED probabilities (no look-ahead). The historical timeline uses
SMOOTHED probabilities (full-sample, hence not usable for real-time backtesting).
"""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

MIN_OBS_2 = 250
MIN_OBS_3 = 750


@dataclass
class RegimeResult:
    k: int
    labels: list
    smoothed: pd.DataFrame
    filtered: pd.DataFrame
    hard: pd.Series                 # most-likely regime (smoothed), int index in sorted order
    P: pd.DataFrame                 # from → to
    durations: pd.Series            # expected durations (periods) from transition matrix
    stats: pd.DataFrame             # realised stats per regime
    model_params: pd.DataFrame      # fitted μ, σ per regime
    current: pd.Series              # filtered probability today
    next_probs: pd.Series           # one-step-ahead probabilities
    loglik: float
    converged: bool
    notes: list
    ppy: int


def _labels(k: int):
    return {2: ["Low-vol", "High-vol"], 3: ["Low-vol", "Medium-vol", "High-vol"]}[k]


def fit_regimes(returns: pd.Series, k: int = 2, switching_mean: bool = True, ppy: int = 252,
                rf: float = 0.0, seed: int = 11) -> RegimeResult:
    r = returns.dropna()
    need = MIN_OBS_2 if k == 2 else MIN_OBS_3
    if len(r) < need:
        raise ValueError(f"A {k}-regime model needs at least {need} observations; only {len(r)} available.")
    y = (r * 100).values
    mod = sm.tsa.MarkovRegression(y, k_regimes=k, trend="c", switching_variance=True,
                                  switching_trend=switching_mean)
    np.random.seed(seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = mod.fit(search_reps=30, maxiter=300, disp=False)
    notes = []
    converged = bool(res.mle_retvals.get("converged", True)) if hasattr(res, "mle_retvals") and res.mle_retvals else True
    if not converged:
        notes.append("Optimiser did not report convergence — treat results with caution.")
    pn = dict(zip(res.model.param_names, np.asarray(res.params)))
    sig2 = np.array([pn[f"sigma2[{i}]"] for i in range(k)])
    mu = np.array([pn[f"const[{i}]"] for i in range(k)]) if switching_mean else np.full(k, pn["const"])
    order = np.argsort(sig2)
    labs = _labels(k)
    sm_p = pd.DataFrame(np.asarray(res.smoothed_marginal_probabilities)[:, order], index=r.index, columns=labs)
    fl_p = pd.DataFrame(np.asarray(res.filtered_marginal_probabilities)[:, order], index=r.index, columns=labs)
    Pt = np.asarray(res.regime_transition)[:, :, 0].T  # rows = from, cols = to
    P = pd.DataFrame(Pt[np.ix_(order, order)], index=labs, columns=labs)
    dur = pd.Series({l: (1 / (1 - P.loc[l, l]) if P.loc[l, l] < 1 else np.inf) for l in labs})
    hard = sm_p.values.argmax(axis=1)
    hard_s = pd.Series(hard, index=r.index)
    rows = []
    for i, l in enumerate(labs):
        x = r[hard == i]
        n = len(x)
        if n < 2:
            rows.append(dict(Regime=l, Obs=n)); continue
        runs = (hard_s != hard_s.shift()).cumsum()
        avg_run = hard_s[hard_s == i].groupby(runs[hard_s == i]).size().mean()
        sd = x.std(ddof=1)
        tstat = x.mean() / (sd / np.sqrt(n)) if sd > 0 else np.nan
        rows.append(dict(Regime=l, Obs=n, **{"Share of time": n / len(r),
                         "Ann. return (arith)": x.mean() * ppy, "Ann. volatility": sd * np.sqrt(ppy),
                         "Sharpe (ann.)": (x.mean() - rf / ppy) / sd * np.sqrt(ppy) if sd > 0 else np.nan,
                         "Worst period": x.min(), "Avg realised run": avg_run, "t-stat of mean": tstat}))
    stats_df = pd.DataFrame(rows).set_index("Regime")
    mp = pd.DataFrame({"μ per period (%)": mu[order], "σ per period (%)": np.sqrt(sig2[order]),
                       "σ annualised": np.sqrt(sig2[order]) / 100 * np.sqrt(ppy),
                       "μ annualised (arith)": mu[order] / 100 * ppy}, index=labs)
    cur = fl_p.iloc[-1]
    nxt = pd.Series(cur.values @ P.values, index=labs)
    if (stats_df["Share of time"] < 0.03).any():
        notes.append("At least one regime occupies <3% of the sample — it may be capturing outliers rather than a persistent state.")
    if (np.diag(P.values) > 0.999).any():
        notes.append("A regime is (nearly) absorbing — the fit may be degenerate.")
    return RegimeResult(k=k, labels=labs, smoothed=sm_p, filtered=fl_p, hard=hard_s, P=P, durations=dur,
                        stats=stats_df, model_params=mp, current=cur, next_probs=nxt,
                        loglik=float(res.llf), converged=converged, notes=notes, ppy=ppy)


def drift_text(row, label: str) -> str:
    t = row.get("t-stat of mean", np.nan)
    m = row.get("Ann. return (arith)", np.nan)
    if not np.isfinite(t):
        return "n/a"
    if abs(t) < 1.65:
        return f"drift {m:+.1%}/yr, not statistically distinguishable from zero (t={t:.1f})"
    return f"{'positive' if m > 0 else 'negative'} drift {m:+.1%}/yr (t={t:.1f})"


def interpret(rr: RegimeResult, label: str) -> list[str]:
    hi, lo = rr.labels[-1], rr.labels[0]
    cur = rr.current
    top = cur.idxmax()
    out = [f"{label}: the filtered probability of the {hi} regime today is {cur[hi]:.0%} "
           f"(most likely regime: {top}, {cur[top]:.0%})."]
    stay = rr.P.loc[top, top]
    out.append(f"If the current regime is {top}, the model assigns a {stay:.0%} chance of staying in it next period "
               f"(expected duration ≈ {rr.durations[top]:.0f} periods) and {1 - stay:.0%} of switching.")
    s = rr.stats
    if "Ann. volatility" in s and lo in s.index and hi in s.index and pd.notna(s.loc[hi].get("Ann. volatility")):
        out.append(f"In this dataset the {hi} regime shows realised volatility of {s.loc[hi, 'Ann. volatility']:.1%} "
                   f"versus {s.loc[lo, 'Ann. volatility']:.1%} in {lo}; its Sharpe ratio was "
                   f"{s.loc[hi, 'Sharpe (ann.)']:.2f} versus {s.loc[lo, 'Sharpe (ann.)']:.2f}. "
                   f"Return character of {hi}: {drift_text(s.loc[hi], hi)}.")
    return out

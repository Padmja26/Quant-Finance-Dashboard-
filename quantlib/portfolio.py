"""Portfolio context: valuation, aligned returns, covariance, metrics, risk decomposition.

Methodology notes
-----------------
* No transaction history is assumed. Risk analytics use PRO-FORMA returns: today's weights
  (market value / total value incl. cash) applied to the aligned asset return history.
  Cash is treated as a zero-return, zero-risk asset in this history.
* Holdings with no usable price history are valued (if a price override exists) but are
  EXCLUDED from risk analytics, and the coverage % is reported.
* The covariance matrix is the sample covariance of aligned (common-date) returns.
"""
from __future__ import annotations
from dataclasses import dataclass, field, replace
import numpy as np
import pandas as pd

from . import risk as rk
from .returns import (resample_prices, compute_returns, lookback_periods, tail_window,
                      periods_per_year)

LIQ_PARTICIPATION = 0.20  # assume we can trade 20% of average daily volume


@dataclass(frozen=True)
class Settings:
    benchmark: str = "BENCH"
    rf: float = 0.06
    freq: str = "Daily"
    lookback: int | None = 504
    var_conf: float = 0.95
    var_method: str = "historical"
    cash: float = 0.0
    currency: str = "₹"
    ewma_lambda: float = 0.94
    min_obs: int = 30


@dataclass
class Context:
    settings: Settings
    holdings: pd.DataFrame
    total_value: float
    invested: float
    cash: float
    ppy: int
    risk_tickers: list
    ret: pd.DataFrame                  # aligned period returns, lookback window
    bench_ret: pd.Series | None
    daily_full: pd.DataFrame           # aligned DAILY returns, full history, risk tickers
    bench_daily_full: pd.Series | None
    w: pd.Series                       # weights of TOTAL value, risk tickers (cash excluded)
    port_ret: pd.Series                # pro-forma portfolio returns (window)
    cov: pd.DataFrame                  # annualised sample covariance
    corr: pd.DataFrame
    betas: pd.Series
    rc: pd.DataFrame                   # risk decomposition table
    sector_rc: pd.DataFrame
    metrics: dict
    coverage: float                    # share of invested MV in risk universe
    warnings: list = field(default_factory=list)

    @property
    def sectors(self) -> pd.Series:
        return self.holdings.set_index("ticker")["sector"].reindex(self.risk_tickers)


def _liquidity(row) -> tuple[float, str]:
    adv = row.get("avg_daily_volume")
    if pd.isna(adv) or adv <= 0:
        return np.nan, "n/a"
    d = row["quantity"] / (LIQ_PARTICIPATION * adv)
    return d, ("High" if d <= 1 else "Medium" if d <= 5 else "Low")


def value_holdings(holdings: pd.DataFrame, prices: pd.DataFrame, cash: float):
    """Attach current price (data or override), market value, P&L, liquidity. Returns df + warnings."""
    h = holdings.copy()
    warns = []
    px, src, pdate = [], [], []
    for _, r in h.iterrows():
        t = r["ticker"]
        ov = r.get("price_override")
        if pd.notna(ov) and ov > 0:
            px.append(float(ov)); src.append("override"); pdate.append(pd.NaT)
        elif t in prices.columns and prices[t].notna().any():
            s = prices[t].dropna()
            px.append(float(s.iloc[-1])); src.append("data"); pdate.append(s.index[-1])
        else:
            px.append(np.nan); src.append("missing"); pdate.append(pd.NaT)
            warns.append(f"{t}: no price available — position valued at zero.")
    h["price"], h["price_source"], h["price_date"] = px, src, pdate
    h["market_value"] = (h["quantity"] * h["price"]).fillna(0.0)
    h["cost"] = h["quantity"] * h["avg_price"]
    h["pnl"] = h["market_value"] - h["cost"]
    h["pnl_pct"] = np.where(h["cost"] > 0, h["pnl"] / h["cost"], np.nan)
    liq = h.apply(_liquidity, axis=1, result_type="expand") if len(h) else pd.DataFrame(columns=[0, 1])
    h["liq_days"], h["liquidity"] = (liq[0], liq[1]) if len(h) else ([], [])
    invested = float(h["market_value"].sum())
    total = invested + float(cash)
    h["weight"] = h["market_value"] / total if total > 0 else 0.0
    return h, invested, total, warns


def build_context(holdings: pd.DataFrame, prices: pd.DataFrame, s: Settings) -> Context:
    warns: list[str] = []
    ppy = periods_per_year(s.freq)
    h, invested, total, w0 = value_holdings(holdings, prices, s.cash)
    warns += w0
    bench_ok = s.benchmark in prices.columns
    if not bench_ok:
        warns.append(f"Benchmark '{s.benchmark}' not found in price data.")

    # ---- daily returns, last-day return per holding
    daily_all = compute_returns(prices) if len(prices) > 1 else pd.DataFrame()
    h["daily_ret"] = [float(daily_all[t].iloc[-1]) if t in daily_all.columns and pd.notna(daily_all[t].iloc[-1])
                      else np.nan for t in h["ticker"]]

    # ---- aligned windowed returns at chosen frequency
    pf = resample_prices(prices, s.freq)
    n = lookback_periods(s.lookback, s.freq)
    cand = [t for t in h["ticker"] if t in pf.columns and h.loc[h.ticker == t, "market_value"].iloc[0] > 0]
    R = compute_returns(pf[cand + ([s.benchmark] if bench_ok and s.benchmark not in cand else [])]) \
        if cand else pd.DataFrame()
    Rw = tail_window(R, n) if len(R) else R
    risk_t = [t for t in cand if len(Rw) and Rw[t].notna().sum() >= s.min_obs]
    for t in h.loc[h.market_value > 0, "ticker"]:
        if t not in prices.columns:
            warns.append(f"{t}: no price history — valued from the price override, EXCLUDED from risk analytics.")
    for t in set(cand) - set(risk_t):
        warns.append(f"{t}: fewer than {s.min_obs} return observations in the window — excluded from risk analytics.")
    # progressively drop the least-covered ticker until common-date sample is adequate
    while risk_t and Rw[risk_t].dropna(how="any").shape[0] < s.min_obs and len(risk_t) > 1:
        worst = Rw[risk_t].notna().sum().idxmin()
        risk_t.remove(worst)
        warns.append(f"{worst}: too little overlapping history with other holdings — excluded from risk analytics.")
    ret = Rw[risk_t].dropna(how="any") if risk_t else pd.DataFrame()
    h["in_risk"] = h["ticker"].isin(risk_t)
    dropped_rows = (len(Rw) - len(ret)) if risk_t else 0
    if dropped_rows > 0:
        warns.append(f"{dropped_rows} date(s) dropped to align holdings on common dates.")
    coverage = float(h.loc[h.in_risk, "market_value"].sum() / invested) if invested > 0 else 0.0
    if risk_t and coverage < 0.999:
        warns.append(f"Risk analytics cover {coverage:.1%} of invested value; the rest has no usable history.")

    w = pd.Series({t: float(h.loc[h.ticker == t, "weight"].iloc[0]) for t in risk_t}, dtype=float)
    bench_ret = Rw[s.benchmark].reindex(ret.index) if (bench_ok and len(ret)) else None

    if len(ret) >= 2:
        port_ret = pd.Series(ret.values @ w.values, index=ret.index, name="Portfolio")
        cov = ret.cov() * ppy
        corr = ret.corr()
        betas = pd.Series({t: rk.beta(ret[t], bench_ret) if bench_ret is not None else np.nan
                           for t in risk_t})
        dec = rk.risk_decomposition(w.values, cov.values)
        rc = pd.DataFrame({"weight": w, "vol_asset": np.sqrt(np.diag(cov.values)), "mcr": dec["mcr"],
                           "ccr": dec["ccr"], "pct": dec["pct"]}, index=risk_t)
        rc["sector"] = h.set_index("ticker")["sector"].reindex(risk_t).values
        sector_rc = rc.groupby("sector").agg(weight=("weight", "sum"), ccr=("ccr", "sum"), pct=("pct", "sum"))
    else:
        port_ret = pd.Series(dtype=float)
        cov = corr = pd.DataFrame()
        betas = pd.Series(dtype=float)
        rc = pd.DataFrame(columns=["weight", "vol_asset", "mcr", "ccr", "pct", "sector"])
        sector_rc = pd.DataFrame(columns=["weight", "ccr", "pct"])
        dec = dict(vol=np.nan)
        if risk_t:
            warns.append("Not enough aligned history for risk analytics.")

    # holdings-table model columns
    h["hist_vol"] = h["ticker"].map(rc["vol_asset"]) if len(rc) else np.nan
    h["beta"] = h["ticker"].map(betas) if len(betas) else np.nan
    h["risk_pct"] = h["ticker"].map(rc["pct"]) if len(rc) else np.nan

    # ---- full-history aligned daily returns (for pro-forma performance charts)
    if risk_t:
        dcols = risk_t + ([s.benchmark] if bench_ok and s.benchmark not in risk_t else [])
        dfull = daily_all[dcols].dropna(how="any")
        bench_daily = dfull[s.benchmark] if bench_ok else None
        dfull = dfull[risk_t]
    else:
        dfull, bench_daily = pd.DataFrame(), None

    metrics = _metrics(port_ret, bench_ret, w, cov, ret, s, ppy, total, dec)
    return Context(settings=s, holdings=h, total_value=total, invested=invested, cash=float(s.cash), ppy=ppy,
                   risk_tickers=risk_t, ret=ret, bench_ret=bench_ret, daily_full=dfull,
                   bench_daily_full=bench_daily, w=w, port_ret=port_ret, cov=cov, corr=corr, betas=betas,
                   rc=rc, sector_rc=sector_rc, metrics=metrics, coverage=coverage, warnings=warns)


def _metrics(pr, br, w, cov, ret, s: Settings, ppy: int, total: float, dec: dict) -> dict:
    m: dict = {}
    if len(pr) < 10:
        return m
    m["vol"] = rk.ann_vol(pr, ppy)
    m["period_vol"] = float(pr.std(ddof=1))
    m["sharpe"] = rk.sharpe(pr, s.rf, ppy)
    m["sortino"] = rk.sortino(pr, s.rf, ppy)
    m["mdd"] = rk.max_drawdown(pr)
    m["cagr"] = rk.cagr(pr, ppy)
    m["calmar"] = rk.calmar(pr, ppy)
    m["cum_return"] = float((1 + pr).prod() - 1)
    m["current_dd"] = float(rk.drawdown_series(pr).iloc[-1])
    m["var"], m["cvar"] = rk.var_cvar(pr, s.var_conf, s.var_method)
    m["var_hist"], m["cvar_hist"] = rk.var_cvar(pr, s.var_conf, "historical")
    m["var_param"], m["cvar_param"] = rk.var_cvar(pr, s.var_conf, "parametric")
    m["var_cf"], m["cvar_cf"] = rk.var_cvar(pr, s.var_conf, "cornish-fisher")
    m["var99"], m["cvar99"] = rk.var_cvar(pr, 0.99, s.var_method)
    m["var_amt"] = m["var"] * total
    m["cvar_amt"] = m["cvar"] * total
    from scipy import stats
    m["skew"], m["kurt"] = float(stats.skew(pr)), float(stats.kurtosis(pr))
    m["model_vol"] = float(dec["vol"]) if dec.get("vol") == dec.get("vol") else np.nan
    if br is not None and br.notna().sum() > 10:
        b = br.dropna()
        pr2 = pr.reindex(b.index)
        m["beta"] = rk.beta(pr2, b)
        m["te"] = rk.tracking_error(pr2, b, ppy)
        m["ir"] = rk.information_ratio(pr2, b, ppy)
        m.update({f"ab_{k}": v for k, v in rk.alpha_beta(pr2, b, s.rf, ppy).items()})
        m["b_vol"] = rk.ann_vol(b, ppy)
        m["b_sharpe"] = rk.sharpe(b, s.rf, ppy)
        m["b_mdd"] = rk.max_drawdown(b)
        m["b_cagr"] = rk.cagr(b, ppy)
        m["b_cum_return"] = float((1 + b).prod() - 1)
        m["b_var"], m["b_cvar"] = rk.var_cvar(b, s.var_conf, s.var_method)
        m["b_sortino"] = rk.sortino(b, s.rf, ppy)
        m["b_calmar"] = rk.calmar(b, ppy)
        m["b_current_dd"] = float(rk.drawdown_series(b).iloc[-1])
    return m


def day_change(h: pd.DataFrame) -> tuple[float, float]:
    """Actual last-day P&L and return of the invested book, from current MV and last-day returns."""
    r = h["daily_ret"].fillna(0.0)
    prev = h["market_value"] / (1 + r)
    pnl = float((h["market_value"] - prev).sum())
    prev_total = float(prev.sum())
    return pnl, (pnl / prev_total if prev_total > 0 else np.nan)


def proforma_series(ctx: Context, freq: str = "Daily") -> tuple[pd.Series, pd.Series | None]:
    """Pro-forma portfolio & benchmark return series over FULL history at the requested frequency."""
    if ctx.daily_full.empty:
        return pd.Series(dtype=float), None
    pr = pd.Series(ctx.daily_full.values @ ctx.w.values, index=ctx.daily_full.index)
    bn = ctx.bench_daily_full.reindex(pr.index) if ctx.bench_daily_full is not None else None
    if freq == "Daily":
        return pr, bn
    rule = {"Weekly": "W-FRI", "Monthly": "ME"}[freq]
    comp = lambda x: (1 + x).prod() - 1  # noqa: E731
    pr_f = pr.resample(rule).apply(comp)
    bn_f = bn.resample(rule).apply(comp) if bn is not None else None
    keep = pr.resample(rule).count() > 0
    return pr_f[keep], (bn_f[keep] if bn_f is not None else None)


def sector_table(ctx: Context) -> pd.DataFrame:
    h = ctx.holdings
    g = h.groupby("sector").agg(market_value=("market_value", "sum"), weight=("weight", "sum"),
                                 n=("ticker", "count"))
    if len(ctx.sector_rc):
        g["risk_pct"] = ctx.sector_rc["pct"].reindex(g.index)
    return g.sort_values("weight", ascending=False)

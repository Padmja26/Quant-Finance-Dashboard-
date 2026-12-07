"""Insight engine: every finding is computed from the Context (and optional model outputs).
No text is hard-coded without a number behind it. Insights never instruct to buy or sell.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

from . import risk as rk

CATS = ["Critical risk", "Warning", "Opportunity", "Neutral observation"]
DEFAULT_LIMITS = dict(max_position=0.10, max_sector=0.35, max_var=0.025, max_dd_alert=0.15,
                      beta_lo=0.8, beta_hi=1.2, top3_risk=0.50, avg_corr=0.50, liq_days=5.0, vol_target=0.18)


@dataclass
class Insight:
    category: str
    title: str
    finding: str
    metric: str
    why: str
    action: str
    limits: str
    key: str = ""


def _pct(x, d=1):
    return f"{x:.{d}%}"


def generate(ctx, limits: dict | None = None, garch=None, regime=None, opt=None, kelly_over=None,
             stale=None) -> list[Insight]:
    L = {**DEFAULT_LIMITS, **(limits or {})}
    out: list[Insight] = []
    h = ctx.holdings; m = ctx.metrics
    if not m or ctx.ret.empty:
        return [Insight("Warning", "Insufficient data", "Risk analytics could not be computed.",
                        "n/a", "Without aligned return history no risk statements can be made.",
                        "Upload price history covering the holdings.", "—", "data")]
    inv = h[h.market_value > 0]
    # 1 position concentration
    big = inv[inv.weight > L["max_position"]].sort_values("weight", ascending=False)
    if len(big):
        worst = big.weight.max()
        cat = "Critical risk" if worst > 1.5 * L["max_position"] else "Warning"
        out.append(Insight(cat, "Single-name concentration above limit",
            f"{len(big)} holding(s) exceed the {_pct(L['max_position'],0)} position limit: "
            + ", ".join(f"{r.ticker} {_pct(r.weight)}" for r in big.itertuples()) + ".",
            f"Largest position {_pct(worst)} of total portfolio value (limit {_pct(L['max_position'],0)}).",
            "A single adverse event in one company can move the whole portfolio by roughly weight × the stock's move.",
            "Committee may review whether each oversized position reflects deliberate conviction, and whether the limit or the position should change.",
            "Weights use current prices/quantities entered by the user; limit is a configurable policy value.", "conc"))
    # 2 sector concentration
    sw = inv.groupby("sector").weight.sum().sort_values(ascending=False)
    over = sw[sw > L["max_sector"]]
    if len(over):
        top2 = sw.head(2)
        rs = ctx.sector_rc["pct"].reindex(over.index) if len(ctx.sector_rc) else None
        out.append(Insight("Critical risk" if over.max() > 1.25 * L["max_sector"] else "Warning",
            "Sector overexposure",
            ", ".join(f"{s} {_pct(v)}" for s, v in over.items()) + f" of portfolio value vs a {_pct(L['max_sector'],0)} sector limit."
            + f" The two largest sectors ({', '.join(top2.index)}) hold {_pct(top2.sum())} combined.",
            "Sector risk share: " + ", ".join(f"{s} {_pct(v)}" for s, v in rs.items()) if rs is not None else "n/a",
            "Same-sector stocks tend to fall together, so sector tilts add correlated risk that stock-picking alone does not diversify.",
            "Committee may decide whether the sector tilt is an intended view; consider the sector shock scenarios in Stress Testing.",
            "Sector labels are user-supplied; sector risk share is based on the lookback-window covariance.", "sector"))
    # 3 risk imbalance
    rc = ctx.rc.sort_values("pct", ascending=False)
    top3 = float(rc.pct.head(3).sum())
    if top3 > L["top3_risk"]:
        out.append(Insight("Warning", "Risk is concentrated in a few holdings",
            f"The top three risk contributors ({', '.join(rc.index[:3])}) account for {_pct(top3)} of portfolio volatility "
            f"but hold {_pct(rc.weight.head(3).sum()/rc.weight.sum())} of invested weight.",
            f"Top-3 risk share {_pct(top3)} (alert level {_pct(L['top3_risk'],0)}).",
            "Risk contribution combines weight, own volatility and correlation, so it can differ materially from capital weight.",
            "Committee may compare these names' risk share to the conviction behind them.",
            "Risk contributions are historical and sample-dependent; they change with the lookback window.", "rc_top3"))
    imb = rc[(rc.pct > 0.10) & (rc.pct > 1.5 * rc.weight / rc.weight.sum())]
    if len(imb):
        out.append(Insight("Warning", "Holdings contributing disproportionately to risk",
            ", ".join(f"{t}: {_pct(r.pct)} of risk vs {_pct(r.weight/rc.weight.sum())} of invested weight" for t, r in imb.iterrows()) + ".",
            "Risk share ≥ 1.5× weight share and ≥ 10%.",
            "These positions are 'louder' than their capital weight suggests — high volatility and/or high correlation to the rest.",
            "Committee may review whether risk-adjusted sizing is intended.", "Historical estimate; excludes tail dependence.", "rc_imb"))
    # 4 volatility trend
    pr = ctx.port_ret
    if len(pr) >= 80:
        n20, n60 = max(int(round(20 * ctx.ppy / 252)), 5), None
        v_short = rk.ann_vol(pr.tail(n20), ctx.ppy); v_long = m["vol"]
        ratio = v_short / v_long
        cat = "Critical risk" if ratio > 1.75 else "Warning" if ratio > 1.3 else "Neutral observation"
        txt = ("increased" if ratio > 1 else "decreased")
        if ratio > 1.3 or ratio < 0.75:
            out.append(Insight(cat, f"Portfolio volatility has {txt} recently",
                f"Realised volatility over the last {n20} periods is {_pct(v_short)} annualised vs {_pct(v_long)} over the full lookback ({ratio:.2f}×).",
                f"Short/long volatility ratio {ratio:.2f}.",
                "Volatility clusters: elevated recent volatility tends to persist for some time, widening the range of near-term outcomes." if ratio > 1 else
                "Lower recent volatility can reduce near-term risk but also tends to mean-revert; position limits sized in calm periods may be too loose later.",
                "Committee may review the volatility forecast (GARCH page) against the portfolio's risk budget.",
                "Short windows are noisy (few observations).", "vol_trend"))
        else:
            out.append(Insight("Neutral observation", "Portfolio volatility is in line with its recent average",
                f"Last-{n20}-period volatility is {_pct(v_short)} vs {_pct(v_long)} over the lookback ({ratio:.2f}×).",
                f"Ratio {ratio:.2f}", "No sign of a volatility regime shift in the pro-forma series.",
                "No action indicated by this metric alone.", "Short windows are noisy.", "vol_trend"))
    # 5 correlation trend
    if ctx.ret.shape[1] >= 3 and len(ctx.ret) >= 80:
        w60 = max(int(round(60 * ctx.ppy / 252)), 15)
        c_s = rk.avg_pairwise_corr(ctx.ret.tail(w60).corr()); c_l = rk.avg_pairwise_corr(ctx.corr)
        if c_s - c_l > 0.10 or c_s > L["avg_corr"]:
            out.append(Insight("Warning", "Correlations among holdings have risen" if c_s > c_l else "Holdings are highly correlated",
                f"Average pairwise correlation is {c_s:.2f} over the last {w60} periods vs {c_l:.2f} over the lookback.",
                f"Avg pairwise correlation {c_s:.2f} (alert level {L['avg_corr']:.2f}).",
                "When correlations rise, diversification weakens exactly when it is needed; portfolio volatility rises without any change in holdings.",
                "Committee may review diversification (Risk Analytics → Correlation) and consider whether hedges or lower-correlation holdings are warranted.",
                "Correlations are unstable and typically rise in sell-offs.", "corr"))
        else:
            out.append(Insight("Neutral observation", "Average correlation is moderate",
                f"Average pairwise correlation {c_s:.2f} (last {w60} periods) vs {c_l:.2f} (lookback).", f"{c_s:.2f}",
                "Diversification benefit is intact on this measure.", "None indicated.", "Estimates are sample-dependent.", "corr"))
    # 6 drawdown
    cd, md = m["current_dd"], m["mdd"]
    if cd < -L["max_dd_alert"]:
        dd_s = rk.drawdown_series(pr)
        recent = dd_s.iloc[-1] - dd_s.iloc[-min(20, len(dd_s))]
        out.append(Insight("Critical risk" if cd < -2 * L["max_dd_alert"] else "Warning", "Portfolio is in a significant drawdown",
            f"Pro-forma portfolio is {_pct(abs(cd))} below its peak (worst in window {_pct(abs(md))}); "
            f"over the last 20 periods the drawdown has {'deepened' if recent < -0.005 else 'recovered' if recent > 0.005 else 'been flat'} ({recent:+.1%}).",
            f"Current drawdown {_pct(cd)}; alert at {_pct(-L['max_dd_alert'],0)}.",
            "Deep drawdowns need disproportionately larger gains to recover (−20% needs +25%).",
            "Committee may review risk limits and whether the drawdown reflects market-wide or portfolio-specific losses (compare with benchmark).",
            "Pro-forma: applies today's weights to history — not the realised P&L of past holdings.", "dd"))
    # 7 beta
    if "beta" in m and np.isfinite(m["beta"]):
        b = m["beta"]
        if b > L["beta_hi"] or b < L["beta_lo"]:
            out.append(Insight("Warning", "Portfolio beta outside target range",
                f"Portfolio beta to {ctx.settings.benchmark} is {b:.2f} (target {L['beta_lo']:.1f}–{L['beta_hi']:.1f}); "
                f"systematic exposure explains {m.get('ab_r2', np.nan):.0%} of return variance.",
                f"Beta {b:.2f}", "Beta sets how much of a market move passes through to the portfolio.",
                "Committee may decide whether this market sensitivity is intentional.", "Beta is estimated and unstable across windows.", "beta"))
        else:
            out.append(Insight("Neutral observation", "Portfolio beta within target range",
                f"Beta to {ctx.settings.benchmark} is {b:.2f}.", f"Beta {b:.2f}",
                "Market sensitivity is close to the benchmark's.", "None indicated.", "Beta is estimated.", "beta"))
    # 8 VaR
    if m["var"] > L["max_var"]:
        out.append(Insight("Warning", "VaR above limit",
            f"{ctx.settings.var_conf:.0%} one-period VaR is {_pct(m['var'],2)} of portfolio value (≈ {ctx.settings.currency}{m['var_amt']:,.0f}); "
            f"expected shortfall {_pct(m['cvar'],2)}.", f"VaR {_pct(m['var'],2)} vs limit {_pct(L['max_var'],1)}.",
            "VaR is the loss exceeded on only (1−confidence) of periods; ES is the average loss on those bad periods.",
            "Committee may review whether the risk budget is consistent with this loss level.",
            "Historical VaR cannot see risks outside the sample window.", "var"))
    # 9 fat tails
    if m["kurt"] > 3 or m["skew"] < -0.7:
        gap = m["var_cf"] / m["var_param"] - 1
        out.append(Insight("Neutral observation", "Return distribution has fat or skewed tails",
            f"Pro-forma returns show excess kurtosis {m['kurt']:.1f} and skewness {m['skew']:.2f}; the Cornish-Fisher VaR is {gap:+.0%} vs the Gaussian VaR.",
            f"Kurtosis {m['kurt']:.1f}, skew {m['skew']:.2f}", "A normal-distribution VaR can understate tail losses when tails are fat.",
            "Prefer historical/Cornish-Fisher VaR and expected shortfall for risk reporting.", "Tail moments are noisy with few extreme observations.", "tails"))
    # 10 liquidity
    liq = inv[inv.liq_days > L["liq_days"]]
    if len(liq):
        out.append(Insight("Warning", "Illiquid positions",
            ", ".join(f"{r.ticker}: {r.liq_days:.1f} days" for r in liq.itertuples()) + f" to exit at 20% of average daily volume (limit {L['liq_days']:.0f} days).",
            f"Max days-to-liquidate {liq.liq_days.max():.1f}", "In stress, selling these positions could take long or move the price.",
            "Committee may review sizing against liquidity.", "Based on user-entered average daily volume.", "liq"))
    # 11 diversifiers
    if ctx.ret.shape[1] >= 4:
        dv = rk.diversifier_table(ctx.corr, ctx.w / ctx.w.sum())
        cand = dv.head(2)
        small = cand[cand.Weight < 0.05]
        if len(small):
            out.append(Insight("Opportunity", "Low-correlation holdings are small",
                ", ".join(f"{r.Ticker} (avg corr {r._2:.2f}, weight {_pct(r.Weight)})" for r in small.itertuples()) + ".",
                f"Portfolio average corr {rk.avg_pairwise_corr(ctx.corr):.2f}",
                "Low-correlation holdings reduce portfolio volatility more per unit of capital.",
                "Committee may examine whether a higher allocation to the more diversifying holdings fits its views.",
                "Low historical correlation is not a guarantee of future diversification.", "div"))
    # 12 optimiser vs current
    if opt:
        out.append(Insight("Opportunity" if opt["vol_gain"] > 0.005 else "Neutral observation", "Current vs minimum-variance allocation",
            f"A constrained minimum-variance allocation would have in-sample volatility of {_pct(opt['mv_vol'])} vs {_pct(opt['cur_vol'])} today, "
            f"requiring {_pct(opt['turnover'])} one-way turnover; largest changes: {opt['moves']}.",
            f"Volatility {_pct(opt['cur_vol'])} → {_pct(opt['mv_vol'])}", "Shows how much risk reduction is available from re-weighting alone, ignoring return views.",
            "Committee may compare this with the Black–Litterman and risk-parity alternatives before deciding anything.",
            "In-sample optimisation uses estimated covariance and overstates future benefit; excludes costs and taxes.", "opt"))
    # 13 Kelly
    if kelly_over is not None and len(kelly_over):
        out.append(Insight("Warning", "Positions larger than estimated Kelly size",
            ", ".join(f"{t} (current {_pct(c)} vs full-Kelly {_pct(k)})" for t, c, k in kelly_over[:4]) + ".",
            "Current weight > full Kelly using shrunk historical returns.",
            "Kelly sizes bets to maximise long-run growth; sizes above full Kelly reduce growth AND raise risk given the assumed edge.",
            "Treat as a prompt to re-examine the expected-return assumptions, not as a trading instruction.",
            "Kelly is extremely sensitive to the expected return input, which is estimated with large error.", "kelly"))
    # 14 GARCH / regime
    if garch is not None:
        label, g, hv = garch
        cur = float(g.cond_vol.iloc[-1]); f20 = g.horizon_vol.get(20, np.nan)
        if np.isfinite(f20) and cur / hv > 1.25:
            out.append(Insight("Warning", "GARCH volatility above realised average",
                f"{label}: conditional vol {_pct(cur)} vs {_pct(hv)} one-year realised; 20-day forecast {_pct(f20)}.",
                f"Cond./realised {cur/hv:.2f}×", "Model sees recent shocks that the 1-year average understates.",
                "Committee may use the forecast, not the trailing average, when reviewing the risk budget.",
                "GARCH is a statistical forecast, not a certainty; parameters are estimated.", "garch"))
    if regime is not None:
        label, rr = regime
        hi = rr.labels[-1]; p = float(rr.current[hi])
        out.append(Insight("Warning" if p > 0.6 else "Neutral observation", f"Regime model: {hi} probability {_pct(p,0)}",
            f"{label}: filtered probability of {hi} regime is {_pct(p,0)}; chance of staying in the current regime next period {_pct(rr.P.loc[rr.current.idxmax(), rr.current.idxmax()],0)}.",
            f"P({hi}) = {_pct(p,0)}", "Regimes differ materially in realised volatility; the current state conditions near-term risk.",
            "Committee may review whether risk limits should be state-dependent.", "Regime probabilities are model-based and can flip quickly near 50%.", "regime"))
    # 15 pro-forma alpha
    if "ab_alpha" in m and np.isfinite(m.get("ab_alpha", np.nan)):
        ta = m["ab_t_alpha"]
        out.append(Insight("Neutral observation", "Pro-forma risk-adjusted performance vs benchmark",
            f"Applying today's weights to history: annualised alpha {m['ab_alpha']:+.1%} (t={ta:.1f}), information ratio {m['ir']:.2f}, tracking error {_pct(m['te'])}.",
            f"Alpha t-stat {ta:.1f}" + (" (not significant)" if abs(ta) < 2 else ""),
            "Indicates whether the CURRENT mix would have beaten the benchmark per unit of risk. It does not measure whether past decisions added value.",
            "To evaluate decisions, supply purchase dates and review the Decision Scorecard below.",
            "Hindsight bias: today's holdings are survivors of past decisions. Alpha estimates are noisy (|t|<2 is indistinguishable from luck).", "alpha"))
    # data quality
    if ctx.coverage < 0.999 or stale:
        out.append(Insight("Warning", "Data quality",
            (f"Risk analytics cover {_pct(ctx.coverage)} of invested value. " if ctx.coverage < 0.999 else "")
            + (f"Price data is {stale[1]} business days old (last date {stale[0].date()})." if stale else ""),
            "Coverage / staleness", "Risk and valuation figures are only as current as the inputs.",
            "Update prices or holdings.", "—", "dq"))
    order = {c: i for i, c in enumerate(CATS)}
    out.sort(key=lambda x: order[x.category])
    return out


def decision_scorecard(ctx, prices: pd.DataFrame) -> pd.DataFrame | None:
    """Per-holding: price return since purchase_date vs benchmark over the same window."""
    b = ctx.settings.benchmark
    if b not in prices.columns:
        return None
    rows = []
    for r in ctx.holdings.itertuples():
        d = pd.to_datetime(r.purchase_date, errors="coerce")
        if pd.isna(d) or r.ticker not in prices.columns or r.market_value <= 0:
            continue
        s = prices[r.ticker].dropna(); bs = prices[b].dropna()
        s0 = s[s.index >= d]; b0 = bs[bs.index >= d]
        if len(s0) < 20 or len(b0) < 20:
            continue
        ret = r.price / s0.iloc[0] - 1
        bret = bs.iloc[-1] / b0.iloc[0] - 1
        yrs = (s.index[-1] - s0.index[0]).days / 365.25
        rows.append(dict(Ticker=r.ticker, Purchased=d.date(), Years=yrs, Return=ret, Benchmark=bret,
                         Excess=ret - bret, MV=r.market_value))
    if not rows:
        return None
    return pd.DataFrame(rows)


def summary_text(ctx, vol_ratio_window: int = 20) -> str:
    """Plain-language summary built ONLY from calculated values."""
    m, h = ctx.metrics, ctx.holdings
    if not m or ctx.ret.empty:
        return "Not enough aligned price history to compute risk statements."
    parts = []
    pr = ctx.port_ret
    n = max(int(round(vol_ratio_window * ctx.ppy / 252)), 5)
    vs, vl = rk.ann_vol(pr.tail(n), ctx.ppy), m["vol"]
    ratio = vs / vl
    trend = "increased" if ratio > 1.1 else "decreased" if ratio < 0.9 else "been broadly stable"
    parts.append(f"Portfolio volatility has {trend} over the last {n} periods ({vs:.1%} annualised vs {vl:.1%} over the lookback).")
    inv = h[h.market_value > 0]
    sw = inv.groupby("sector").weight.sum().sort_values(ascending=False)
    if len(sw) >= 2:
        parts.append(f"{sw.index[0]} and {sw.index[1]} account for {sw.iloc[:2].sum():.0%} of total portfolio exposure.")
    elif len(sw) == 1:
        parts.append(f"All invested capital is in {sw.index[0]}.")
    rc = ctx.rc
    imb = rc[(rc.pct > 0.10) & (rc.pct > 1.5 * rc.weight / rc.weight.sum())]
    if len(imb):
        parts.append(f"{len(imb)} holding(s) ({', '.join(imb.index)}) contribute disproportionately to total portfolio risk "
                     f"({imb.pct.sum():.0%} of volatility vs {imb.weight.sum() / rc.weight.sum():.0%} of invested weight).")
    else:
        top = rc.pct.sort_values(ascending=False)
        parts.append(f"Risk is spread without a single dominant contributor; the largest is {top.index[0]} at {top.iloc[0]:.0%} of volatility.")
    if "beta" in m:
        parts.append(f"Beta to {ctx.settings.benchmark} is {m['beta']:.2f}.")
    if m["current_dd"] < -0.02:
        parts.append(f"The portfolio is currently {abs(m['current_dd']):.1%} below its peak in the lookback window.")
    return " ".join(parts)

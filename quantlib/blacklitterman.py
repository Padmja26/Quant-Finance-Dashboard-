"""Black–Litterman model.

Prior (equilibrium):     π = δ Σ w_mkt                       (excess returns, reverse optimisation)
Views:                   P μ = Q + ε,  ε ~ N(0, Ω)
Ω (from confidence c):   Ω_kk = (1/c_k − 1) · p_k (τΣ) p_kᵀ     (c→1: certain, c→0: ignorable)
Posterior mean:          μ_BL = π + τΣPᵀ (P τΣ Pᵀ + Ω)⁻¹ (Q − Pπ)
Posterior covariance:    Σ_BL = Σ + τΣ − τΣPᵀ (PτΣPᵀ + Ω)⁻¹ PτΣ
With no views μ_BL = π, and the unconstrained optimum recovers w_mkt exactly.

Market weights: the dataset has no market caps, so the default 'market' portfolio is the current
portfolio (or equal weight / a user-supplied cap column). This is a modelling proxy, stated in the UI.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class View:
    kind: str            # 'absolute' | 'relative' | 'sector_vs_bench' | 'sector_abs'
    q: float             # annual return (absolute) or annual outperformance (others), decimal
    confidence: float    # 0..1
    asset_a: str | None = None
    asset_b: str | None = None
    sector: str | None = None

    def describe(self) -> str:
        if self.kind == "absolute":
            return f"{self.asset_a} returns {self.q:+.1%} p.a."
        if self.kind == "relative":
            return f"{self.asset_a} outperforms {self.asset_b} by {self.q:+.1%} p.a."
        if self.kind == "sector_vs_bench":
            return f"{self.sector} sector outperforms the equilibrium portfolio by {self.q:+.1%} p.a."
        return f"{self.sector} sector returns {self.q:+.1%} p.a."


def implied_risk_aversion(bench_ret: pd.Series, rf: float, ppy: int, lo=1.0, hi=10.0, default=2.5) -> float:
    ex = bench_ret.mean() * ppy - rf
    v = bench_ret.var(ddof=1) * ppy
    d = ex / v if v > 0 else default
    return float(np.clip(d, lo, hi)) if np.isfinite(d) and d > 0 else default


def equilibrium_returns(cov: pd.DataFrame, w_mkt: np.ndarray, delta: float) -> pd.Series:
    return pd.Series(delta * cov.values @ np.asarray(w_mkt), index=cov.index, name="Prior π (excess)")


def _within(sector_mask: np.ndarray, w_ref: np.ndarray) -> np.ndarray:
    v = np.where(sector_mask, w_ref, 0.0)
    return v / v.sum() if v.sum() > 0 else sector_mask / max(sector_mask.sum(), 1)


def build_PQ(views: list[View], tickers: list, sectors: pd.Series, w_ref: np.ndarray, rf: float):
    n = len(tickers)
    P = np.zeros((len(views), n)); Q = np.zeros(len(views)); conf = np.zeros(len(views))
    idx = {t: i for i, t in enumerate(tickers)}
    for k, v in enumerate(views):
        if v.kind == "absolute":
            P[k, idx[v.asset_a]] = 1; Q[k] = v.q - rf
        elif v.kind == "relative":
            P[k, idx[v.asset_a]] = 1; P[k, idx[v.asset_b]] = -1; Q[k] = v.q
        elif v.kind in ("sector_vs_bench", "sector_abs"):
            mask = (sectors.values == v.sector).astype(float)
            if mask.sum() == 0:
                raise ValueError(f"No holdings in sector '{v.sector}'.")
            p = _within(mask, w_ref)
            if v.kind == "sector_vs_bench":
                P[k] = p - w_ref / w_ref.sum(); Q[k] = v.q
            else:
                P[k] = p; Q[k] = v.q - rf
        else:
            raise ValueError(v.kind)
        conf[k] = np.clip(v.confidence, 0.01, 0.99)
    return P, Q, conf


def posterior(pi: pd.Series, cov: pd.DataFrame, P, Q, conf, tau: float = 0.05) -> dict:
    S = cov.values; n = len(S)
    if len(Q) == 0:
        return dict(mu=pi.copy(), cov=cov.copy(), omega=np.zeros((0, 0)))
    tS = tau * S
    PtSP = P @ tS @ P.T
    omega = np.diag((1.0 / conf - 1.0) * np.diag(PtSP))
    A = PtSP + omega
    mu = pi.values + tS @ P.T @ np.linalg.solve(A, Q - P @ pi.values)
    Spost = S + tS - tS @ P.T @ np.linalg.solve(A, P @ tS)
    return dict(mu=pd.Series(mu, index=pi.index, name="Posterior μ (excess)"),
                cov=pd.DataFrame(Spost, index=cov.index, columns=cov.columns), omega=omega)


def view_diagnostics(views, P, Q, pi: pd.Series, post_mu: pd.Series, conf, rf) -> pd.DataFrame:
    rows = []
    for k, v in enumerate(views):
        off = rf if v.kind in ("absolute", "sector_abs") else 0.0
        rows.append({"View": v.describe(), "Confidence": conf[k],
                     "Prior-implied": float(P[k] @ pi.values + off),
                     "Your view": float(Q[k] + off),
                     "Posterior-implied": float(P[k] @ post_mu.values + off)})
    return pd.DataFrame(rows)


def explain_influence(views, vd: pd.DataFrame, w_prior: pd.Series, w_bl: pd.Series, top: int = 3) -> list[str]:
    out = []
    dw = (w_bl - w_prior)
    for k, v in enumerate(views):
        r = vd.iloc[k]
        pull = (r["Posterior-implied"] - r["Prior-implied"]) / (r["Your view"] - r["Prior-implied"]) \
            if abs(r["Your view"] - r["Prior-implied"]) > 1e-12 else np.nan
        out.append(f"View {k + 1} — {v.describe()} (confidence {r['Confidence']:.0%}): the model-implied figure moved "
                   f"from {r['Prior-implied']:+.1%} (market-implied) to {r['Posterior-implied']:+.1%} "
                   f"(you asked for {r['Your view']:+.1%}"
                   + (f"; it adopted {pull:.0%} of the gap" if np.isfinite(pull) else "") + ").")
    if len(dw):
        up = dw.sort_values(ascending=False).head(top); dn = dw.sort_values().head(top)
        out.append("Largest weight increases vs. equilibrium: " + ", ".join(f"{t} {x:+.1%}" for t, x in up.items() if x > 1e-4)
                   + ". Largest decreases: " + ", ".join(f"{t} {x:+.1%}" for t, x in dn.items() if x < -1e-4) + ".")
    return out

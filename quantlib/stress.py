"""Stress testing.

Three distinct kinds of scenario (labelled everywhere in the UI):
  Historical-replay : ACTUAL asset returns over a date window in YOUR uploaded data, applied to today's holdings.
  Historical-stylized: approximate magnitudes of well-known episodes (market shock + sector add-ons). These
                       are round-number ASSUMPTIONS for illustration, not computed from your data. Editable.
  Hypothetical      : user/committee defined shocks.

Stock impact (linear):  ΔP_i = β_i·M + S_sector(i) + ρ_sector(i)·(Δrate/100bp) + φ_sector(i)·(FX/5%) + ω_sector(i)·(Oil/20%)
β_i is estimated from data; the sector sensitivities ρ, φ, ω are ASSUMPTIONS (editable table) and not estimated.
Linear beta scaling typically UNDERSTATES losses in extreme crashes (correlations and betas rise in stress).
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np
import pandas as pd

DEFAULT_SENS = pd.DataFrame({
    "rate_per_100bp": {"IT": -0.010, "Financials": -0.010, "Energy": 0.0, "Utilities": -0.030, "Consumer": -0.015,
                       "Healthcare": -0.010, "Industrials": -0.020, "Materials": -0.010, "Real Estate": -0.050,
                       "Autos": -0.020},
    "fx_per_5pct_inr_depr": {"IT": 0.030, "Financials": -0.005, "Energy": -0.010, "Utilities": -0.005,
                             "Consumer": -0.010, "Healthcare": 0.015, "Industrials": -0.005, "Materials": 0.005,
                             "Real Estate": 0.0, "Autos": -0.010},
    "oil_per_20pct": {"IT": 0.0, "Financials": -0.005, "Energy": 0.040, "Utilities": -0.010, "Consumer": -0.015,
                      "Healthcare": -0.005, "Industrials": -0.015, "Materials": -0.010, "Real Estate": -0.005,
                      "Autos": -0.030},
})


@dataclass
class Scenario:
    name: str
    category: str                       # Historical-stylized | Hypothetical | Custom | Historical-replay
    market: float = 0.0                 # broad market move, decimal
    sector: dict = field(default_factory=dict)
    rate_bp: float = 0.0
    fx_pct: float = 0.0                 # INR depreciation %, e.g. 5 = 5%
    oil_pct: float = 0.0
    note: str = ""
    replay: tuple | None = None         # (start, end) timestamps


def preset_scenarios() -> list[Scenario]:
    S = Scenario
    return [
        S("2008 Global Financial Crisis (stylized)", "Historical-stylized", -0.55,
          {"Financials": -0.10, "Industrials": -0.05, "Materials": -0.08, "Energy": -0.05},
          note="Approximate peak-to-trough magnitude of broad equity indices in 2007–09; sector add-ons are illustrative."),
        S("2020 COVID crash (stylized)", "Historical-stylized", -0.35,
          {"Energy": -0.10, "Financials": -0.05, "Industrials": -0.03, "Healthcare": 0.05, "IT": 0.03},
          note="Approximate Feb–Mar 2020 drawdown of broad indices; sector add-ons are illustrative."),
        S("2022 rate-hike / inflation shock (stylized)", "Historical-stylized", -0.20,
          {"IT": -0.05, "Consumer": -0.02}, rate_bp=200,
          note="Approximate 2022 drawdown with a 200bp tightening component; sector add-ons are illustrative."),
        S("Market −10%", "Hypothetical", -0.10),
        S("Market −20%", "Hypothetical", -0.20),
        S("Market −30%", "Hypothetical", -0.30),
        S("Rates +100 bp", "Hypothetical", rate_bp=100, note="Uses editable sector rate sensitivities (assumptions)."),
        S("Rates +200 bp", "Hypothetical", rate_bp=200, note="Uses editable sector rate sensitivities (assumptions)."),
        S("INR depreciates 5%", "Hypothetical", fx_pct=5, note="Uses editable sector FX sensitivities (assumptions)."),
        S("Oil +20%", "Hypothetical", oil_pct=20, note="Uses editable sector oil sensitivities (assumptions)."),
        S("IT sector −15%", "Hypothetical", sector={"IT": -0.15}),
        S("Financials −20%", "Hypothetical", sector={"Financials": -0.20}),
        S("IT −15% & Financials −20% (simultaneous)", "Hypothetical", sector={"IT": -0.15, "Financials": -0.20}),
    ]


def run_scenario(sc: Scenario, h: pd.DataFrame, betas: pd.Series, total_value: float, sens: pd.DataFrame,
                 prices: pd.DataFrame | None = None, benchmark: str | None = None) -> dict:
    """h: valued holdings (ticker, sector, market_value). Returns dict with per-stock table & totals."""
    h = h[h["market_value"] > 0].copy()
    notes = []
    if sc.replay is not None:
        a, b = sc.replay
        px = prices.loc[a:b]
        imp, miss = {}, []
        for t in h["ticker"]:
            if t in px.columns and px[t].dropna().shape[0] >= 2:
                s = px[t].dropna(); imp[t] = s.iloc[-1] / s.iloc[0] - 1
            else:
                miss.append(t)
        if miss:
            notes.append(f"No data in window for {miss}: assumed 0% change.")
        h["impact"] = h["ticker"].map(imp).fillna(0.0)
        bench = None
        if benchmark in px.columns and px[benchmark].dropna().shape[0] >= 2:
            s = px[benchmark].dropna(); bench = float(s.iloc[-1] / s.iloc[0] - 1)
    else:
        b_i = h["ticker"].map(betas)
        if b_i.isna().any():
            notes.append("Holdings without an estimated beta use β=1.0: " + ", ".join(h.loc[b_i.isna(), "ticker"]))
        b_i = b_i.fillna(1.0)
        sec = h["sector"]
        sec_shock = sec.map(sc.sector).fillna(0.0)
        s_ = sens.reindex(sec).fillna(0.0)
        imp = (b_i.values * sc.market + sec_shock.values + s_["rate_per_100bp"].values * sc.rate_bp / 100
               + s_["fx_per_5pct_inr_depr"].values * sc.fx_pct / 5 + s_["oil_per_20pct"].values * sc.oil_pct / 20)
        h["impact"] = np.maximum(imp, -1.0)
        bench = sc.market if sc.market != 0 else None
    h["pnl"] = h["market_value"] * h["impact"]
    h["value_after"] = h["market_value"] + h["pnl"]
    loss = h["pnl"].sum()
    h["share_of_pnl"] = h["pnl"] / loss if loss != 0 else 0.0
    sector = h.groupby("sector").agg(market_value=("market_value", "sum"), pnl=("pnl", "sum"))
    sector["impact"] = sector["pnl"] / sector["market_value"]
    return dict(scenario=sc, stocks=h[["ticker", "sector", "market_value", "impact", "pnl", "value_after",
                                       "share_of_pnl"]].sort_values("pnl"),
                sector=sector.sort_values("pnl"), pnl=float(loss), pnl_pct_total=float(loss / total_value),
                value_after=float(total_value + loss), bench=bench, notes=notes)


def worst_window(r: pd.Series, k: int) -> tuple:
    """Worst compounded return over any k consecutive observations: (start, end, ret)."""
    if len(r) < k:
        return None
    lw = np.log1p(r.values)
    c = np.concatenate([[0], np.cumsum(lw)])
    roll = c[k:] - c[:-k]
    i = int(np.argmin(roll))
    return r.index[i], r.index[i + k - 1], float(np.expm1(roll[i]))

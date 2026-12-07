"""Generate the SYNTHETIC demo dataset (prices + holdings).

Everything produced here is simulated: fictional companies, fictional prices.
Model: 2-state Markov regime market factor with GARCH(1,1)-style clustering,
fat-tailed (Student-t) shocks, sector factors and idiosyncratic noise.
Run:  python scripts/generate_sample_data.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

import os
SEED = int(os.environ.get("SEED", 21))
OUT = Path(__file__).resolve().parents[1] / "data"

UNIVERSE = [  # ticker, name, sector, beta, idio_vol(daily), start_price, target_weight
    ("AURM", "Aurum Infotech", "IT", 1.00, 0.0115, 1450, 0.150),
    ("NVTX", "Novatrix Systems", "IT", 1.05, 0.0130, 3100, 0.135),
    ("CYBX", "Cybex Digital", "IT", 0.95, 0.0140, 820, 0.100),
    ("BNKA", "Bharat Mercantile Bank", "Financials", 1.20, 0.0120, 1520, 0.120),
    ("CRDT", "Crestline Finance", "Financials", 1.30, 0.0150, 640, 0.080),
    ("HRZN", "Horizon Capital", "Financials", 1.15, 0.0125, 1080, 0.070),
    ("ANVL", "Anvil Insurance", "Financials", 1.00, 0.0110, 1290, 0.040),
    ("PETR", "Petrolux Energy", "Energy", 1.05, 0.0120, 2480, 0.055),
    ("GRDX", "Gridex Power", "Utilities", 0.60, 0.0100, 310, 0.030),
    ("FMCG", "Everfresh Consumer", "Consumer", 0.60, 0.0085, 2350, 0.045),
    ("RTLX", "Retailix", "Consumer", 0.85, 0.0140, 3600, 0.030),
    ("PHRM", "Meridian Pharma", "Healthcare", 0.70, 0.0110, 1120, 0.040),
    ("BLDR", "Bastion Engineering", "Industrials", 1.10, 0.0135, 2900, 0.040),
    ("STLM", "Steelmark Metals", "Materials", 1.35, 0.0165, 112, 0.040),
]
SECTOR_VOL = 0.0060


def t_shocks(rng, df, size):
    return rng.standard_t(df, size) / np.sqrt(df / (df - 2))


def main():
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("2021-12-01", "2026-11-30")
    T = len(dates)
    P = np.array([[0.985, 0.015], [0.05, 0.95]])
    s = np.zeros(T, dtype=int)
    for t in range(1, T):
        s[t] = rng.choice(2, p=P[s[t - 1]])
    mult = np.where(s == 0, 1.0, 2.1)
    drift = np.where(s == 0, 0.00060, -0.00090)
    om, a, b = 0.0075 ** 2 * 0.03, 0.07, 0.90
    var = 0.0075 ** 2
    z = t_shocks(rng, 7, T)
    m = np.zeros(T)
    for t in range(T):
        eps = np.sqrt(var) * z[t]
        m[t] = drift[t] + mult[t] * eps
        var = om + a * eps ** 2 + b * var
    sectors = sorted({u[2] for u in UNIVERSE})
    f = {sec: t_shocks(rng, 6, T) * SECTOR_VOL * np.sqrt(mult) for sec in sectors}
    px = {}
    for tk, name, sec, beta, iv, p0, _ in UNIVERSE:
        e = t_shocks(rng, 5, T) * iv * np.sqrt(mult)
        r = np.clip(0.0002 + beta * m + f[sec] + e, -0.35, 0.35)
        px[tk] = p0 * np.cumprod(1 + r)
    px["BENCH"] = 1000 * np.cumprod(1 + m)
    prices = pd.DataFrame(px, index=dates).round(2)
    prices.index.name = "Date"
    prices.to_csv(OUT / "sample_prices.csv")

    total = 1.0e7
    last = prices.iloc[-1]
    rows = []
    for tk, name, sec, beta, iv, p0, w in UNIVERSE:
        qty = int(round(w * total / last[tk]))
        k = int(rng.integers(60, T - 60))
        rows.append(dict(
            ticker=tk, name=name, sector=sec, asset_class="Equity", quantity=qty,
            avg_price=float(prices[tk].iloc[k]), purchase_date=dates[k].date().isoformat(),
            avg_daily_volume=int(rng.integers(400_000, 4_000_000)) if tk != "BLDR" else 60_000))
    pd.DataFrame(rows).to_csv(OUT / "sample_holdings.csv", index=False)
    print("stress-regime share:", round(float(s.mean()), 3), "| rows:", T)


if __name__ == "__main__":
    main()

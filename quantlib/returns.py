"""Return calculations: frequency conversion, lookback windows, annualisation."""
from __future__ import annotations
import numpy as np
import pandas as pd

FREQ = {"Daily": ("D", 252), "Weekly": ("W-FRI", 52), "Monthly": ("ME", 12)}


def periods_per_year(freq: str) -> int:
    return FREQ[freq][1]


def resample_prices(prices: pd.DataFrame | pd.Series, freq: str):
    """Last observation of each period. The final period may be partial."""
    if freq == "Daily":
        return prices
    return prices.resample(FREQ[freq][0]).last().dropna(how="all")


def compute_returns(prices, kind: str = "simple"):
    """Simple or log returns. No forward filling is done here (see data.py)."""
    p = prices.astype(float)
    if kind == "log":
        out = np.log(p / p.shift(1))
    else:
        out = p.pct_change(fill_method=None)
    return out.iloc[1:]


def lookback_periods(lookback_days: int | None, freq: str) -> int | None:
    """Convert a lookback expressed in trading days to a number of periods."""
    if not lookback_days:
        return None
    return max(int(round(lookback_days * periods_per_year(freq) / 252)), 2)


def tail_window(obj, n: int | None):
    return obj if not n else obj.iloc[-n:]


def cumulative(returns: pd.Series, start: float = 1.0) -> pd.Series:
    return start * (1 + returns).cumprod()


def annualise_return(returns: pd.Series, ppy: int) -> float:
    """Geometric (CAGR-style) annualisation."""
    r = returns.dropna()
    if len(r) == 0:
        return float("nan")
    total = float((1 + r).prod())
    return total ** (ppy / len(r)) - 1 if total > 0 else -1.0

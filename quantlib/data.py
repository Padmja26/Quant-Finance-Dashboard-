"""Data ingestion & validation: holdings and price CSVs.

Rules enforced here (never silently):
  * every cleaning action is reported in a DataReport
  * prices are NOT fabricated: forward-fill is limited and counted, long gaps stay NaN
  * suspected corporate actions are flagged; adjustment is opt-in
"""
from __future__ import annotations
from dataclasses import dataclass, field
import io
import numpy as np
import pandas as pd

HOLD_ALIASES = {
    "symbol": "ticker", "ticker_symbol": "ticker", "qty": "quantity", "shares": "quantity",
    "avg_cost": "avg_price", "average_price": "avg_price", "purchase_price": "avg_price",
    "cost_price": "avg_price", "company": "name", "company_name": "name",
    "adv": "avg_daily_volume", "volume": "avg_daily_volume",
}
HOLD_REQUIRED = ["ticker", "quantity", "avg_price"]
HOLD_COLUMNS = ["ticker", "name", "sector", "asset_class", "quantity", "avg_price",
                "purchase_date", "avg_daily_volume", "price_override"]


@dataclass
class DataReport:
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    info: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def _read(src) -> pd.DataFrame:
    if isinstance(src, pd.DataFrame):
        return src.copy()
    if isinstance(src, (str, bytes)) and not isinstance(src, io.IOBase):
        return pd.read_csv(src)
    return pd.read_csv(src)


def empty_holdings() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in HOLD_COLUMNS}).astype(
        {"quantity": float, "avg_price": float, "avg_daily_volume": float, "price_override": float})


def normalise_holdings(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure all holdings columns exist with proper dtypes (used after manual edits)."""
    out = df.copy()
    out.columns = [str(c).strip().lower().replace(" ", "_") for c in out.columns]
    out = out.rename(columns=HOLD_ALIASES)
    for c in HOLD_COLUMNS:
        if c not in out.columns:
            out[c] = np.nan if c in ("quantity", "avg_price", "avg_daily_volume", "price_override") else ""
    out["ticker"] = out["ticker"].astype(str).str.strip().str.upper()
    out = out[~out["ticker"].isin(["", "NAN", "NONE"])]
    for c in ("quantity", "avg_price", "avg_daily_volume", "price_override"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("name", "sector", "asset_class"):
        out[c] = out[c].fillna("").astype(str).str.strip()
    out["name"] = np.where(out["name"] == "", out["ticker"], out["name"])
    out["sector"] = np.where(out["sector"] == "", "Unclassified", out["sector"])
    out["asset_class"] = np.where(out["asset_class"] == "", "Equity", out["asset_class"])
    out["purchase_date"] = out["purchase_date"].fillna("").astype(str).str.slice(0, 10)
    return out[HOLD_COLUMNS].reset_index(drop=True)


def parse_holdings(src) -> tuple[pd.DataFrame, DataReport]:
    rep = DataReport()
    try:
        raw = _read(src)
    except Exception as e:  # noqa: BLE001
        rep.errors.append(f"Could not read holdings file: {e}")
        return empty_holdings(), rep
    raw.columns = [str(c).strip().lower().replace(" ", "_") for c in raw.columns]
    raw = raw.rename(columns=HOLD_ALIASES)
    missing = [c for c in HOLD_REQUIRED if c not in raw.columns]
    if missing:
        rep.errors.append(f"Missing required column(s): {missing}. Required: {HOLD_REQUIRED}.")
        return empty_holdings(), rep
    df = normalise_holdings(raw)
    n0 = len(df)
    bad = df["quantity"].isna() | df["avg_price"].isna()
    if bad.any():
        rep.warnings.append(f"Dropped {int(bad.sum())} row(s) with non-numeric quantity/avg_price: "
                            f"{df.loc[bad, 'ticker'].tolist()}")
        df = df[~bad]
    neg = (df["quantity"] <= 0) | (df["avg_price"] <= 0)
    if neg.any():
        rep.warnings.append("Dropped row(s) with quantity<=0 or avg_price<=0 (short positions are not "
                            f"supported in this version): {df.loc[neg, 'ticker'].tolist()}")
        df = df[~neg]
    dup = df["ticker"].duplicated(keep=False)
    if dup.any():
        rep.warnings.append(f"Duplicate tickers aggregated (quantity summed, cost weighted): "
                            f"{sorted(df.loc[dup, 'ticker'].unique())}")
        df["_cost"] = df["quantity"] * df["avg_price"]
        agg = df.groupby("ticker", sort=False).agg(
            name=("name", "first"), sector=("sector", "first"), asset_class=("asset_class", "first"),
            quantity=("quantity", "sum"), _cost=("_cost", "sum"), purchase_date=("purchase_date", "first"),
            avg_daily_volume=("avg_daily_volume", "first"), price_override=("price_override", "first"))
        agg["avg_price"] = agg["_cost"] / agg["quantity"]
        df = agg.drop(columns="_cost").reset_index()[HOLD_COLUMNS]
    if df.empty:
        rep.errors.append("No valid holdings rows found.")
    rep.info.append(f"Loaded {len(df)} of {n0} rows.")
    return df.reset_index(drop=True), rep


def _snap_ratio(x: float, tol: float = 0.03):
    """If a price ratio looks like a split factor (k or 1/k), return the snapped ratio."""
    for k in (2, 3, 4, 5, 8, 10, 20):
        for cand in (1 / k, float(k)):
            if abs(x / cand - 1) < tol:
                return cand
    return None


def parse_prices(src, max_ffill: int = 5, min_valid_frac: float = 0.5,
                 auto_adjust_splits: bool = False, jump_threshold: float = 0.25
                 ) -> tuple[pd.DataFrame, DataReport]:
    """Parse a wide (Date,T1,T2,...) or long (date,ticker,close) price CSV into an aligned frame."""
    rep = DataReport()
    try:
        raw = _read(src)
    except Exception as e:  # noqa: BLE001
        rep.errors.append(f"Could not read price file: {e}")
        return pd.DataFrame(), rep
    cols = {str(c).strip().lower(): c for c in raw.columns}
    if {"date", "ticker"} <= set(cols) and any(k in cols for k in ("close", "adj_close", "price", "adj close")):
        pc = next(cols[k] for k in ("adj_close", "adj close", "close", "price") if k in cols)
        raw = raw.pivot_table(index=cols["date"], columns=cols["ticker"], values=pc, aggfunc="last")
        raw.index.name = "Date"
        rep.info.append("Detected long format (date, ticker, close) and pivoted to wide.")
    else:
        raw = raw.rename(columns={raw.columns[0]: "Date"}).set_index("Date")
    idx = pd.to_datetime(raw.index, errors="coerce")
    nat = idx.isna()
    if nat.any():
        rep.warnings.append(f"Dropped {int(nat.sum())} row(s) with unparseable dates.")
    raw = raw[~nat]
    raw.index = idx[~nat]
    raw.columns = [str(c).strip().upper() for c in raw.columns]
    if raw.columns.duplicated().any():
        rep.errors.append("Duplicate ticker columns in price file.")
        return pd.DataFrame(), rep
    raw = raw.apply(pd.to_numeric, errors="coerce")
    if raw.index.duplicated().any():
        rep.warnings.append(f"{int(raw.index.duplicated().sum())} duplicate date(s): kept the last row.")
        raw = raw[~raw.index.duplicated(keep="last")]
    raw = raw.sort_index()
    nonpos = (raw <= 0)
    if nonpos.any().any():
        rep.warnings.append("Non-positive prices set to missing in: "
                            f"{list(raw.columns[nonpos.any()])}")
        raw = raw.mask(nonpos)
    raw = raw.dropna(how="all", axis=1).dropna(how="all", axis=0)
    if raw.empty:
        rep.errors.append("No usable price data after cleaning.")
        return raw, rep
    # Missing data handling
    miss_before = raw.isna().sum()
    first = raw.apply(lambda s: s.first_valid_index())
    last = raw.apply(lambda s: s.last_valid_index())
    filled = raw.ffill(limit=max_ffill)
    # do not fill after a series' last valid date (delisting / stale feed) beyond the limit
    nfilled = (miss_before - filled.isna().sum())
    inner_miss = {c: int(filled[c].loc[first[c]:last[c]].isna().sum()) for c in raw.columns}
    for c in raw.columns:
        if nfilled[c] > 0:
            rep.info.append(f"{c}: forward-filled {int(nfilled[c])} missing value(s) (limit {max_ffill} days).")
        if inner_miss[c] > 0:
            rep.warnings.append(f"{c}: {inner_miss[c]} gap value(s) remain after limited fill — rows with "
                                "gaps are excluded from aligned calculations.")
        frac_valid = filled[c].notna().mean()
        if frac_valid < min_valid_frac:
            rep.warnings.append(f"{c}: only {frac_valid:.0%} of dates have prices — likely unusable.")
        if last[c] < raw.index.max() - pd.Timedelta(days=7):
            rep.warnings.append(f"{c}: last price is {last[c].date()} — series ends before the dataset "
                                "(delisted or stale).")
    raw = filled
    # Corporate action detection
    rets = raw.pct_change(fill_method=None)
    for c in raw.columns:
        jumps = rets[c][rets[c].abs() > jump_threshold].dropna()
        for d, r in jumps.items():
            ratio = 1 + r
            snap = _snap_ratio(ratio)
            if snap is not None and auto_adjust_splits:
                raw.loc[raw.index < d, c] *= snap
                rep.warnings.append(f"{c}: {d.date()} move of {r:+.1%} looks like a split/consolidation "
                                    f"(factor {snap:g}); history before that date was ADJUSTED.")
            elif snap is not None:
                rep.warnings.append(f"{c}: {d.date()} move of {r:+.1%} matches a split-like factor "
                                    f"({snap:g}). Prices may be unadjusted — enable split auto-adjust "
                                    "or upload adjusted prices.")
            else:
                rep.warnings.append(f"{c}: {d.date()} single-day move of {r:+.1%} — verify (corporate "
                                    "action, data error or genuine shock).")
    rep.info.append(f"{raw.shape[1]} series, {raw.shape[0]} dates, {raw.index.min().date()} → "
                    f"{raw.index.max().date()}.")
    return raw, rep


def merge_prices(existing: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """New data wins where both exist; union of dates and tickers."""
    if existing is None or existing.empty:
        return new
    return new.combine_first(existing).sort_index()


def staleness(prices: pd.DataFrame, today: pd.Timestamp | None = None, bdays: int = 5):
    """Return (is_stale, last_date, business_days_old)."""
    if prices is None or len(prices) == 0:
        return False, pd.NaT, 0
    today = pd.Timestamp.today().normalize() if today is None else today
    last = prices.index.max()
    age = int(np.busday_count(last.date(), today.date())) if today > last else 0
    return age > bdays, last, age


def validate_holdings_vs_prices(h: pd.DataFrame, prices: pd.DataFrame, benchmark: str) -> DataReport:
    rep = DataReport()
    for t in h["ticker"]:
        has_override = pd.notna(h.loc[h.ticker == t, "price_override"]).any()
        if t not in prices.columns:
            msg = f"{t}: no price history uploaded."
            msg += " Using price override for valuation only (excluded from risk analytics)." if has_override \
                else " Position cannot be valued — add a price override or upload prices."
            rep.warnings.append(msg)
    if benchmark not in prices.columns:
        rep.warnings.append(f"Benchmark '{benchmark}' not in price data — beta, tracking error and "
                            "benchmark comparisons are unavailable.")
    return rep


def holdings_template() -> str:
    return ("ticker,name,sector,asset_class,quantity,avg_price,purchase_date,avg_daily_volume,price_override\n"
            "ABC,Example Co,IT,Equity,100,250.50,2024-03-15,1500000,\n"
            "XYZ,Another Co,Financials,Equity,200,98.20,2023-11-02,900000,\n")


def prices_template() -> str:
    return ("Date,ABC,XYZ,BENCH\n2024-01-01,250.0,98.0,1000.0\n2024-01-02,251.4,97.6,1003.2\n"
            "2024-01-03,249.9,98.9,1001.1\n")

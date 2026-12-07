"""Committee report: a self-contained HTML document built from live context + insights."""
from __future__ import annotations
import html
import pandas as pd
import plotly.graph_objects as go


def _tbl(df: pd.DataFrame, fmt: dict | None = None) -> str:
    fmt = fmt or {}
    d = df.copy()
    for c, f in fmt.items():
        if c in d:
            d[c] = d[c].map(lambda v, f=f: f(v) if pd.notna(v) else "—")
    return d.to_html(index=False, escape=True, border=0, classes="t")


def build_html(ctx, insights, source_label: str, summary: str, extra: dict | None = None) -> str:
    s, m, cur = ctx.settings, ctx.metrics, ctx.settings.currency
    h = ctx.holdings
    pct = lambda v: f"{v:.1%}" if pd.notna(v) else "—"  # noqa: E731
    kp = [("Total value", f"{cur}{ctx.total_value:,.0f}"), ("Cash", f"{cur}{ctx.cash:,.0f}"),
          ("Ann. volatility", pct(m.get("vol"))), ("Sharpe", f"{m.get('sharpe', float('nan')):.2f}"),
          ("Max drawdown", pct(m.get("mdd"))), ("Beta", f"{m.get('beta', float('nan')):.2f}"),
          (f"VaR {s.var_conf:.0%} (1 period)", pct(m.get("var"))), ("ES", pct(m.get("cvar")))]
    kp_html = "".join(f"<div class='k'><span>{a}</span><b>{b}</b></div>" for a, b in kp)
    figs = ""
    if len(ctx.rc):
        r = ctx.rc.sort_values("pct")
        f = go.Figure(go.Bar(x=r["pct"] * 100, y=r.index, orientation="h", marker_color="#4C9AFF"))
        f.update_layout(template="plotly_dark", height=380, title="Share of portfolio volatility (%)",
                        margin=dict(l=60, r=20, t=40, b=30), paper_bgcolor="#0E1117", plot_bgcolor="#0E1117")
        figs += f.to_html(full_html=False, include_plotlyjs="cdn")
    hold = h[h.market_value > 0][["ticker", "name", "sector", "market_value", "weight", "pnl_pct", "hist_vol", "beta", "risk_pct"]]
    hold = hold.rename(columns={"ticker": "Ticker", "name": "Name", "sector": "Sector", "market_value": "Market value",
                                "weight": "Weight", "pnl_pct": "Unrealised P&L %", "hist_vol": "Hist. vol",
                                "beta": "Beta", "risk_pct": "Risk share"})
    ins_html = ""
    for i in insights:
        ins_html += (f"<div class='ins {i.category.split()[0].lower()}'><h4>[{i.category}] {html.escape(i.title)}</h4>"
                     f"<p><b>Finding:</b> {html.escape(i.finding)}</p><p><b>Metric:</b> {html.escape(i.metric)}</p>"
                     f"<p><b>Why it matters:</b> {html.escape(i.why)}</p><p><b>Potential committee action:</b> {html.escape(i.action)}</p>"
                     f"<p class='lim'><b>Confidence / limitations:</b> {html.escape(i.limits)}</p></div>")
    banner = ("<div class='demo'>DEMO DATA — synthetic prices and holdings. Not real market information.</div>"
              if "DEMO" in source_label.upper() else "")
    return f"""<!doctype html><html><head><meta charset='utf-8'><title>Portfolio Risk Committee Report</title>
<style>body{{background:#0E1117;color:#E6EDF3;font-family:Segoe UI,Arial,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px}}
h1{{font-size:22px}}h2{{font-size:16px;border-bottom:1px solid #30363D;padding-bottom:4px;margin-top:28px;color:#9DA7B3}}
.k{{display:inline-block;background:#161B22;border:1px solid #30363D;padding:8px 14px;margin:4px;min-width:130px}}
.k span{{display:block;color:#9DA7B3;font-size:11px}}.k b{{font-size:18px}}
table.t{{border-collapse:collapse;width:100%;font-size:12px}}table.t th,table.t td{{border-bottom:1px solid #30363D;padding:4px 8px;text-align:right}}
table.t th:first-child,table.t td:first-child{{text-align:left}}
.ins{{background:#161B22;border-left:4px solid #4C9AFF;padding:6px 14px;margin:10px 0}}.ins.critical{{border-color:#F85149}}
.ins.warning{{border-color:#D29922}}.ins.opportunity{{border-color:#3FB950}}.ins h4{{margin:6px 0}}.ins p{{margin:4px 0;font-size:13px}}
.lim{{color:#9DA7B3}}.demo{{background:#5a1d1d;border:1px solid #F85149;padding:8px;text-align:center;font-weight:bold}}
.note{{color:#9DA7B3;font-size:12px}}</style></head><body>{banner}
<h1>Portfolio Risk &amp; Management — Committee Report</h1>
<p class='note'>Data source: {html.escape(source_label)} · Last price date: {max((d for d in h['price_date'].dropna()), default='n/a')} ·
Benchmark: {html.escape(s.benchmark)} · Risk-free: {s.rf:.2%} · Frequency: {s.freq} · Lookback: {s.lookback or 'all'} days ·
Analytics are PRO-FORMA (today's weights applied to history).</p>
<h2>Summary</h2><p>{html.escape(summary)}</p><h2>Key metrics</h2>{kp_html}
<h2>Risk contribution</h2>{figs}<h2>Holdings</h2>{_tbl(hold, {"Market value": lambda v: f"{v:,.0f}", "Weight": pct, "Unrealised P&L %": pct,
 "Hist. vol": pct, "Beta": lambda v: f"{v:.2f}", "Risk share": pct})}
<h2>Insights</h2>{ins_html}
<p class='note'>Limitations: historical estimates, not forecasts. Models rest on stated assumptions. This report does not constitute
investment advice or a recommendation to buy or sell any security.</p></body></html>"""

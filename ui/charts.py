"""Plotly figure builders with a consistent institutional dark style."""
from __future__ import annotations
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from .theme import C, SEQ


def style(fig: go.Figure, height: int = 340, legend=True, title: str | None = None, ytitle=None, yfmt=None):
    fig.update_layout(template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=12, color=C["text"]),
                      margin=dict(l=48, r=16, t=36 if title else 12, b=36), showlegend=legend,
                      legend=dict(orientation="h", y=1.08, x=0, font=dict(size=11)),
                      title=dict(text=title, font=dict(size=13, color=C["muted"]), x=0) if title else None,
                      hovermode="x unified")
    fig.update_xaxes(gridcolor=C["grid"], zeroline=False, linecolor=C["border"])
    fig.update_yaxes(gridcolor=C["grid"], zeroline=False, linecolor=C["border"], title=ytitle,
                     tickformat=yfmt)
    return fig


def lines(df: pd.DataFrame, height=340, yfmt=None, ytitle=None, title=None, colors=None, dash=None):
    fig = go.Figure()
    for i, c in enumerate(df.columns):
        fig.add_trace(go.Scatter(x=df.index, y=df[c], name=str(c), mode="lines",
                                 line=dict(width=1.6, color=(colors or {}).get(c, SEQ[i % len(SEQ)]),
                                           dash=(dash or {}).get(c))))
    return style(fig, height, len(df.columns) > 1, title, ytitle, yfmt)


def hbar(s: pd.Series, height=300, yfmt=".1%", color=C["blue"], title=None, colors=None):
    s = s.sort_values()
    fig = go.Figure(go.Bar(x=s.values, y=s.index.astype(str), orientation="h",
                           marker_color=colors if colors is not None else color,
                           text=[f"{v:{yfmt[1:] if yfmt.startswith('.') else yfmt}}" for v in s.values],
                           textposition="outside", cliponaxis=False))
    style(fig, height, False, title)
    fig.update_xaxes(tickformat=yfmt)
    fig.update_layout(hovermode="closest", margin=dict(l=70, r=50, t=30 if title else 8, b=28))
    return fig


def grouped_bars(df: pd.DataFrame, height=320, yfmt=".0%", title=None, colors=None):
    fig = go.Figure()
    for i, c in enumerate(df.columns):
        fig.add_trace(go.Bar(name=str(c), x=df.index.astype(str), y=df[c],
                             marker_color=(colors or SEQ)[i % len(colors or SEQ)]))
    fig.update_layout(barmode="group")
    style(fig, height, True, title, yfmt=yfmt)
    fig.update_layout(hovermode="x unified")
    return fig


def donut(labels, values, height=300, title=None, colors=None):
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.58, sort=False, textinfo="label+percent",
                           marker=dict(colors=colors or SEQ, line=dict(color=C["bg"], width=1)),
                           textfont=dict(size=11)))
    style(fig, height, False, title)
    fig.update_layout(hovermode="closest", margin=dict(l=8, r=8, t=30 if title else 8, b=8))
    return fig


def treemap(df: pd.DataFrame, height=360):
    """df columns: label, parent, value, color (optional numeric)."""
    fig = go.Figure(go.Treemap(labels=df["label"], parents=df["parent"], values=df["value"], branchvalues="total",
                               marker=dict(colors=df.get("color"), colorscale=[[0, C["red"]], [.5, "#2D333B"], [1, C["green"]]],
                                           cmid=0 if "color" in df else None, line=dict(width=1, color=C["bg"])),
                               textinfo="label+percent root", textfont=dict(size=12),
                               hovertemplate="%{label}<br>%{value:,.0f} (%{percentRoot:.1%})<extra></extra>"))
    style(fig, height, False)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=0), hovermode="closest")
    return fig


def heatmap(df: pd.DataFrame, zmin=-1, zmax=1, height=420, fmt=".2f", colorscale=None, title=None):
    cs = colorscale or [[0, C["blue"]], [.5, "#1C2128"], [1, C["red"]]]
    fig = go.Figure(go.Heatmap(z=df.values, x=df.columns.astype(str), y=df.index.astype(str), zmin=zmin, zmax=zmax,
                               colorscale=cs, text=[[f"{v:{fmt}}" for v in r] for r in df.values], texttemplate="%{text}",
                               textfont=dict(size=10), hoverongaps=False, colorbar=dict(thickness=10)))
    style(fig, height, False, title)
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(hovermode="closest")
    return fig


def drawdown_fig(dd: dict, height=300):
    fig = go.Figure()
    for i, (k, s) in enumerate(dd.items()):
        fig.add_trace(go.Scatter(x=s.index, y=s.values, name=k, mode="lines", fill="tozeroy" if i == 0 else None,
                                 line=dict(width=1.3, color=[C["red"], C["muted"]][i % 2]),
                                 fillcolor="rgba(248,81,73,0.18)"))
    return style(fig, height, len(dd) > 1, yfmt=".0%")


def regime_shading(fig: go.Figure, hard: pd.Series, labels: list, colors: list, row=None):
    """Add background bands for consecutive identical regimes."""
    runs = (hard != hard.shift()).cumsum()
    for _, seg in hard.groupby(runs):
        fig.add_vrect(x0=seg.index[0], x1=seg.index[-1], fillcolor=colors[int(seg.iloc[0])], opacity=0.16,
                      line_width=0, layer="below")
    return fig

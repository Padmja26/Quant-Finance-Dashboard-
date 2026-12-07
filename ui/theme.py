"""Visual theme, formatting helpers and reusable UI components."""
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st

C = dict(bg="#0E1117", panel="#161B22", border="#30363D", grid="#21262D", text="#E6EDF3", muted="#9DA7B3",
         green="#3FB950", red="#F85149", amber="#D29922", blue="#4C9AFF", purple="#A371F7", teal="#39C5CF")
SEQ = [C["blue"], C["amber"], C["green"], C["purple"], C["teal"], C["red"], "#8B949E", "#F0883E", "#DB61A2"]

CSS = f"""
<style>
.block-container {{padding-top: 3.2rem; padding-bottom: 2rem; max-width: 1600px;}}
h1 {{font-size: 1.45rem !important; font-weight: 600 !important; margin-bottom: .2rem;}}
h2 {{font-size: 1.1rem !important; font-weight: 600 !important; color:{C['muted']}; border-bottom:1px solid {C['border']}; padding-bottom:4px; margin-top:1.1rem;}}
h3 {{font-size: .98rem !important; font-weight: 600 !important;}}
[data-testid="stMetric"] {{background:{C['panel']}; border:1px solid {C['border']}; padding:8px 12px; border-radius:4px;}}
[data-testid="stMetricLabel"] p {{font-size:.72rem; color:{C['muted']}; text-transform:uppercase; letter-spacing:.03em;}}
[data-testid="stMetricValue"] {{font-size:1.25rem; font-variant-numeric: tabular-nums;}}
[data-testid="stMetricDelta"] {{font-size:.72rem;}}
section[data-testid="stSidebar"] {{background:{C['panel']}; border-right:1px solid {C['border']};}}
section[data-testid="stSidebar"] .stRadio label {{font-size:.88rem;}}
.demo-banner {{background:#4a1c1c; border:1px solid {C['red']}; color:#ffd7d5; padding:6px 12px; border-radius:4px;
   font-size:.82rem; font-weight:600; letter-spacing:.04em; margin-bottom:8px; text-align:center;}}
.src-banner {{background:{C['panel']}; border:1px solid {C['border']}; color:{C['muted']}; padding:5px 12px; border-radius:4px;
   font-size:.78rem; margin-bottom:8px;}}
.tag {{display:inline-block; font-size:.66rem; padding:1px 6px; border-radius:3px; margin-right:4px; border:1px solid;}}
.tag-a {{color:{C['green']}; border-color:{C['green']};}} .tag-i {{color:{C['amber']}; border-color:{C['amber']};}}
.tag-m {{color:{C['blue']}; border-color:{C['blue']};}}
.insight-card {{background:{C['panel']}; border:1px solid {C['border']}; border-left:4px solid {C['blue']}; padding:8px 14px; margin:8px 0; border-radius:3px;}}
.insight-card.crit {{border-left-color:{C['red']};}} .insight-card.warn {{border-left-color:{C['amber']};}}
.insight-card.opp {{border-left-color:{C['green']};}}
.insight-card h4 {{margin:2px 0 6px 0; font-size:.95rem;}} .insight-card p {{margin:3px 0; font-size:.84rem;}}
.insight-card .lim {{color:{C['muted']};}}
.summary-box {{background:{C['panel']}; border:1px solid {C['border']}; border-left:4px solid {C['blue']}; padding:10px 14px; font-size:.9rem; border-radius:3px;}}
.small-muted {{color:{C['muted']}; font-size:.78rem;}}
div[data-testid="stExpander"] {{border:1px solid {C['border']}; border-radius:4px;}}
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def tag(kind: str) -> str:
    return {"a": "<span class='tag tag-a'>ACTUAL</span>", "i": "<span class='tag tag-i'>USER INPUT</span>",
            "m": "<span class='tag tag-m'>MODEL ESTIMATE</span>"}[kind]


def legend():
    st.markdown(f"{tag('a')} market data / calculated from data &nbsp; {tag('i')} entered by you &nbsp; "
                f"{tag('m')} statistical model output (estimate, not a fact)", unsafe_allow_html=True)


# ---------------------------------------------------------------- formatting
def pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x:.{d}%}"


def num(x, d=2):
    return "—" if x is None or not np.isfinite(x) else f"{x:,.{d}f}"


def money(x, cur="₹", d=0):
    if x is None or not np.isfinite(x):
        return "—"
    s = f"{abs(x):,.{d}f}"
    return f"-{cur}{s}" if x < 0 else f"{cur}{s}"


def compact_money(x, cur="₹"):
    if x is None or not np.isfinite(x):
        return "—"
    a = abs(x); sg = "-" if x < 0 else ""
    if cur == "₹":
        if a >= 1e7: return f"{sg}{cur}{a / 1e7:.2f} Cr"
        if a >= 1e5: return f"{sg}{cur}{a / 1e5:.2f} L"
    else:
        if a >= 1e9: return f"{sg}{cur}{a / 1e9:.2f}B"
        if a >= 1e6: return f"{sg}{cur}{a / 1e6:.2f}M"
    return f"{sg}{cur}{a:,.0f}"


def metric(col, label, value, delta=None, help=None, inverse=False, neutral=False):
    kw = {}
    if delta is not None:
        kw["delta"] = delta
        kw["delta_color"] = "off" if neutral else ("inverse" if inverse else "normal")
    col.metric(label, value, help=help, **kw)


def is_quant() -> bool:
    return st.session_state.get("view_mode", "Basic") == "Quant"


def method_box(title: str, inputs: str, assumptions: str, method: str, interpretation: str, limitations: str,
               formula: str | None = None):
    """Standard methodology block: Inputs / Assumptions / Methodology / Output interpretation / Limitations."""
    with st.expander(f"Methodology — {title}", expanded=is_quant()):
        if formula:
            st.latex(formula)
        st.markdown(f"**Inputs.** {inputs}\n\n**Assumptions.** {assumptions}\n\n**Methodology.** {method}\n\n"
                    f"**How to read the output.** {interpretation}\n\n**Limitations.** {limitations}")


def explain(basic: str, quant: str | None = None):
    """Show a plain-language note; in Quant view append the technical note."""
    st.caption(basic + (f"  \n*Technical:* {quant}" if (quant and is_quant()) else ""))


def insight_card(i):
    cls = {"Critical risk": "crit", "Warning": "warn", "Opportunity": "opp"}.get(i.category, "")
    icon = {"Critical risk": "●", "Warning": "▲", "Opportunity": "◆", "Neutral observation": "○"}[i.category]
    st.markdown(f"""<div class='insight-card {cls}'><h4>{icon} {i.category} — {i.title}</h4>
<p><b>Finding.</b> {i.finding}</p><p><b>Supporting metric.</b> {i.metric}</p><p><b>Why it matters.</b> {i.why}</p>
<p><b>Potential committee action.</b> {i.action}</p><p class='lim'><b>Confidence / limitations.</b> {i.limits}</p></div>""",
                unsafe_allow_html=True)

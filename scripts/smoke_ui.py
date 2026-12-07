"""Headless UI smoke test: renders each page with Streamlit's AppTest and fails on any exception."""
import sys
from pathlib import Path
from streamlit.testing.v1 import AppTest

PAGES = ["Overview", "Portfolio Holdings", "Risk Analytics", "Volatility & GARCH", "Market Regimes",
         "Portfolio Optimization", "Position Sizing — Kelly", "Stress Testing", "Monte Carlo Simulation",
         "Investment Insights", "Data & Settings"]
only = sys.argv[1:] or PAGES
bad = 0
for mode in ["Basic", "Quant"] if not sys.argv[1:] else ["Quant"]:
    for p in only:
        at = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=180)
        at.session_state["view_mode"] = mode
        at.session_state["nav"] = p
        at.run()
        errs = [e.value for e in at.exception]
        print(f"{'FAIL' if errs else 'ok  '} [{mode}] {p}  (errors={len(errs)}, warnings={len(at.warning)})")
        for e in errs:
            print("   ", str(e)[:600]); bad += 1
sys.exit(1 if bad else 0)

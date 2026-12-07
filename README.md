# Quantitative Portfolio Risk & Management Dashboard

An interactive Streamlit application for an investment committee: portfolio risk, concentration, volatility (GARCH/EWMA),
market regimes (Markov switching), optimisation (min-variance, max-Sharpe, risk parity, Black–Litterman), Kelly sizing,
stress tests, Monte Carlo, automated insights and an exportable committee report.

> **Data integrity.** The bundled dataset is **synthetic** (fictional companies, simulated prices) and is always marked with a
> persistent **DEMO DATA** banner. Nothing is fabricated silently: missing data are reported, models refuse to run on insufficient
> data, and synthetic/real data are never mixed without a label. All analytics are **pro-forma** (today's weights applied to history).

## Quick start
```bash
cd portfolio_dashboard
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py                                    # opens http://localhost:8501
```
Python 3.10+ (developed on 3.12; pandas 3, NumPy 2, Streamlit ≥ 1.50).

## Using your own portfolio
1. **Data & Settings → Upload / replace.**
   * Holdings CSV — required: `ticker, quantity, avg_price`; optional: `name, sector, asset_class, purchase_date, avg_daily_volume, price_override`.
   * Prices CSV — wide (`Date, TICK1, TICK2, …, BENCHMARK`) or long (`date, ticker, close`); use **adjusted** closes.
     Include a benchmark column and pick it under *Global assumptions* (sidebar).
2. Set cash, risk-free rate, frequency, lookback in the sidebar. Templates are in `data/` and downloadable in-app.
3. Check **Data quality** (gaps, stale data, split-like jumps). Forward-fill is limited (default 5 days); longer gaps are never filled.
4. The **Basic / Quant** toggle (sidebar) switches between plain-language explanations and formulas / diagnostics / parameters.

## Pages
| Page | What it answers |
|---|---|
| Overview | KPIs vs benchmark, performance (4 views, D/W/M), allocation (treemap/sector/asset class), risk snapshot, auto-summary |
| Portfolio Holdings | Sortable/searchable table (inputs vs actuals vs model estimates tagged), edit/import/export, per-holding drill-down |
| Risk Analytics | Vol, beta, Sharpe, Sortino, Calmar, VaR (historical / parametric / Cornish-Fisher), ES, tracking error; Euler risk decomposition; correlation + rolling; drawdown episodes |
| Volatility & GARCH | GARCH(1,1) (normal/t) vs EWMA vs historical, forecast with simulation band, diagnostics, stationarity |
| Market Regimes | 2/3-state Markov switching, filtered vs smoothed probabilities, transition matrix, durations, return vs volatility character |
| Portfolio Optimization | Current / equal / min-var / max-Sharpe / risk parity / Black–Litterman, efficient frontier, constraints (weights, sector, turnover, long/short) |
| Position Sizing — Kelly | Full / ½ / ¼ / custom Kelly, joint multi-asset, discrete bet, sensitivity to μ error |
| Stress Testing | Stylized historical, replay of *your* data windows, hypothetical, custom; loss by stock/sector; observed outcomes shown separately |
| Monte Carlo | Normal vs Student-t vs block bootstrap, fan chart, percentiles, P(loss), P(drawdown breach) |
| Investment Insights | Categorised, traceable findings (finding / metric / why / action / limitations), limit status, decision scorecard, HTML report |
| Data & Settings | Upload, manual entry, data quality, risk limits, templates, reset |

## Project layout
```
app.py                     Streamlit entry point + navigation
quantlib/                  Pure-Python model layer (no Streamlit imports)
  data.py                  CSV parsing, validation, alignment, split detection
  returns.py               Frequency conversion, lookback, annualisation
  portfolio.py             Valuation, aligned returns, covariance, metrics, risk decomposition
  risk.py                  Vol/Sharpe/Sortino/VaR/ES/drawdowns/decomposition/correlation
  garch.py                 Historical, EWMA, GARCH(1,1) (arch package), diagnostics, forecasts
  regimes.py               Markov regime switching (statsmodels)
  optimization.py          SLSQP optimisers, frontier, constraints, Ledoit-Wolf, shrinkage
  blacklitterman.py        Equilibrium, views → P/Q/Ω, posterior, explanations
  kelly.py  montecarlo.py  stress.py  insights.py  report.py
ui/                        Streamlit layer: theme.py, charts.py (Plotly), state.py (session + caching), views/*.py (one per page)
data/                      sample_holdings.csv, sample_prices.csv (SYNTHETIC) + templates
scripts/                   generate_sample_data.py, smoke_ui.py
tests/                     test_quantlib.py (math), test_ui.py (headless UI interactions)
```

## Testing
```bash
pytest -q                  # 42 tests: VaR/ES, risk-decomposition identity (ΣCCR = σ), optimiser constraints,
                           # BL no-views ⇒ market weights, Kelly growth maximum, MC moments, GARCH parameter recovery,
                           # regime recovery, stress identities, data validation, UI interactions
python scripts/smoke_ui.py # renders every page in Basic and Quant mode
```

## Methodology notes & limitations (summary)
* **Pro-forma history**: no transaction history is assumed; today's weights are applied to past returns (cash = 0% return). This is *not* the portfolio's realised performance.
  Add `purchase_date` to see price return since purchase vs benchmark (survivorship-biased: sold positions are absent).
* **Risk metrics** are historical estimates; VaR/ES are one-period losses; a calm lookback understates risk.
* **GARCH** runs on daily returns, constant mean, no asymmetry; the forecast band excludes parameter uncertainty.
* **Regimes**: filtered probabilities (no look-ahead) for "now"; smoothed (full-sample) only for the historical timeline. Drift is tested separately from volatility.
* **Optimisation** is on the equity sleeve; μ is shrunk and covariance Ledoit-Wolf by default; in-sample drawdowns flatter optimised portfolios.
* **Black–Litterman**: no market caps are available, so the "market" portfolio is a proxy (current portfolio or equal-weight).
* **Kelly** is highly sensitive to the expected-return input and is *not* a trading instruction.
* **Stress**: stylized historical magnitudes and sector rate/FX/oil sensitivities are editable **assumptions**, not estimates; linear β scaling understates crash tails.
* Nothing here is investment advice. The app never recommends buying or selling a security.

## Extending
Add live data by writing a loader that returns the same wide price DataFrame as `parse_prices` and setting `st.session_state.source` to a label that makes its provenance clear.
Regenerate the demo data: `SEED=21 python scripts/generate_sample_data.py`.

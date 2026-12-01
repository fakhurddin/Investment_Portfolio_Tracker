# Investment Portfolio Tracker

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fakhurddin-portfolio-tracker.streamlit.app/)

**Live Demo:** [fakhurddin-portfolio-tracker.streamlit.app](https://fakhurddin-portfolio-tracker.streamlit.app/)

An interactive **Investment Portfolio Analytics & Risk Dashboard** built with **Python**, **Streamlit**, **Pandas**, **NumPy**, **Plotly**, and **yfinance** by **Fakhurddin J.**

Designed with a zero-friction first load (preloaded realistic portfolios), plain-language explanations for every number, a calm dark design, clean separation between pure financial math (`src/portfolio_engine.py`) and UI (`app.py`), and unit tests (`pytest`).

---

## Features

- **Zero-Friction Start & Custom Input**
  - Preloaded sample portfolios (*Growth Tech*, *Balanced Dividend*, *Global ETF Mix*) ready immediately on startup.
  - Custom CSV upload with schema & value validation (`ticker, shares, avg_buy_price, asset_class, sector`) plus a one-click **Sample CSV Template** download.
  - Interactive **Holdings Editor** (`st.data_editor`) to add, modify, or remove positions on the fly.
- **Dynamic Sidebar Drill-Down**
  - Benchmark selector (`S&P 500`, `NASDAQ Composite`, `Dow Jones`, or any custom ticker).
  - Timeframe presets (`1M`, `3M`, `6M`, `1Y`, `3Y`, `5Y`, or `Custom` date range).
  - **Asset Class** and **Sector** multiselect filters that dynamically recalculate all KPIs, charts, and risk metrics.
  - Adjustable annual **Risk-Free Rate** slider (default `4.0%`).
- **Executive KPI Strip & Plain-English Insights**
  - Total Portfolio Value & Unrealized P&L (`$` / `%`), Period Return / CAGR (vs. benchmark), Annualized Sharpe Ratio, Annualized Volatility, and Max Drawdown.
  - Deterministic, data-backed summary insights covering top/bottom contributors, risk-adjusted benchmark comparison, pair correlations, and concentration alerts.
- **Plain-Language Help:** every number has a short explanation on hover, each chart a one-line caption, and a glossary explains the terms.
- **Three Interactive Dashboard Tabs**
  1. **Performance:** Normalized Base-100 / `% Return` trajectory vs. benchmark, monthly return bars / calendar heatmap, top & bottom performers, and exportable holdings breakdown table.
  2. **Risk:** Portfolio Beta, Sortino Ratio, 95% Daily Historical VaR, Concentration Check (top-1 > 25% / top-3 > 60% & HHI), Underwater Drawdown chart, Rolling 30-Day Annualized Volatility, Asset Correlation Heatmap, and Risk-vs-Return bubble scatter.
  3. **Allocation:** Hierarchical Sunburst (`Asset Class -> Sector -> Ticker`), Donut breakdowns, and a Rebalancing Helper (Equal Weight or Custom Target Weights) showing exact `$` and share trades.

---

## Multi-Source Market Data & Price Verification

To prevent stale quotes, single-provider outages, or bad ticks from distorting portfolio valuation:
- **Multi-Source Live Quote Consensus:** Current prices are queried across **Yahoo Finance**, **CNBC**, **Nasdaq Official API**, and **CoinGecko** (for crypto) with 5-minute caching (`ttl=300`).
  - With **3+ sources**, prices deviating >2% from the median are automatically rejected as outliers and the agreeing cluster mean is used.
  - With **2 sources**, prices within 1% are averaged; larger discrepancies are flagged in the **Multi-Source Price Verification** table.
- **Historical Price Failover Chain:** Adjusted daily price history uses `yfinance` (`auto_adjust=True`) first, automatically failing over per ticker to **Yahoo Chart API v8**, **Nasdaq Historical API**, and **CoinGecko** if any provider drops a symbol.

---

## Financial & Risk Formulas

All portfolio calculations use share-weighted buy-and-hold daily market values $V_t = \sum_i \text{shares}_i \cdot P_{i,t}$ on split- and dividend-adjusted closing prices (`auto_adjust=True`), aligned across trading days (`ffill` + common-date `dropna`):

- **Daily Return:** $r_t = \frac{V_t}{V_{t-1}} - 1$
- **CAGR (252 trading days/year):** $\left(\prod_{t=1}^{N} (1 + r_t)\right)^{252/N} - 1$
- **Annualized Volatility:** $\sigma_{\text{ann}} = s(r, \text{ddof}=1) \cdot \sqrt{252}$
- **Sharpe Ratio:** $\sqrt{252} \cdot \frac{\overline{r - r_{f,\text{daily}}}}{s(r - r_{f,\text{daily}}, \text{ddof}=1)}$, where $r_{f,\text{daily}} = (1 + r_f)^{1/252} - 1$
- **Sortino Ratio:** $\frac{\overline{r - r_{f,\text{daily}}} \cdot 252}{\sqrt{\frac{1}{N}\sum_{t=1}^{N} \min(0, r_t - r_{f,\text{daily}})^2} \cdot \sqrt{252}}$
- **Max Drawdown:** $\min_t \left(\frac{W_t}{\max(1.0, \max_{k \le t} W_k)} - 1\right)$ where $W_t = \prod_{k \le t}(1 + r_k)$
- **Portfolio Beta:** $\frac{\text{Cov}(r_p, r_b)}{\text{Var}(r_b)}$
- **95% Daily Historical VaR:** 5th percentile of historical daily returns

---

## Architecture

```text
investment-portfolio-tracker/
├── app.py                        # Streamlit app: sidebar, KPIs, insights and the three tabs
├── src/
│   ├── __init__.py
│   ├── theme.py                  # One dark palette shared by the app and every chart
│   ├── data_loader.py            # Sample portfolios, CSV validation, cached multi-source market data
│   ├── price_providers.py        # Yahoo, CNBC, Nasdaq & CoinGecko adapters for verification/failover
│   ├── portfolio_engine.py       # Pure financial, risk & price reconciliation math (unit-tested)
│   └── charts.py                 # Plotly charts in the app's dark style
├── data/
│   └── sample_portfolios.csv     # Preloaded realistic sample portfolios
├── tests/
│   └── test_portfolio_engine.py  # Pytest suite for financial formulas & edge cases
├── .streamlit/
│   └── config.toml               # Dark theme: Inter font, rounded corners, #1C1917 background, #60A5FA accent
├── requirements.txt              # App dependencies (pinned)
├── requirements-dev.txt          # Adds pytest
└── README.md
```

---

## Local Setup

```bash
# 1. Clone the repository
git clone https://github.com/fakhurddin/Investment_Portfolio_Tracker.git
cd Investment_Portfolio_Tracker

# 2. Create and activate a Python 3.11+ virtual environment (the demo uses 3.13)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

# 3. Install dependencies (requirements-dev.txt adds pytest)
pip install -r requirements-dev.txt

# 4. Run unit tests
pytest -v

# 5. Launch the Streamlit app
streamlit run app.py
```

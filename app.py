"""
Investment Portfolio Tracker: the Streamlit app.

    streamlit run app.py
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.charts import (
    plot_allocation_donut,
    plot_allocation_treemap,
    plot_correlation_heatmap,
    plot_cumulative_performance,
    plot_drawdown_chart,
    plot_monthly_returns,
    plot_risk_return_scatter,
    plot_rolling_volatility,
)
from src.data_loader import (
    BENCHMARK_OPTIONS,
    TIMEFRAME_DAYS,
    MarketDataBundle,
    build_market_data_bundle,
    empty_holdings,
    fetch_live_verified_quotes,
    get_csv_template_bytes,
    load_sample_portfolios,
    parse_uploaded_csv,
    resolve_date_range,
    validate_holdings_dataframe,
)
from src.portfolio_engine import (
    ConcentrationMetrics,
    PortfolioMetrics,
    align_price_history,
    compute_annualized_volatility,
    compute_asset_returns,
    compute_asset_risk_return,
    compute_cagr,
    compute_concentration_metrics,
    compute_correlation_matrix,
    compute_holdings_summary,
    compute_max_drawdown,
    compute_portfolio_metrics,
    compute_portfolio_returns,
    compute_rebalancing_plan,
    compute_rolling_volatility,
    compute_sharpe_ratio,
    compute_total_return,
    find_extreme_correlation_pairs,
    format_money,
    generate_portfolio_insights,
)
from src.theme import AMBER, BLUE, BORDER, GREEN, MUTED, RED, SURFACE, SURFACE_2, TEXT

REPO_URL = "https://github.com/fakhurddin/Investment_Portfolio_Tracker"
ROLLING_WINDOW = 30
CHART_CONFIG = {"displayModeBar": False}
TONE = {"good": GREEN, "warn": AMBER, "info": BLUE}
SOURCE_LABELS = {"Sample": ":material/folder_open: Sample", "Upload CSV": ":material/upload_file: My CSV"}
GROWTH_VIEWS = {"growth": ":material/trending_up: Growth of 100", "percent": ":material/percent: % return"}
GROUPS = {"asset_class": "Asset class", "sector": "Sector", "ticker": "Ticker"}
TARGET_LABELS = {"Equal weight": ":material/balance: Equal weight", "My own targets": ":material/edit: My own targets"}

st.set_page_config(page_title="Investment Portfolio Tracker", page_icon=":material/monitoring:", layout="wide")

st.markdown(f"""
<style>
  .block-container {{ max-width: 1240px; padding: 2.2rem 1.5rem 3rem; }}
  h1, h2, h3, h4 {{ letter-spacing: -0.015em; }}
  [class*="st-key-card"] {{ background: {SURFACE}; box-shadow: 0 1px 2px rgba(0,0,0,.25), 0 8px 24px rgba(0,0,0,.18); }}
  [class*="st-key-card"] h4 {{ font-size: 1.12rem; }}
  [data-testid="stMetric"] {{ background: {SURFACE}; }}
  [data-testid="stBaseButton-primary"] {{ color: #0F172A; }}
  .muted {{ color: {MUTED}; }}
  .eyebrow {{ color: {MUTED}; font-size: .78rem; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; }}
  .steps {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: .75rem; margin: .4rem 0 1.25rem; }}
  .step {{ display: flex; gap: .75rem; align-items: flex-start; background: {SURFACE}; border: 1px solid {BORDER};
           border-radius: 16px; padding: .85rem 1rem; }}
  .step b {{ display: block; font-size: .95rem; }}
  .step span {{ color: {MUTED}; font-size: .86rem; line-height: 1.4; }}
  .num {{ flex: 0 0 28px; height: 28px; border-radius: 999px; background: rgba(96,165,250,.14); color: {BLUE};
          display: inline-flex; align-items: center; justify-content: center; font-weight: 700; font-size: .85rem; }}
  .tone {{ display: inline-flex; align-items: center; gap: .45rem; font-weight: 600; margin-bottom: .2rem; }}
  .tone i {{ width: 9px; height: 9px; border-radius: 999px; display: inline-block; }}
  .pill {{ display: inline-flex; align-items: center; padding: .15rem .6rem; border-radius: 999px; font-size: .8rem;
           font-weight: 600; }}
  /* tabs: a large, clearly clickable pill switcher (same as the churn app) */
  [data-testid="stTabs"] [role="tablist"] {{ display: grid; grid-auto-flow: column; grid-auto-columns: 1fr; gap: .4rem;
      padding: .35rem; margin-bottom: 1.4rem; background: #161311; border: 1px solid {BORDER}; border-radius: 999px; }}
  [data-testid="stTab"] {{ justify-content: center; height: auto; min-height: 48px; padding: .6rem 1rem; border-radius: 999px;
      color: {MUTED}; cursor: pointer; transition: background .2s ease, color .2s ease, box-shadow .2s ease; }}
  [data-testid="stTab"] p {{ font-size: 1rem; font-weight: 600; text-align: center; }}
  [data-testid="stTab"] p span {{ margin-right: .35rem; font-size: 1.25em; vertical-align: -0.2em !important; }}
  [data-testid="stTab"]:hover {{ background: rgba(255,255,255,.05); color: {TEXT}; }}
  [data-testid="stTab"][data-selected="true"] {{ background: {SURFACE_2}; color: {BLUE};
      box-shadow: 0 1px 2px rgba(0,0,0,.3), 0 4px 14px rgba(0,0,0,.25); }}
  [data-testid="stTab"][data-focus-visible="true"] {{ outline: 2px solid {BLUE}; outline-offset: 2px; }}
  [data-testid="stTabs"] .react-aria-SelectionIndicator {{ display: none; }}
  @media (max-width: 700px) {{
    .block-container {{ padding: 1.4rem 1rem 2.5rem; }}
    .steps {{ grid-template-columns: 1fr; }}
    .step {{ padding: .65rem .85rem; align-items: center; }}
    .step span:not(.num) {{ display: none; }}
    [class*="st-key-kpis"] [data-testid="stHorizontalBlock"] {{ flex-flow: row wrap !important; gap: .6rem !important; }}
    [class*="st-key-kpis"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {{
        flex: 1 1 calc(50% - .3rem) !important; min-width: calc(50% - .3rem) !important; width: auto !important; }}
    [data-testid="stMetricValue"] {{ font-size: 1.5rem; }}
    [data-testid="stMetricLabel"] * {{ white-space: normal !important; overflow: visible !important; text-overflow: clip !important; }}
    [data-testid="stTabs"] [role="tablist"] {{ border-radius: 22px; gap: .25rem; padding: .3rem; }}
    [data-testid="stTab"] {{ border-radius: 18px; padding: .5rem .35rem; min-height: 56px; }}
    [data-testid="stTab"] p {{ font-size: .86rem; line-height: 1.25; }}
    [data-testid="stTab"] p span {{ display: block !important; margin: 0 auto .15rem; }}
  }}
</style>
""", unsafe_allow_html=True)


@dataclass(frozen=True)
class Settings:
    """Everything chosen in the sidebar."""

    source: str
    holdings: pd.DataFrame
    benchmark_ticker: str
    benchmark_label: str
    start: date
    end: date
    risk_free_rate: float
    verify_prices: bool


@dataclass(frozen=True)
class Analysis:
    """Every number the dashboard shows, computed once."""

    bundle: MarketDataBundle
    summary: pd.DataFrame
    prices: pd.DataFrame
    returns: pd.Series
    bench_returns: pd.Series
    metrics: PortfolioMetrics
    concentration: ConcentrationMetrics
    corr: pd.DataFrame

    @property
    def has_bench(self) -> bool:
        return len(self.bench_returns) >= 2


# ── small building blocks ──────────────────────────────────────────────────────
def steps_html(items: list[tuple[str, str]]) -> str:
    return "<div class='steps'>" + "".join(
        f"<div class='step'><span class='num'>{i}</span><div><b>{title}</b><span>{text}</span></div></div>"
        for i, (title, text) in enumerate(items, 1)) + "</div>"


def chart_card(key: str, title: str, caption: str, fig) -> None:
    with st.container(border=True, key=f"card_{key}"):
        st.markdown(f"#### {title}")
        st.caption(caption)
        st.plotly_chart(fig, width="stretch", config=CHART_CONFIG)


def pct_points(value: float) -> str:
    return f"{value * 100:+.1f} pts"


# ── sidebar ────────────────────────────────────────────────────────────────────
def render_sidebar(samples: dict[str, pd.DataFrame]) -> Settings:
    sb = st.sidebar
    sb.markdown("### :material/tune: Settings")

    sb.markdown("<span class='eyebrow'>1 · Your portfolio</span>", unsafe_allow_html=True)
    source = sb.segmented_control("Portfolio source", ["Sample", "Upload CSV"], default="Sample", required=True,
                                  label_visibility="collapsed", width="stretch", format_func=SOURCE_LABELS.get,
                                  help="Use a ready-made sample or your own CSV file.")
    holdings, source_key = empty_holdings(), ""
    if source == "Sample":
        if samples:
            name = sb.selectbox("Sample portfolio", list(samples), help="Ready-made portfolios to explore.")
            holdings, source_key = samples[name].copy(), f"sample::{name}"
        else:
            sb.error("No sample portfolios found in data/sample_portfolios.csv.")
    else:
        sb.download_button("Download the CSV template", get_csv_template_bytes(), "portfolio_template.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        upload = sb.file_uploader("Upload your CSV", type=["csv"],
                                  help="Columns: ticker, shares, avg_buy_price, asset_class, sector")
        if upload is not None:
            parsed, errors = parse_uploaded_csv(upload)
            for err in errors:
                sb.error(err, icon=":material/error:")
            if not errors:
                holdings, source_key = parsed, f"upload::{upload.name}::{upload.size}"

    # A new source replaces whatever was being edited
    if source_key and source_key != st.session_state.get("source_key"):
        st.session_state.source_key = source_key
        st.session_state.edited_holdings = holdings.copy()

    sb.markdown("<span class='eyebrow'>2 · Compare with</span>", unsafe_allow_html=True)
    choice = sb.selectbox("Benchmark", list(BENCHMARK_OPTIONS), help="The market index your results are compared with.")
    if BENCHMARK_OPTIONS[choice] == "CUSTOM":
        bench_ticker = sb.text_input("Benchmark ticker", value="SPY").strip().upper() or "^GSPC"
        bench_label = bench_ticker
    else:
        bench_ticker, bench_label = BENCHMARK_OPTIONS[choice], choice.split(" (")[0]

    sb.markdown("<span class='eyebrow'>3 · Period</span>", unsafe_allow_html=True)
    timeframe = sb.segmented_control("Period", list(TIMEFRAME_DAYS), default="1Y", required=True,
                                     label_visibility="collapsed", help="How far back to look. M = months, Y = years.")
    custom_start = custom_end = None
    if timeframe == "Custom":
        today = date.today()
        c1, c2 = sb.columns(2)
        custom_start = c1.date_input("From", today - timedelta(days=365), max_value=today - timedelta(days=2))
        custom_end = c2.date_input("To", today, max_value=today)
    start, end = resolve_date_range(timeframe, custom_start, custom_end)

    rf = sb.slider("Risk-free rate (yearly)", 0.0, 10.0, 4.0, 0.25, format="%.2f%%",
                   help="What a safe investment (like treasury bills) pays. Used for the Sharpe and Sortino ratios.")

    sb.markdown("<span class='eyebrow'>4 · Prices</span>", unsafe_allow_html=True)
    verify = sb.toggle("Cross-check live prices", value=True,
                       help="Compares Yahoo Finance, CNBC, Nasdaq and CoinGecko and ignores prices that disagree.")
    if sb.button("Refresh prices", icon=":material/refresh:", width="stretch",
                 help="Fetch the latest prices again (they are kept for 5 minutes)."):
        fetch_live_verified_quotes.clear()
        st.rerun()

    return Settings(source, holdings, bench_ticker, bench_label, start, end, rf / 100.0, verify)


def render_filters(holdings: pd.DataFrame) -> pd.DataFrame:
    """Sidebar filters, built from the holdings in use."""
    sb = st.sidebar
    sb.markdown("<span class='eyebrow'>5 · Focus on</span>", unsafe_allow_html=True)
    classes = sorted(holdings["asset_class"].astype(str).unique())
    sectors = sorted(holdings["sector"].astype(str).unique())
    picked_classes = sb.multiselect("Asset classes", classes, default=classes)
    picked_sectors = sb.multiselect("Sectors", sectors, default=sectors)
    mask = holdings["asset_class"].isin(picked_classes) & holdings["sector"].isin(picked_sectors)
    return holdings[mask].reset_index(drop=True)


# ── holdings editor ────────────────────────────────────────────────────────────
def render_holdings_editor(source_holdings: pd.DataFrame) -> pd.DataFrame:
    with st.expander("Edit holdings: add, change or remove positions", icon=":material/edit_note:"):
        info, reset = st.columns([4, 1], vertical_alignment="center")
        info.caption("Change shares or buy prices, or add and remove rows. Everything below updates automatically.")
        if reset.button("Reset", icon=":material/restart_alt:", width="stretch"):
            st.session_state.edited_holdings = source_holdings.copy()
            st.rerun()

        edited = st.data_editor(
            st.session_state.edited_holdings, num_rows="dynamic", width="stretch", key="holdings_editor",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", required=True),
                "shares": st.column_config.NumberColumn("Shares", min_value=0.0001, step=1.0, format="%.4f"),
                "avg_buy_price": st.column_config.NumberColumn("Average buy price", min_value=0.0, format="$%.2f"),
                "asset_class": st.column_config.TextColumn("Asset class"),
                "sector": st.column_config.TextColumn("Sector"),
            })

        rows = edited.dropna(how="all")
        if rows.empty:
            return empty_holdings()
        validated, errors = validate_holdings_dataframe(rows)
        for err in errors:
            st.warning(err, icon=":material/warning:")
        if errors:
            return st.session_state.edited_holdings
        st.session_state.edited_holdings = validated
        return validated


# ── data ───────────────────────────────────────────────────────────────────────
def analyse(holdings: pd.DataFrame, s: Settings) -> Analysis | None:
    tickers = tuple(dict.fromkeys(holdings["ticker"].tolist() + [s.benchmark_ticker]))
    with st.spinner("Fetching prices and checking them across sources…"):
        bundle = build_market_data_bundle(tickers, s.start, s.end, use_multi_source=s.verify_prices)

    bad = [t for t in bundle.invalid_tickers if t != s.benchmark_ticker]
    if bad:
        st.warning(f"No price data found for **{', '.join(bad)}**, so they are left out.", icon=":material/warning:")
    if s.benchmark_ticker in bundle.invalid_tickers:
        st.warning(f"No data for the benchmark **{s.benchmark_ticker}** in this period, so comparisons are hidden.",
                   icon=":material/warning:")

    valid = holdings[~holdings["ticker"].isin(bundle.invalid_tickers)].reset_index(drop=True)
    if valid.empty or bundle.prices_df.empty:
        st.error("No price data is available for these holdings and this period.", icon=":material/error:")
        return None

    tickers_held = list(dict.fromkeys(valid["ticker"]))
    prices = bundle.prices_df[[t for t in tickers_held if t in bundle.prices_df.columns]]
    summary = compute_holdings_summary(valid, prices, current_prices=bundle.reconciled_prices,
                                       daily_changes=bundle.daily_changes)
    if summary.empty:
        st.error("Could not value the holdings from the available prices.", icon=":material/error:")
        return None

    returns = compute_portfolio_returns(valid, prices)
    bench_returns = pd.Series(dtype=float)
    if s.benchmark_ticker in bundle.prices_df.columns and not returns.empty:
        bench = align_price_history(bundle.prices_df[[s.benchmark_ticker]])[s.benchmark_ticker].pct_change().dropna()
        common = returns.index.intersection(bench.index)   # compare on the same trading days
        returns, bench_returns = returns.loc[common], bench.loc[common]

    metrics = compute_portfolio_metrics(summary, returns, bench_returns, risk_free_rate=s.risk_free_rate)
    corr = compute_correlation_matrix(compute_asset_returns(prices, tickers_held))
    return Analysis(bundle, summary, prices, returns, bench_returns, metrics,
                    compute_concentration_metrics(summary), corr)


# ── sections ───────────────────────────────────────────────────────────────────
def render_kpis(a: Analysis, s: Settings) -> None:
    m, b, label = a.metrics, a.bench_returns, s.benchmark_label

    def vs(diff: str) -> str | None:
        return f"{diff} vs {label}" if a.has_bench else None

    yearly = m.trading_days >= 252
    ret = m.cagr if yearly else m.period_return
    bench_ret = (compute_cagr(b) if yearly else compute_total_return(b)) if a.has_bench else 0.0
    bench_sharpe = compute_sharpe_ratio(b, risk_free_rate=s.risk_free_rate) if a.has_bench else 0.0
    bench_vol = compute_annualized_volatility(b) if a.has_bench else 0.0
    bench_mdd = compute_max_drawdown(b) if a.has_bench else 0.0

    k = st.container(key="kpis_main").columns(5)
    k[0].metric("Portfolio value", f"${m.total_value:,.0f}", f"{format_money(m.total_pnl, signed=True)} ({m.total_pnl_pct:+.1%})",
                border=True, help="What the holdings are worth now, and the gain or loss against what you paid.")
    k[1].metric("Yearly growth (CAGR)" if yearly else "Return in period", f"{ret:+.1%}", vs(pct_points(ret - bench_ret)),
                border=True, help=f"Over {m.trading_days} trading days. Yearly growth is shown for periods of a year or more.")
    k[2].metric("Sharpe ratio", f"{m.sharpe_ratio:.2f}", vs(f"{m.sharpe_ratio - bench_sharpe:+.2f}"), border=True,
                help=f"Return earned per unit of risk, above the {s.risk_free_rate:.2%} risk-free rate. Above 1 is good.")
    k[3].metric("Volatility (yearly)", f"{m.annualized_volatility:.1%}", vs(pct_points(m.annualized_volatility - bench_vol)),
                delta_color="inverse", border=True, help="How much the value swings. Lower means a smoother ride.")
    k[4].metric("Largest drop", f"{m.max_drawdown:.1%}", vs(pct_points(m.max_drawdown - bench_mdd)), border=True,
                help="The biggest fall from a high point to a later low in this period.")


def render_insights(a: Analysis, s: Settings) -> None:
    insights = generate_portfolio_insights(a.summary, a.metrics, a.bench_returns, s.benchmark_label, a.corr,
                                           a.concentration, risk_free_rate=s.risk_free_rate)
    if not insights:
        return
    st.markdown("<span class='eyebrow'>What stands out</span>", unsafe_allow_html=True)
    cols = st.columns(2)
    for i, ins in enumerate(insights):
        with cols[i % 2].container(border=True, key=f"card_insight_{i}", height="stretch"):
            st.markdown(f"<span class='tone'><i style='background:{TONE[ins.tone]}'></i>{ins.title}</span>",
                        unsafe_allow_html=True)
            st.markdown(ins.text.replace("$", "\\$"))


def render_performance(a: Analysis, s: Settings) -> None:
    with st.container(border=True, key="card_growth"):
        st.markdown("#### :material/show_chart: Growth over time")
        view = st.segmented_control("Show as", list(GROWTH_VIEWS), default="growth", required=True,
                                    format_func=GROWTH_VIEWS.get)
        st.caption(f"Blue is your portfolio, the dotted grey line is the {s.benchmark_label}. "
                   + ("Both start at 100, so 120 means +20%." if view == "growth" else "Total gain or loss since the start."))
        st.plotly_chart(plot_cumulative_performance(a.returns, a.bench_returns, s.benchmark_label, view),
                        width="stretch", config=CHART_CONFIG)

    left, right = st.columns([2, 1])
    with left:
        chart_card("monthly", ":material/calendar_month: Month by month",
                   "Green months gained, red months lost (up to the last 24 months).",
                   plot_monthly_returns(a.returns))
    with right, st.container(border=True, key="card_movers", height="stretch"):
        st.markdown("#### :material/swap_vert: Best and worst")
        st.caption("Gain or loss against what you paid.")
        summary = a.summary
        best = summary.loc[summary["unrealized_pnl_pct"].idxmax()]
        worst = summary.loc[summary["unrealized_pnl_pct"].idxmin()]
        st.metric(f"Best: {best['ticker']}", f"{best['unrealized_pnl_pct']:+.1%}",
                  f"{format_money(best['unrealized_pnl'], signed=True)} · {best['sector']}", border=True)
        st.metric(f"Worst: {worst['ticker']}", f"{worst['unrealized_pnl_pct']:+.1%}",
                  f"{format_money(worst['unrealized_pnl'], signed=True)} · {worst['sector']}", border=True)
        up = summary.loc[summary["daily_change_pct"].idxmax()]
        down = summary.loc[summary["daily_change_pct"].idxmin()]
        st.caption(f"Latest day: **{up['ticker']}** {up['daily_change_pct']:+.2%}, "
                   f"**{down['ticker']}** {down['daily_change_pct']:+.2%}.")

    with st.container(border=True, key="card_holdings"):
        head, export = st.columns([3, 1], vertical_alignment="center")
        head.markdown("#### :material/table_rows: Holdings")
        export.download_button("Download as CSV", a.summary.to_csv(index=False).encode(), "holdings.csv", "text/csv",
                               icon=":material/download:", width="stretch")
        table = a.summary.assign(weight=a.summary["weight"] * 100, unrealized_pnl_pct=a.summary["unrealized_pnl_pct"] * 100,
                                 daily_change_pct=a.summary["daily_change_pct"] * 100)
        st.dataframe(table.drop(columns=["cost_basis"]), hide_index=True, width="stretch", column_config={
            "ticker": "Ticker", "asset_class": "Asset class", "sector": "Sector",
            "shares": st.column_config.NumberColumn("Shares", format="%.2f"),
            "avg_buy_price": st.column_config.NumberColumn("Bought at", format="$%.2f"),
            "current_price": st.column_config.NumberColumn("Price now", format="$%.2f"),
            "market_value": st.column_config.NumberColumn("Value", format="$%,.0f"),
            "weight": st.column_config.ProgressColumn("Weight", format="%.1f%%", min_value=0, max_value=100),
            "unrealized_pnl": st.column_config.NumberColumn("Gain / loss ($)", format="%+,.0f"),
            "unrealized_pnl_pct": st.column_config.NumberColumn("Gain / loss %", format="%+.1f%%"),
            "daily_change_pct": st.column_config.NumberColumn("Today", format="%+.2f%%"),
        })

    render_price_check(a.bundle)


def render_price_check(bundle: MarketDataBundle) -> None:
    v = bundle.verification_df
    if v.empty:
        return
    checked = int((v["sources_used"] >= 2).sum())
    flagged = v[v["status"].str.contains("Divergence|Outlier", na=False)]
    if not flagged.empty:
        st.info(f"Sources disagreed on **{', '.join(flagged['ticker'])}**; outliers were ignored. "
                "See the price check below.", icon=":material/info:")
    with st.expander(f"Price check: {checked} of {len(v)} prices confirmed by 2 or more sources",
                     icon=":material/verified:"):
        st.caption("Each live price is compared across Yahoo Finance, CNBC, Nasdaq and CoinGecko (crypto). With 3 or "
                   "more sources, a price more than 2% from the middle value is ignored; 2 sources within 1% are averaged.")
        sources = [c for c in ("Yahoo Finance", "CNBC", "Nasdaq", "CoinGecko") if c in v.columns]
        shown = v.assign(spread_pct=v["spread_pct"] * 100)[["ticker", "reconciled_price", *sources, "spread_pct",
                                                              "history_source", "status"]]
        st.dataframe(shown, hide_index=True, width="stretch", column_config={
            "ticker": "Ticker", "reconciled_price": st.column_config.NumberColumn("Price used", format="$%,.2f"),
            **{c: st.column_config.NumberColumn(c, format="$%,.2f") for c in sources},
            "spread_pct": st.column_config.NumberColumn("Spread", format="%.2f%%",
                                                        help="Gap between the highest and lowest source."),
            "history_source": "History from", "status": "Result",
        })


def render_risk(a: Analysis, s: Settings) -> None:
    m, c = a.metrics, a.concentration
    concentrated = c.is_single_concentrated or c.is_top3_concentrated
    r = st.container(key="kpis_risk").columns(4)
    r[0].metric("Beta", f"{m.beta:.2f}" if a.has_bench else "n/a", border=True,
                help=f"How much the portfolio moves when the {s.benchmark_label} moves 1%. 1.2 means 1.2%.")
    r[1].metric("Sortino ratio", f"{m.sortino_ratio:.2f}", border=True,
                help="Like Sharpe, but only counts the bad swings. Higher is better.")
    r[2].metric("Bad-day loss (95% VaR)", f"{m.var_95:.2%}", f"about {format_money(m.total_value * m.var_95)} on 1 day in 20",
                delta_color="off", delta_arrow="off", border=True,
                help="On 1 trading day in 20, the portfolio lost at least this much in this period.")
    r[3].metric("Largest holding", f"{c.top_weight:.1%}", f"Top 3: {c.top3_weight:.1%}",
                delta_color="off", delta_arrow="off", border=True,
                help="Flagged when one holding is above 25% or the top 3 are above 60% of the value.")
    if concentrated:
        st.warning(f"**{c.top_ticker}** is **{c.top_weight:.1%}** of this portfolio and the top 3 are "
                   f"**{c.top3_weight:.1%}**, so a few positions drive most of the results.", icon=":material/warning:")

    left, right = st.columns(2)
    with left:
        chart_card("drawdown", ":material/trending_down: Drops from the high",
                   "How far below its previous high the portfolio was on each day. Closer to 0% is better.",
                   plot_drawdown_chart(a.returns, a.bench_returns, s.benchmark_label))
    with right:
        roll = compute_rolling_volatility(a.returns, window=ROLLING_WINDOW)
        if roll.empty:
            with st.container(border=True, key="card_vol", height="stretch"):
                st.markdown(f"#### :material/ssid_chart: {ROLLING_WINDOW}-day volatility")
                st.info("Choose a period of 3M or longer to see this chart.", icon=":material/info:")
        else:
            bench_roll = compute_rolling_volatility(a.bench_returns, window=ROLLING_WINDOW) if a.has_bench else pd.Series(dtype=float)
            chart_card("vol", f":material/ssid_chart: {ROLLING_WINDOW}-day volatility",
                       "How bumpy the ride was over the last 30 trading days. Lower is calmer.",
                       plot_rolling_volatility(roll, bench_roll, s.benchmark_label))

    left, right = st.columns(2)
    with left:
        if a.corr.shape[0] >= 2:
            hi, lo = find_extreme_correlation_pairs(a.corr)
            caption = "Green pairs move independently, which spreads risk; red pairs move together."
            if hi and lo:
                caption += f" Most alike: {hi[0]} & {hi[1]} ({hi[2]:.2f}). Least: {lo[0]} & {lo[1]} ({lo[2]:.2f})."
            chart_card("corr", ":material/hub: Which holdings move together", caption, plot_correlation_heatmap(a.corr))
        else:
            with st.container(border=True, key="card_corr", height="stretch"):
                st.markdown("#### :material/hub: Which holdings move together")
                st.info("Needs at least 2 holdings.", icon=":material/info:")
    with right:
        rr = compute_asset_risk_return(a.summary, a.prices, risk_free_rate=s.risk_free_rate)
        chart_card("rr", ":material/bubble_chart: Risk and return of each holding",
                   "Top-left is best: more return, less swing. Bigger bubbles are bigger positions.",
                   plot_risk_return_scatter(rr))


def render_allocation(a: Analysis) -> None:
    left, right = st.columns([1.2, 1])
    with left:
        chart_card("treemap", ":material/dashboard: Where the money is",
                   "Each box is a holding: the bigger the box, the more money. Boxes are grouped by asset class.",
                   plot_allocation_treemap(a.summary))
    with right, st.container(border=True, key="card_donut", height="stretch"):
        st.markdown("#### :material/donut_large: Split by")
        group = st.segmented_control("Group by", list(GROUPS), default="asset_class", required=True,
                                     format_func=GROUPS.get, label_visibility="collapsed", width="stretch")
        st.caption("Share of the total value in each group.")
        st.plotly_chart(plot_allocation_donut(a.summary, group), width="stretch", config=CHART_CONFIG)

    with st.container(border=True, key="card_rebalance"):
        st.markdown("#### :material/balance: Rebalancing helper")
        st.caption("Pick target weights and see what to buy or sell to get there.")
        mode = st.segmented_control("Rebalance to", ["Equal weight", "My own targets"], default="Equal weight",
                                    required=True, format_func=TARGET_LABELS.get,
                                    help="Equal weight gives every holding the same share.")
        n = len(a.summary)
        if mode == "Equal weight":
            targets = {t: 1.0 / n for t in a.summary["ticker"]}
        else:
            editor = st.data_editor(
                pd.DataFrame({"ticker": a.summary["ticker"], "current": (a.summary["weight"] * 100).round(2),
                              "target": round(100.0 / n, 2)}),
                hide_index=True, width="stretch", disabled=["ticker", "current"], key="target_editor",
                column_config={"ticker": "Ticker",
                               "current": st.column_config.NumberColumn("Now", format="%.2f%%"),
                               "target": st.column_config.NumberColumn("Target", min_value=0.0, max_value=100.0,
                                                                       step=1.0, format="%.2f%%")})
            total = float(editor["target"].fillna(0).sum())
            if abs(total - 100.0) > 0.1:
                st.info(f"Targets add up to **{total:.1f}%**, so they are scaled to 100%.", icon=":material/info:")
            targets = {str(t): float(w or 0.0) for t, w in zip(editor["ticker"], editor["target"])}

        plan = compute_rebalancing_plan(a.summary, targets)
        if plan.empty:
            return
        shown = plan.assign(current_weight=plan["current_weight"] * 100, target_weight=plan["target_weight"] * 100)
        styled = shown[["ticker", "action", "current_weight", "target_weight", "current_value", "target_value",
                        "dollar_diff", "share_diff"]].style.map(
            lambda v: f"color:{GREEN if v == 'BUY' else RED if v == 'SELL' else MUTED};font-weight:600", subset=["action"])
        st.dataframe(styled, hide_index=True, width="stretch", column_config={
            "ticker": "Ticker", "action": "Action",
            "current_weight": st.column_config.NumberColumn("Now", format="%.1f%%"),
            "target_weight": st.column_config.NumberColumn("Target", format="%.1f%%"),
            "current_value": st.column_config.NumberColumn("Value now", format="$%,.0f"),
            "target_value": st.column_config.NumberColumn("Target value", format="$%,.0f"),
            "dollar_diff": st.column_config.NumberColumn("Trade ($)", format="%+,.0f"),
            "share_diff": st.column_config.NumberColumn("Shares", format="%+.2f"),
        })


def render_glossary() -> None:
    with st.expander("Words used in this app", icon=":material/menu_book:"):
        st.markdown(
            "- **Benchmark:** a market index, like the S&P 500, used to judge your results.\n"
            "- **CAGR:** the steady yearly growth that would give the same end result.\n"
            "- **Volatility:** how much the value swings up and down, scaled to a year.\n"
            "- **Sharpe ratio:** return above the risk-free rate per unit of volatility. Above 1 is good.\n"
            "- **Sortino ratio:** like Sharpe, but only counts downward swings.\n"
            "- **Largest drop (max drawdown):** the biggest fall from a high to a later low.\n"
            "- **Beta:** how much the portfolio moves when the benchmark moves 1%.\n"
            "- **95% VaR:** the loss exceeded on only 1 trading day in 20.\n"
            "- **Correlation:** how closely two holdings move together, from -1 to 1.\n"
            "- **Rebalancing:** buying and selling to bring weights back to a target.")
    with st.expander("How the numbers are calculated", icon=":material/calculate:"):
        st.markdown(
            "- Prices are daily closes adjusted for splits and dividends, aligned to shared trading days.\n"
            "- Portfolio value each day is shares × price, summed (buy and hold).\n"
            "- Yearly figures use 252 trading days. Volatility uses the sample standard deviation.\n"
            "- Live prices are cross-checked across up to four sources; price history falls back from "
            "Yahoo Finance to the Yahoo Chart API, Nasdaq and CoinGecko if a source has no data.\n"
            "- For information only, not investment advice.")


# ── page ───────────────────────────────────────────────────────────────────────
def main() -> None:
    samples = load_sample_portfolios()
    if "edited_holdings" not in st.session_state:
        st.session_state.edited_holdings = next(iter(samples.values())).copy() if samples else empty_holdings()

    st.title("Investment Portfolio Tracker")
    st.markdown("<p class='muted' style='font-size:1.05rem;margin-top:-.4rem'>See how your investments are doing, "
                "how much risk they carry and how the money is spread, compared with a market index.</p>",
                unsafe_allow_html=True)
    st.markdown(steps_html([
        ("Pick a portfolio", "Start with a sample or upload your own CSV in the sidebar."),
        ("Choose a benchmark and period", "For example the S&P 500 over the last year."),
        ("Read the results", "Key numbers first, then growth, risk and allocation."),
    ]), unsafe_allow_html=True)

    settings = render_sidebar(samples)
    if settings.source == "Upload CSV" and settings.holdings.empty:
        st.info("Upload a portfolio CSV in the sidebar, or switch to **Sample** to explore.", icon=":material/upload_file:")
        return

    holdings = render_holdings_editor(settings.holdings)
    if holdings.empty:
        st.info("Add at least one holding to see the analysis.", icon=":material/info:")
        return
    holdings = render_filters(holdings)
    if holdings.empty:
        st.warning("No holdings match the asset class and sector filters in the sidebar.", icon=":material/filter_alt:")
        return

    analysis = analyse(holdings, settings)
    if analysis is None:
        return

    render_kpis(analysis, settings)
    st.write("")
    render_insights(analysis, settings)
    st.write("")
    perf, risk, alloc = st.tabs([":material/show_chart: Performance", ":material/shield: Risk",
                                 ":material/donut_large: Allocation"])
    with perf:
        render_performance(analysis, settings)
    with risk:
        render_risk(analysis, settings)
    with alloc:
        render_allocation(analysis)

    render_glossary()
    st.divider()
    st.caption(f"Built with Python, pandas, Plotly and Streamlit · Prices from Yahoo Finance, CNBC, Nasdaq and "
               f"CoinGecko · For information only · [Code on GitHub]({REPO_URL})")


main()

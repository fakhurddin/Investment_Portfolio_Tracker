"""Investment Portfolio Tracker — Streamlit Application.

Built by Fakhurddin J. for data science & analytics portfolio demonstration.
"""

from __future__ import annotations

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from src.charts import (
    plot_allocation_donut,
    plot_allocation_sunburst,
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
    build_market_data_bundle,
    fetch_live_verified_quotes,
    get_csv_template_bytes,
    load_sample_portfolios,
    parse_uploaded_csv,
    resolve_date_range,
    validate_holdings_dataframe,
)
from src.portfolio_engine import (
    align_price_history,
    compute_annualized_volatility,
    compute_asset_returns,
    compute_asset_risk_return,
    compute_cagr,
    compute_concentration_metrics,
    compute_correlation_matrix,
    compute_historical_var,
    compute_holdings_summary,
    compute_max_drawdown,
    compute_portfolio_metrics,
    compute_portfolio_returns,
    compute_rebalancing_plan,
    compute_rolling_volatility,
    compute_sharpe_ratio,
    compute_total_return,
    find_extreme_correlation_pairs,
    generate_portfolio_insights,
)

st.set_page_config(
    page_title="Investment Portfolio Tracker | Fakhurddin J.",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    [data-testid="stMetric"] {
        background-color: #26201D;
        border: 1px solid rgba(237, 232, 227, 0.08);
        padding: 0.75rem 0.9rem;
        border-radius: 0.6rem;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.5rem;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.85rem;
    }
    [data-testid="stMetricDelta"] {
        font-size: 0.78rem;
    }
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _init_session_state(sample_portfolios: dict[str, pd.DataFrame]) -> None:
    """Initialize session state keys for interactive holdings editing."""
    if "active_source_key" not in st.session_state:
        st.session_state.active_source_key = ""
    if "edited_holdings" not in st.session_state:
        first_name = next(iter(sample_portfolios), "")
        st.session_state.edited_holdings = (
            sample_portfolios[first_name].copy()
            if first_name
            else pd.DataFrame(columns=["ticker", "shares", "avg_buy_price", "asset_class", "sector"])
        )


def _render_sidebar(sample_portfolios: dict[str, pd.DataFrame]) -> tuple[
    pd.DataFrame,
    str,
    str,
    date,
    date,
    float,
    str,
]:
    """Render sidebar controls and return active holdings, benchmark, dates, and rf rate."""
    st.sidebar.title("Portfolio Controls")

    source_mode = st.sidebar.radio(
        "Portfolio Source",
        options=["Sample Preset", "Upload CSV"],
        horizontal=True,
    )

    source_holdings = pd.DataFrame(columns=["ticker", "shares", "avg_buy_price", "asset_class", "sector"])
    source_key = ""

    if source_mode == "Sample Preset":
        preset_names = list(sample_portfolios.keys())
        if not preset_names:
            st.sidebar.error("No sample portfolios found in `data/sample_portfolios.csv`.")
        else:
            selected_preset = st.sidebar.selectbox("Select Sample Portfolio", options=preset_names)
            source_holdings = sample_portfolios[selected_preset].copy()
            source_key = f"preset::{selected_preset}"
    else:
        st.sidebar.download_button(
            label="Download Sample CSV Template",
            data=get_csv_template_bytes(),
            file_name="portfolio_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        uploaded_file = st.sidebar.file_uploader(
            "Upload Portfolio CSV",
            type=["csv"],
            help="Required columns: ticker, shares, avg_buy_price, asset_class, sector",
        )
        if uploaded_file is not None:
            parsed_df, errors = parse_uploaded_csv(uploaded_file)
            if errors:
                for err in errors:
                    st.sidebar.error(err)
            else:
                source_holdings = parsed_df
                source_key = f"upload::{uploaded_file.name}::{uploaded_file.size}"
        else:
            st.sidebar.info("Upload a CSV or switch to a Sample Preset to get started.")

    if source_key and source_key != st.session_state.active_source_key:
        st.session_state.active_source_key = source_key
        st.session_state.edited_holdings = source_holdings.copy()

    st.sidebar.divider()
    st.sidebar.subheader("Benchmark & Horizon")

    bench_choice = st.sidebar.selectbox("Benchmark Index", options=list(BENCHMARK_OPTIONS.keys()))
    if BENCHMARK_OPTIONS[bench_choice] == "CUSTOM":
        custom_bench = st.sidebar.text_input("Custom Benchmark Ticker", value="SPY").strip().upper()
        benchmark_ticker = custom_bench or "^GSPC"
        benchmark_label = benchmark_ticker
    else:
        benchmark_ticker = BENCHMARK_OPTIONS[bench_choice]
        benchmark_label = bench_choice.split(" (")[0]

    timeframe = st.sidebar.selectbox(
        "Timeframe",
        options=list(TIMEFRAME_DAYS.keys()),
        index=3,  # Default: 1Y
    )

    custom_start, custom_end = None, None
    if timeframe == "Custom":
        today = date.today()
        col_s, col_e = st.sidebar.columns(2)
        custom_start = col_s.date_input("Start", value=today - timedelta(days=365), max_value=today - timedelta(days=2))
        custom_end = col_e.date_input("End", value=today, max_value=today)

    start_date, end_date = resolve_date_range(timeframe, custom_start, custom_end)

    rf_pct = st.sidebar.slider(
        "Risk-Free Rate (Annual %)",
        min_value=0.0,
        max_value=10.0,
        value=4.0,
        step=0.25,
        help="Used for annualized Sharpe and Sortino ratio calculations.",
    )
    risk_free_rate = rf_pct / 100.0

    st.sidebar.divider()
    st.sidebar.subheader("Price Verification")
    use_multi_source = st.sidebar.toggle(
        "Multi-Source Consensus",
        value=True,
        help="Cross-checks live prices across Yahoo Finance, CNBC, Nasdaq, and CoinGecko, rejecting outliers.",
    )
    if st.sidebar.button("Refresh Live Quotes", use_container_width=True):
        fetch_live_verified_quotes.clear()
        st.rerun()

    return (
        source_holdings,
        benchmark_ticker,
        benchmark_label,
        start_date,
        end_date,
        risk_free_rate,
        source_mode,
        use_multi_source,
    )


def _render_holdings_editor(source_holdings: pd.DataFrame) -> pd.DataFrame:
    """Render interactive holdings editor inside a clean expander and return validated holdings."""
    with st.expander("Edit Holdings (Add / Modify / Remove Positions)", expanded=False):
        col_info, col_reset = st.columns([4, 1])
        col_info.caption(
            "Experiment freely: edit shares, buy prices, or add/remove rows. "
            "All metrics and charts recalculate automatically."
        )
        if col_reset.button("Reset to Source", use_container_width=True) and not source_holdings.empty:
            st.session_state.edited_holdings = source_holdings.copy()
            st.rerun()

        edited = st.data_editor(
            st.session_state.edited_holdings,
            num_rows="dynamic",
            use_container_width=True,
            key="holdings_data_editor",
            column_config={
                "ticker": st.column_config.TextColumn("Ticker", required=True),
                "shares": st.column_config.NumberColumn("Shares", min_value=0.0001, step=1.0, format="%.4f"),
                "avg_buy_price": st.column_config.NumberColumn("Avg Buy Price ($)", min_value=0.0, step=1.0, format="$%.2f"),
                "asset_class": st.column_config.TextColumn("Asset Class"),
                "sector": st.column_config.TextColumn("Sector"),
            },
        )

        # Drop completely blank newly inserted rows before validation
        non_empty = edited.dropna(how="all").copy()
        if not non_empty.empty:
            validated, errors = validate_holdings_dataframe(non_empty)
            if errors:
                for err in errors:
                    st.warning(f"Editor validation: {err}")
                return st.session_state.edited_holdings
            st.session_state.edited_holdings = validated
            return validated

        return pd.DataFrame(columns=["ticker", "shares", "avg_buy_price", "asset_class", "sector"])


def main() -> None:
    sample_portfolios = load_sample_portfolios()
    _init_session_state(sample_portfolios)

    st.title("Investment Portfolio Tracker")
    st.caption("Interactive Risk, Performance & Allocation Analytics  |  Fakhurddin J.")

    (
        source_holdings,
        benchmark_ticker,
        benchmark_label,
        start_date,
        end_date,
        risk_free_rate,
        source_mode,
        use_multi_source,
    ) = _render_sidebar(sample_portfolios)

    if source_mode == "Upload CSV" and source_holdings.empty:
        st.info("Upload a valid portfolio CSV in the sidebar or switch to **Sample Preset** to explore preloaded portfolios.")
        return

    active_holdings = _render_holdings_editor(source_holdings)
    if active_holdings.empty:
        st.info("Add at least one valid holding to display portfolio analytics.")
        return

    # Sidebar Drill-Down Filters (dynamically scoped to active holdings)
    st.sidebar.divider()
    st.sidebar.subheader("Drill-Down Filters")

    asset_classes = sorted(active_holdings["asset_class"].astype(str).unique().tolist())
    selected_classes = st.sidebar.multiselect(
        "Asset Class",
        options=asset_classes,
        default=asset_classes,
    )

    sectors = sorted(active_holdings["sector"].astype(str).unique().tolist())
    selected_sectors = st.sidebar.multiselect(
        "Sector",
        options=sectors,
        default=sectors,
    )

    filtered_holdings = active_holdings[
        active_holdings["asset_class"].isin(selected_classes)
        & active_holdings["sector"].isin(selected_sectors)
    ].reset_index(drop=True)

    if filtered_holdings.empty:
        st.warning("No holdings match the selected Asset Class / Sector filters. Adjust your sidebar filters.")
        return

    tickers_to_fetch = tuple(dict.fromkeys(filtered_holdings["ticker"].tolist() + [benchmark_ticker]))

    with st.spinner("Fetching & verifying market prices across multiple sources..."):
        bundle = build_market_data_bundle(
            tickers_to_fetch,
            start_date,
            end_date,
            use_multi_source=use_multi_source,
        )

    prices_df = bundle.prices_df
    invalid_tickers = bundle.invalid_tickers

    # Warn gracefully for bad/delisted tickers without crashing
    bad_portfolio_tickers = [t for t in invalid_tickers if t != benchmark_ticker]
    if bad_portfolio_tickers:
        st.warning(
            f"Could not retrieve price data from any source for ticker(s): **{', '.join(bad_portfolio_tickers)}**. "
            "They have been excluded from calculations."
        )
    if benchmark_ticker in invalid_tickers:
        st.warning(
            f"Benchmark ticker **{benchmark_ticker}** returned no data for this window. "
            "Benchmark comparisons are temporarily unavailable."
        )

    valid_holdings = filtered_holdings[~filtered_holdings["ticker"].isin(invalid_tickers)].reset_index(drop=True)
    if valid_holdings.empty or prices_df.empty:
        st.error("No valid market price data available for the selected holdings and timeframe.")
        return

    portfolio_tickers = list(dict.fromkeys(valid_holdings["ticker"].tolist()))
    portfolio_prices = prices_df[[t for t in portfolio_tickers if t in prices_df.columns]]
    holdings_summary = compute_holdings_summary(
        valid_holdings,
        portfolio_prices,
        current_prices=bundle.reconciled_prices,
        daily_changes=bundle.daily_changes,
    )

    if holdings_summary.empty:
        st.error("Unable to compute holdings valuation from available market data.")
        return

    portfolio_returns = compute_portfolio_returns(valid_holdings, portfolio_prices)

    if benchmark_ticker in prices_df.columns and not portfolio_returns.empty:
        bench_aligned = align_price_history(prices_df[[benchmark_ticker]])
        bench_returns_raw = bench_aligned[benchmark_ticker].pct_change().dropna()
        # Align benchmark returns strictly to portfolio trading dates for apples-to-apples comparisons
        common_idx = portfolio_returns.index.intersection(bench_returns_raw.index)
        portfolio_returns = portfolio_returns.loc[common_idx]
        benchmark_returns = bench_returns_raw.loc[common_idx]
    else:
        benchmark_returns = pd.Series(dtype=float)

    metrics = compute_portfolio_metrics(
        holdings_summary=holdings_summary,
        portfolio_returns=portfolio_returns,
        benchmark_returns=benchmark_returns,
        risk_free_rate=risk_free_rate,
    )
    concentration = compute_concentration_metrics(holdings_summary)
    asset_returns = compute_asset_returns(portfolio_prices, portfolio_tickers)
    corr_matrix = compute_correlation_matrix(asset_returns)

    # Benchmark reference metrics for KPI deltas
    has_bench = len(benchmark_returns) >= 2
    bench_period_ret = compute_total_return(benchmark_returns) if has_bench else 0.0
    bench_cagr = compute_cagr(benchmark_returns) if has_bench else 0.0
    bench_sharpe = compute_sharpe_ratio(benchmark_returns, risk_free_rate=risk_free_rate) if has_bench else 0.0
    bench_vol = compute_annualized_volatility(benchmark_returns) if has_bench else 0.0
    bench_mdd = compute_max_drawdown(benchmark_returns) if has_bench else 0.0

    # --- TOP KPI SUMMARY STRIP ---
    kpi_cols = st.columns(5)
    kpi_cols[0].metric(
        label="Total Portfolio Value",
        value=f"${metrics.total_value:,.2f}",
        delta=f"${metrics.total_pnl:+,.2f} ({metrics.total_pnl_pct:+.1%})",
        help="Current market value and total unrealized gain/loss vs. cost basis.",
    )

    use_cagr = metrics.trading_days >= 252
    if use_cagr:
        ret_label = "CAGR (Annualized)"
        ret_val = f"{metrics.cagr:+.2%}"
        ret_delta = f"{(metrics.cagr - bench_cagr):+.2%} vs {benchmark_label}" if has_bench else None
        ret_help = f"Period total return: {metrics.period_return:+.2%} across {metrics.trading_days} trading days."
    else:
        ret_label = "Period Return"
        ret_val = f"{metrics.period_return:+.2%}"
        ret_delta = f"{(metrics.period_return - bench_period_ret):+.2%} vs {benchmark_label}" if has_bench else None
        ret_help = f"Compounded return over {metrics.trading_days} trading days (annualized CAGR shown for >= 1Y windows)."

    kpi_cols[1].metric(
        label=ret_label,
        value=ret_val,
        delta=ret_delta,
        help=ret_help,
    )

    kpi_cols[2].metric(
        label="Sharpe Ratio",
        value=f"{metrics.sharpe_ratio:.2f}",
        delta=f"{(metrics.sharpe_ratio - bench_sharpe):+.2f} vs {benchmark_label}" if has_bench else None,
        help=f"Annualized risk-adjusted return over {risk_free_rate:.2%} risk-free rate.",
    )

    kpi_cols[3].metric(
        label="Annualized Volatility",
        value=f"{metrics.annualized_volatility:.2%}",
        delta=f"{(metrics.annualized_volatility - bench_vol):+.2%} vs {benchmark_label}" if has_bench else None,
        delta_color="inverse",
        help="Annualized standard deviation of daily returns (sqrt(252) scaling).",
    )

    kpi_cols[4].metric(
        label="Max Drawdown",
        value=f"{metrics.max_drawdown:.2%}",
        delta=f"{(metrics.max_drawdown - bench_mdd):+.2%} vs {benchmark_label}" if has_bench else None,
        help="Worst peak-to-trough decline over the selected timeframe.",
    )

    # --- PLAIN-ENGLISH SUMMARY INSIGHTS ---
    insights = generate_portfolio_insights(
        holdings_summary=holdings_summary,
        portfolio_metrics=metrics,
        benchmark_returns=benchmark_returns,
        benchmark_label=benchmark_label,
        corr_matrix=corr_matrix,
        concentration=concentration,
        risk_free_rate=risk_free_rate,
    )
    if insights:
        with st.container(border=True):
            st.markdown("#### Key Portfolio Insights")
            for bullet in insights:
                safe_bullet = bullet.replace("$", "\\$")
                st.markdown(f"- {safe_bullet}")

    # --- THREE MAIN DASHBOARD TABS ---
    tab_perf, tab_risk, tab_alloc = st.tabs(
        [
            "Portfolio Performance",
            "Risk Overview",
            "Allocation & Drill-Down",
        ]
    )

    # TAB 1: PORTFOLIO PERFORMANCE
    with tab_perf:
        perf_header_col, mode_col = st.columns([3, 1])
        perf_header_col.subheader("Portfolio vs. Benchmark Trajectory")
        chart_mode = mode_col.radio(
            "Scale",
            options=["Base 100", "% Return"],
            horizontal=True,
            label_visibility="collapsed",
        )

        st.plotly_chart(
            plot_cumulative_performance(
                portfolio_returns=portfolio_returns,
                benchmark_returns=benchmark_returns,
                benchmark_label=benchmark_label,
                mode=chart_mode,
            ),
            use_container_width=True,
        )

        col_monthly, col_movers = st.columns([2, 1])
        with col_monthly:
            st.plotly_chart(plot_monthly_returns(portfolio_returns), use_container_width=True)

        with col_movers:
            st.markdown("#### Top & Bottom Performers")
            best_row = holdings_summary.loc[holdings_summary["unrealized_pnl_pct"].idxmax()]
            worst_row = holdings_summary.loc[holdings_summary["unrealized_pnl_pct"].idxmin()]
            daily_best = holdings_summary.loc[holdings_summary["daily_change_pct"].idxmax()]
            daily_worst = holdings_summary.loc[holdings_summary["daily_change_pct"].idxmin()]

            st.metric(
                label=f"Best Unrealized: {best_row['ticker']}",
                value=f"{best_row['unrealized_pnl_pct']:+.2%}",
                delta=f"${best_row['unrealized_pnl']:+,.2f} ({best_row['sector']})",
            )
            st.metric(
                label=f"Worst Unrealized: {worst_row['ticker']}",
                value=f"{worst_row['unrealized_pnl_pct']:+.2%}",
                delta=f"${worst_row['unrealized_pnl']:+,.2f} ({worst_row['sector']})",
            )
            st.caption(
                f"Latest session movers: **{daily_best['ticker']}** ({daily_best['daily_change_pct']:+.2%}) "
                f"vs. **{daily_worst['ticker']}** ({daily_worst['daily_change_pct']:+.2%})."
            )

        st.divider()
        tbl_header, export_col = st.columns([3, 1])
        tbl_header.subheader("Holdings Breakdown")
        export_col.download_button(
            label="Export Holdings CSV",
            data=holdings_summary.to_csv(index=False).encode("utf-8"),
            file_name="holdings_breakdown.csv",
            mime="text/csv",
            use_container_width=True,
        )

        display_df = holdings_summary.copy()
        display_df["weight_pct"] = display_df["weight"] * 100.0
        display_df["pnl_pct"] = display_df["unrealized_pnl_pct"] * 100.0
        display_df["daily_pct"] = display_df["daily_change_pct"] * 100.0

        st.dataframe(
            display_df[
                [
                    "ticker",
                    "asset_class",
                    "sector",
                    "shares",
                    "avg_buy_price",
                    "current_price",
                    "market_value",
                    "weight_pct",
                    "unrealized_pnl",
                    "pnl_pct",
                    "daily_pct",
                ]
            ],
            use_container_width=True,
            hide_index=True,
            column_config={
                "ticker": st.column_config.TextColumn("Ticker"),
                "asset_class": st.column_config.TextColumn("Asset Class"),
                "sector": st.column_config.TextColumn("Sector"),
                "shares": st.column_config.NumberColumn("Shares", format="%.2f"),
                "avg_buy_price": st.column_config.NumberColumn("Avg Buy", format="$%.2f"),
                "current_price": st.column_config.NumberColumn("Current", format="$%.2f"),
                "market_value": st.column_config.NumberColumn("Market Value", format="$%,.2f"),
                "weight_pct": st.column_config.NumberColumn("Weight %", format="%.2f%%"),
                "unrealized_pnl": st.column_config.NumberColumn("Unrealized P&L $", format="$%+,.2f"),
                "pnl_pct": st.column_config.NumberColumn("Unrealized P&L %", format="%+.2f%%"),
                "daily_pct": st.column_config.NumberColumn("Daily %", format="%+.2f%%"),
            },
        )

        # Multi-Source Price Verification Audit Panel
        if not bundle.verification_df.empty:
            vdf = bundle.verification_df.copy()
            verified_cnt = int((vdf["sources_used"] >= 2).sum())
            total_cnt = len(vdf)
            divergent = vdf[vdf["status"].str.contains("Divergence|Outlier", na=False)]

            if not divergent.empty:
                st.warning(
                    f"Price discrepancy >1% detected on **{', '.join(divergent['ticker'].tolist())}** — "
                    "consensus/outlier filtering applied. Inspect details below."
                )

            with st.expander(
                f"Multi-Source Price Verification ({verified_cnt}/{total_cnt} symbols cross-verified)",
                expanded=False,
            ):
                st.caption(
                    "Current prices are cross-checked across **Yahoo Finance**, **CNBC**, **Nasdaq**, "
                    "and **CoinGecko** (for crypto). With 3+ sources, outliers >2% from the median are "
                    "excluded; with 2 agreeing sources (<=1% spread), the consensus mean is used."
                )
                v_display = vdf.copy()
                v_display["spread_pct_fmt"] = v_display["spread_pct"] * 100.0
                base_cols = ["ticker", "reconciled_price"]
                src_cols = [c for c in ("Yahoo Finance", "CNBC", "Nasdaq", "CoinGecko") if c in v_display.columns]
                tail_cols = ["spread_pct_fmt", "history_source", "status"]
                col_cfg: dict[str, object] = {
                    "ticker": st.column_config.TextColumn("Ticker"),
                    "reconciled_price": st.column_config.NumberColumn("Verified Price", format="$%,.2f"),
                    "spread_pct_fmt": st.column_config.NumberColumn("Spread %", format="%.3f%%"),
                    "history_source": st.column_config.TextColumn("History Source"),
                    "status": st.column_config.TextColumn("Verification Status"),
                }
                for sc in src_cols:
                    col_cfg[sc] = st.column_config.NumberColumn(sc, format="$%,.2f")

                st.dataframe(
                    v_display[base_cols + src_cols + tail_cols],
                    use_container_width=True,
                    hide_index=True,
                    column_config=col_cfg,
                )

    # TAB 2: RISK OVERVIEW
    with tab_risk:
        r_cols = st.columns(4)
        r_cols[0].metric(
            label="Portfolio Beta",
            value=f"{metrics.beta:.2f}" if has_bench else "N/A",
            help=f"Sensitivity to {benchmark_label} daily returns.",
        )
        r_cols[1].metric(
            label="Sortino Ratio",
            value=f"{metrics.sortino_ratio:.2f}",
            help="Return over risk-free rate per unit of downside deviation.",
        )
        r_cols[2].metric(
            label="95% Daily Historical VaR",
            value=f"{metrics.var_95:.2%}",
            delta=f"${metrics.total_value * metrics.var_95:+,.0f} est. 1-day tail",
            delta_color="off",
            help="5th percentile of historical daily returns (1-in-20 worst trading day threshold).",
        )
        conc_status = (
            "High Concentration"
            if (concentration.is_single_concentrated or concentration.is_top3_concentrated)
            else "Well Diversified"
        )
        r_cols[3].metric(
            label="Concentration Check",
            value=f"Top: {concentration.top_weight:.1%}",
            delta=f"Top-3: {concentration.top3_weight:.1%} ({conc_status})",
            delta_color="inverse" if "High" in conc_status else "normal",
            help="Flags if single holding > 25% or top-3 holdings combined > 60%.",
        )

        if concentration.is_single_concentrated or concentration.is_top3_concentrated:
            st.warning(
                f"Concentration alert: **{concentration.top_ticker}** is **{concentration.top_weight:.1%}** of "
                f"this slice and top-3 holdings total **{concentration.top3_weight:.1%}** "
                f"(effective holdings: **{concentration.effective_holdings:.1f}**)."
            )

        col_dd, col_vol = st.columns(2)
        with col_dd:
            st.plotly_chart(
                plot_drawdown_chart(portfolio_returns, benchmark_returns, benchmark_label),
                use_container_width=True,
            )

        with col_vol:
            roll_port = compute_rolling_volatility(portfolio_returns, window=30)
            roll_bench = compute_rolling_volatility(benchmark_returns, window=30) if has_bench else pd.Series(dtype=float)
            if roll_port.empty:
                st.info("Select a timeframe of **3M or longer** (>= 30 trading days) to display 30-day rolling volatility.")
            else:
                st.plotly_chart(
                    plot_rolling_volatility(roll_port, roll_bench, benchmark_label, window=30),
                    use_container_width=True,
                )

        col_corr, col_rr = st.columns(2)
        with col_corr:
            if corr_matrix.shape[0] >= 2:
                st.plotly_chart(plot_correlation_heatmap(corr_matrix), use_container_width=True)
                hi_pair, lo_pair = find_extreme_correlation_pairs(corr_matrix)
                if hi_pair and lo_pair:
                    st.caption(
                        f"Diversification takeaway: Highest overlap is **{hi_pair[0]} / {hi_pair[1]}** "
                        f"({hi_pair[2]:.2f}); lowest correlation is **{lo_pair[0]} / {lo_pair[1]}** ({lo_pair[2]:.2f})."
                    )
            else:
                st.info("At least 2 holdings are required to compute an asset correlation heatmap.")

        with col_rr:
            asset_rr = compute_asset_risk_return(holdings_summary, portfolio_prices, risk_free_rate=risk_free_rate)
            st.plotly_chart(plot_risk_return_scatter(asset_rr), use_container_width=True)

    # TAB 3: ALLOCATION & DRILL-DOWN
    with tab_alloc:
        col_sun, col_donuts = st.columns([1.15, 1])
        with col_sun:
            st.plotly_chart(plot_allocation_sunburst(holdings_summary), use_container_width=True)

        with col_donuts:
            donut_tab1, donut_tab2, donut_tab3 = st.tabs(["Asset Class", "Sector", "Ticker"])
            with donut_tab1:
                st.plotly_chart(
                    plot_allocation_donut(holdings_summary, "asset_class", "Allocation by Asset Class"),
                    use_container_width=True,
                )
            with donut_tab2:
                st.plotly_chart(
                    plot_allocation_donut(holdings_summary, "sector", "Allocation by Sector"),
                    use_container_width=True,
                )
            with donut_tab3:
                st.plotly_chart(
                    plot_allocation_donut(holdings_summary, "ticker", "Allocation by Ticker"),
                    use_container_width=True,
                )

        st.divider()
        st.subheader("Rebalancing Helper")
        st.caption(
            "Compare your current weights against Equal Weight or Custom Target Weights to see exact dollar and share adjustments."
        )

        rebal_mode = st.radio(
            "Target Allocation Strategy",
            options=["Equal Weight", "Custom Target Weights"],
            horizontal=True,
        )

        n_assets = len(holdings_summary)
        default_eq_pct = round(100.0 / n_assets, 2) if n_assets > 0 else 0.0

        if rebal_mode == "Equal Weight":
            target_weights = {t: 1.0 / n_assets for t in holdings_summary["ticker"]}
        else:
            target_input_df = pd.DataFrame(
                {
                    "ticker": holdings_summary["ticker"],
                    "current_weight_pct": (holdings_summary["weight"] * 100.0).round(2),
                    "target_weight_pct": [default_eq_pct] * n_assets,
                }
            )
            edited_targets = st.data_editor(
                target_input_df,
                use_container_width=True,
                hide_index=True,
                disabled=["ticker", "current_weight_pct"],
                column_config={
                    "ticker": st.column_config.TextColumn("Ticker"),
                    "current_weight_pct": st.column_config.NumberColumn("Current %", format="%.2f%%"),
                    "target_weight_pct": st.column_config.NumberColumn(
                        "Target %", min_value=0.0, max_value=100.0, step=1.0, format="%.2f%%"
                    ),
                },
                key="rebalance_target_editor",
            )
            raw_sum = float(edited_targets["target_weight_pct"].fillna(0.0).sum())
            if abs(raw_sum - 100.0) > 0.1:
                st.info(
                    f"Target weights currently sum to **{raw_sum:.2f}%** — normalized proportionally to 100% in the plan below."
                )
            target_weights = {
                str(r["ticker"]): float(r["target_weight_pct"] or 0.0)
                for _, r in edited_targets.iterrows()
            }

        rebal_plan = compute_rebalancing_plan(holdings_summary, target_weights)
        if not rebal_plan.empty:
            rebal_display = rebal_plan.copy()
            rebal_display["current_weight_pct"] = rebal_display["current_weight"] * 100.0
            rebal_display["target_weight_pct"] = rebal_display["target_weight"] * 100.0

            st.dataframe(
                rebal_display[
                    [
                        "ticker",
                        "action",
                        "current_weight_pct",
                        "target_weight_pct",
                        "current_value",
                        "target_value",
                        "dollar_diff",
                        "share_diff",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
                column_config={
                    "ticker": st.column_config.TextColumn("Ticker"),
                    "action": st.column_config.TextColumn("Action"),
                    "current_weight_pct": st.column_config.NumberColumn("Current %", format="%.2f%%"),
                    "target_weight_pct": st.column_config.NumberColumn("Target %", format="%.2f%%"),
                    "current_value": st.column_config.NumberColumn("Current Value", format="$%,.2f"),
                    "target_value": st.column_config.NumberColumn("Target Value", format="$%,.2f"),
                    "dollar_diff": st.column_config.NumberColumn("Trade $", format="$%+,.2f"),
                    "share_diff": st.column_config.NumberColumn("Trade Shares", format="%+.2f"),
                },
            )

    st.divider()
    st.caption(
        "Built with Python, Streamlit, Pandas, NumPy, Plotly & yfinance  •  "
        "Portfolio project by **Fakhurddin J.**  •  Market data for informational purposes only."
    )


if __name__ == "__main__":
    main()

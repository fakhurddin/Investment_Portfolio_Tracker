"""Unit tests for src/portfolio_engine.py."""

import numpy as np
import pandas as pd
import pytest

from src.portfolio_engine import (
    TRADING_DAYS_PER_YEAR,
    align_price_history,
    compute_annualized_volatility,
    compute_asset_risk_return,
    compute_beta,
    compute_cagr,
    compute_concentration_metrics,
    compute_correlation_matrix,
    compute_cumulative_returns,
    compute_drawdown_series,
    compute_historical_var,
    compute_holdings_summary,
    compute_max_drawdown,
    compute_portfolio_metrics,
    compute_portfolio_returns,
    compute_rebalancing_plan,
    compute_rolling_volatility,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_total_return,
    find_extreme_correlation_pairs,
    generate_portfolio_insights,
    reconcile_portfolio_prices,
    reconcile_ticker_prices,
)


def _make_dates(n: int) -> pd.DatetimeIndex:
    return pd.date_range("2024-01-02", periods=n, freq="B")


def test_cumulative_and_total_return() -> None:
    returns = pd.Series([0.10, -0.10, 0.20], index=_make_dates(3))
    cum = compute_cumulative_returns(returns)
    expected_cum = pd.Series([0.10, -0.01, 0.188], index=returns.index)
    pd.testing.assert_series_equal(cum, expected_cum, atol=1e-9)
    assert compute_total_return(returns) == pytest.approx(0.188, abs=1e-9)


def test_cagr_one_year_exact() -> None:
    daily_r = (1.12 ** (1 / TRADING_DAYS_PER_YEAR)) - 1.0
    returns = pd.Series([daily_r] * TRADING_DAYS_PER_YEAR, index=_make_dates(TRADING_DAYS_PER_YEAR))
    assert compute_cagr(returns) == pytest.approx(0.12, abs=1e-6)


def test_cagr_total_wipeout() -> None:
    returns = pd.Series([0.05, -1.0], index=_make_dates(2))
    assert compute_cagr(returns) == -1.0


def test_annualized_volatility_and_zero_vol_edge_case() -> None:
    constant = pd.Series([0.001] * 20, index=_make_dates(20))
    assert compute_annualized_volatility(constant) == 0.0
    assert compute_sharpe_ratio(constant, risk_free_rate=0.04) == 0.0
    assert compute_sortino_ratio(constant, risk_free_rate=0.04) == 0.0

    alternating = pd.Series([0.01, -0.01] * 50, index=_make_dates(100))
    expected_vol = alternating.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR)
    assert compute_annualized_volatility(alternating) == pytest.approx(expected_vol, abs=1e-9)


def test_sharpe_ratio_formula() -> None:
    returns = pd.Series([0.01, 0.02, -0.005, 0.015, 0.005], index=_make_dates(5))
    rf = 0.04
    daily_rf = (1.0 + rf) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = returns - daily_rf
    expected = np.sqrt(TRADING_DAYS_PER_YEAR) * excess.mean() / excess.std(ddof=1)
    assert compute_sharpe_ratio(returns, risk_free_rate=rf) == pytest.approx(expected, abs=1e-9)


def test_sortino_ratio_full_sample_downside_deviation() -> None:
    returns = pd.Series([0.03, -0.02, 0.02, -0.01, 0.01], index=_make_dates(5))
    rf = 0.0
    downside = np.minimum(0.0, returns.to_numpy())
    downside_dev_ann = np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR)
    ann_excess = returns.mean() * TRADING_DAYS_PER_YEAR
    expected = ann_excess / downside_dev_ann
    assert compute_sortino_ratio(returns, risk_free_rate=rf) == pytest.approx(expected, abs=1e-9)


def test_sortino_no_downside_returns_zero() -> None:
    returns = pd.Series([0.01, 0.02, 0.015, 0.03], index=_make_dates(4))
    assert compute_sortino_ratio(returns, risk_free_rate=0.0) == 0.0


def test_max_drawdown_anchors_initial_peak() -> None:
    # Immediate Day-1 -10% drop followed by Day-2 -10% drop -> -19% total drawdown
    returns = pd.Series([-0.10, -0.10, 0.05], index=_make_dates(3))
    dd = compute_drawdown_series(returns)
    assert dd.iloc[0] == pytest.approx(-0.10, abs=1e-9)
    assert dd.iloc[1] == pytest.approx(-0.19, abs=1e-9)
    assert compute_max_drawdown(returns) == pytest.approx(-0.19, abs=1e-9)


def test_max_drawdown_monotonic_growth() -> None:
    returns = pd.Series([0.01, 0.02, 0.01], index=_make_dates(3))
    assert compute_max_drawdown(returns) == 0.0


def test_beta_exact_linear_relationship() -> None:
    bench = pd.Series([0.01, -0.02, 0.015, -0.005, 0.02], index=_make_dates(5))
    port = 1.5 * bench + 0.001
    assert compute_beta(port, bench) == pytest.approx(1.5, abs=1e-9)


def test_beta_zero_benchmark_variance() -> None:
    bench = pd.Series([0.0] * 5, index=_make_dates(5))
    port = pd.Series([0.01, -0.01, 0.02, -0.02, 0.01], index=_make_dates(5))
    assert compute_beta(port, bench) == 0.0


def test_historical_var_95() -> None:
    returns = pd.Series(np.linspace(-0.05, 0.05, 101), index=_make_dates(101))
    # 5th percentile of [-0.05, ..., 0.05] with 101 points is -0.045
    assert compute_historical_var(returns, confidence_level=0.95) == pytest.approx(-0.045, abs=1e-9)


def test_portfolio_returns_share_weighted_and_single_asset() -> None:
    dates = _make_dates(4)
    prices = pd.DataFrame(
        {
            "AAA": [100.0, 110.0, 121.0, 121.0],
            "BBB": [50.0, 50.0, 50.0, 55.0],
        },
        index=dates,
    )
    holdings = pd.DataFrame(
        [
            {"ticker": "AAA", "shares": 10, "avg_buy_price": 90.0, "asset_class": "Equity", "sector": "Tech"},
            {"ticker": "BBB", "shares": 20, "avg_buy_price": 45.0, "asset_class": "Bond", "sector": "Fixed Income"},
        ]
    )
    # Day 0 value = 10*100 + 20*50 = 2000
    # Day 1 value = 10*110 + 20*50 = 2100 -> +5.0%
    # Day 2 value = 10*121 + 20*50 = 2210 -> 2210/2100 - 1
    # Day 3 value = 10*121 + 20*55 = 2310 -> 2310/2210 - 1
    port_r = compute_portfolio_returns(holdings, prices)
    assert port_r.iloc[0] == pytest.approx(0.05, abs=1e-9)
    assert port_r.iloc[1] == pytest.approx(2210.0 / 2100.0 - 1.0, abs=1e-9)
    assert port_r.iloc[2] == pytest.approx(2310.0 / 2210.0 - 1.0, abs=1e-9)

    # Single asset test
    single_holding = holdings.iloc[[0]].copy()
    single_r = compute_portfolio_returns(single_holding, prices[["AAA"]])
    assert single_r.iloc[0] == pytest.approx(0.10, abs=1e-9)
    assert single_r.iloc[1] == pytest.approx(0.10, abs=1e-9)
    assert single_r.iloc[2] == pytest.approx(0.0, abs=1e-9)


def test_holdings_summary_and_duplicate_ticker_aggregation() -> None:
    dates = _make_dates(2)
    prices = pd.DataFrame({"AAPL": [100.0, 120.0], "MSFT": [200.0, 200.0]}, index=dates)
    holdings = pd.DataFrame(
        [
            {"ticker": "AAPL", "shares": 10, "avg_buy_price": 100.0, "asset_class": "Equity", "sector": "Tech"},
            {"ticker": "aapl", "shares": 10, "avg_buy_price": 110.0, "asset_class": "Equity", "sector": "Tech"},
            {"ticker": "MSFT", "shares": 5, "avg_buy_price": 180.0, "asset_class": "Equity", "sector": "Tech"},
        ]
    )
    summary = compute_holdings_summary(holdings, prices)
    assert len(summary) == 2
    aapl = summary[summary["ticker"] == "AAPL"].iloc[0]
    assert aapl["shares"] == pytest.approx(20.0)
    assert aapl["avg_buy_price"] == pytest.approx(105.0)
    assert aapl["market_value"] == pytest.approx(2400.0)
    assert aapl["unrealized_pnl"] == pytest.approx(300.0)
    assert aapl["daily_change_pct"] == pytest.approx(0.20)
    assert summary["weight"].sum() == pytest.approx(1.0)


def test_concentration_and_rebalancing() -> None:
    dates = _make_dates(2)
    prices = pd.DataFrame({"AAPL": [100.0, 100.0], "MSFT": [100.0, 100.0]}, index=dates)
    holdings = pd.DataFrame(
        [
            {"ticker": "AAPL", "shares": 8, "avg_buy_price": 90.0, "asset_class": "Equity", "sector": "Tech"},
            {"ticker": "MSFT", "shares": 2, "avg_buy_price": 90.0, "asset_class": "Equity", "sector": "Tech"},
        ]
    )
    summary = compute_holdings_summary(holdings, prices)
    conc = compute_concentration_metrics(summary)
    assert conc.top_ticker == "AAPL"
    assert conc.top_weight == pytest.approx(0.8)
    assert conc.is_single_concentrated is True
    assert conc.hhi == pytest.approx(0.8 ** 2 + 0.2 ** 2)

    rebal = compute_rebalancing_plan(summary, {"AAPL": 0.5, "MSFT": 0.5})
    aapl_row = rebal[rebal["ticker"] == "AAPL"].iloc[0]
    msft_row = rebal[rebal["ticker"] == "MSFT"].iloc[0]
    assert aapl_row["dollar_diff"] == pytest.approx(-300.0)
    assert aapl_row["share_diff"] == pytest.approx(-3.0)
    assert aapl_row["action"] == "SELL"
    assert msft_row["dollar_diff"] == pytest.approx(300.0)
    assert msft_row["action"] == "BUY"


def test_align_price_history_ffill_and_dropna() -> None:
    dates = _make_dates(4)
    raw = pd.DataFrame(
        {
            "A": [10.0, np.nan, 12.0, 13.0],
            "B": [np.nan, 20.0, 21.0, 22.0],
        },
        index=dates,
    )
    aligned = align_price_history(raw, ["A", "B"])
    assert len(aligned) == 3
    assert aligned.iloc[0]["A"] == 10.0
    assert aligned.iloc[0]["B"] == 20.0


def test_empty_data_edge_cases() -> None:
    empty_s = pd.Series(dtype=float)
    empty_df = pd.DataFrame()

    assert compute_total_return(empty_s) == 0.0
    assert compute_cagr(empty_s) == 0.0
    assert compute_annualized_volatility(empty_s) == 0.0
    assert compute_sharpe_ratio(empty_s) == 0.0
    assert compute_sortino_ratio(empty_s) == 0.0
    assert compute_max_drawdown(empty_s) == 0.0
    assert compute_beta(empty_s, empty_s) == 0.0
    assert compute_historical_var(empty_s) == 0.0
    assert compute_rolling_volatility(empty_s).empty
    assert compute_correlation_matrix(empty_df).empty
    assert find_extreme_correlation_pairs(empty_df) == (None, None)
    assert compute_holdings_summary(empty_df, empty_df).empty
    assert compute_portfolio_returns(empty_df, empty_df).empty
    assert compute_asset_risk_return(empty_df, empty_df).empty

    metrics = compute_portfolio_metrics(empty_df, empty_s, empty_s)
    assert metrics.total_value == 0.0
    assert metrics.sharpe_ratio == 0.0

    conc = compute_concentration_metrics(empty_df)
    assert conc.top_ticker == "N/A"
    assert generate_portfolio_insights(empty_df, metrics, empty_s, "S&P 500", empty_df, conc) == []


def test_rolling_volatility_and_correlations_non_empty() -> None:
    dates = _make_dates(45)
    # Two anti-correlated series and one identical to A
    a_ret = pd.Series([0.01 if i % 2 == 0 else -0.01 for i in range(45)], index=dates)
    b_ret = -a_ret
    c_ret = a_ret * 2.0

    roll = compute_rolling_volatility(a_ret, window=30)
    assert len(roll) == 16  # 45 - 30 + 1
    assert roll.iloc[-1] > 0.0

    asset_rets = pd.DataFrame({"A": a_ret, "B": b_ret, "C": c_ret})
    corr = compute_correlation_matrix(asset_rets)
    assert corr.loc["A", "C"] == pytest.approx(1.0, abs=1e-9)
    assert corr.loc["A", "B"] == pytest.approx(-1.0, abs=1e-9)

    hi, lo = find_extreme_correlation_pairs(corr)
    assert hi is not None and hi[2] == pytest.approx(1.0, abs=1e-9)
    assert lo is not None and lo[2] == pytest.approx(-1.0, abs=1e-9)


def test_full_metrics_and_insights_generation() -> None:
    dates = _make_dates(30)
    prices = pd.DataFrame(
        {
            "AAA": np.linspace(100.0, 130.0, 30),
            "BBB": np.linspace(100.0, 95.0, 30),
            "BENCH": np.linspace(100.0, 110.0, 30),
        },
        index=dates,
    )
    holdings = pd.DataFrame(
        [
            {"ticker": "AAA", "shares": 10, "avg_buy_price": 100.0, "asset_class": "Equity", "sector": "Tech"},
            {"ticker": "BBB", "shares": 5, "avg_buy_price": 100.0, "asset_class": "Bond", "sector": "Fixed Income"},
        ]
    )
    summary = compute_holdings_summary(holdings, prices[["AAA", "BBB"]])
    port_ret = compute_portfolio_returns(holdings, prices[["AAA", "BBB"]])
    bench_ret = prices["BENCH"].pct_change().dropna()
    metrics = compute_portfolio_metrics(summary, port_ret, bench_ret, risk_free_rate=0.04)
    conc = compute_concentration_metrics(summary)
    corr = compute_correlation_matrix(prices[["AAA", "BBB"]].pct_change().dropna())

    assert metrics.total_value == pytest.approx(10 * 130.0 + 5 * 95.0)
    assert metrics.total_cost == pytest.approx(1500.0)
    assert metrics.total_pnl == pytest.approx(275.0)

    insights = generate_portfolio_insights(summary, metrics, bench_ret, "S&P 500", corr, conc, risk_free_rate=0.04)
    assert len(insights) == 4
    assert any("AAA" in i.text and "BBB" in i.text for i in insights)
    assert all(i.tone in {"good", "warn", "info"} and i.title for i in insights)


def test_reconcile_ticker_prices_consensus_and_outlier_rejection() -> None:
    # 3 agreeing sources -> consensus mean
    r1 = reconcile_ticker_prices("AAPL", {"Yahoo Finance": 200.0, "CNBC": 200.2, "Nasdaq": 199.8})
    assert r1.reconciled_price == pytest.approx(200.0, abs=1e-6)
    assert r1.sources_used == 3
    assert "Verified" in r1.status

    # 3 sources with 1 corrupted outlier (e.g., 20.0 instead of 200.0) -> outlier excluded
    r2 = reconcile_ticker_prices("AAPL", {"Yahoo Finance": 200.0, "CNBC": 200.4, "Nasdaq": 20.0})
    assert r2.reconciled_price == pytest.approx(200.2, abs=1e-6)
    assert "Outlier Excluded" in r2.status

    # 2 agreeing sources within 1% -> mean
    r3 = reconcile_ticker_prices("MSFT", {"Yahoo Finance": 400.0, "CNBC": 401.0, "Nasdaq": None})
    assert r3.reconciled_price == pytest.approx(400.5, abs=1e-6)
    assert r3.status == "Verified (2/2 Agree)"

    # 2 divergent sources > 1% -> flags divergence and uses primary provider
    r4 = reconcile_ticker_prices("NVDA", {"Yahoo Finance": 150.0, "CNBC": 160.0})
    assert r4.reconciled_price == pytest.approx(150.0, abs=1e-6)
    assert r4.status == "Divergence (>1%)"

    # 1 source -> Single Source
    r5 = reconcile_ticker_prices("TCS.NS", {"Yahoo Finance": 4100.0, "CNBC": None, "Nasdaq": None})
    assert r5.reconciled_price == pytest.approx(4100.0)
    assert r5.status == "Single Source"

    # 0 live sources -> History Fallback
    r6 = reconcile_ticker_prices("OLD", {"Yahoo Finance": None, "CNBC": -5.0}, fallback_price=55.5)
    assert r6.reconciled_price == pytest.approx(55.5)
    assert r6.status == "History Fallback"

    # 0 live + no fallback -> Unavailable
    r7 = reconcile_ticker_prices("BAD", {"Yahoo Finance": None})
    assert r7.reconciled_price == 0.0
    assert r7.status == "Unavailable"


def test_reconcile_portfolio_prices_flows_into_holdings_summary() -> None:
    dates = _make_dates(3)
    hist_prices = pd.DataFrame(
        {
            "AAPL": [190.0, 195.0, 200.0],
            "MSFT": [390.0, 395.0, 400.0],
        },
        index=dates,
    )
    holdings = pd.DataFrame(
        [
            {"ticker": "AAPL", "shares": 10, "avg_buy_price": 150.0, "asset_class": "Equity", "sector": "Tech"},
            {"ticker": "MSFT", "shares": 5, "avg_buy_price": 300.0, "asset_class": "Equity", "sector": "Tech"},
        ]
    )
    quotes_by_source = {
        "Yahoo Finance": {"AAPL": 205.0, "MSFT": 410.0},
        "CNBC": {"AAPL": 205.2, "MSFT": 410.4},
        "Nasdaq": {"AAPL": 204.8, "MSFT": 409.6},
    }
    reconciled_map, vdf = reconcile_portfolio_prices(["AAPL", "MSFT"], quotes_by_source)
    assert reconciled_map["AAPL"] == pytest.approx(205.0)
    assert reconciled_map["MSFT"] == pytest.approx(410.0)
    assert len(vdf) == 2

    summary = compute_holdings_summary(
        holdings,
        hist_prices,
        current_prices=reconciled_map,
        daily_changes={"AAPL": 0.025, "MSFT": 0.015},
    )
    aapl = summary[summary["ticker"] == "AAPL"].iloc[0]
    assert aapl["current_price"] == pytest.approx(205.0)
    assert aapl["market_value"] == pytest.approx(2050.0)
    assert aapl["unrealized_pnl"] == pytest.approx(550.0)
    assert aapl["daily_change_pct"] == pytest.approx(0.025)

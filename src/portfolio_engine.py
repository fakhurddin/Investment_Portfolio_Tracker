"""Pure financial and risk calculation engine for the Investment Portfolio Tracker.

All functions operate strictly on pandas DataFrames/Series and Python primitives
so they remain UI-agnostic and thoroughly unit-testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd

TRADING_DAYS_PER_YEAR: int = 252


@dataclass(frozen=True)
class PortfolioMetrics:
    """Aggregated performance and risk metrics for a portfolio slice."""

    total_value: float
    total_cost: float
    total_pnl: float
    total_pnl_pct: float
    period_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    beta: float
    var_95: float
    trading_days: int


@dataclass(frozen=True)
class ConcentrationMetrics:
    """Portfolio concentration diagnostics."""

    top_ticker: str
    top_weight: float
    top3_weight: float
    hhi: float
    effective_holdings: float
    is_single_concentrated: bool
    is_top3_concentrated: bool


@dataclass(frozen=True)
class ReconciledPrice:
    """Multi-source price verification and consensus result for a single ticker."""

    ticker: str
    reconciled_price: float
    source_prices: dict[str, float]
    sources_used: int
    spread_pct: float
    status: str
    primary_source: str


def reconcile_ticker_prices(
    ticker: str,
    source_quotes: dict[str, float | None],
    fallback_price: float | None = None,
    divergence_threshold: float = 0.01,
    outlier_threshold: float = 0.02,
) -> ReconciledPrice:
    """Reconcile quotes from multiple providers into one verified price.

    Rules:
    - Filters strictly positive, finite prices.
    - 3+ sources: uses median to detect outliers (>2% away from median); averages
      the agreeing inlier cluster when >=2 sources agree, rejecting bad ticks.
    - 2 sources: averages when within 1%; otherwise flags divergence and prefers
      the first valid source in provider priority order.
    - 1 source: uses that quote and marks Single Source.
    - 0 sources: uses `fallback_price` (historical close) if available.
    """
    valid: dict[str, float] = {}
    for src, raw_val in source_quotes.items():
        if raw_val is None:
            continue
        try:
            val = float(raw_val)
        except (TypeError, ValueError):
            continue
        if np.isfinite(val) and val > 0.0:
            valid[str(src)] = val

    if not valid:
        if fallback_price is not None and np.isfinite(fallback_price) and fallback_price > 0.0:
            fb = float(fallback_price)
            return ReconciledPrice(
                ticker=ticker,
                reconciled_price=fb,
                source_prices={"Historical Close": fb},
                sources_used=1,
                spread_pct=0.0,
                status="History Fallback",
                primary_source="Historical Close",
            )
        return ReconciledPrice(
            ticker=ticker,
            reconciled_price=0.0,
            source_prices={},
            sources_used=0,
            spread_pct=0.0,
            status="Unavailable",
            primary_source="None",
        )

    vals = list(valid.values())
    names = list(valid.keys())

    if len(vals) == 1:
        return ReconciledPrice(
            ticker=ticker,
            reconciled_price=vals[0],
            source_prices=valid,
            sources_used=1,
            spread_pct=0.0,
            status="Single Source",
            primary_source=names[0],
        )

    if len(vals) == 2:
        mean_val = float(np.mean(vals))
        spread = abs(vals[0] - vals[1]) / mean_val
        if spread <= divergence_threshold:
            return ReconciledPrice(
                ticker=ticker,
                reconciled_price=mean_val,
                source_prices=valid,
                sources_used=2,
                spread_pct=float(spread),
                status="Verified (2/2 Agree)",
                primary_source="Consensus",
            )
        return ReconciledPrice(
            ticker=ticker,
            reconciled_price=vals[0],
            source_prices=valid,
            sources_used=2,
            spread_pct=float(spread),
            status="Divergence (>1%)",
            primary_source=names[0],
        )

    median_val = float(np.median(vals))
    spread = (max(vals) - min(vals)) / median_val
    inliers = [v for v in vals if abs(v - median_val) / median_val <= outlier_threshold]

    if len(inliers) >= 2:
        reconciled = float(np.mean(inliers))
        if len(inliers) < len(vals):
            status = f"Outlier Excluded ({len(inliers)}/{len(vals)} Agree)"
        elif spread <= divergence_threshold:
            status = f"Verified ({len(vals)}/{len(vals)} Agree)"
        else:
            status = "Divergence (>1%)"
        primary = "Consensus"
    else:
        reconciled = median_val
        status = "Divergence (>1%)"
        primary = "Median"

    return ReconciledPrice(
        ticker=ticker,
        reconciled_price=reconciled,
        source_prices=valid,
        sources_used=len(vals),
        spread_pct=float(spread),
        status=status,
        primary_source=primary,
    )


def reconcile_portfolio_prices(
    tickers: Iterable[str],
    quotes_by_source: dict[str, dict[str, float | None]],
    fallback_prices: dict[str, float] | None = None,
) -> tuple[dict[str, float], pd.DataFrame]:
    """Reconcile multi-source quotes across all portfolio tickers.

    Returns (reconciled_price_map, verification_dataframe).
    """
    source_names = list(quotes_by_source.keys())
    reconciled_map: dict[str, float] = {}
    rows: list[dict[str, object]] = []

    for raw_t in dict.fromkeys(tickers):
        ticker = str(raw_t).strip().upper()
        per_source = {src: quotes_by_source[src].get(ticker) for src in source_names}
        fb = fallback_prices.get(ticker) if fallback_prices else None
        result = reconcile_ticker_prices(ticker, per_source, fallback_price=fb)
        if result.reconciled_price > 0:
            reconciled_map[ticker] = result.reconciled_price

        row: dict[str, object] = {
            "ticker": ticker,
            "reconciled_price": result.reconciled_price,
            "sources_used": result.sources_used,
            "spread_pct": result.spread_pct,
            "status": result.status,
        }
        for src in source_names:
            row[src] = result.source_prices.get(src)
        rows.append(row)

    return reconciled_map, pd.DataFrame(rows)


def _clean_returns(returns: pd.Series) -> pd.Series:
    """Return a float Series free of NaNs and infinities."""
    if returns is None or len(returns) == 0:
        return pd.Series(dtype=float)
    cleaned = pd.to_numeric(returns, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    return cleaned.astype(float)


def align_price_history(
    price_history: pd.DataFrame,
    tickers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Align trading dates across selected tickers cleanly.

    Forward-fills isolated missing days (e.g., mixed exchange holidays) and drops
    leading rows where any selected asset lacks price history so buy-and-hold
    market value calculations have no artificial inception jumps.
    """
    if price_history is None or price_history.empty:
        return pd.DataFrame()

    cols = list(dict.fromkeys(tickers)) if tickers is not None else list(price_history.columns)
    available = [c for c in cols if c in price_history.columns]
    if not available:
        return pd.DataFrame()

    aligned = price_history[available].copy()
    aligned = aligned.sort_index()
    aligned = aligned.apply(pd.to_numeric, errors="coerce")
    aligned = aligned.ffill().dropna(how="any")
    return aligned


def aggregate_holdings(holdings_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate duplicate tickers cleanly while preserving metadata.

    If a ticker appears multiple times, shares are summed and avg_buy_price is
    computed as the share-weighted average cost basis.
    """
    if holdings_df is None or holdings_df.empty:
        return pd.DataFrame(columns=["ticker", "shares", "avg_buy_price", "asset_class", "sector"])

    df = holdings_df.copy()
    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    df["shares"] = pd.to_numeric(df["shares"], errors="coerce").fillna(0.0)
    df["avg_buy_price"] = pd.to_numeric(df["avg_buy_price"], errors="coerce").fillna(0.0)
    df = df[df["shares"] > 0].copy()

    if df.empty:
        return pd.DataFrame(columns=["ticker", "shares", "avg_buy_price", "asset_class", "sector"])

    df["_cost"] = df["shares"] * df["avg_buy_price"]
    grouped = (
        df.groupby("ticker", as_index=False, sort=False)
        .agg(
            shares=("shares", "sum"),
            _cost=("_cost", "sum"),
            asset_class=("asset_class", "first"),
            sector=("sector", "first"),
        )
    )
    grouped["avg_buy_price"] = grouped["_cost"] / grouped["shares"]
    return grouped[["ticker", "shares", "avg_buy_price", "asset_class", "sector"]]


def compute_holdings_summary(
    holdings_df: pd.DataFrame,
    price_history: pd.DataFrame,
    current_prices: dict[str, float] | None = None,
    daily_changes: dict[str, float] | None = None,
) -> pd.DataFrame:
    """Compute current valuation, weights, unrealized P&L, and daily change per holding.

    When `current_prices` is supplied (e.g., reconciled multi-source quotes), it
    overrides the latest historical close for valuation and unrealized P&L.
    """
    agg = aggregate_holdings(holdings_df)
    columns = [
        "ticker",
        "asset_class",
        "sector",
        "shares",
        "avg_buy_price",
        "current_price",
        "cost_basis",
        "market_value",
        "weight",
        "unrealized_pnl",
        "unrealized_pnl_pct",
        "daily_change_pct",
    ]
    if agg.empty:
        return pd.DataFrame(columns=columns)

    has_history = price_history is not None and not price_history.empty
    prices = price_history.sort_index() if has_history else pd.DataFrame()
    rows = []
    for _, row in agg.iterrows():
        ticker = row["ticker"]
        series = (
            pd.to_numeric(prices[ticker], errors="coerce").dropna()
            if (has_history and ticker in prices.columns)
            else pd.Series(dtype=float)
        )

        override_px = current_prices.get(ticker) if current_prices else None
        if override_px is not None and np.isfinite(override_px) and override_px > 0:
            current_price = float(override_px)
        elif not series.empty:
            current_price = float(series.iloc[-1])
        else:
            continue

        if daily_changes and ticker in daily_changes and daily_changes[ticker] is not None:
            daily_change_pct = float(daily_changes[ticker])
        elif len(series) >= 2:
            hist_last = float(series.iloc[-1])
            hist_prev = float(series.iloc[-2])
            # If live quote tracks today's bar vs yesterday's close, measure against prior close cleanly
            if hist_last > 0 and abs(current_price - hist_last) / hist_last < 0.005:
                ref_prev = hist_prev
            else:
                ref_prev = hist_last
            daily_change_pct = (current_price / ref_prev - 1.0) if ref_prev > 0 else 0.0
        else:
            daily_change_pct = 0.0

        shares = float(row["shares"])
        avg_buy = float(row["avg_buy_price"])
        cost_basis = shares * avg_buy
        market_value = shares * current_price
        unrealized_pnl = market_value - cost_basis
        unrealized_pnl_pct = (unrealized_pnl / cost_basis) if cost_basis > 0 else 0.0

        rows.append(
            {
                "ticker": ticker,
                "asset_class": str(row["asset_class"]),
                "sector": str(row["sector"]),
                "shares": shares,
                "avg_buy_price": avg_buy,
                "current_price": current_price,
                "cost_basis": cost_basis,
                "market_value": market_value,
                "weight": 0.0,
                "unrealized_pnl": unrealized_pnl,
                "unrealized_pnl_pct": unrealized_pnl_pct,
                "daily_change_pct": daily_change_pct,
            }
        )

    if not rows:
        return pd.DataFrame(columns=columns)

    summary = pd.DataFrame(rows)
    total_mv = float(summary["market_value"].sum())
    if total_mv > 0:
        summary["weight"] = summary["market_value"] / total_mv
    summary = summary.sort_values("market_value", ascending=False).reset_index(drop=True)
    return summary[columns]


def compute_portfolio_value_series(
    holdings_df: pd.DataFrame,
    price_history: pd.DataFrame,
) -> pd.Series:
    """Compute historical buy-and-hold market value series V_t = sum(shares_i * P_{i,t})."""
    agg = aggregate_holdings(holdings_df)
    if agg.empty or price_history is None or price_history.empty:
        return pd.Series(dtype=float)

    valid_tickers = [t for t in agg["ticker"] if t in price_history.columns]
    if not valid_tickers:
        return pd.Series(dtype=float)

    aligned = align_price_history(price_history, valid_tickers)
    if aligned.empty:
        return pd.Series(dtype=float)

    shares_map = agg.set_index("ticker")["shares"].reindex(aligned.columns).fillna(0.0)
    portfolio_value = aligned.mul(shares_map, axis=1).sum(axis=1)
    portfolio_value.name = "portfolio_value"
    return portfolio_value


def compute_portfolio_returns(
    holdings_df: pd.DataFrame,
    price_history: pd.DataFrame,
) -> pd.Series:
    """Compute daily simple returns from the share-weighted portfolio value series."""
    values = compute_portfolio_value_series(holdings_df, price_history)
    if len(values) < 2:
        return pd.Series(dtype=float)

    returns = values.pct_change().replace([np.inf, -np.inf], np.nan).dropna()
    returns.name = "portfolio_return"
    return returns


def compute_asset_returns(
    price_history: pd.DataFrame,
    tickers: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Compute aligned daily simple returns for each asset."""
    aligned = align_price_history(price_history, tickers)
    if len(aligned) < 2:
        return pd.DataFrame(columns=aligned.columns if not aligned.empty else [])
    return aligned.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")


def compute_cumulative_returns(returns: pd.Series) -> pd.Series:
    """Compute cumulative percentage return series (decimal: 0.15 = +15%)."""
    clean = _clean_returns(returns)
    if clean.empty:
        return pd.Series(dtype=float)
    return (1.0 + clean).cumprod() - 1.0


def compute_wealth_index(returns: pd.Series, base: float = 100.0) -> pd.Series:
    """Compute normalized wealth index starting from `base` (e.g., 100)."""
    clean = _clean_returns(returns)
    if clean.empty:
        return pd.Series(dtype=float)
    return base * (1.0 + clean).cumprod()


def compute_total_return(returns: pd.Series) -> float:
    """Compute compounded total return over the full return series."""
    clean = _clean_returns(returns)
    if clean.empty:
        return 0.0
    return float((1.0 + clean).prod() - 1.0)


def compute_cagr(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized compound growth rate (CAGR) using trading-day convention."""
    clean = _clean_returns(returns)
    n_periods = len(clean)
    if n_periods == 0 or trading_days_per_year <= 0:
        return 0.0

    growth_factor = float((1.0 + clean).prod())
    if growth_factor <= 0.0:
        return -1.0
    return float(growth_factor ** (trading_days_per_year / n_periods) - 1.0)


def compute_annualized_volatility(
    returns: pd.Series,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized sample volatility (ddof=1)."""
    clean = _clean_returns(returns)
    if len(clean) < 2 or trading_days_per_year <= 0:
        return 0.0
    vol = float(clean.std(ddof=1))
    if np.isnan(vol) or vol <= 1e-12:
        return 0.0
    return float(vol * np.sqrt(trading_days_per_year))


def _daily_rf(risk_free_rate: float, trading_days_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Convert annual risk-free rate to geometrically consistent daily rate."""
    if risk_free_rate <= -1.0 or trading_days_per_year <= 0:
        return 0.0
    return float((1.0 + risk_free_rate) ** (1.0 / trading_days_per_year) - 1.0)


def compute_sharpe_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.04,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized Sharpe ratio: sqrt(252) * mean(excess) / std(excess)."""
    clean = _clean_returns(returns)
    if len(clean) < 2 or trading_days_per_year <= 0:
        return 0.0

    excess = clean - _daily_rf(risk_free_rate, trading_days_per_year)
    std_excess = float(excess.std(ddof=1))
    if np.isnan(std_excess) or std_excess <= 1e-12:
        return 0.0
    return float(np.sqrt(trading_days_per_year) * excess.mean() / std_excess)


def compute_sortino_ratio(
    returns: pd.Series,
    risk_free_rate: float = 0.04,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> float:
    """Compute annualized Sortino ratio using full-sample downside deviation.

    Downside deviation clips positive excess returns to 0 across all N observations:
    sigma_down = sqrt(mean(min(0, r_t - r_f_daily)^2)) * sqrt(252).
    Returns 0.0 when downside deviation is effectively zero.
    """
    clean = _clean_returns(returns)
    if len(clean) < 2 or trading_days_per_year <= 0:
        return 0.0

    excess = clean - _daily_rf(risk_free_rate, trading_days_per_year)
    downside = np.minimum(0.0, excess.to_numpy(dtype=float))
    downside_dev_daily = float(np.sqrt(np.mean(downside ** 2)))
    if downside_dev_daily <= 1e-12:
        return 0.0

    ann_excess = float(excess.mean()) * trading_days_per_year
    ann_downside_dev = downside_dev_daily * np.sqrt(trading_days_per_year)
    return float(ann_excess / ann_downside_dev)


def compute_drawdown_series(returns: pd.Series) -> pd.Series:
    """Compute underwater drawdown series (<= 0.0), anchored at initial wealth 1.0."""
    clean = _clean_returns(returns)
    if clean.empty:
        return pd.Series(dtype=float)

    wealth = (1.0 + clean).cumprod()
    running_peak = wealth.cummax().clip(lower=1.0)
    drawdown = wealth / running_peak - 1.0
    drawdown.name = "drawdown"
    return drawdown


def compute_max_drawdown(returns: pd.Series) -> float:
    """Compute peak-to-trough maximum drawdown (negative decimal, e.g. -0.25)."""
    dd = compute_drawdown_series(returns)
    if dd.empty:
        return 0.0
    return float(dd.min())


def compute_beta(
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
) -> float:
    """Compute portfolio Beta relative to benchmark: Cov(r_p, r_b) / Var(r_b)."""
    p = _clean_returns(portfolio_returns)
    b = _clean_returns(benchmark_returns)
    if len(p) < 2 or len(b) < 2:
        return 0.0

    aligned = pd.concat([p.rename("p"), b.rename("b")], axis=1).dropna()
    if len(aligned) < 2:
        return 0.0

    bench_var = float(aligned["b"].var(ddof=1))
    if np.isnan(bench_var) or bench_var <= 1e-12:
        return 0.0

    cov = float(aligned["p"].cov(aligned["b"]))
    return float(cov / bench_var)


def compute_historical_var(
    returns: pd.Series,
    confidence_level: float = 0.95,
) -> float:
    """Compute daily Historical Value at Risk at `confidence_level` (e.g. 0.95 -> 5th pct).

    Returns a negative decimal representing the tail return threshold (e.g., -0.021 = -2.1%).
    """
    clean = _clean_returns(returns)
    if clean.empty:
        return 0.0
    alpha = max(0.0, min(100.0, (1.0 - confidence_level) * 100.0))
    return float(np.percentile(clean.to_numpy(dtype=float), alpha))


def compute_rolling_volatility(
    returns: pd.Series,
    window: int = 30,
    trading_days_per_year: int = TRADING_DAYS_PER_YEAR,
) -> pd.Series:
    """Compute rolling annualized volatility over `window` trading days."""
    clean = _clean_returns(returns)
    if len(clean) < window or window < 2:
        return pd.Series(dtype=float)
    rolling = clean.rolling(window=window).std(ddof=1) * np.sqrt(trading_days_per_year)
    rolling.name = "rolling_volatility"
    return rolling.dropna()


def compute_monthly_returns(returns: pd.Series) -> pd.Series:
    """Compound daily returns into monthly total returns."""
    clean = _clean_returns(returns)
    if clean.empty or not isinstance(clean.index, pd.DatetimeIndex):
        return pd.Series(dtype=float)
    monthly = (1.0 + clean).resample("ME").prod() - 1.0
    monthly.name = "monthly_return"
    return monthly


def compute_correlation_matrix(asset_returns: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise Pearson correlation matrix across asset return columns."""
    if asset_returns is None or asset_returns.empty:
        return pd.DataFrame()
    numeric = asset_returns.apply(pd.to_numeric, errors="coerce").dropna(how="all")
    if numeric.empty:
        return pd.DataFrame()
    return numeric.corr()


def find_extreme_correlation_pairs(
    corr_matrix: pd.DataFrame,
) -> tuple[tuple[str, str, float] | None, tuple[str, str, float] | None]:
    """Return ((t1, t2, max_corr), (t1, t2, min_corr)) for distinct asset pairs."""
    if corr_matrix is None or corr_matrix.shape[0] < 2:
        return None, None

    tickers = list(corr_matrix.columns)
    pairs: list[tuple[str, str, float]] = []
    for i in range(len(tickers)):
        for j in range(i + 1, len(tickers)):
            val = corr_matrix.iloc[i, j]
            if pd.notna(val):
                pairs.append((str(tickers[i]), str(tickers[j]), float(val)))

    if not pairs:
        return None, None

    highest = max(pairs, key=lambda x: x[2])
    lowest = min(pairs, key=lambda x: x[2])
    return highest, lowest


def compute_asset_risk_return(
    holdings_summary: pd.DataFrame,
    price_history: pd.DataFrame,
    risk_free_rate: float = 0.04,
) -> pd.DataFrame:
    """Compute per-asset annualized return, volatility, Sharpe, and portfolio weight."""
    cols = ["ticker", "asset_class", "sector", "weight", "cagr", "volatility", "sharpe"]
    if holdings_summary is None or holdings_summary.empty or price_history is None or price_history.empty:
        return pd.DataFrame(columns=cols)

    asset_returns = compute_asset_returns(price_history, holdings_summary["ticker"].tolist())
    rows = []
    for _, row in holdings_summary.iterrows():
        ticker = row["ticker"]
        if ticker not in asset_returns.columns:
            continue
        r = asset_returns[ticker].dropna()
        if len(r) < 2:
            continue
        rows.append(
            {
                "ticker": ticker,
                "asset_class": row["asset_class"],
                "sector": row["sector"],
                "weight": float(row["weight"]),
                "cagr": compute_cagr(r),
                "volatility": compute_annualized_volatility(r),
                "sharpe": compute_sharpe_ratio(r, risk_free_rate=risk_free_rate),
            }
        )
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols]


def compute_concentration_metrics(
    holdings_summary: pd.DataFrame,
    single_threshold: float = 0.25,
    top3_threshold: float = 0.60,
) -> ConcentrationMetrics:
    """Evaluate single-holding and top-3 concentration plus HHI diversification."""
    if holdings_summary is None or holdings_summary.empty:
        return ConcentrationMetrics(
            top_ticker="N/A",
            top_weight=0.0,
            top3_weight=0.0,
            hhi=0.0,
            effective_holdings=0.0,
            is_single_concentrated=False,
            is_top3_concentrated=False,
        )

    ordered = holdings_summary.sort_values("weight", ascending=False).reset_index(drop=True)
    weights = ordered["weight"].astype(float).clip(lower=0.0)
    top_ticker = str(ordered.iloc[0]["ticker"])
    top_weight = float(weights.iloc[0])
    top3_weight = float(weights.iloc[:3].sum())
    hhi = float((weights ** 2).sum())
    effective_holdings = (1.0 / hhi) if hhi > 1e-12 else 0.0

    return ConcentrationMetrics(
        top_ticker=top_ticker,
        top_weight=top_weight,
        top3_weight=top3_weight,
        hhi=hhi,
        effective_holdings=effective_holdings,
        is_single_concentrated=top_weight > single_threshold,
        is_top3_concentrated=top3_weight > top3_threshold,
    )


def compute_rebalancing_plan(
    holdings_summary: pd.DataFrame,
    target_weights: dict[str, float],
) -> pd.DataFrame:
    """Compute dollar and share trades required to move from current to target weights."""
    cols = [
        "ticker",
        "current_price",
        "current_value",
        "current_weight",
        "target_weight",
        "target_value",
        "dollar_diff",
        "share_diff",
        "action",
    ]
    if holdings_summary is None or holdings_summary.empty:
        return pd.DataFrame(columns=cols)

    total_value = float(holdings_summary["market_value"].sum())
    if total_value <= 0:
        return pd.DataFrame(columns=cols)

    raw_targets = np.array(
        [max(0.0, float(target_weights.get(t, 0.0))) for t in holdings_summary["ticker"]],
        dtype=float,
    )
    target_sum = float(raw_targets.sum())
    norm_targets = (raw_targets / target_sum) if target_sum > 0 else np.zeros_like(raw_targets)

    rows = []
    for idx, (_, row) in enumerate(holdings_summary.iterrows()):
        curr_val = float(row["market_value"])
        curr_px = float(row["current_price"])
        curr_wt = float(row["weight"])
        tgt_wt = float(norm_targets[idx])
        tgt_val = total_value * tgt_wt
        dollar_diff = tgt_val - curr_val
        share_diff = (dollar_diff / curr_px) if curr_px > 0 else 0.0

        if abs(dollar_diff) < 1.0:
            action = "HOLD"
        elif dollar_diff > 0:
            action = "BUY"
        else:
            action = "SELL"

        rows.append(
            {
                "ticker": row["ticker"],
                "current_price": curr_px,
                "current_value": curr_val,
                "current_weight": curr_wt,
                "target_weight": tgt_wt,
                "target_value": tgt_val,
                "dollar_diff": dollar_diff,
                "share_diff": share_diff,
                "action": action,
            }
        )

    return pd.DataFrame(rows)[cols]


def compute_portfolio_metrics(
    holdings_summary: pd.DataFrame,
    portfolio_returns: pd.Series,
    benchmark_returns: pd.Series,
    risk_free_rate: float = 0.04,
) -> PortfolioMetrics:
    """Compute full PortfolioMetrics snapshot for KPI cards and risk panel."""
    if holdings_summary is not None and not holdings_summary.empty:
        total_value = float(holdings_summary["market_value"].sum())
        total_cost = float(holdings_summary["cost_basis"].sum())
    else:
        total_value = 0.0
        total_cost = 0.0

    total_pnl = total_value - total_cost
    total_pnl_pct = (total_pnl / total_cost) if total_cost > 0 else 0.0
    clean_p = _clean_returns(portfolio_returns)

    return PortfolioMetrics(
        total_value=total_value,
        total_cost=total_cost,
        total_pnl=total_pnl,
        total_pnl_pct=total_pnl_pct,
        period_return=compute_total_return(clean_p),
        cagr=compute_cagr(clean_p),
        annualized_volatility=compute_annualized_volatility(clean_p),
        sharpe_ratio=compute_sharpe_ratio(clean_p, risk_free_rate=risk_free_rate),
        sortino_ratio=compute_sortino_ratio(clean_p, risk_free_rate=risk_free_rate),
        max_drawdown=compute_max_drawdown(clean_p),
        beta=compute_beta(clean_p, benchmark_returns),
        var_95=compute_historical_var(clean_p, confidence_level=0.95),
        trading_days=len(clean_p),
    )


def generate_portfolio_insights(
    holdings_summary: pd.DataFrame,
    portfolio_metrics: PortfolioMetrics,
    benchmark_returns: pd.Series,
    benchmark_label: str,
    corr_matrix: pd.DataFrame,
    concentration: ConcentrationMetrics,
    risk_free_rate: float = 0.04,
) -> list[str]:
    """Generate 3-4 deterministic, data-backed plain-English portfolio insights."""
    insights: list[str] = []

    if holdings_summary is not None and not holdings_summary.empty:
        best = holdings_summary.loc[holdings_summary["unrealized_pnl_pct"].idxmax()]
        worst = holdings_summary.loc[holdings_summary["unrealized_pnl_pct"].idxmin()]
        if len(holdings_summary) == 1:
            insights.append(
                f"**Single-Position Return:** **{best['ticker']}** drives 100% of this slice "
                f"with an unrealized return of **{best['unrealized_pnl_pct']:+.1%}** "
                f"(${best['unrealized_pnl']:+,.0f})."
            )
        else:
            insights.append(
                f"**Top & Bottom Contributors:** **{best['ticker']}** leads unrealized performance "
                f"at **{best['unrealized_pnl_pct']:+.1%}** (${best['unrealized_pnl']:+,.0f}), "
                f"while **{worst['ticker']}** lags at **{worst['unrealized_pnl_pct']:+.1%}** "
                f"(${worst['unrealized_pnl']:+,.0f})."
            )

    clean_bench = _clean_returns(benchmark_returns)
    if not clean_bench.empty and portfolio_metrics.trading_days >= 2:
        bench_sharpe = compute_sharpe_ratio(clean_bench, risk_free_rate=risk_free_rate)
        bench_ret = compute_total_return(clean_bench)
        ret_diff = portfolio_metrics.period_return - bench_ret
        sharpe_diff = portfolio_metrics.sharpe_ratio - bench_sharpe
        risk_verdict = "outperformed" if sharpe_diff >= 0 else "trailed"
        ret_verdict = "ahead of" if ret_diff >= 0 else "behind"
        insights.append(
            f"**Benchmark Comparison ({benchmark_label}):** The portfolio returned "
            f"**{portfolio_metrics.period_return:+.1%}** ({ret_diff:+.1%} {ret_verdict} benchmark) "
            f"and **{risk_verdict}** on a risk-adjusted basis with a Sharpe ratio of "
            f"**{portfolio_metrics.sharpe_ratio:.2f}** vs. **{bench_sharpe:.2f}** "
            f"(Beta: **{portfolio_metrics.beta:.2f}**)."
        )

    highest_pair, lowest_pair = find_extreme_correlation_pairs(corr_matrix)
    if highest_pair is not None:
        t1, t2, hi = highest_pair
        msg = (
            f"**Correlation & Diversification:** **{t1}** and **{t2}** show the strongest "
            f"co-movement (**{hi:.2f}** correlation)"
        )
        if lowest_pair is not None and (lowest_pair[0], lowest_pair[1]) != (t1, t2):
            lt1, lt2, lo = lowest_pair
            msg += f", whereas **{lt1}** and **{lt2}** provide the best pair diversification (**{lo:.2f}**)."
        else:
            msg += "."
        insights.append(msg)

    if holdings_summary is not None and not holdings_summary.empty:
        if concentration.is_single_concentrated or concentration.is_top3_concentrated:
            insights.append(
                f"**Concentration Warning:** Top holding **{concentration.top_ticker}** accounts for "
                f"**{concentration.top_weight:.1%}** and the top 3 holdings represent "
                f"**{concentration.top3_weight:.1%}** of total value (effective bets: "
                f"**{concentration.effective_holdings:.1f}**). Consider trimming concentrated weights."
            )
        else:
            insights.append(
                f"**Balanced Diversification:** No single holding exceeds 25% "
                f"(largest is **{concentration.top_ticker}** at **{concentration.top_weight:.1%}**), "
                f"top-3 weight is **{concentration.top3_weight:.1%}**, and effective holdings count is "
                f"**{concentration.effective_holdings:.1f}**."
            )

    return insights

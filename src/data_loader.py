"""Data loading, CSV validation, and cached market data retrieval via yfinance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import streamlit as st
import yfinance as yf

from src.portfolio_engine import reconcile_portfolio_prices
from src.price_providers import (
    fetch_coingecko_history,
    fetch_nasdaq_history,
    fetch_yahoo_v8_history,
    gather_multi_source_quotes,
)


@dataclass(frozen=True)
class MarketDataBundle:
    """Complete historical and multi-source reconciled current price bundle."""

    prices_df: pd.DataFrame
    reconciled_prices: dict[str, float]
    daily_changes: dict[str, float | None]
    verification_df: pd.DataFrame
    history_sources: dict[str, str]
    invalid_tickers: list[str]

REQUIRED_COLUMNS: tuple[str, ...] = (
    "ticker",
    "shares",
    "avg_buy_price",
    "asset_class",
    "sector",
)

BENCHMARK_OPTIONS: dict[str, str] = {
    "S&P 500 (^GSPC)": "^GSPC",
    "NASDAQ Composite (^IXIC)": "^IXIC",
    "Dow Jones (^DJI)": "^DJI",
    "Custom Ticker": "CUSTOM",
}

TIMEFRAME_DAYS: dict[str, int | None] = {
    "1M": 30,
    "3M": 90,
    "6M": 180,
    "1Y": 365,
    "3Y": 365 * 3,
    "5Y": 365 * 5,
    "Custom": None,
}

SAMPLE_DATA_PATH: Path = Path(__file__).resolve().parent.parent / "data" / "sample_portfolios.csv"


def load_sample_portfolios() -> dict[str, pd.DataFrame]:
    """Load preconfigured sample portfolios from data/sample_portfolios.csv."""
    if not SAMPLE_DATA_PATH.exists():
        return {}

    df = pd.read_csv(SAMPLE_DATA_PATH)
    df.columns = [c.strip().lower() for c in df.columns]

    if "portfolio_name" not in df.columns:
        return {"Sample Portfolio": df[list(REQUIRED_COLUMNS)].copy()}

    portfolios: dict[str, pd.DataFrame] = {}
    for name, group in df.groupby("portfolio_name", sort=False):
        portfolios[str(name)] = group[list(REQUIRED_COLUMNS)].reset_index(drop=True)
    return portfolios


def get_csv_template_bytes() -> bytes:
    """Return a clean sample CSV template for custom user uploads."""
    template_df = pd.DataFrame(
        [
            {"ticker": "AAPL", "shares": 25, "avg_buy_price": 170.00, "asset_class": "Equity", "sector": "Technology"},
            {"ticker": "MSFT", "shares": 15, "avg_buy_price": 350.00, "asset_class": "Equity", "sector": "Technology"},
            {"ticker": "VTI", "shares": 30, "avg_buy_price": 240.00, "asset_class": "ETF", "sector": "Broad Market"},
            {"ticker": "BND", "shares": 40, "avg_buy_price": 72.50, "asset_class": "Fixed Income", "sector": "Bonds"},
        ]
    )
    return template_df.to_csv(index=False).encode("utf-8")


def validate_holdings_dataframe(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Validate and normalize a holdings DataFrame against schema and numeric constraints."""
    errors: list[str] = []
    if raw_df is None or raw_df.empty:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), ["Holdings table is empty."]

    df = raw_df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), [
            f"Missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(REQUIRED_COLUMNS)}."
        ]

    df = df[list(REQUIRED_COLUMNS)].copy()
    df = df.dropna(how="all").reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), ["CSV contains no valid holding rows."]

    df["ticker"] = df["ticker"].fillna("").astype(str).str.strip().str.upper()
    blank_tickers = df[df["ticker"] == ""]
    if not blank_tickers.empty:
        errors.append(f"Found {len(blank_tickers)} row(s) with an empty ticker symbol.")

    df["shares"] = pd.to_numeric(df["shares"], errors="coerce")
    bad_shares = df[df["shares"].isna() | (df["shares"] <= 0)]
    if not bad_shares.empty:
        errors.append("All rows must have numeric `shares` strictly greater than 0.")

    df["avg_buy_price"] = pd.to_numeric(df["avg_buy_price"], errors="coerce")
    bad_prices = df[df["avg_buy_price"].isna() | (df["avg_buy_price"] < 0)]
    if not bad_prices.empty:
        errors.append("All rows must have numeric `avg_buy_price` >= 0.")

    df["asset_class"] = (
        df["asset_class"].fillna("Unclassified").astype(str).str.strip().replace("", "Unclassified")
    )
    df["sector"] = (
        df["sector"].fillna("Unclassified").astype(str).str.strip().replace("", "Unclassified")
    )

    if errors:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), errors

    return df.reset_index(drop=True), []


def parse_uploaded_csv(uploaded_file) -> tuple[pd.DataFrame, list[str]]:
    """Read and validate a user-uploaded CSV file."""
    try:
        raw_df = pd.read_csv(uploaded_file)
    except Exception as exc:
        return pd.DataFrame(columns=list(REQUIRED_COLUMNS)), [f"Could not parse CSV file: {exc}"]

    return validate_holdings_dataframe(raw_df)


def resolve_date_range(
    timeframe: str,
    custom_start: date | None = None,
    custom_end: date | None = None,
) -> tuple[date, date]:
    """Convert timeframe preset or custom bounds into (start_date, end_date)."""
    today = date.today()
    if timeframe == "Custom":
        start = custom_start or (today - timedelta(days=365))
        end = custom_end or today
        if start >= end:
            start = end - timedelta(days=30)
        return start, end

    days = TIMEFRAME_DAYS.get(timeframe, 365) or 365
    return today - timedelta(days=days), today


def _extract_close_prices(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Normalize yfinance output (single-ticker or multi-ticker) into a clean Close DataFrame."""
    if raw is None or raw.empty:
        return pd.DataFrame()

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)
        if "Close" in level_0:
            prices = raw["Close"].copy()
        elif "Close" in level_1:
            prices = raw.xs("Close", level=1, axis=1).copy()
        elif "Adj Close" in level_0:
            prices = raw["Adj Close"].copy()
        else:
            return pd.DataFrame()
    else:
        col = "Close" if "Close" in raw.columns else ("Adj Close" if "Adj Close" in raw.columns else None)
        if col is None:
            return pd.DataFrame()
        ticker_name = tickers[0] if len(tickers) == 1 else str(col)
        prices = raw[[col]].rename(columns={col: ticker_name}).copy()

    if isinstance(prices, pd.Series):
        ticker_name = tickers[0] if tickers else "TICKER"
        prices = prices.to_frame(name=ticker_name)

    prices.columns = [str(c).strip().upper() for c in prices.columns]
    if isinstance(prices.index, pd.DatetimeIndex) and prices.index.tz is not None:
        prices.index = prices.index.tz_localize(None)
    prices = prices.sort_index()
    prices = prices.dropna(how="all")
    return prices


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history_with_sources(
    tickers: tuple[str, ...],
    start_date: date,
    end_date: date,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    """Fetch historical adjusted prices from yfinance with multi-source failover.

    Failover chain per ticker:
    1. Yahoo Finance (`yfinance`, auto_adjust=True, threads=False)
    2. Yahoo Chart v8 HTTP API
    3. Nasdaq Official Historical API (US stocks & ETFs)
    4. CoinGecko Historical API (major crypto pairs)

    Returns (prices_df, history_source_map, invalid_tickers).
    """
    unique_tickers = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    if not unique_tickers:
        return pd.DataFrame(), {}, []

    # yfinance treats `end` as exclusive; add 1 day so the end_date bar is included.
    yf_end = end_date + timedelta(days=1)

    try:
        raw = yf.download(
            tickers=unique_tickers,
            start=start_date.isoformat(),
            end=yf_end.isoformat(),
            auto_adjust=True,
            progress=False,
            threads=False,
        )
    except Exception:
        raw = pd.DataFrame()

    prices = _extract_close_prices(raw, unique_tickers)
    history_sources: dict[str, str] = {}
    valid_cols: list[str] = []

    if not prices.empty:
        for col in unique_tickers:
            if col in prices.columns and not prices[col].dropna().empty:
                valid_cols.append(col)
                history_sources[col] = "Yahoo Finance"

    missing_tickers = [t for t in unique_tickers if t not in valid_cols]

    # Failover chain for any ticker missed by yfinance
    for ticker in missing_tickers:
        fallback_series = pd.Series(dtype=float)
        source_label = ""

        # 1) Retry yfinance individually, then Yahoo v8 direct API
        try:
            single_raw = yf.download(
                tickers=[ticker],
                start=start_date.isoformat(),
                end=yf_end.isoformat(),
                auto_adjust=True,
                progress=False,
                threads=False,
            )
            single_prices = _extract_close_prices(single_raw, [ticker])
            if not single_prices.empty and ticker in single_prices.columns and not single_prices[ticker].dropna().empty:
                fallback_series = single_prices[ticker].dropna()
                source_label = "Yahoo Finance"
        except Exception:
            pass

        if fallback_series.empty:
            fallback_series = fetch_yahoo_v8_history(ticker, start_date, end_date)
            if not fallback_series.empty:
                source_label = "Yahoo Chart API"

        if fallback_series.empty:
            fallback_series = fetch_nasdaq_history(ticker, start_date, end_date)
            if not fallback_series.empty:
                source_label = "Nasdaq Historical"

        if fallback_series.empty:
            fallback_series = fetch_coingecko_history(ticker, start_date, end_date)
            if not fallback_series.empty:
                source_label = "CoinGecko"

        if not fallback_series.empty:
            fallback_df = fallback_series.to_frame(name=ticker)
            prices = fallback_df if prices.empty else prices.join(fallback_df, how="outer")
            valid_cols.append(ticker)
            history_sources[ticker] = source_label

    if prices.empty or not valid_cols:
        return pd.DataFrame(), {}, unique_tickers

    valid_cols = [t for t in unique_tickers if t in valid_cols]
    invalid_tickers = [t for t in unique_tickers if t not in valid_cols]
    clean_prices = prices[valid_cols].apply(pd.to_numeric, errors="coerce").dropna(how="all")
    return clean_prices, history_sources, invalid_tickers


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(
    tickers: tuple[str, ...],
    start_date: date,
    end_date: date,
) -> tuple[pd.DataFrame, list[str]]:
    """Fetch split/dividend-adjusted daily close prices with multi-source failover."""
    clean_prices, _, invalid_tickers = fetch_price_history_with_sources(tickers, start_date, end_date)
    return clean_prices, invalid_tickers


@st.cache_data(ttl=300, show_spinner=False)
def fetch_live_verified_quotes(
    tickers: tuple[str, ...],
) -> tuple[dict[str, dict[str, float | None]], dict[str, float | None]]:
    """Fetch cached (5-min TTL) live quotes across Yahoo, CNBC, Nasdaq, and CoinGecko."""
    return gather_multi_source_quotes(tickers)


def build_market_data_bundle(
    tickers: tuple[str, ...],
    start_date: date,
    end_date: date,
    use_multi_source: bool = True,
) -> MarketDataBundle:
    """Fetch historical series + reconcile current prices across independent providers."""
    prices_df, history_sources, invalid_tickers = fetch_price_history_with_sources(
        tickers, start_date, end_date
    )
    valid_tickers = [t for t in dict.fromkeys(tickers) if t not in invalid_tickers]

    fallback_prices: dict[str, float] = {}
    for t in valid_tickers:
        if not prices_df.empty and t in prices_df.columns:
            s = prices_df[t].dropna()
            if not s.empty:
                fallback_prices[t] = float(s.iloc[-1])

    if use_multi_source and valid_tickers:
        quotes_by_source, daily_changes = fetch_live_verified_quotes(tuple(valid_tickers))
    else:
        quotes_by_source = {"Yahoo Finance": fallback_prices}
        daily_changes = {}

    reconciled_prices, verification_df = reconcile_portfolio_prices(
        tickers=valid_tickers,
        quotes_by_source=quotes_by_source,
        fallback_prices=fallback_prices,
    )

    if not verification_df.empty:
        verification_df["history_source"] = verification_df["ticker"].map(
            lambda t: history_sources.get(t, "N/A")
        )

    return MarketDataBundle(
        prices_df=prices_df,
        reconciled_prices=reconciled_prices,
        daily_changes=daily_changes,
        verification_df=verification_df,
        history_sources=history_sources,
        invalid_tickers=invalid_tickers,
    )

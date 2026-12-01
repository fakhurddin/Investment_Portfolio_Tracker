"""Independent market data provider adapters for multi-source price verification & failover."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
import re
from typing import Iterable

import pandas as pd
import requests

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
}

_CNBC_INDEX_MAP: dict[str, str] = {
    "^GSPC": ".SPX",
    "^IXIC": ".IXIC",
    "^DJI": ".DJI",
    "^RUT": ".RUT",
    "^VIX": ".VIX",
    "BTC-USD": "BTC.CM=",
    "ETH-USD": "ETH.CM=",
}

_COINGECKO_MAP: dict[str, str] = {
    "BTC-USD": "bitcoin",
    "ETH-USD": "ethereum",
    "SOL-USD": "solana",
    "BNB-USD": "binancecoin",
    "XRP-USD": "ripple",
    "ADA-USD": "cardano",
    "DOGE-USD": "dogecoin",
    "AVAX-USD": "avalanche-2",
    "DOT-USD": "polkadot",
    "LINK-USD": "chainlink",
    "LTC-USD": "litecoin",
}


def _parse_number(raw: object) -> float | None:
    """Parse formatted price or percentage string (e.g., '$1,234.56', '+1.25%') into float."""
    if raw is None:
        return None
    if isinstance(raw, (int, float)):
        val = float(raw)
        return val if pd.notna(val) else None
    text = str(raw).strip()
    if not text or text.lower() in {"n/a", "na", "--", "unch", "null"}:
        return None
    cleaned = re.sub(r"[,$%\s]", "", text)
    try:
        return float(cleaned)
    except ValueError:
        return None


def _to_cnbc_symbol(ticker: str) -> str:
    t = ticker.strip().upper()
    if t in _CNBC_INDEX_MAP:
        return _CNBC_INDEX_MAP[t]
    if "-" in t and not t.endswith("-USD"):
        return t.replace("-", ".")
    return t


def _to_nasdaq_symbol(ticker: str) -> str | None:
    t = ticker.strip().upper()
    if t.startswith("^") or t.endswith("-USD") or "." in t:
        return None
    if "-" in t:
        return t.replace("-", ".")
    return t


def fetch_yahoo_v8_quote(ticker: str, timeout: float = 6.0) -> tuple[float | None, float | None]:
    """Fetch live/latest price and daily change % from Yahoo Chart v8 API."""
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{ticker}?range=5d&interval=1d"
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            result = (resp.json().get("chart", {}).get("result") or [None])[0]
            if not result:
                continue
            meta = result.get("meta") or {}
            price = _parse_number(meta.get("regularMarketPrice"))
            prev = _parse_number(meta.get("chartPreviousClose") or meta.get("previousClose"))
            if price is not None and price > 0:
                chg = ((price / prev) - 1.0) if (prev and prev > 0) else None
                return price, chg
        except Exception:
            continue
    return None, None


def fetch_yahoo_v8_history(
    ticker: str,
    start_date: date,
    end_date: date,
    timeout: float = 8.0,
) -> pd.Series:
    """Fetch daily adjusted Close series from Yahoo Chart v8 API as a direct backup."""
    p1 = int(datetime.combine(start_date, time.min).timestamp())
    p2 = int(datetime.combine(end_date + timedelta(days=1), time.min).timestamp())

    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        url = f"https://{host}/v8/finance/chart/{ticker}?period1={p1}&period2={p2}&interval=1d"
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            result = (resp.json().get("chart", {}).get("result") or [None])[0]
            if not result:
                continue
            timestamps = result.get("timestamp") or []
            indicators = result.get("indicators") or {}
            adj = (indicators.get("adjclose") or [{}])[0].get("adjclose")
            close = (indicators.get("quote") or [{}])[0].get("close")
            values = adj if adj else close
            if not timestamps or not values or len(timestamps) != len(values):
                continue
            idx = pd.to_datetime(timestamps, unit="s").tz_localize(None).normalize()
            series = pd.Series(values, index=idx, name=ticker, dtype=float)
            series = series.dropna()
            series = series[~series.index.duplicated(keep="last")].sort_index()
            if not series.empty:
                return series
        except Exception:
            continue
    return pd.Series(dtype=float)


def fetch_cnbc_quotes(
    tickers: Iterable[str],
    timeout: float = 6.0,
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Batch-fetch latest prices and daily % changes from CNBC quote feed."""
    unique = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    quotes: dict[str, float | None] = {t: None for t in unique}
    changes: dict[str, float | None] = {t: None for t in unique}
    if not unique:
        return quotes, changes

    sym_to_tickers: dict[str, list[str]] = {}
    for t in unique:
        cnbc_sym = _to_cnbc_symbol(t)
        sym_to_tickers.setdefault(cnbc_sym, []).append(t)

    url = (
        "https://quote.cnbc.com/quote-html-webservice/restQuote/symbolType/symbol"
        f"?symbols={'|'.join(sym_to_tickers.keys())}"
        "&requestMethod=itv&noform=1&partnerId=2&fund=1&exthrs=1&output=json"
    )
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return quotes, changes
        items = resp.json().get("FormattedQuoteResult", {}).get("FormattedQuote", [])
        for item in items:
            if item.get("code") not in (0, "0", None):
                continue
            sym = str(item.get("symbol", "")).strip()
            price = _parse_number(item.get("last"))
            chg_pct = _parse_number(item.get("change_pct"))
            for orig_t in sym_to_tickers.get(sym, []):
                if price is not None and price > 0:
                    quotes[orig_t] = price
                if chg_pct is not None:
                    changes[orig_t] = chg_pct / 100.0
    except Exception:
        pass
    return quotes, changes


def fetch_nasdaq_quote(ticker: str, timeout: float = 6.0) -> tuple[float | None, float | None]:
    """Fetch official Nasdaq quote (supports Nasdaq & NYSE stocks and ETFs)."""
    nasdaq_sym = _to_nasdaq_symbol(ticker)
    if not nasdaq_sym:
        return None, None

    for asset_class in ("stocks", "etf"):
        url = f"https://api.nasdaq.com/api/quote/{nasdaq_sym}/info?assetclass={asset_class}"
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            data = resp.json().get("data") or {}
            primary = data.get("primaryData") or {}
            price = _parse_number(primary.get("lastSalePrice"))
            chg_pct = _parse_number(primary.get("percentageChange"))
            if price is not None and price > 0:
                return price, (chg_pct / 100.0 if chg_pct is not None else None)
        except Exception:
            continue
    return None, None


def fetch_nasdaq_history(
    ticker: str,
    start_date: date,
    end_date: date,
    timeout: float = 8.0,
) -> pd.Series:
    """Fetch historical daily close prices from Nasdaq API as an independent backup."""
    nasdaq_sym = _to_nasdaq_symbol(ticker)
    if not nasdaq_sym:
        return pd.Series(dtype=float)

    for asset_class in ("stocks", "etf"):
        url = (
            f"https://api.nasdaq.com/api/quote/{nasdaq_sym}/historical"
            f"?assetclass={asset_class}&fromdate={start_date.isoformat()}&limit=5000&todate={end_date.isoformat()}"
        )
        try:
            resp = requests.get(url, headers=_HEADERS, timeout=timeout)
            if resp.status_code != 200:
                continue
            rows = ((resp.json().get("data") or {}).get("tradesTable") or {}).get("rows") or []
            if not rows:
                continue
            dates: list[pd.Timestamp] = []
            closes: list[float] = []
            for row in rows:
                dt = pd.to_datetime(row.get("date"), errors="coerce")
                px = _parse_number(row.get("close"))
                if pd.notna(dt) and px is not None and px > 0:
                    dates.append(dt.normalize())
                    closes.append(px)
            if dates:
                series = pd.Series(closes, index=pd.DatetimeIndex(dates), name=ticker, dtype=float)
                series = series[~series.index.duplicated(keep="last")].sort_index()
                return series
        except Exception:
            continue
    return pd.Series(dtype=float)


def fetch_coingecko_quotes(
    tickers: Iterable[str],
    timeout: float = 6.0,
) -> tuple[dict[str, float | None], dict[str, float | None]]:
    """Fetch live USD spot price and 24h change for supported crypto tickers."""
    unique = [str(t).strip().upper() for t in tickers if str(t).strip().upper() in _COINGECKO_MAP]
    quotes: dict[str, float | None] = {}
    changes: dict[str, float | None] = {}
    if not unique:
        return quotes, changes

    ids = ",".join(dict.fromkeys(_COINGECKO_MAP[t] for t in unique))
    url = f"https://api.coingecko.com/api/v3/simple/price?ids={ids}&vs_currencies=usd&include_24hr_change=true"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return quotes, changes
        payload = resp.json()
        for t in unique:
            cg_id = _COINGECKO_MAP[t]
            entry = payload.get(cg_id) or {}
            px = _parse_number(entry.get("usd"))
            chg = _parse_number(entry.get("usd_24h_change"))
            if px is not None and px > 0:
                quotes[t] = px
            if chg is not None:
                changes[t] = chg / 100.0
    except Exception:
        pass
    return quotes, changes


def fetch_coingecko_history(
    ticker: str,
    start_date: date,
    end_date: date,
    timeout: float = 8.0,
) -> pd.Series:
    """Fetch daily historical USD close prices from CoinGecko for supported crypto tickers."""
    cg_id = _COINGECKO_MAP.get(ticker.strip().upper())
    if not cg_id:
        return pd.Series(dtype=float)

    p1 = int(datetime.combine(start_date, time.min).timestamp())
    p2 = int(datetime.combine(end_date + timedelta(days=1), time.min).timestamp())
    url = f"https://api.coingecko.com/api/v3/coins/{cg_id}/market_chart/range?vs_currency=usd&from={p1}&to={p2}"
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=timeout)
        if resp.status_code != 200:
            return pd.Series(dtype=float)
        prices = resp.json().get("prices") or []
        if not prices:
            return pd.Series(dtype=float)
        idx = pd.to_datetime([p[0] for p in prices], unit="ms").normalize()
        vals = [float(p[1]) for p in prices]
        series = pd.Series(vals, index=idx, name=ticker, dtype=float)
        series = series[~series.index.duplicated(keep="last")].sort_index()
        return series
    except Exception:
        return pd.Series(dtype=float)


def gather_multi_source_quotes(
    tickers: Iterable[str],
) -> tuple[dict[str, dict[str, float | None]], dict[str, float | None]]:
    """Gather latest quotes concurrently from Yahoo Finance, CNBC, Nasdaq, and CoinGecko.

    Returns (quotes_by_source, best_daily_changes).
    """
    unique = list(dict.fromkeys(str(t).strip().upper() for t in tickers if str(t).strip()))
    yahoo_quotes: dict[str, float | None] = {t: None for t in unique}
    yahoo_changes: dict[str, float | None] = {t: None for t in unique}
    nasdaq_quotes: dict[str, float | None] = {t: None for t in unique}
    nasdaq_changes: dict[str, float | None] = {t: None for t in unique}

    if not unique:
        return {"Yahoo Finance": {}, "CNBC": {}, "Nasdaq": {}}, {}

    with ThreadPoolExecutor(max_workers=8) as pool:
        cnbc_future = pool.submit(fetch_cnbc_quotes, unique)
        cg_future = pool.submit(fetch_coingecko_quotes, unique)
        yh_futures = {t: pool.submit(fetch_yahoo_v8_quote, t) for t in unique}
        nq_futures = {t: pool.submit(fetch_nasdaq_quote, t) for t in unique}

        cnbc_quotes, cnbc_changes = cnbc_future.result()
        cg_quotes, cg_changes = cg_future.result()
        for t, fut in yh_futures.items():
            px, chg = fut.result()
            yahoo_quotes[t] = px
            yahoo_changes[t] = chg
        for t, fut in nq_futures.items():
            px, chg = fut.result()
            nasdaq_quotes[t] = px
            nasdaq_changes[t] = chg

    quotes_by_source: dict[str, dict[str, float | None]] = {
        "Yahoo Finance": yahoo_quotes,
        "CNBC": cnbc_quotes,
        "Nasdaq": nasdaq_quotes,
    }
    if any(v is not None for v in cg_quotes.values()):
        quotes_by_source["CoinGecko"] = {t: cg_quotes.get(t) for t in unique}

    daily_changes: dict[str, float | None] = {}
    for t in unique:
        daily_changes[t] = (
            yahoo_changes.get(t)
            if yahoo_changes.get(t) is not None
            else (
                nasdaq_changes.get(t)
                if nasdaq_changes.get(t) is not None
                else (cnbc_changes.get(t) if cnbc_changes.get(t) is not None else cg_changes.get(t))
            )
        )

    return quotes_by_source, daily_changes

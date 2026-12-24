"""yfinance-backed price data with local parquet cache.

Downloads adjusted-close prices for a ticker list and caches them to
.data_cache/ under the repo root. Re-running uses the cache.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf


REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".data_cache"


def cache_path(tickers: list[str], start: str, end: str, interval: str) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    key = f"{'_'.join(sorted(tickers))[:80]}_{start}_{end}_{interval}"
    # hash long keys to avoid filesystem path length issues
    if len(key) > 100:
        key = hashlib.sha256("_".join(sorted(tickers)).encode()).hexdigest()[:16]
        key = f"{key}_{start}_{end}_{interval}_n{len(tickers)}"
    return CACHE_DIR / f"{key}.parquet"


def load_prices(
    tickers: list[str],
    start: str = "2005-01-01",
    end: str | None = None,
    interval: str = "1d",
    field: str = "Close",
    use_cache: bool = True,
) -> pd.DataFrame:
    """Download (or load from cache) a wide-format price DataFrame.

    Rows: dates. Columns: tickers. Values: adjusted close by default.
    Auto-adjusted, so dividends/splits are reflected in Close.
    """
    if end is None:
        end = pd.Timestamp.today().strftime("%Y-%m-%d")

    path = cache_path(tickers, start, end, interval)
    if use_cache and path.exists():
        return pd.read_parquet(path)

    # PAID, off: yfinance lists survivors only. Norgate Data US Stocks Platinum
    # ($630/yr, checked 2026-12-24) adds delisted names and point-in-time index
    # membership, which is the one bias every backtest here still carries. It
    # would replace this call behind a NORGATE=1 switch; not implemented.
    raw = yf.download(
        tickers,
        start=start,
        end=end,
        interval=interval,
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )

    if isinstance(raw.columns, pd.MultiIndex):
        if field in raw.columns.get_level_values(0):
            df = raw[field]
        else:
            df = raw.xs(field, axis=1, level=-1)
    else:
        df = raw[[field]].rename(columns={field: tickers[0]})

    df = df.dropna(how="all")
    if df.empty:
        # yfinance answers a rate limit or an outage with an empty frame, not
        # an error. Caching it would poison every later run with this key.
        raise RuntimeError(f"yfinance returned no {field} data for {len(tickers)} "
                           f"tickers {start}..{end}; nothing cached")
    df.index = pd.to_datetime(df.index).tz_localize(None)

    if use_cache:
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp)
        tmp.replace(path)
    return df


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices).diff()

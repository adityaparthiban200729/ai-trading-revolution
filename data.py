"""Data layer: real NIFTY50 daily prices via yfinance, cached to disk.

If yfinance / internet is unavailable, a clearly-labelled synthetic
fallback (geometric Brownian motion) is generated so the pipeline still
runs end-to-end. The `source` field in results always says which was used.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

# A liquid subset of NIFTY 50 constituents (Yahoo Finance symbols).
TICKERS = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "TITAN.NS",
    "SUNPHARMA.NS", "ULTRACEMCO.NS", "NESTLEIND.NS", "WIPRO.NS", "ONGC.NS",
]
INDEX_TICKER = "^NSEI"  # NIFTY 50 index
CACHE_FILE = os.path.join(os.path.dirname(__file__), "data_cache.csv")


def _download_yfinance(start: str) -> pd.DataFrame:
    import yfinance as yf

    symbols = TICKERS + [INDEX_TICKER]
    raw = yf.download(symbols, start=start, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data")
    # yfinance returns MultiIndex columns (field, ticker) for many symbols.
    close = raw["Close"].copy()
    volume = raw["Volume"].copy()
    frames = []
    for sym in symbols:
        if sym not in close.columns:
            continue
        df = pd.DataFrame({
            "date": close.index,
            "ticker": sym,
            "close": close[sym].values,
            "volume": volume[sym].values if sym in volume.columns else np.nan,
        }).dropna(subset=["close"])
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    # Require a decent history for most stocks, else treat as failure.
    counts = out[out.ticker != INDEX_TICKER].groupby("ticker").size()
    if (counts > 500).sum() < 10:
        raise RuntimeError(f"Too little real data: {counts.to_dict()}")
    return out


def _synthetic(start: str, seed: int = 42) -> pd.DataFrame:
    """Clearly-labelled synthetic fallback. NOT real market data."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=1500)
    frames = []
    market = rng.normal(0.0004, 0.011, len(dates))
    for i, sym in enumerate(TICKERS + [INDEX_TICKER]):
        beta = 0.7 + 0.6 * rng.random()
        drift = rng.normal(0.0003, 0.0004)
        vol = 0.012 + 0.012 * rng.random()
        rets = drift + beta * (market - 0.0004) + rng.normal(0, vol, len(dates))
        price = (100 + 50 * i) * np.exp(np.cumsum(rets))
        frames.append(pd.DataFrame({
            "date": dates, "ticker": sym, "close": price,
            "volume": rng.integers(100_000, 5_000_000, len(dates)).astype(float),
        }))
    return pd.concat(frames, ignore_index=True)


def load_data(start: str = "2019-01-01", use_cache: bool = True):
    """Return (long_df[date,ticker,close,volume], source_label)."""
    if use_cache and os.path.exists(CACHE_FILE):
        df = pd.read_csv(CACHE_FILE, parse_dates=["date"])
        if len(df) > 5000:
            return df, "yfinance (cached real NSE data)"
    try:
        df = _download_yfinance(start)
        df.to_csv(CACHE_FILE, index=False)
        return df, "yfinance (real NSE data, Yahoo Finance)"
    except Exception as exc:  # noqa: BLE001 - fallback is intentional
        print(f"[data] yfinance failed ({exc}); using SYNTHETIC fallback")
        return _synthetic(start), "SYNTHETIC fallback (not real market data)"

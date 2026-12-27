"""Feature engineering with NO lookahead (v4).

Every feature at date t uses only prices/volumes up to and including t.
Targets (next-5-day raw return and its cross-sectional rank) are labels
for training only; backtest.py enforces that a training sample is used
only after its target window has fully finished.

v3 additions vs v2:
- Longer-horizon features: 120-day momentum, distance from 52-week high.
- Sector-relative momentum (stock minus sector median, same date).
- Market-regime features from the NIFTY index: distance from its
  200-day moving average, index volatility, and market breadth
  (% of stocks above their 50-day MA). Same for all stocks on a date.
- Cross-sectional rank versions (`*_rank`, percentile 0..1 within the
  date) of every stock-specific feature. Rank features are robust to
  outliers/regime scale shifts and suit linear models in the ensemble.
- `target_rank`: cross-sectional percentile rank of the next-5-day
  return. Predicting *relative* performance matches the top-k
  portfolio construction better than predicting raw returns.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 5  # predict next 5 trading days (~1 week)

SECTORS = {
    "HDFCBANK.NS": "banks", "ICICIBANK.NS": "banks", "KOTAKBANK.NS": "banks",
    "AXISBANK.NS": "banks", "SBIN.NS": "banks",
    "TCS.NS": "it", "INFY.NS": "it", "WIPRO.NS": "it",
    "HINDUNILVR.NS": "fmcg", "ITC.NS": "fmcg", "NESTLEIND.NS": "fmcg",
    "RELIANCE.NS": "energy", "ONGC.NS": "energy",
    "MARUTI.NS": "auto", "SUNPHARMA.NS": "pharma",
    "BHARTIARTL.NS": "telecom", "ULTRACEMCO.NS": "materials",
    "ASIANPAINT.NS": "materials", "TITAN.NS": "consumer", "LT.NS": "infra",
}

_RANKED = ["ret_5", "ret_20", "ret_60", "ret_120", "dist_ma50",
           "dist_ma200", "rsi_14", "vol_20", "vol_60", "volume_z",
           "dist_52w_high", "mom_vol_adj", "sector_rel_20",
           "sector_rel_60", "drawdown_60",
           # v4 event proxies (no fake sentiment: see README)
           "downside_vol_20", "vol_shock", "abs_ret_z", "vol_spike_5"]
_MARKET = ["idx_dist_ma200", "idx_vol_20", "breadth_ma50"]

FEATURE_SETS = {
    "core": ["ret_5", "ret_20", "rsi_14", "vol_20", "dist_ma50"],
    "trend": ["ret_5", "ret_20", "ret_60", "dist_ma20", "dist_ma50",
              "dist_ma200", "rsi_14", "vol_20"],
    "all": ["ret_1", "ret_5", "ret_20", "ret_60", "dist_ma20", "dist_ma50",
            "dist_ma200", "rsi_14", "vol_20", "vol_60", "vol_ratio",
            "volume_z", "mom_vol_adj", "drawdown_60"],
    "v3": [f"{c}_rank" for c in _RANKED] + _MARKET,
    "v3core": [f"{c}_rank" for c in
               ["ret_20", "ret_60", "ret_120", "dist_ma200", "rsi_14",
                "vol_20", "dist_52w_high", "sector_rel_60"]] + _MARKET,
    # v4: v3 ranks + earnings/vol-event proxies + results-season flag.
    # NOTE: no historical news-sentiment feature — no free point-in-time
    # archive exists for NSE stocks (yfinance news = ~10 recent items,
    # checked 2026-12-27). Sentiment is future work, not faked here.
    "v4": [f"{c}_rank" for c in _RANKED] + _MARKET + ["is_results_season"],
    "v4core": [f"{c}_rank" for c in
               ["ret_20", "ret_60", "ret_120", "dist_ma200", "rsi_14",
                "vol_20", "downside_vol_20", "vol_shock",
                "dist_52w_high", "sector_rel_60"]]
              + _MARKET + ["is_results_season"],
}


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def _market_features(df: pd.DataFrame) -> pd.DataFrame:
    idx = df[df.ticker == "^NSEI"].sort_values("date").copy()
    if idx.empty:
        return pd.DataFrame(columns=["date", "idx_dist_ma200", "idx_vol_20"])
    c = idx["close"]
    idx["idx_dist_ma200"] = c / c.rolling(200).mean() - 1
    idx["idx_vol_20"] = c.pct_change().rolling(20).std() * np.sqrt(252)
    return idx[["date", "idx_dist_ma200", "idx_vol_20"]]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """long df -> feature df (one row per ticker/date, index excluded)."""
    out = []
    stocks = df[df.ticker != "^NSEI"].copy()
    for ticker, g in stocks.groupby("ticker"):
        g = g.sort_values("date").copy()
        c, v = g["close"], g["volume"].fillna(0)
        daily_ret = c.pct_change()
        g["ret_1"] = daily_ret
        g["ret_5"] = c.pct_change(5)
        g["ret_20"] = c.pct_change(20)
        g["ret_60"] = c.pct_change(60)
        g["ret_120"] = c.pct_change(120)
        for w in (20, 50, 200):
            g[f"dist_ma{w}"] = c / c.rolling(w).mean() - 1
        g["rsi_14"] = _rsi(c)
        g["vol_20"] = daily_ret.rolling(20).std() * np.sqrt(252)
        g["vol_60"] = daily_ret.rolling(60).std() * np.sqrt(252)
        g["vol_ratio"] = g["vol_20"] / g["vol_60"]
        vol_mean, vol_std = v.rolling(20).mean(), v.rolling(20).std()
        g["volume_z"] = (v - vol_mean) / vol_std.replace(0, np.nan)
        g["mom_vol_adj"] = g["ret_60"] / g["vol_60"].replace(0, np.nan)
        g["drawdown_60"] = c / c.rolling(60).max() - 1
        g["dist_52w_high"] = c / c.rolling(252, min_periods=200).max() - 1
        # v4 event proxies: downside vol, vol shock vs own history,
        # |return| z-score, short volume spike (earnings/event footprint).
        neg = daily_ret.clip(upper=0)
        g["downside_vol_20"] = neg.rolling(20).std() * np.sqrt(252)
        g["vol_shock"] = g["vol_20"] / g["vol_60"].replace(0, np.nan)
        absr = daily_ret.abs()
        g["abs_ret_z"] = ((absr - absr.rolling(60).mean())
                          / absr.rolling(60).std().replace(0, np.nan))
        g["vol_spike_5"] = (v.rolling(5).mean()
                            / v.rolling(60).mean().replace(0, np.nan))
        # Indian quarterly results seasons: Jan/Apr/Jul/Oct (+- a month
        # of announcements). Calendar only — known in advance, no leak.
        g["is_results_season"] = g["date"].dt.month.isin(
            [1, 2, 4, 5, 7, 8, 10, 11]).astype(float)
        g["sector"] = SECTORS.get(ticker, "other")
        g["target"] = c.shift(-HORIZON) / c - 1
        g["fwd_ret"] = g["target"]
        out.append(g)
    feat = pd.concat(out, ignore_index=True)

    for col in ("ret_20", "ret_60"):
        med = feat.groupby(["date", "sector"])[col].transform("median")
        feat[f"sector_rel_{col.split('_')[1]}"] = feat[col] - med

    breadth = (feat.assign(above=feat["dist_ma50"] > 0)
               .groupby("date")["above"].mean().rename("breadth_ma50"))
    feat = feat.merge(breadth, on="date", how="left")
    feat = feat.merge(_market_features(df), on="date", how="left")

    for col in _RANKED:
        feat[f"{col}_rank"] = feat.groupby("date")[col].rank(pct=True)
    feat["target_rank"] = feat.groupby("date")["target"].rank(pct=True)

    return feat.replace([np.inf, -np.inf], np.nan)

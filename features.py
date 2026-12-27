"""Feature engineering with NO lookahead.

Every feature at date t uses only prices/volumes up to and including t.
The target is the NEXT 5-trading-day return (t -> t+5), used only for
training samples whose target window has fully finished before the
prediction date (enforced in backtest.py).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 5  # predict next 5 trading days (~1 week)

FEATURE_SETS = {
    "core": ["ret_5", "ret_20", "rsi_14", "vol_20", "dist_ma50"],
    "trend": ["ret_5", "ret_20", "ret_60", "dist_ma20", "dist_ma50",
              "dist_ma200", "rsi_14", "vol_20"],
    "all": ["ret_1", "ret_5", "ret_20", "ret_60", "dist_ma20", "dist_ma50",
            "dist_ma200", "rsi_14", "vol_20", "vol_60", "vol_ratio",
            "volume_z", "mom_vol_adj", "drawdown_60"],
}


def _rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / window, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / window, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """long df -> feature df (one row per ticker/date, index ticker excluded)."""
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
        # Target: future return. Only for training; never a feature.
        g["target"] = c.shift(-HORIZON) / c - 1
        g["fwd_ret"] = g["target"]
        out.append(g)
    feat = pd.concat(out, ignore_index=True)
    return feat.replace([np.inf, -np.inf], np.nan)

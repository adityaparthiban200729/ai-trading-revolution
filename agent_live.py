"""Live demo agent: signals from latest data + one rebalance tick.

A tick = fetch latest prices (yfinance, cached fallback), rebuild
features, train the validated ensemble on data realised before the
latest date, rank stocks, apply inverse-vol sizing + regime filter,
and rebalance the DEMO account through the risk gate. Demo money
only — there is no real-broker path in this module.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from backtest import _predict, _weights
from broker import DemoBroker
from data import load_data
from evolution import DEFAULT_GENOME
from features import FEATURE_SETS, build_features

HERE = os.path.dirname(os.path.abspath(__file__))


def load_genome() -> dict:
    """Validated v4 genome if main.py has run, else declared default."""
    for name in ("validation.json", "results.json"):
        path = os.path.join(HERE, name)
        if os.path.exists(path):
            try:
                with open(path) as f:
                    data = json.load(f)
                genome = (data.get("chosen_genome")
                          or data.get("validation_summary", {})
                          .get("chosen_genome"))
                if genome:
                    return genome
            except (json.JSONDecodeError, OSError):
                pass
    return dict(DEFAULT_GENOME)


def latest_signals(genome: dict | None = None) -> dict:
    genome = genome or load_genome()
    df, source = load_data(use_cache=False)
    feat = build_features(df)
    latest = feat["date"].max()
    today, preds = _predict(feat, genome, FEATURE_SETS[genome["feature_set"]],
                            latest, latest, cache=None)
    if today is None:
        raise RuntimeError("no features available for latest date")
    today = today.assign(score=preds).sort_values("score", ascending=False)
    signals = [{
        "rank": i + 1, "ticker": row["ticker"],
        "score": round(float(row["score"]), 4),
        "last_price": round(float(row["close"]), 2),
        "vol_20_pct": (round(float(row["vol_20"]) * 100, 1)
                       if pd.notna(row["vol_20"]) else None),
        "ret_60_pct": (round(float(row["ret_60"]) * 100, 2)
                       if pd.notna(row["ret_60"]) else None),
    } for i, (_, row) in enumerate(today.iterrows())]
    idx_dist = today["idx_dist_ma200"].iloc[0] \
        if "idx_dist_ma200" in today else None
    return {
        "as_of": str(pd.Timestamp(latest).date()),
        "data_source": source,
        "genome": genome,
        "index_vs_200dma_pct": (round(float(idx_dist) * 100, 2)
                                if pd.notna(idx_dist) else None),
        "signals": signals,
        "_today": today,
    }


def agent_tick(broker: DemoBroker) -> dict:
    """One live demo tick: signals -> target weights -> paper orders."""
    genome = load_genome()
    sig = latest_signals(genome)
    today = sig.pop("_today")
    hurdle = (0.5 + genome.get("min_edge", 0.0)
              if genome.get("target") == "target_rank"
              else genome.get("min_edge", 0.0))
    passing = [s["ticker"] for s in sig["signals"] if s["score"] > hurdle]
    # v4 abstention: too few confident names -> keep current positions.
    abstain_min = int(genome.get("abstain_min_names", 0))
    current = [p["ticker"] for p in broker.positions()]
    if abstain_min and len(passing) < abstain_min and current:
        chosen = current
    else:
        chosen = passing[:int(genome["top_k"])]
    vols = dict(zip(today["ticker"], today["vol_20"].fillna(0)))
    prices = dict(zip(today["ticker"], today["close"].astype(float)))
    weights = _weights(chosen, vols, genome.get("weighting", "invvol"))
    # v4 core-satellite
    core_w = float(genome.get("core_weight", 0.0))
    if core_w > 0:
        all_t = list(today["ticker"])
        core = {t: core_w / len(all_t) for t in all_t}
        weights = {t: core.get(t, 0.0) + (1 - core_w) * weights.get(t, 0.0)
                   for t in set(core) | set(weights)}
    regime = genome.get("regime", "none")
    idx_pct = sig["index_vs_200dma_pct"]
    if regime != "none" and idx_pct is not None:
        idx_dist = idx_pct / 100.0
        if regime == "scale":
            scale = float(min(1.0, max(0.2, 0.68 + 6.4 * idx_dist)))
            weights = {t: w * scale for t, w in weights.items()
                       if w * scale > 1e-9}
        elif idx_dist < 0:
            scale = 0.5 if regime == "half" else 0.0
            weights = {t: w * scale for t, w in weights.items()
                       if w * scale > 1e-9}
    broker.state["last_signals"] = sig["signals"]
    orders = broker.rebalance_to_weights(
        weights, prices, vols,
        reason=f"agent tick, data as of {sig['as_of']}")
    return {
        "as_of": sig["as_of"], "data_source": sig["data_source"],
        "target_weights": {t: round(w, 4) for t, w in weights.items()},
        "orders_placed": orders,
        "account": broker.account(),
        "positions": broker.positions(),
        "top_signals": sig["signals"][:10],
    }

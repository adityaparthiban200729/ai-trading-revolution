"""Walk-forward backtest / paper trading engine (v3).

Honesty rules (unchanged since v1):
- At rebalance date t, the model trains ONLY on samples whose 5-day
  target window finished on/before t (sample date <= t-5). No lookahead.
- Transaction costs (15 bps per side) charged on every trade.
- Proposed weights pass through the deterministic RiskGate (veto power);
  the gate's hard limits are not evolvable.

v3 portfolio layer (all options validated pre-OOS, see validation.py):
- Inverse-volatility position sizing (volatility-targeted) or equal.
- Top-k with buffer/no-trade band + turnover cap (from v2).
- Biweekly or monthly rebalance.
- Market-regime filter: if NIFTY is below its 200-day MA, scale
  exposure to half or hold cash (`regime` gene). This is a *strategy*
  choice validated pre-OOS, separate from the hard risk gate.
- Prediction cache: identical (model genes, train date, predict date)
  predictions are computed once and reused across validation configs
  and evolution generations. Pure speed; results identical.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from features import FEATURE_SETS, HORIZON
from metrics import compute_metrics
from model import make_model
from paper_trade import PaperTrader
from risk import RiskGate

COST_BPS = 15.0
V2_TURNOVER = {"rebalance_every": 2, "buffer": 3, "turnover_cap": 0.60}

_MODEL_GENES = ("model_mix", "feature_set", "target", "n_estimators",
                "max_depth", "learning_rate", "subsample",
                "colsample_bytree", "reg_lambda", "min_child_weight")

_ctx_cache: dict = {}


def _context(feat: pd.DataFrame) -> dict:
    """Precomputed date index / per-date slices (speed only)."""
    key = (id(feat), len(feat))
    if key not in _ctx_cache:
        dates = np.sort(feat["date"].unique())
        by_date = {pd.Timestamp(d): g for d, g in feat.groupby("date")}
        _ctx_cache.clear()
        _ctx_cache[key] = {
            "dates": dates,
            "by_date": by_date,
            "pos": {pd.Timestamp(d): i for i, d in enumerate(dates)},
        }
    return _ctx_cache[key]


def _rebalance_dates(feat: pd.DataFrame, start, end) -> list:
    dates = _context(feat)["dates"]
    dates = [pd.Timestamp(d) for d in dates if start <= pd.Timestamp(d) <= end]
    return dates[::HORIZON]


def _model_key(genome: dict) -> tuple:
    return tuple(genome.get(g) for g in _MODEL_GENES)


def _predict(feat, genome, feature_cols, train_date, predict_date,
             cache: dict | None):
    """Predictions for predict_date from a model trained at train_date.

    Training samples: rolling 4y window ending at the cutoff whose
    5-day target window finished by train_date. Returns (today, preds).
    """
    ctx = _context(feat)
    today = ctx["by_date"].get(predict_date)
    if today is None:
        return None, None
    today = today.dropna(subset=feature_cols)
    if today.empty:
        return None, None
    cache_key = None
    if cache is not None:
        cache_key = (_model_key(genome), str(train_date.date()),
                     str(predict_date.date()))
        if cache_key in cache:
            tickers, preds = cache[cache_key]
            today = today.set_index("ticker").loc[tickers].reset_index()
            return today, np.asarray(preds)
    pos = ctx["pos"][train_date]
    cutoff = pd.Timestamp(ctx["dates"][max(pos - HORIZON, 0)])
    target_col = genome.get("target", "target")
    train_start = cutoff - pd.Timedelta(days=4 * 365)
    train = feat[(feat["date"] <= cutoff) & (feat["date"] >= train_start)]
    train = train.dropna(subset=feature_cols + [target_col])
    # Weekly-sampled training rows: the 5-day target windows of daily
    # samples overlap almost completely, so daily rows add compute and
    # label correlation, not information. One sample per week per stock.
    sample_dates = np.sort(train["date"].unique())[::HORIZON]
    train = train[train["date"].isin(sample_dates)]
    if len(train) < 200:
        return None, None
    model, _ = make_model(genome)
    model.fit(train[feature_cols], train[target_col])
    preds = np.asarray(model.predict(today[feature_cols]), dtype=float)
    if cache is not None:
        cache[cache_key] = (list(today["ticker"]), preds.tolist())
    return today, preds


def _weights(chosen: list, vols: dict, weighting: str) -> dict:
    if not chosen:
        return {}
    if weighting == "invvol":
        raw = {t: 1.0 / max(vols.get(t, 0.30), 0.05) for t in chosen}
        total = sum(raw.values())
        return {t: w / total for t, w in raw.items()}
    return {t: 1.0 / len(chosen) for t in chosen}


def run_strategy(feat: pd.DataFrame, genome: dict, start, end,
                 capital: float = 100_000.0, retrain_every: int = 4,
                 memory=None, generation: int | None = None,
                 rebalance_every: int | None = None,
                 buffer: int = 3,
                 turnover_cap: float | None = 0.60,
                 cache: dict | None = None) -> dict:
    """Trade one genome walk-forward over [start, end]."""
    feature_cols = FEATURE_SETS[genome["feature_set"]]
    rebalance_every = rebalance_every or int(genome.get("rebalance_every", 2))
    weighting = genome.get("weighting", "equal")
    regime = genome.get("regime", "none")
    trader = PaperTrader(capital=capital, cost_bps=COST_BPS)
    gate = RiskGate()
    gate.peak_equity = capital
    ctx = _context(feat)
    dates = _rebalance_dates(feat, start, end)
    weekly_returns, turnovers, equity = [], [], [capital]
    equity_dates = [dates[0] - pd.Timedelta(days=1)] if dates else []
    train_date = None

    for i, date in enumerate(dates):
        today_all = ctx["by_date"][date]
        realised = dict(zip(today_all["ticker"],
                            today_all["fwd_ret"].fillna(0)))
        if i % rebalance_every != 0:
            turnovers.append(0.0)
            weekly_returns.append(trader.apply_returns(date, realised))
            equity.append(trader.equity)
            equity_dates.append(date)
            gate.check_stop_losses(
                {t: realised.get(t, 0.0) for t in trader.weights}, date)
            gate.update_equity(trader.equity, date)
            continue

        if train_date is None or i % retrain_every == 0:
            train_date = date
        today, preds = _predict(feat, genome, feature_cols, train_date,
                                date, cache)
        if today is None:
            continue
        today = today.assign(pred=preds)
        # Hurdle: raw-return target -> min_edge; rank target -> 0.5+edge.
        hurdle = (0.5 + genome.get("min_edge", 0.0)
                  if genome.get("target") == "target_rank"
                  else genome.get("min_edge", 0.0))
        top_k = int(genome["top_k"])
        ranked_all = today[today["pred"] > hurdle].sort_values(
            "pred", ascending=False)
        chosen = list(ranked_all.head(top_k)["ticker"])
        if buffer and trader.weights:
            rank_of = {t: r for r, t in enumerate(ranked_all["ticker"])}
            for held in list(trader.weights):
                if held in chosen or rank_of.get(held, 10 ** 9) >= top_k + buffer:
                    continue
                entrants = [t for t in reversed(chosen)
                            if t not in trader.weights]
                if entrants:
                    chosen[chosen.index(entrants[0])] = held
        vols = dict(zip(today["ticker"], today["vol_20"].fillna(0)))
        proposed = _weights(chosen, vols, weighting)
        # Market-regime filter (strategy choice, validated pre-OOS).
        if regime != "none" and "idx_dist_ma200" in today_all:
            idx_dist = today_all["idx_dist_ma200"].iloc[0]
            if pd.notna(idx_dist) and idx_dist < 0:
                scale = 0.5 if regime == "half" else 0.0
                proposed = {t: w * scale for t, w in proposed.items()
                            if w * scale > 1e-9}
        weights = gate.apply(proposed, vols, date)
        if turnover_cap is not None and trader.weights:
            current = dict(trader.weights)
            vetoed = {t for t in proposed if t not in weights}
            forced = {t for t in current if t in vetoed or gate.halted}
            deltas = {t: weights.get(t, 0.0) - current.get(t, 0.0)
                      for t in set(current) | set(weights)}
            forced_turn = sum(abs(deltas[t]) for t in forced)
            disc_turn = sum(abs(d) for t, d in deltas.items()
                            if t not in forced)
            budget = max(turnover_cap - forced_turn, 0.0)
            if disc_turn > budget and disc_turn > 0:
                scale = budget / disc_turn
                weights = {
                    t: current.get(t, 0.0) + d * (1.0 if t in forced else scale)
                    for t, d in deltas.items()}
                weights = {t: w for t, w in weights.items() if w > 1e-6}
        prices = dict(zip(today["ticker"], today["close"]))
        turnovers.append(trader.rebalance(date, weights, prices))
        pos_returns = {t: realised.get(t, 0.0) for t in weights}
        weekly_returns.append(trader.apply_returns(date, realised))
        equity.append(trader.equity)
        equity_dates.append(date)
        gate.check_stop_losses(pos_returns, date)
        gate.update_equity(trader.equity, date)
        if memory is not None:
            for _, row in today.iterrows():
                memory.log(
                    date=date, generation=generation, ticker=row["ticker"],
                    prediction=float(row["pred"]),
                    selected=row["ticker"] in weights,
                    weight=weights.get(row["ticker"], 0.0),
                    actual_return=(float(row["fwd_ret"])
                                   if pd.notna(row["fwd_ret"]) else None),
                    features={c: (None if pd.isna(row[c])
                                  else round(float(row[c]), 4))
                              for c in feature_cols},
                )
    metrics = compute_metrics(equity, weekly_returns, turnovers)
    return {"metrics": metrics, "equity": equity,
            "equity_dates": equity_dates,
            "weekly_returns": weekly_returns, "ledger": trader.ledger,
            "veto_log": gate.veto_log, "turnovers": turnovers}


def run_buy_and_hold(feat: pd.DataFrame, start, end,
                     capital: float = 100_000.0) -> dict:
    dates = _rebalance_dates(feat, start, end)
    if not dates:
        return {"metrics": compute_metrics([capital], []),
                "equity": [capital], "equity_dates": []}
    ctx = _context(feat)
    first = ctx["by_date"][dates[0]]
    tickers = list(first["ticker"])
    w = 1.0 / len(tickers)
    equity, weekly, eq_dates = [capital], [], [dates[0] - pd.Timedelta(days=1)]
    value = capital * (1 - COST_BPS / 10_000)
    for date in dates:
        today = ctx["by_date"][date]
        rets = dict(zip(today["ticker"], today["fwd_ret"].fillna(0)))
        r = sum(w * rets.get(t, 0.0) for t in tickers)
        value *= (1 + r)
        weekly.append(r)
        equity.append(value)
        eq_dates.append(date)
    return {"metrics": compute_metrics(equity, weekly, [0.0] * len(weekly)),
            "equity": equity, "equity_dates": eq_dates,
            "weekly_returns": weekly}


def run_momentum(feat: pd.DataFrame, start, end, top_k: int = 5,
                 capital: float = 100_000.0) -> dict:
    trader = PaperTrader(capital=capital, cost_bps=COST_BPS)
    gate = RiskGate()
    gate.peak_equity = capital
    ctx = _context(feat)
    dates = _rebalance_dates(feat, start, end)
    weekly, turnovers, equity = [], [], [capital]
    eq_dates = [dates[0] - pd.Timedelta(days=1)] if dates else []
    for date in dates:
        today = ctx["by_date"][date].dropna(subset=["ret_60"])
        ranked = today.nlargest(top_k, "ret_60")
        proposed = ({t: 1.0 / len(ranked) for t in ranked["ticker"]}
                    if len(ranked) else {})
        vols = dict(zip(today["ticker"], today["vol_20"].fillna(0)))
        weights = gate.apply(proposed, vols, date)
        prices = dict(zip(today["ticker"], today["close"]))
        turnovers.append(trader.rebalance(date, weights, prices))
        realised = dict(zip(today["ticker"], today["fwd_ret"].fillna(0)))
        weekly.append(trader.apply_returns(date, realised))
        equity.append(trader.equity)
        eq_dates.append(date)
        gate.check_stop_losses({t: realised.get(t, 0) for t in weights}, date)
        gate.update_equity(trader.equity, date)
    return {"metrics": compute_metrics(equity, weekly, turnovers),
            "equity": equity, "equity_dates": eq_dates,
            "weekly_returns": weekly, "ledger": trader.ledger}

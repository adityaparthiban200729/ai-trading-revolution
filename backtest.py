"""Walk-forward backtest / paper trading engine.

Rules that keep it honest:
- Rebalance every 5 trading days (weekly).
- At rebalance date t, the model trains ONLY on samples whose 5-day
  target window finished on/before t (sample date <= t-5). No lookahead.
- Transaction costs (default 15 bps per side) charged on every trade.
- Proposed weights pass through the deterministic RiskGate (veto power).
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


def _rebalance_dates(feat: pd.DataFrame, start, end) -> list:
    dates = np.sort(feat["date"].unique())
    dates = [pd.Timestamp(d) for d in dates if start <= pd.Timestamp(d) <= end]
    return dates[::HORIZON]


def _train_predict(feat, feature_cols, params, train_cutoff, predict_date,
                   model=None):
    """Train (or reuse) on samples fully realised by predict_date."""
    if model is not None:
        today = feat[feat["date"] == predict_date].dropna(subset=feature_cols)
        if today.empty:
            return None, None, model
        return today, model.predict(today[feature_cols]), model
    train_start = train_cutoff - pd.Timedelta(days=4 * 365)  # rolling 4y window
    train = feat[(feat["date"] <= train_cutoff) & (feat["date"] >= train_start)]
    train = train.dropna(subset=feature_cols + ["target"])
    today = feat[feat["date"] == predict_date].dropna(subset=feature_cols)
    if len(train) < 500 or today.empty:
        return None, None, None
    model, _ = make_model(params)
    model.fit(train[feature_cols], train["target"])
    preds = model.predict(today[feature_cols])
    return today, preds, model


# v2 turnover controls (declared fixes, see README): rebalance every
# 2 weeks instead of weekly, buffer/no-trade band around top-k, and a
# hard cap on turnover per rebalance. Defaults preserve v1 behaviour.
V2_TURNOVER = {"rebalance_every": 2, "buffer": 3, "turnover_cap": 0.60}


def run_strategy(feat: pd.DataFrame, genome: dict, start, end,
                 capital: float = 100_000.0, retrain_every: int = 1,
                 memory=None, generation: int | None = None,
                 rebalance_every: int = 1, buffer: int = 0,
                 turnover_cap: float | None = None) -> dict:
    """Trade one genome walk-forward over [start, end]. Returns results."""
    feature_cols = FEATURE_SETS[genome["feature_set"]]
    trader = PaperTrader(capital=capital, cost_bps=COST_BPS)
    gate = RiskGate()
    gate.peak_equity = capital
    dates = _rebalance_dates(feat, start, end)
    weekly_returns, turnovers, equity = [], [], [capital]
    equity_dates = [dates[0] - pd.Timedelta(days=1)] if dates else []
    model = None

    for i, date in enumerate(dates):
        if i % rebalance_every != 0:
            # Hold week: no trading, just mark to market. This halves
            # churn vs v1 weekly rebalancing.
            today = feat[feat["date"] == date]
            realised = dict(zip(today["ticker"], today["fwd_ret"].fillna(0)))
            weights = dict(trader.weights)
            turnovers.append(0.0)
            weekly_returns.append(trader.apply_returns(date, realised))
            equity.append(trader.equity)
            equity_dates.append(date)
            gate.check_stop_losses(
                {t: realised.get(t, 0.0) for t in weights}, date)
            gate.update_equity(trader.equity, date)
            continue
        # Training cutoff: target window (date-5 -> date) must be finished.
        all_dates = np.sort(feat["date"].unique())
        pos = int(np.searchsorted(all_dates, np.datetime64(date)))
        cutoff = pd.Timestamp(all_dates[max(pos - HORIZON, 0)])
        # Retrain on a rolling/expanding window every `retrain_every`
        # cycles; between retrains the same model predicts new weeks.
        # The model only ever saw data realised before its training date.
        if model is None or i % retrain_every == 0:
            today, preds, model = _train_predict(
                feat, feature_cols, genome, cutoff, date)
        else:
            today, preds, model = _train_predict(
                feat, feature_cols, genome, cutoff, date, model=model)
        if today is None or len(today) == 0:
            continue
        today = today.assign(pred=preds)
        # Only buy if predicted edge beats round-trip cost hurdle.
        hurdle = genome.get("min_edge", 0.0)
        top_k = int(genome["top_k"])
        ranked_all = today[today["pred"] > hurdle].sort_values(
            "pred", ascending=False)
        ranked = ranked_all.head(top_k)
        chosen = list(ranked["ticker"])
        if buffer and trader.weights:
            # No-trade band: keep a current holding whose rank is within
            # top_k+buffer, replacing the weakest new entrant. Avoids
            # selling a stock only to buy a near-identical signal.
            rank_of = {t: r for r, t in enumerate(ranked_all["ticker"])}
            for held in list(trader.weights):
                if held in chosen or rank_of.get(held, 10**9) >= top_k + buffer:
                    continue
                entrants = [t for t in reversed(chosen)
                            if t not in trader.weights]
                if entrants:
                    chosen[chosen.index(entrants[0])] = held
        proposed = {}
        if chosen:
            w = 1.0 / len(chosen)
            proposed = {t: w for t in chosen}
        vols = dict(zip(today["ticker"], today["vol_20"].fillna(0)))
        weights = gate.apply(proposed, vols, date)
        if turnover_cap is not None and trader.weights:
            # Cap discretionary turnover; risk-gate forced exits (vetoed
            # or halted holdings) always execute in full.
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
        turnover = trader.rebalance(date, weights, prices)
        turnovers.append(turnover)
        # Realised next-5-day returns (what actually happened).
        realised = dict(zip(today["ticker"], today["fwd_ret"].fillna(0)))
        pos_returns = {t: realised.get(t, 0.0) for t in weights}
        port_ret = trader.apply_returns(date, realised)
        weekly_returns.append(port_ret)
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
                    actual_return=float(row["fwd_ret"]) if pd.notna(row["fwd_ret"]) else None,
                    features={c: (None if pd.isna(row[c]) else round(float(row[c]), 4))
                              for c in feature_cols},
                )
    metrics = compute_metrics(equity, weekly_returns, turnovers)
    return {"metrics": metrics, "equity": equity, "equity_dates": equity_dates,
            "weekly_returns": weekly_returns, "ledger": trader.ledger,
            "veto_log": gate.veto_log, "turnovers": turnovers}


def run_buy_and_hold(feat: pd.DataFrame, start, end,
                     capital: float = 100_000.0) -> dict:
    """Equal-weight buy & hold of all stocks, bought once at start."""
    dates = _rebalance_dates(feat, start, end)
    if not dates:
        return {"metrics": compute_metrics([capital], []), "equity": [capital],
                "equity_dates": []}
    first = feat[feat["date"] == dates[0]]
    tickers = list(first["ticker"])
    w = 1.0 / len(tickers)
    equity, weekly, eq_dates = [capital], [], [dates[0] - pd.Timedelta(days=1)]
    value = capital * (1 - COST_BPS / 10_000)  # one entry cost
    for date in dates:
        today = feat[feat["date"] == date]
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
    """Classic baseline: every week buy top-k by 60-day momentum."""
    trader = PaperTrader(capital=capital, cost_bps=COST_BPS)
    gate = RiskGate()
    gate.peak_equity = capital
    dates = _rebalance_dates(feat, start, end)
    weekly, turnovers, equity = [], [], [capital]
    eq_dates = [dates[0] - pd.Timedelta(days=1)] if dates else []
    for date in dates:
        today = feat[feat["date"] == date].dropna(subset=["ret_60"])
        ranked = today.nlargest(top_k, "ret_60")
        proposed = {t: 1.0 / len(ranked) for t in ranked["ticker"]} if len(ranked) else {}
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

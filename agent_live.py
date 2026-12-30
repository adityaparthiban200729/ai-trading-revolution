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
from market_calendar import (IST, is_trading_day, market_status,
                             next_trading_day)
from data import latest_intraday_prices, load_data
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
    feature_cols = FEATURE_SETS[genome["feature_set"]]
    # At market open the newest daily bar can be partial (e.g. stocks
    # present but the index bar missing, so index features are NaN for
    # every name). Signals are daily, so use the latest date with
    # complete features instead of failing the tick.
    latest = None
    for date in sorted(feat["date"].unique(), reverse=True):
        if not feat[feat["date"] == date].dropna(
                subset=feature_cols).empty:
            latest = date
            break
    if latest is None:
        raise RuntimeError("no features available for latest date")
    today, preds = _predict(feat, genome, feature_cols,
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
    # Latest daily close per stock can be newer than the signals date
    # (partial bar at market open); execution should use that price.
    stocks = df[df["ticker"] != "^NSEI"].sort_values("date")
    latest_rows = stocks.groupby("ticker").tail(1)
    latest_prices = dict(zip(latest_rows["ticker"],
                             latest_rows["close"].astype(float)))
    latest_price_date = str(pd.Timestamp(
        latest_rows["date"].max()).date())
    for s in signals:
        if s["ticker"] in latest_prices:
            s["last_price"] = round(latest_prices[s["ticker"]], 2)
    return {
        "as_of": str(pd.Timestamp(latest).date()),
        "data_source": source,
        "genome": genome,
        "index_vs_200dma_pct": (round(float(idx_dist) * 100, 2)
                                if pd.notna(idx_dist) else None),
        "signals": signals,
        "_today": today,
        "_latest_prices": latest_prices,
        "_latest_price_date": latest_price_date,
    }


def queue_fresh_signal(broker: DemoBroker, weights: dict, vols: dict,
                       signal_date, trade_date, reason: str,
                       blocked_replacement_buys: list | None = None,
                       executed_signal_date=None) -> dict | None:
    """Queue today's fresh signal for the next trading day.

    Bug found 2026-12-29 (preflight, before the expiry tick): when a
    queued T+1 target executed, agent_tick returned without queueing
    that day's fresh signal at all. The fresh signal was silently
    dropped, the next tick executed a two-trading-day-old target
    (or a deferred rotation), and that day's signal was dropped too
    — the daily pipeline rebalanced on stale targets every other
    day. A fresher signal also supersedes a paired-rotation deferral
    queued during today's execution: it already contains today's
    information, so executing the stale deferred target tomorrow
    instead would trade on older data for no benefit.
    """
    from datetime import date as _date
    def _d(v):
        return v if isinstance(v, _date) else _date.fromisoformat(str(v)[:10])
    signal_date, trade_date = _d(signal_date), _d(trade_date)
    if executed_signal_date is not None and \
            signal_date <= _d(executed_signal_date):
        return None  # same/older signal already executed today
    pending = broker.state.get("pending_rebalance")
    if pending and _d(pending["signal_date"]) >= signal_date:
        return None  # an equally fresh target is already queued
    # Earliest execution: T+1 from the signal, and never today if a
    # rebalance already ran today (one rebalance per trading day).
    earliest = max(next_trading_day(signal_date),
                   next_trading_day(trade_date)
                   if executed_signal_date is not None
                   else next_trading_day(signal_date))
    superseded = None
    if pending:
        superseded = {
            "signal_date": pending["signal_date"],
            "deferred_rotation": bool(pending.get("deferred_rotation")),
        }
        broker._log(
            f"Fresh signal {signal_date} supersedes queued target "
            f"from {pending['signal_date']}"
            + (" (deferred rotation)" if superseded["deferred_rotation"]
               else "")
            + f"; executes {earliest} (no look-ahead)")
    queued = broker.queue_rebalance(
        weights, vols, signal_date.isoformat(), reason,
        blocked_replacement_buys=blocked_replacement_buys,
        execute_on_or_after=earliest.isoformat())
    queued["superseded"] = superseded
    return queued


def supersede_stale_pending(broker: DemoBroker, signal_date,
                            trade_date) -> dict | None:
    """Drop a queued target a fresher, T+1-eligible signal replaces.

    Morning-tick pipeline (declared 2026-12-29): at 09:40 the
    latest complete daily signal is yesterday's. If a deferred
    rotation from two days ago is queued and yesterday's fresh
    signal can already trade today, executing the stale deferred
    target first would push the fresh signal another day out.
    The fresh target already contains the newer information (and
    the deferred rotation if it is still wanted), so it executes
    today and the stale queue is dropped, logged.
    """
    from datetime import date as _date
    def _d(v):
        return v if isinstance(v, _date) else _date.fromisoformat(str(v)[:10])
    signal_date, trade_date = _d(signal_date), _d(trade_date)
    pending = broker.state.get("pending_rebalance")
    if not pending:
        return None
    if signal_date <= _d(pending["signal_date"]):
        return None
    if trade_date < next_trading_day(signal_date):
        return None  # fresh signal not tradable yet; keep queue
    broker.state["pending_rebalance"] = None
    broker._log(
        f"Fresh signal {signal_date} supersedes queued target from "
        f"{pending['signal_date']}"
        + (" (deferred rotation)" if pending.get("deferred_rotation")
           else "")
        + f"; executes {trade_date} (no look-ahead)")
    broker._save()
    return {"signal_date": pending["signal_date"],
            "deferred_rotation": bool(pending.get("deferred_rotation"))}


def effective_trade_datetime(price_dt, now=None):
    """Execution timestamp for session/expiry guards.

    Declared 2026-12-29 (morning-tick preflight): the daily tick
    moved from ~16:38 to ~09:40 IST so the Tuesday expiry
    no-new-buys-after-14:00 rule stops blocking every Tuesday.
    But guards judged on the PRICE timestamp alone would defeat
    that: at 09:40 Yahoo intraday (~15m delayed) can still show
    yesterday's last bar, and the daily-price fallback stamps
    today 15:30 — a future time that re-triggers the expiry block
    and leaves a due queued rotation unexecuted for another day.

    Rule: when the tick actually runs inside today's session, the
    execution time is the run time if the price stamp is from an
    earlier day (stale feed; prices still reported with their real
    timestamp) or later today (15:30 daily stamp). A fresh
    in-session price stamp is kept as-is. Outside the session the
    price stamp still governs, so a post-close run valuing at the
    15:30 close models a close fill and stale weekend prices
    never trade.
    """
    from datetime import datetime
    now = now or datetime.now(IST)
    if now.tzinfo is None:
        now = now.replace(tzinfo=IST)
    else:
        now = now.astimezone(IST)
    if price_dt.tzinfo is None:
        price_dt = price_dt.replace(tzinfo=IST)
    else:
        price_dt = price_dt.astimezone(IST)
    if market_status(now)["in_session"] and (
            price_dt.date() < now.date() or price_dt > now):
        return now
    return price_dt


def agent_tick(broker: DemoBroker, now=None) -> dict:
    """One live demo tick: signals -> target weights -> paper orders."""
    genome = load_genome()
    sig = latest_signals(genome)
    today = sig.pop("_today")
    latest_prices = sig.pop("_latest_prices", {})
    latest_price_date = sig.pop("_latest_price_date", sig["as_of"])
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
    # Screener.in fundamentals overlay (live only, never backtest):
    # block NEW buys with quality <35, flag holdings <25 for review.
    # Any failure here must not crash the tick -> no filter.
    fund_report = {"enabled": os.environ.get("FUNDAMENTALS_FILTER") != "0"}
    blocked_replacements = []
    try:
        from data import TICKERS
        from fundamentals import apply_quality_filter, get_fundamentals
        fund = get_fundamentals(TICKERS)
        fund_report.update({
            "as_of": fund.get("as_of"), "source": fund.get("source"),
            "warnings": fund.get("warnings", [])})
        if fund_report["enabled"]:
            filtered = apply_quality_filter(chosen, passing, current,
                                            fund)
            chosen = filtered["chosen"]
            fund_report.update(filtered)
            if filtered.get("unfilled_slots"):
                blocked_replacements = filtered[
                    "blocked_new_buys"][:filtered["unfilled_slots"]]
        for s in sig["signals"]:
            c = fund.get("companies", {}).get(
                s["ticker"].replace(".NS", ""), {})
            s["quality_score"] = c.get("score")
    except Exception as exc:  # noqa: BLE001 - overlay never crashes tick
        fund_report["error"] = f"{type(exc).__name__}: {exc}"
    vols = dict(zip(today["ticker"], today["vol_20"].fillna(0)))
    prices = dict(zip(today["ticker"], today["close"].astype(float)))
    prices.update(latest_prices)
    # Execute/value at the latest intraday price, not yesterday's close,
    # so the 9:15/11:00/13:00/15:00 demo ticks see the moving market.
    # But never let a stale intraday bar (e.g. last session's close at
    # 09:15, before today's delayed bars arrive) overwrite a newer
    # daily price.
    intraday, price_as_of = latest_intraday_prices(list(prices))
    if intraday and price_as_of and \
            str(price_as_of)[:10] < latest_price_date:
        intraday, price_as_of = {}, None
    prices.update(intraday)
    for s in sig["signals"]:
        if s["ticker"] in intraday:
            s["last_price"] = round(intraday[s["ticker"]], 2)
    if not intraday:
        price_as_of = latest_price_date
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
    # Price timestamp drives the session/expiry guards (IST). Daily
    # fallback prices are stamped at the 15:30 close they represent.
    from datetime import datetime, time as dtime
    if intraday and price_as_of:
        trade_dt = price_as_of if isinstance(price_as_of, datetime) \
            else datetime.fromisoformat(str(price_as_of))
        if trade_dt.tzinfo is None:
            trade_dt = trade_dt.replace(tzinfo=IST)
    else:
        trade_dt = datetime.combine(
            datetime.fromisoformat(str(price_as_of or sig["as_of"])[:10]).date(),
            dtime(15, 30), tzinfo=IST)
    # Morning tick: a stale/future price stamp must not move the
    # execution out of today's session (see effective_trade_datetime).
    trade_dt = effective_trade_datetime(trade_dt, now=now)
    trade_date = trade_dt.date()
    signal_date = datetime.fromisoformat(sig["as_of"][:10]).date()
    reason = (f"agent tick, signals as of {sig['as_of']}, "
              f"prices as of {price_as_of or sig['as_of']}")
    # 0) A fresher T+1-eligible signal supersedes a stale queued
    #    target (morning pipeline; see supersede_stale_pending).
    supersede_stale_pending(broker, signal_date, trade_date)
    # 1) Execute yesterday's queued target first (T+1, no look-ahead).
    pending_before = broker.state.get("pending_rebalance") or {}
    orders = broker.execute_pending(
        prices, trade_date, trade_datetime=trade_dt,
        price_as_of=price_as_of or sig["as_of"])
    queued = None
    if orders is not None:
        # 2) Queue today's fresh signal for tomorrow. Without this it
        #    was silently dropped whenever a pending target executed
        #    (see queue_fresh_signal). It also supersedes any
        #    paired-rotation deferral queued during step 1.
        queued = queue_fresh_signal(
            broker, weights, vols, signal_date, trade_date, reason,
            blocked_replacement_buys=blocked_replacements,
            executed_signal_date=pending_before.get("signal_date"))
    if orders is None:
        if trade_date >= next_trading_day(signal_date):
            # Signal is at least one trading day old: trade it now.
            orders = broker.rebalance_to_weights(
                weights, prices, vols, reason=reason,
                signal_date=sig["as_of"], trade_date=trade_date,
                trade_datetime=trade_dt,
                blocked_replacement_buys=blocked_replacements)
        else:
            # Signal uses today's data: queue for next trading day and
            # mark-to-market only this tick (broker guard enforces).
            queued = broker.queue_rebalance(
                weights, vols, sig["as_of"], reason,
                blocked_replacement_buys=blocked_replacements)
            orders = broker.rebalance_to_weights(
                {p["ticker"]: p["weight_pct"] / 100
                 for p in broker.positions()},
                prices, vols, reason=reason + " [MTM, signal queued T+1]",
                signal_date=sig["as_of"], trade_date=trade_date,
                trade_datetime=trade_dt)
    # News sentiment COLLECTION ONLY (declared 2026-12-30): log
    # point-in-time headlines daily so a future sentiment feature
    # can be validated honestly. Never used in trading; failure
    # here must never crash the tick.
    news_report = {"enabled": os.environ.get("NEWS_COLLECTION") != "0",
                   "used_in_trading": False}
    try:
        from data import TICKERS as _NEWS_TICKERS
        from news_sentiment import collect_news, daily_aggregate
        news_report.update(collect_news(_NEWS_TICKERS))
        news_report["today_aggregate"] = daily_aggregate()
    except Exception as exc:  # noqa: BLE001 - collection never crashes tick
        news_report["error"] = f"{type(exc).__name__}: {exc}"
    return {
        "news_collection": news_report,
        "as_of": sig["as_of"], "data_source": sig["data_source"],
        "price_as_of": price_as_of,
        "price_source": ("yfinance 5m intraday (~15m delayed)"
                         if intraday else
                         "yfinance daily latest (intraday stale/unavailable)"),
        "target_weights": {t: round(w, 4) for t, w in weights.items()},
        "signal_date": sig["as_of"],
        "execution_date": trade_date.isoformat(),
        "execution_datetime_ist": trade_dt.isoformat(),
        "queued_for_next_trading_day": (
            queued is not None
            or broker.state.get("pending_rebalance") is not None),
        "is_trading_day": is_trading_day(trade_date),
        "orders_placed": orders,
        "execution_report": getattr(broker, "last_execution_report", None),
        "fundamentals": fund_report,
        "account": broker.account(),
        "positions": broker.positions(),
        "top_signals": sig["signals"][:10],
    }

"""Tests for the daily signal pipeline in the live DEMO agent.

Bug (found by preflight simulation 2026-12-29 morning, before the
expiry tick): when a queued T+1 target executed, agent_tick never
queued that day's fresh signal. Tue 2026-12-29 would execute/defer
the Mon 2026-12-28 target and silently drop the Tue signal; Wed
would execute the two-trading-day-old Mon target and drop the Wed
signal. The daily pipeline rebalanced on stale targets.

Fix: after executing a pending target, queue the fresh signal for
the next trading day (queue_fresh_signal). A fresher signal
supersedes a paired-rotation deferral queued during execution.

Copy state files in a temp dir only; never touches the real
demo_account.json. Run: .venv/bin/python test_signal_pipeline.py
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime

from agent_live import queue_fresh_signal
from broker import DemoBroker
from market_calendar import IST
from test_paired_rotation import POSITIONS, PRICES, TARGET

RESULTS = {}
TUE = datetime(2026, 12, 29, 15, 30, tzinfo=IST)   # NIFTY expiry
WED = datetime(2026, 12, 30, 15, 30, tzinfo=IST)


def seeded(tmp, name):
    path = os.path.join(tmp, name)
    if os.path.exists(path):
        os.remove(path)
    b = DemoBroker(path)
    b.state["positions"] = {t: dict(p) for t, p in POSITIONS.items()}
    b.state["cash"] = 0.0
    b.state["last_prices"] = dict(PRICES)
    b.state["status"] = "running"
    b.queue_rebalance(dict(TARGET), {}, "2026-12-28", "queued rotation")
    return b


def main() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        # 1. Expiry Tue: Mon target defers (0 orders), then the fresh
        #    Tue signal is queued and supersedes the deferral.
        b = seeded(tmp, "expiry.json")
        orders = b.execute_pending(PRICES, "2026-12-29",
                                   trade_datetime=TUE)
        assert not [o for o in orders if o["status"] == "FILLED"]
        assert b.state["pending_rebalance"]["deferred_rotation"] is True
        fresh = dict(TARGET)  # Tue signal happens to agree: LT -> UltraTech
        queued = queue_fresh_signal(
            b, fresh, {}, "2026-12-29", "2026-12-29", "Tue signal",
            executed_signal_date="2026-12-28")
        assert queued is not None
        assert queued["superseded"] == {
            "signal_date": "2026-12-28", "deferred_rotation": True}
        pending = b.state["pending_rebalance"]
        assert pending["signal_date"] == "2026-12-29", pending
        assert pending["execute_on_or_after"] == "2026-12-30", pending
        assert not pending.get("deferred_rotation")
        assert any("supersedes queued target" in a["message"]
                   for a in b.state["activity"])
        RESULTS["tue_expiry"] = {
            "orders": 0, "holdings": len(b.state["positions"]),
            "pending_signal": pending["signal_date"],
            "executes": pending["execute_on_or_after"],
            "superseded": queued["superseded"]}

        # 2. Wed: the fresh Tue target executes (both legs), and the
        #    Wed signal is queued for Thu instead of being dropped.
        #    Order reasons stamp the EXECUTION prices (2026-12-30
        #    mistake review: Wed fills at fresh prices were labelled
        #    with the queue-time Tue 15:25 price stamp).
        orders = b.execute_pending(
            PRICES, "2026-12-30", trade_datetime=WED,
            price_as_of="2026-12-30 09:40:00+05:30")
        filled = [o for o in orders if o["status"] == "FILLED"]
        assert [(o["side"], o["ticker"]) for o in filled] == [
            ("SELL", "LT.NS"), ("BUY", "ULTRACEMCO.NS")], filled
        assert all(o["reason"] == (
            "agent tick, signals as of 2026-12-29, prices as of "
            "2026-12-30 09:40:00+05:30 [queued T+1 execution]")
            for o in filled), filled
        queued = queue_fresh_signal(
            b, fresh, {}, "2026-12-30", "2026-12-30", "Wed signal",
            executed_signal_date="2026-12-29")
        assert queued is not None and queued["superseded"] is None
        assert b.state["pending_rebalance"]["signal_date"] == "2026-12-30"
        assert b.state["pending_rebalance"][
            "execute_on_or_after"] == "2026-12-31"
        RESULTS["wed"] = {
            "orders": [(o["side"], o["ticker"]) for o in filled],
            "pending_signal": "2026-12-30", "executes": "2026-12-31"}

        # 3. Same signal re-tick: never re-queued (no churn loop).
        assert queue_fresh_signal(
            b, fresh, {}, "2026-12-30", "2026-12-30", "Wed again",
            executed_signal_date="2026-12-30") is None
        # 4. Older signal than the queued one: ignored.
        assert queue_fresh_signal(
            b, fresh, {}, "2026-12-29", "2026-12-30", "stale",
            executed_signal_date="2026-12-28") is None
        RESULTS["guards"] = "same/older signal not re-queued"

    RESULTS["all_passed"] = True
    return RESULTS


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

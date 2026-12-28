"""Tests for paired-rotation deferral in the live DEMO broker.

Bug (found by simulation 2026-12-28 evening): the queued T+1
rotation sell LT ~Rs 13k -> buy UltraTech ~Rs 10.1k would
half-execute at the Tue 2026-12-29 expiry tick — expiry rule
blocks the new buy after 14:00, the full-exit sell still fills,
~Rs 13k idle cash in 7 holdings.

Rule: blocked replacement new buy (expiry / fundamentals with no
passing replacement / circuit / cooldown) defers the paired
full-exit sell to the next trading day and queues the whole
rotation; risk-gate-forced sells never defer.

All on COPY state files in a temp dir (synthetic snapshot of the
2026-12-28 account); never touches the real demo_account.json.
Run: .venv/bin/python test_paired_rotation.py
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime

import broker as broker_mod
from broker import DemoBroker
from market_calendar import IST

RESULTS = {}

# 2026-12-28 snapshot: 8 holdings, cash ~0, queued target rotates
# LT (full exit) -> ULTRACEMCO (new buy, 10.16% target).
POSITIONS = {
    "KOTAKBANK.NS": {"qty": 21.0808, "avg_price": 510.0},
    "BHARTIARTL.NS": {"qty": 4.7617, "avg_price": 1940.0},
    "MARUTI.NS": {"qty": 1.2203, "avg_price": 13231.0},
    "NESTLEIND.NS": {"qty": 11.0463, "avg_price": 1281.5},
    "RELIANCE.NS": {"qty": 11.0238, "avg_price": 1228.8},
    "ASIANPAINT.NS": {"qty": 4.6826, "avg_price": 2460.0},
    "HINDUNILVR.NS": {"qty": 5.2796, "avg_price": 2133.6},
    "LT.NS": {"qty": 3.0834, "avg_price": 4217.9},
}
PRICES = {
    "KOTAKBANK.NS": 515.55, "BHARTIARTL.NS": 1941.5,
    "MARUTI.NS": 13150.0, "NESTLEIND.NS": 1288.1,
    "RELIANCE.NS": 1228.2, "ASIANPAINT.NS": 2470.7,
    "HINDUNILVR.NS": 2144.5, "LT.NS": 4220.0,
    "ULTRACEMCO.NS": 11789.0,
}
TARGET = {
    "RELIANCE.NS": 0.141013642509574, "NESTLEIND.NS": 0.14436704053292404,
    "MARUTI.NS": 0.16712217402443452, "ASIANPAINT.NS": 0.12011932601149153,
    "BHARTIARTL.NS": 0.0962515861379345, "HINDUNILVR.NS": 0.11609030746223414,
    "KOTAKBANK.NS": 0.11344944956187157, "ULTRACEMCO.NS": 0.10158647375953578,
}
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
        # 1. BEFORE (rule off): expiry tick half-executes.
        broker_mod.PAIRED_ROTATION_DEFERRAL = False
        try:
            b = seeded(tmp, "before.json")
            orders = b.execute_pending(PRICES, "2026-12-29",
                                       trade_datetime=TUE)
        finally:
            broker_mod.PAIRED_ROTATION_DEFERRAL = True
        filled = [o for o in orders if o["status"] == "FILLED"]
        assert len(filled) == 1 and filled[0]["ticker"] == "LT.NS", filled
        assert "ULTRACEMCO.NS" not in b.state["positions"]
        assert len(b.state["positions"]) == 7
        RESULTS["before_tue"] = {
            "orders": [(o["side"], o["ticker"], o["value_inr"])
                       for o in filled],
            "cash_inr": round(b.state["cash"], 2),
            "holdings": len(b.state["positions"]),
        }

        # 2. AFTER (rule on): both legs deferred, 8 holdings kept,
        #    rotation queued for Wednesday, deferral logged.
        b = seeded(tmp, "after.json")
        orders = b.execute_pending(PRICES, "2026-12-29",
                                   trade_datetime=TUE)
        assert not [o for o in orders if o["status"] == "FILLED"], orders
        assert len(b.state["positions"]) == 8
        assert "LT.NS" in b.state["positions"]
        assert round(b.state["cash"], 2) == 0.0
        rep = b.last_execution_report
        assert rep["skipped"]["paired_rotation_deferred"] == 1, rep
        assert rep["skipped"]["expiry_no_new_buys"] == 1, rep
        assert rep["deferred_rotations"][0]["sell_ticker"] == "LT.NS"
        assert rep["deferred_rotations"][0]["buy_ticker"] == \
            "ULTRACEMCO.NS"
        assert rep["rotation_deferred_until"] == "2026-12-30"
        pending = b.state["pending_rebalance"]
        assert pending["execute_on_or_after"] == "2026-12-30"
        assert pending["deferred_rotation"] is True
        assert any("deferred to 2026-12-30" in a["message"]
                   for a in b.state["activity"])
        RESULTS["after_tue"] = {
            "orders": 0, "cash_inr": round(b.state["cash"], 2),
            "holdings": len(b.state["positions"]),
            "deferred": rep["deferred_rotations"],
        }

        # 3. Same-day re-tick cannot execute the deferred rotation.
        assert b.execute_pending(PRICES, "2026-12-29",
                                 trade_datetime=TUE) is None

        # 4. Wednesday: whole rotation executes (sell + buy).
        orders = b.execute_pending(PRICES, "2026-12-30",
                                   trade_datetime=WED)
        filled = [o for o in orders if o["status"] == "FILLED"]
        assert [(o["side"], o["ticker"]) for o in filled] == [
            ("SELL", "LT.NS"), ("BUY", "ULTRACEMCO.NS")], filled
        assert len(b.state["positions"]) == 8
        assert "ULTRACEMCO.NS" in b.state["positions"]
        assert "LT.NS" not in b.state["positions"]
        assert b.state["pending_rebalance"] is None
        RESULTS["after_wed"] = {
            "orders": [(o["side"], o["ticker"], o["value_inr"],
                        o["cost_inr"]) for o in filled],
            "cash_inr": round(b.state["cash"], 2),
            "holdings": len(b.state["positions"]),
        }

        # 5. Risk-forced sell NEVER defers: LT at stop-loss level
        #    (price <= -12% vs avg cost) sells on expiry day even
        #    though the replacement buy is blocked.
        b = seeded(tmp, "forced.json")
        b.state["positions"]["LT.NS"]["avg_price"] = 5000.0  # -15.6%
        b._save()
        orders = b.execute_pending(PRICES, "2026-12-29",
                                   trade_datetime=TUE)
        filled = [o for o in orders if o["status"] == "FILLED"]
        assert any(o["ticker"] == "LT.NS" and o["side"] == "SELL"
                   for o in filled), filled
        assert b.last_execution_report["skipped"][
            "paired_rotation_deferred"] == 0
        RESULTS["risk_forced_sell"] = "executed on expiry day, not deferred"

        # 6. Fundamentals block with no passing replacement also
        #    defers the paired sell (non-expiry day).
        b = seeded(tmp, "fund.json")
        b.state["pending_rebalance"] = None
        orders = b.rebalance_to_weights(
            {t: w for t, w in TARGET.items()
             if t != "ULTRACEMCO.NS"},
            PRICES, {}, reason="fundamentals test",
            signal_date="2026-12-28", trade_date="2026-12-30",
            trade_datetime=WED,
            blocked_replacement_buys=[{
                "ticker": "ULTRACEMCO.NS",
                "reason": "new buy blocked: quality 20 < 35"}])
        assert not [o for o in orders
                    if o["ticker"] == "LT.NS"
                    and o["status"] == "FILLED"], orders
        assert "LT.NS" in b.state["positions"]
        assert b.last_execution_report["skipped"][
            "paired_rotation_deferred"] == 1
        assert b.state["pending_rebalance"]["execute_on_or_after"] == \
            "2026-12-31"
        RESULTS["fundamentals_block"] = "paired sell deferred to 2026-12-31"

    RESULTS["all_passed"] = True
    return RESULTS


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

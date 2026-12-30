"""Tests for Indian-market realism in the live DEMO broker.

Covers: real delivery cost stack (Rs 1L round trip = Rs 237.82),
DP charge once per scrip per day, flat15 comparison flag, NSE
holiday/weekend/session guards, Tuesday expiry flag + no-new-buys
after 14:00, gap slippage >5%, circuit sell-block >10%, and the
T+1 no-look-ahead queue. All on COPY state files in a temp dir;
never touches the real demo_account.json.
Run: .venv/bin/python test_india_realism.py
"""
from __future__ import annotations

import json
import os
import tempfile
from datetime import date, datetime

from broker import DemoBroker
from india_costs import delivery_cost, round_trip_cost
from market_calendar import IST, is_expiry_day, is_trading_day, market_status

RESULTS = {}


def fresh_broker(tmp, name="copy.json", **kw):
    path = os.path.join(tmp, name)
    if os.path.exists(path):
        os.remove(path)
    return DemoBroker(path, **kw)


def seed_positions(broker, positions, cash=0.0, last_prices=None):
    broker.state["positions"] = positions
    broker.state["cash"] = cash
    broker.state["last_prices"] = last_prices or {
        t: p["avg_price"] for t, p in positions.items()}
    broker.state["status"] = "running"
    broker._save()


def main() -> dict:
    # 1. Cost stack: Rs 1L round trip = Rs 237.82 (research report).
    rt = round_trip_cost(100_000)
    assert abs(rt - 237.82) < 0.01, rt
    assert abs(delivery_cost(100_000, "BUY")["total"] - 118.74) < 0.01
    assert abs(delivery_cost(100_000, "SELL")["total"] - 119.08) < 0.01
    RESULTS["round_trip_1L_inr"] = round(rt, 2)
    RESULTS["flat15_round_trip_1L_inr"] = round(
        round_trip_cost(100_000, "flat15"), 2)

    # 2. Calendar guards.
    assert not is_trading_day(date(2026, 12, 25))       # Christmas Fri
    assert not is_trading_day(date(2026, 12, 26))       # Saturday
    assert is_trading_day(date(2026, 12, 28))           # Monday
    assert is_expiry_day(date(2026, 12, 29))            # Tuesday
    assert is_expiry_day(date(2027, 1, 25))             # Tue 26th holiday
    assert not is_trading_day(date(2027, 1, 26))        # Republic Day
    assert not market_status(datetime(2026, 12, 28, 16, 0, tzinfo=IST))["in_session"]
    assert market_status(datetime(2026, 12, 28, 10, 0, tzinfo=IST))["in_session"]
    RESULTS["calendar"] = "holiday/weekend/expiry/session ok"

    with tempfile.TemporaryDirectory() as tmp:
        # 3. DP charged once per scrip per day, again next day.
        b = fresh_broker(tmp)
        seed_positions(b, {"RELIANCE.NS": {"qty": 100.0, "avg_price": 1000.0}},
                       cash=0.0)
        o1 = b.place_order("RELIANCE.NS", "SELL", 10, 1000.0,
                           trade_date="2026-12-28")
        o2 = b.place_order("RELIANCE.NS", "SELL", 10, 1000.0,
                           trade_date="2026-12-28")
        o3 = b.place_order("RELIANCE.NS", "SELL", 10, 1000.0,
                           trade_date="2026-12-29")
        assert o1["cost_breakdown"]["dp_charge"] == 15.34
        assert o2["cost_breakdown"]["dp_charge"] == 0.0
        assert o3["cost_breakdown"]["dp_charge"] == 15.34
        RESULTS["dp_once_per_scrip_day"] = [o1["cost_inr"], o2["cost_inr"],
                                            o3["cost_inr"]]

        # 4. flat15 flag still available for comparison.
        bf = fresh_broker(tmp, "flat.json", cost_model="flat15")
        seed_positions(bf, {"RELIANCE.NS": {"qty": 100.0,
                                            "avg_price": 1000.0}})
        of = bf.place_order("RELIANCE.NS", "SELL", 100, 1000.0,
                            trade_date="2026-12-28")
        # fill at quote-5bps (realistic fills): 15bps of Rs 99,950
        assert of["price"] == 999.50
        assert of["cost_inr"] == 149.93 and of["cost_breakdown"]["model"] == "flat15"
        RESULTS["flat15_sell_1L_inr"] = of["cost_inr"]

        # 5. Holiday tick = mark-to-market only, zero orders.
        b = fresh_broker(tmp, "hol.json")
        seed_positions(b, {"RELIANCE.NS": {"qty": 50.0, "avg_price": 1000.0}},
                       cash=50000.0)
        orders = b.rebalance_to_weights(
            {"TCS.NS": 0.5, "RELIANCE.NS": 0.5},
            {"RELIANCE.NS": 1000.0, "TCS.NS": 3000.0}, {},
            reason="holiday test", signal_date="2026-12-24",
            trade_date="2026-12-25",
            trade_datetime=datetime(2026, 12, 25, 10, 0, tzinfo=IST))
        assert not [o for o in orders if o["status"] == "FILLED"]
        assert b.last_execution_report["market_closed"] is True
        RESULTS["holiday_tick_orders"] = 0

        # 6. After-hours price timestamp = MTM only.
        orders = b.rebalance_to_weights(
            {"TCS.NS": 0.5, "RELIANCE.NS": 0.5},
            {"RELIANCE.NS": 1000.0, "TCS.NS": 3000.0}, {},
            reason="after hours", signal_date="2026-12-24",
            trade_date="2026-12-28",
            trade_datetime=datetime(2026, 12, 28, 16, 38, tzinfo=IST))
        assert not [o for o in orders if o["status"] == "FILLED"]
        RESULTS["after_hours_tick_orders"] = 0

        # 7. Expiry Tuesday after 14:00: no NEW buys, flag in report.
        b = fresh_broker(tmp, "exp.json")
        seed_positions(b, {"RELIANCE.NS": {"qty": 100.0,
                                           "avg_price": 1000.0}}, cash=0.0)
        orders = b.rebalance_to_weights(
            {"RELIANCE.NS": 0.5, "TCS.NS": 0.5},
            {"RELIANCE.NS": 1000.0, "TCS.NS": 3000.0}, {},
            reason="expiry test", signal_date="2026-12-28",
            trade_date="2026-12-29",
            trade_datetime=datetime(2026, 12, 29, 14, 30, tzinfo=IST))
        rep = b.last_execution_report
        assert rep["expiry_day"] is True
        assert rep["skipped"]["expiry_no_new_buys"] == 1
        assert not [o for o in orders
                    if o["ticker"] == "TCS.NS" and o["status"] == "FILLED"]
        RESULTS["expiry_after_1400_new_buys"] = 0

        # 8. Circuit-like >10% move blocks the sell; >5% gap adds
        #    10 bps adverse slippage to fills that do happen.
        b = fresh_broker(tmp, "gap.json")
        seed_positions(
            b, {"RELIANCE.NS": {"qty": 50.0, "avg_price": 1000.0},
                "TCS.NS": {"qty": 10.0, "avg_price": 3000.0}},
            cash=20000.0,
            last_prices={"RELIANCE.NS": 1000.0, "TCS.NS": 3000.0})
        orders = b.rebalance_to_weights(
            {"TCS.NS": 0.6, "INFY.NS": 0.4},
            {"RELIANCE.NS": 880.0, "TCS.NS": 3000.0, "INFY.NS": 1500.0},
            {}, reason="circuit test", signal_date="2026-12-24",
            trade_date="2026-12-28",
            trade_datetime=datetime(2026, 12, 28, 10, 0, tzinfo=IST))
        rep = b.last_execution_report
        assert rep["skipped"]["circuit_block"] == 1, rep
        assert "RELIANCE.NS" in b.state["positions"]  # sell blocked
        RESULTS["circuit_block"] = rep["blocked"]

        b = fresh_broker(tmp, "slip.json")
        seed_positions(b, {}, cash=100000.0,
                       last_prices={"INFY.NS": 1500.0})
        orders = b.rebalance_to_weights(
            {"INFY.NS": 0.2}, {"INFY.NS": 1600.0}, {},  # +6.7% gap
            reason="slippage test", signal_date="2026-12-24",
            trade_date="2026-12-28",
            trade_datetime=datetime(2026, 12, 28, 10, 0, tzinfo=IST))
        filled = [o for o in orders if o["status"] == "FILLED"]
        # 10bps gap + 5bps declared spread (realistic fills 2026-12-30)
        assert filled and filled[0]["gap_slippage_bps"] == 10.0
        assert filled[0]["spread_bps"] == 5.0
        assert filled[0]["slippage_bps"] == 15.0
        assert filled[0]["quote_price"] == 1600.0
        assert filled[0]["price"] == round(1600 * 1.0015, 2)
        RESULTS["gap_slippage_fill_price"] = filled[0]["price"]

        # 9. No look-ahead: same-day signal blocked; queued target
        #    executes next trading day only.
        b = fresh_broker(tmp, "t1.json")
        seed_positions(b, {}, cash=100000.0)
        orders = b.rebalance_to_weights(
            {"INFY.NS": 0.2}, {"INFY.NS": 1500.0}, {},
            reason="lookahead test", signal_date="2026-12-28",
            trade_date="2026-12-28",
            trade_datetime=datetime(2026, 12, 28, 15, 30, tzinfo=IST))
        assert not [o for o in orders if o["status"] == "FILLED"]
        assert b.last_execution_report["lookahead_blocked"] is True
        b.queue_rebalance({"INFY.NS": 0.2}, {}, "2026-12-28", "queued")
        assert b.execute_pending({"INFY.NS": 1500.0}, "2026-12-28") is None
        orders = b.execute_pending(
            {"INFY.NS": 1520.0}, "2026-12-29",
            trade_datetime=datetime(2026, 12, 29, 9, 20, tzinfo=IST))
        filled = [o for o in orders if o["status"] == "FILLED"]
        assert filled and filled[0]["ticker"] == "INFY.NS"
        assert b.state["pending_rebalance"] is None
        RESULTS["t1_queue"] = "blocked same-day, executed 2026-12-29"

    RESULTS["all_passed"] = True
    return RESULTS


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))

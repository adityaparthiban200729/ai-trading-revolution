"""Replay 2026-12-28's four live ticks through the new execution rules.

Reconstructs the demo account as it was before that day (orders 1-19),
then feeds each tick's actual post-tick target weights + order prices
into DemoBroker.rebalance_to_weights on a COPY state file. Compares
order count / costs vs the 35 orders actually placed that day.
Never touches the real demo_account.json.
Run: .venv/bin/python test_live_rules.py
"""
from __future__ import annotations

import json
import os
import tempfile

from broker import DemoBroker

HERE = os.path.dirname(os.path.abspath(__file__))
DAY = "2026-12-28"
# Tick boundaries in the real order log (ids) + equity after each tick.
TICKS = [(20, 28, 99399.20), (29, 36, 100093.30),
         (37, 45, 99799.67), (46, 54, 99801.18)]


def replay() -> dict:
    with open(os.path.join(HERE, "demo_account.json")) as f:
        real = json.load(f)
    orders = {o["id"]: o for o in real["orders"]}
    before = [orders[i] for lo, hi, _ in TICKS for i in range(lo, hi + 1)]

    # Account state before 2026-12-28: replay orders 1-19 from cash.
    positions, cash = {}, 100000.0
    for i in range(1, 20):
        o = orders[i]
        pos = positions.setdefault(o["ticker"], {"qty": 0.0, "avg_price": o["price"]})
        if o["side"] == "BUY":
            new_qty = pos["qty"] + o["quantity"]
            pos["avg_price"] = (pos["qty"] * pos["avg_price"]
                                + o["quantity"] * o["price"]) / new_qty
            pos["qty"] = new_qty
            cash -= o["value_inr"] + o["cost_inr"]
        else:
            pos["qty"] -= o["quantity"]
            cash += o["value_inr"] - o["cost_inr"]
            if pos["qty"] <= 1e-9:
                positions.pop(o["ticker"], None)

    # Prices carried forward from order prints; seed with avg prices.
    prices = {t: p["avg_price"] for t, p in positions.items()}
    state = {
        "status": "running", "cash": cash, "starting_cash": 100000.0,
        "positions": positions, "orders": [], "activity": [],
        "equity_history": [], "last_prices": dict(prices),
        "last_signals": [], "peak_equity": 100000.0,
        "created_at": "2026-12-27T00:00:00+00:00", "ticks": 0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "demo_copy.json")
        with open(path, "w") as f:
            json.dump(state, f)
        broker = DemoBroker(path)
        # Simulate actual post-tick holdings to derive target weights.
        sim_pos = {t: dict(p) for t, p in positions.items()}
        reports = []
        for lo, hi, equity in TICKS:
            for i in range(lo, hi + 1):
                o = orders[i]
                prices[o["ticker"]] = o["price"]
                pos = sim_pos.setdefault(o["ticker"],
                                         {"qty": 0.0, "avg_price": o["price"]})
                pos["qty"] += o["quantity"] if o["side"] == "BUY" else -o["quantity"]
                if pos["qty"] <= 1e-9:
                    sim_pos.pop(o["ticker"], None)
            weights = {t: p["qty"] * prices[t] / equity
                       for t, p in sim_pos.items()}
            placed = broker.rebalance_to_weights(
                weights, dict(prices), {}, reason="replay 2026-12-28 (signals 2026-12-24)",
                signal_date="2026-12-24", trade_date=DAY)
            reports.append({
                "tick_orders": len([o for o in placed
                                    if o["status"] == "FILLED"]),
                "tick_cost_inr": round(sum(o["cost_inr"] for o in placed
                                           if o["status"] == "FILLED"), 2),
                "report": broker.last_execution_report,
            })
        after_orders = [o for o in broker.state["orders"]
                        if o["status"] == "FILLED"]
        result = {
            "before": {"orders": len(before),
                       "cost_inr": round(sum(o["cost_inr"] for o in before), 2),
                       "tiny_orders_lt_500": sum(
                           1 for o in before if o["value_inr"] < 500)},
            "after": {"orders": len(after_orders),
                      "cost_inr": round(sum(o["cost_inr"]
                                            for o in after_orders), 2),
                      "tiny_orders_lt_500": sum(
                          1 for o in after_orders if o["value_inr"] < 500),
                      "lt_orders": [f"{o['side']} Rs {o['value_inr']:,.0f}"
                                    for o in after_orders
                                    if o["ticker"] == "LT.NS"],
                      "final_positions": sorted(broker.state["positions"]),
                      "cash_inr": round(broker.state["cash"], 2)},
            "ticks": reports,
        }
    assert result["after"]["orders"] < result["before"]["orders"]
    assert result["after"]["tiny_orders_lt_500"] == 0
    assert result["after"]["cost_inr"] < result["before"]["cost_inr"]
    return result


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2))

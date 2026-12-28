"""Real Indian delivery (CNC) cost stack for the live DEMO broker.

Declared 2026-12-28 from the Indian-market deep-research report
(~/workspace/research_notes/indian-market-trading-how-it-works-20261228-0944,
section 3; Zerodha charges verified live 2026-12-28 at
https://zerodha.com/charges). Replaces the flat 15 bps/side in the
LIVE demo only. The v4 backtest/OOS keeps its declared 15 bps/side
and is NOT rerun or retuned with this stack.

Delivery stack (Zerodha):
- Brokerage: Rs 0 (delivery)
- STT: 0.1% on buy AND sell value
- Stamp duty: 0.015% buy side only
- NSE transaction charge: 0.00307% of value, both sides
- SEBI charge: Rs 10 per crore (0.0001%), both sides
- GST: 18% on (brokerage + transaction + SEBI), NOT on STT/stamp
- DP charge: Rs 15.34 per scrip per day on delivery sells
  (charged once per ticker per day, however many sell orders)

Check: Rs 1,00,000 round trip = buy Rs 118.74 + sell Rs 119.08
= Rs 237.82 (0.238%), matching the research report.

Config flag: DemoBroker(cost_model="india_delivery") is the default;
cost_model="flat15" keeps the old flat 15 bps/side for comparison.
Env var DEMO_COST_MODEL overrides the default in api.py.
"""
from __future__ import annotations

STT_RATE = 0.001            # 0.1% both sides
STAMP_RATE = 0.00015        # 0.015% buy only
TXN_RATE = 0.0000307        # NSE 0.00307%
SEBI_RATE = 0.000001        # Rs 10 / crore
GST_RATE = 0.18
BROKERAGE_INR = 0.0         # Zerodha delivery
DP_CHARGE_INR = 15.34       # per scrip per day, sell side
FLAT_BPS = 15.0             # legacy comparison model


def delivery_cost(value_inr: float, side: str,
                  dp_already_charged: bool = False) -> dict:
    """Itemised delivery cost for one order. side: BUY | SELL."""
    side = side.upper()
    value = abs(float(value_inr))
    brokerage = BROKERAGE_INR
    stt = value * STT_RATE
    stamp = value * STAMP_RATE if side == "BUY" else 0.0
    txn = value * TXN_RATE
    sebi = value * SEBI_RATE
    gst = GST_RATE * (brokerage + txn + sebi)
    dp = DP_CHARGE_INR if (side == "SELL" and not dp_already_charged) else 0.0
    total = brokerage + stt + stamp + txn + sebi + gst + dp
    return {
        "model": "india_delivery",
        "brokerage": round(brokerage, 4),
        "stt": round(stt, 4),
        "stamp_duty": round(stamp, 4),
        "exchange_txn": round(txn, 4),
        "sebi": round(sebi, 4),
        "gst": round(gst, 4),
        "dp_charge": round(dp, 4),
        "total": round(total, 4),
    }


def flat_cost(value_inr: float, side: str,
              dp_already_charged: bool = False) -> dict:
    total = abs(float(value_inr)) * FLAT_BPS / 1e4
    return {"model": "flat15", "total": round(total, 4)}


def order_cost(value_inr: float, side: str, model: str = "india_delivery",
               dp_already_charged: bool = False) -> dict:
    if model == "flat15":
        return flat_cost(value_inr, side, dp_already_charged)
    return delivery_cost(value_inr, side, dp_already_charged)


def round_trip_cost(value_inr: float,
                    model: str = "india_delivery") -> float:
    """Buy then sell the same value (DP charged once on the sell)."""
    return (order_cost(value_inr, "BUY", model)["total"]
            + order_cost(value_inr, "SELL", model)["total"])


def buy_cost_fraction(model: str = "india_delivery") -> float:
    """Approx buy-side cost as a fraction of value (cash sizing)."""
    if model == "flat15":
        return FLAT_BPS / 1e4
    return delivery_cost(100_000.0, "BUY")["total"] / 100_000.0

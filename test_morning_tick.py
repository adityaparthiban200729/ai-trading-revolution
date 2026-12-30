"""Morning-tick preflight tests (copy accounts only, real untouched).

Declared 2026-12-29: daily tick moved ~16:38 -> ~09:40 IST so the
Tuesday expiry no-new-buys-after-14:00 rule stops blocking every
Tuesday. Guards judged on a stale/future PRICE stamp would defeat
that (yesterday's last Yahoo bar, or the daily fallback's today
15:30 stamp). effective_trade_datetime uses the in-session run
time in those cases; post-close runs keep the price stamp.
"""
import hashlib
import json
import os
import shutil
from datetime import datetime

from agent_live import effective_trade_datetime, supersede_stale_pending
from broker import DemoBroker
from market_calendar import IST, market_status

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "demo_account.json")
COPY = "/tmp/demo_copy_morning_tick.json"


def dt(y, m, d, hh, mm):
    return datetime(y, m, d, hh, mm, tzinfo=IST)


def main():
    real_hash = hashlib.md5(open(REAL, "rb").read()).hexdigest()

    # 1) Helper cases.
    cases = [
        # Wed 09:40 run, stale Tue 15:25 bar -> execute Wed morning.
        (dt(2026, 12, 29, 15, 25), dt(2026, 12, 30, 9, 40),
         dt(2026, 12, 30, 9, 40)),
        # Tue expiry 09:40 run, daily stamp Tue 15:30 -> morning,
        # so expiry no-new-buys-after-14:00 does not trigger.
        (dt(2026, 12, 29, 15, 30), dt(2026, 12, 29, 9, 40),
         dt(2026, 12, 29, 9, 40)),
        # Fresh in-session bar Wed 09:25 at 09:40 run -> kept
        # (Yahoo ~15m delayed, reported as-is).
        (dt(2026, 12, 30, 9, 25), dt(2026, 12, 30, 9, 40),
         dt(2026, 12, 30, 9, 25)),
        # Post-close Tue 16:38 run, price 15:25 -> kept (close fill,
        # expiry block still applies as before).
        (dt(2026, 12, 29, 15, 25), dt(2026, 12, 29, 16, 38),
         dt(2026, 12, 29, 15, 25)),
        # Pre-open Wed 08:00 run, stale Tue bar -> kept (no trade
        # before the open; queued target stays queued).
        (dt(2026, 12, 29, 15, 25), dt(2026, 12, 30, 8, 0),
         dt(2026, 12, 29, 15, 25)),
    ]
    for price_dt, now, want in cases:
        got = effective_trade_datetime(price_dt, now=now)
        assert got == want, (price_dt, now, got, want)
    print("helper cases ok")

    # 2) Wed 2026-12-30 09:40 simulation on a copy, latest prices.
    shutil.copyfile(REAL, COPY)
    broker = DemoBroker(state_file=COPY)
    prices = dict(broker.state["last_prices"])
    trade_dt = effective_trade_datetime(dt(2026, 12, 29, 15, 25),
                                        now=dt(2026, 12, 30, 9, 40))
    status = market_status(trade_dt)
    assert status["in_session"] and not status["expiry_day"], status
    orders = broker.execute_pending(prices, trade_dt.date(),
                                    trade_datetime=trade_dt)
    assert orders is not None and len(orders) == 5, orders
    sides = [(o["side"], o["ticker"]) for o in orders]
    assert ("BUY", "ULTRACEMCO.NS") in sides, sides
    assert ("BUY", "TITAN.NS") in sides, sides
    rep = broker.last_execution_report
    assert rep["skipped"]["expiry_no_new_buys"] == 0, rep
    assert rep["skipped"]["market_closed"] == 0, rep
    assert rep["cash_inr"] == 0.0, rep
    assert len(broker.positions()) == 8
    pending = broker.state.get("pending_rebalance") or {}
    # SBIN+ASIANPAINT paired rotation deferred to Thu (turnover cap).
    assert pending.get("execute_on_or_after") == "2026-12-31", pending
    assert pending.get("deferred_rotation"), pending
    print("wed 09:40 copy sim ok:",
          [(o["side"], o["ticker"], round(o["value_inr"]))
           for o in orders],
          "equity", broker.account()["equity_inr"])

    # 3) Tuesday expiry MORNING: new buy not blocked at 09:40 even
    #    with a 15:30 daily price stamp.
    shutil.copyfile(REAL, COPY)
    broker = DemoBroker(state_file=COPY)
    broker.state["pending_rebalance"] = None
    broker.state["execution"]["last_rebalance_date"] = None
    broker.state["execution"]["last_rebalance_signal_date"] = None
    prices = dict(broker.state["last_prices"])
    target = {p["ticker"]: p["weight_pct"] / 100
              for p in broker.positions()}
    target.pop("LT.NS")
    target["ULTRACEMCO.NS"] = 0.13
    trade_dt = effective_trade_datetime(dt(2026, 12, 29, 15, 30),
                                        now=dt(2026, 12, 29, 9, 40))
    orders = broker.rebalance_to_weights(
        target, prices, {}, reason="morning expiry test",
        signal_date="2026-12-28", trade_date=trade_dt.date(),
        trade_datetime=trade_dt)
    rep = broker.last_execution_report
    assert rep["expiry_day"] and rep["market_status"]["in_session"], rep
    assert rep["skipped"]["expiry_no_new_buys"] == 0, rep
    assert any(o["side"] == "BUY" and o["ticker"] == "ULTRACEMCO.NS"
               for o in orders), orders
    print("tue expiry 09:40 buy ok")

    # 4) Thu morning: Wed fresh signal supersedes Tue deferred
    #    rotation queued Wed, executes Thu (not Fri).
    shutil.copyfile(REAL, COPY)
    broker = DemoBroker(state_file=COPY)
    prices = dict(broker.state["last_prices"])
    broker.execute_pending(prices, dt(2026, 12, 30, 9, 40).date(),
                           trade_datetime=dt(2026, 12, 30, 9, 40))
    assert broker.state["pending_rebalance"]["deferred_rotation"]
    # Wed signal not tradable Wed: queue kept.
    assert supersede_stale_pending(broker, "2026-12-30",
                                   "2026-12-30") is None
    assert broker.state["pending_rebalance"] is not None
    # Thu 09:40: Wed signal is T+1-eligible, stale queue dropped.
    dropped = supersede_stale_pending(broker, "2026-12-30",
                                      "2026-12-31")
    assert dropped and dropped["signal_date"] == "2026-12-29", dropped
    assert broker.state["pending_rebalance"] is None
    print("thu fresh-signal supersede ok")

    assert hashlib.md5(open(REAL, "rb").read()).hexdigest() == real_hash
    print("real demo_account.json untouched:", real_hash)
    print(json.dumps({"wed_orders": 5, "holdings": 8}, indent=1))


if __name__ == "__main__":
    main()

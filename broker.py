"""Broker adapter interface + live DEMO (paper) broker.

The demo broker is a real running account against DEMO money:
state (cash, positions, orders, activity, equity history) persists
to `demo_account.json`, orders fill at the latest available price
with the real Indian delivery cost stack (india_costs.py; flat
15 bps/side kept behind a config flag), inside NSE session/calendar
guards (market_calendar.py), and every order passes through the
hard RiskGate before filling. The v4 backtest keeps its declared
15 bps/side and is not rerun with these live-only rules.

A real broker (e.g. Zerodha Kite) can implement the same interface
later — the stub below is deliberately NOT connected: no credentials,
no network calls, and it raises if used. Connecting a real broker
requires Aditya's explicit approval and his own API credentials,
entered through a secure flow, never in code or chat.
"""
from __future__ import annotations

import json
import os
import threading
from abc import ABC, abstractmethod
from datetime import date, datetime, timedelta, timezone

from india_costs import buy_cost_fraction, order_cost
from market_calendar import (EXPIRY_NO_NEW_BUYS_AFTER, IST, is_expiry_day,
                             is_trading_day, market_status,
                             next_trading_day, to_ist,
                             trading_days_between)
from risk import RiskGate

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(HERE, "demo_account.json")
COST_BPS = 15.0
STARTING_CASH = 100_000.0

# --- Live execution rules (declared 2026-12-28 after first live day) ---
# Evidence: 35 orders in 4 intraday ticks on ONE daily signal, tiny
# Rs 10-400 trims, LT bought->sold->re-bought same day. These are
# execution-discipline rules for the live demo only; they are NOT
# backtest parameters and were not tuned on the OOS period.
MIN_TRADE_INR = 500.0          # skip orders below max(this, 0.5% equity)
MIN_TRADE_EQUITY_FRAC = 0.005
NO_TRADE_BAND = 0.02           # rebalance only if weight drift > 2pp
INTRADAY_DRIFT_BREACH = 0.05   # repeat-signal ticks act only beyond 5pp
REBUY_COOLDOWN_TRADING_DAYS = 2  # fully sold -> no re-buy for 2 trading days
DAILY_TURNOVER_CAP = 0.30        # one-way turnover (gross/2) <= 30% equity/day
# Full exits and risk-gate-forced trades are exempt from min-size/band/
# turnover rules. Initial deployment from mostly-cash is exempt from
# the turnover cap (otherwise the first portfolio could never form).
#
# --- Indian-market realism (declared 2026-12-28, live demo only) ---
# Source: Indian-market deep-research report 2026-12-28 (costs sec.3,
# sessions/circuits sec.1, agent lessons sec.8). NOT backtest params.
GAP_SLIPPAGE_THRESHOLD = 0.05   # >5% move since last tick -> slippage
GAP_SLIPPAGE_BPS = 10.0         # adverse 10 bps on fills after a gap
CIRCUIT_BLOCK_THRESHOLD = 0.10  # >10% move -> sells blocked that tick
# (NIFTY50/F&O names have no fixed band, only a dynamic operating
# range; blocking sells beyond 10% is a declared conservative model
# of "stop may not fill", not an exchange rule.)
#
# --- Paired-rotation deferral (declared 2026-12-28 evening) ---
# Simulation of the Tue 2026-12-29 expiry tick showed the queued
# rotation (sell LT ~Rs 13k -> buy UltraTech ~Rs 10.1k) would
# half-execute: expiry rule blocks the new buy after 14:00, the
# full-exit sell still fills, ~Rs 13k sits idle in 7 holdings.
# Rule: when a rotation's replacement NEW buy is blocked (expiry,
# fundamentals filter with no passing replacement, circuit block,
# re-buy cooldown, or — added 2026-12-29 — the daily turnover cap:
# simulation of the Wed 2026-12-30 queued 3-name rotation showed
# the SBIN replacement buy cap-skipped after all 3 full-exit sells
# filled, leaving ~Rs 10,436 idle cash in 7 holdings), defer the
# paired full-exit sell to the next
# trading day too and queue the whole rotation. Risk-gate-forced
# sells (stop-loss/kill-switch/vol veto/cap breach) NEVER defer.
# Capped so a stale target cannot defer forever (e.g. a quality
# score that stays <35): after the cap the sell executes and the
# cash-idle outcome is logged instead of hidden.
PAIRED_ROTATION_DEFERRAL = True
MAX_ROTATION_DEFERRALS = 3  # trading days, then sell executes
#
# --- Realistic paper fills (declared 2026-12-30, live demo only) ---
# Until now orders filled exactly at the quoted price, which flatters
# the demo: a real market order crosses the spread. Declared model:
# BUY fills at quote +5 bps, SELL at quote -5 bps (liquid NIFTY 50
# names; half-spread + impact at our tiny size), ON TOP of the
# existing >5% gap slippage (10 bps). Order quantity is decided at
# the quote; the fill price is worse, and every order logs
# quote_price, fill price, spread/gap bps and slippage_cost_inr so
# the drag is auditable. No partial fills: our order value (~Rs 10k)
# is far below 2% of any universe name's daily volume, so a partial
# model would be theatre. Disable with REALISTIC_FILLS=0 (fills at
# quote, gap slippage still applies). Backtest unchanged (declared
# 15 bps/side there already covers spread+costs in aggregate).
SPREAD_BPS = 5.0


def _spread_bps() -> float:
    return 0.0 if os.environ.get("REALISTIC_FILLS") == "0" else SPREAD_BPS


def _business_days_between(start: date, end: date) -> int:
    """NSE trading days (weekends + holidays excluded)."""
    return trading_days_between(start, end)


def _parse_date(value) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


class BrokerAdapter(ABC):
    """Interface every broker (demo or real) must implement."""

    @abstractmethod
    def account(self) -> dict: ...

    @abstractmethod
    def positions(self) -> list[dict]: ...

    @abstractmethod
    def place_order(self, ticker: str, side: str, quantity: float,
                    price: float) -> dict: ...


class ZerodhaKiteAdapter(BrokerAdapter):
    """STUB — not connected. No credentials, no network, no orders.

    To connect later (only with Aditya's explicit approval): implement
    with Kite Connect using credentials from a secure vault / env vars,
    keep the RiskGate in front of every order, and start with the
    smallest possible capital after months of live demo proof.
    """

    def _blocked(self):
        raise RuntimeError(
            "Zerodha/Kite adapter is a stub and is NOT connected. "
            "Real-money trading is hard-blocked in this project.")

    def account(self): self._blocked()
    def positions(self): self._blocked()
    def place_order(self, *a, **k): self._blocked()


class DemoBroker(BrokerAdapter):
    """Live demo-money account, persisted to disk, risk-gated."""

    def __init__(self, state_file: str = STATE_FILE,
                 cost_model: str = "india_delivery"):
        # cost_model: "india_delivery" (real stack) | "flat15" (legacy)
        self.cost_model = cost_model
        self.state_file = state_file
        self._lock = threading.Lock()
        self.gate = RiskGate()
        self.state = self._load()
        self.gate.peak_equity = self.state.get("peak_equity", STARTING_CASH)

    # ---------- persistence ----------
    def _load(self) -> dict:
        if os.path.exists(self.state_file):
            with open(self.state_file) as f:
                state = json.load(f)
            state.setdefault("execution", self._fresh_execution())
            state["execution"].setdefault("dp_charged", {})
            state.setdefault("pending_rebalance", None)
            return state
        return self._fresh()

    @staticmethod
    def _fresh_execution() -> dict:
        return {
            "last_signal_date": None,
            "last_rebalance_date": None,
            "last_rebalance_signal_date": None,
            "sold_full": {},       # ticker -> ISO date of full exit
            "bought_new": {},      # ticker -> ISO date of new position
            "daily_gross_inr": {},  # ISO date -> gross traded value
            "dp_charged": {},       # ISO date -> [tickers DP-charged]
        }

    @staticmethod
    def _fresh() -> dict:
        return {
            "status": "stopped",           # stopped | running
            "cash": STARTING_CASH,
            "starting_cash": STARTING_CASH,
            "positions": {},               # ticker -> {qty, avg_price}
            "orders": [],                  # every paper order
            "activity": [],                # human-readable feed
            "equity_history": [],          # {ts, equity, cash}
            "last_prices": {},
            "last_signals": [],
            "peak_equity": STARTING_CASH,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "ticks": 0,
            "execution": DemoBroker._fresh_execution(),
            "last_execution_report": None,
            "pending_rebalance": None,
        }

    def _save(self):
        tmp = self.state_file + ".tmp"
        with open(tmp, "w") as f:
            json.dump(self.state, f, indent=2)
        os.replace(tmp, self.state_file)

    def _log(self, message: str):
        self.state["activity"].append({
            "ts": datetime.now(timezone.utc).isoformat(),
            "message": message})
        self.state["activity"] = self.state["activity"][-200:]

    # ---------- account views ----------
    def equity(self, prices: dict | None = None) -> float:
        prices = prices or self.state["last_prices"]
        held = sum(p["qty"] * prices.get(t, p["avg_price"])
                   for t, p in self.state["positions"].items())
        return self.state["cash"] + held

    def account(self) -> dict:
        eq = self.equity()
        return {
            "mode": "DEMO (paper money only)",
            "status": self.state["status"],
            "cash_inr": round(self.state["cash"], 2),
            "equity_inr": round(eq, 2),
            "starting_cash_inr": self.state["starting_cash"],
            "pnl_inr": round(eq - self.state["starting_cash"], 2),
            "pnl_pct": round(100 * (eq / self.state["starting_cash"] - 1), 2),
            "ticks": self.state["ticks"],
            "orders_count": len(self.state["orders"]),
            "equity_history": self.state["equity_history"][-100:],
        }

    def positions(self) -> list[dict]:
        prices = self.state["last_prices"]
        eq = self.equity() or 1.0
        out = []
        for ticker, p in sorted(self.state["positions"].items()):
            price = prices.get(ticker, p["avg_price"])
            value = p["qty"] * price
            out.append({
                "ticker": ticker, "quantity": round(p["qty"], 4),
                "avg_price": round(p["avg_price"], 2),
                "last_price": round(price, 2),
                "value_inr": round(value, 2),
                "weight_pct": round(100 * value / eq, 2),
                "unrealised_pnl_inr": round(
                    p["qty"] * (price - p["avg_price"]), 2),
            })
        return out

    def orders(self, limit: int = 50) -> list[dict]:
        return self.state["orders"][-limit:][::-1]

    def activity(self, limit: int = 50) -> list[dict]:
        return self.state["activity"][-limit:][::-1]

    # ---------- lifecycle ----------
    def start(self) -> dict:
        with self._lock:
            self.state["status"] = "running"
            self._log("Demo agent started (demo money, paper orders only)")
            self._save()
            return self.account()

    def stop(self) -> dict:
        with self._lock:
            self.state["status"] = "stopped"
            self._log("Demo agent stopped")
            self._save()
            return self.account()

    def reset(self) -> dict:
        with self._lock:
            self.state = self._fresh()
            self.gate = RiskGate()
            self.gate.peak_equity = STARTING_CASH
            self._log("Demo account reset to Rs 1,00,000 demo money")
            self._save()
            return self.account()

    # ---------- trading ----------
    def place_order(self, ticker: str, side: str, quantity: float,
                    price: float, reason: str = "manual",
                    trade_date=None) -> dict:
        """Single paper order through the risk gate. Demo money only."""
        side = side.upper()
        if side not in ("BUY", "SELL") or quantity <= 0 or price <= 0:
            raise ValueError("side must be BUY/SELL, qty and price > 0")
        with self._lock:
            return self._fill(ticker, side, quantity, price, reason,
                              trade_date=trade_date)

    def _cost(self, ticker, side, value, trade_date) -> dict:
        ex = self.state.setdefault("execution", self._fresh_execution())
        charged = ex.setdefault("dp_charged", {}).get(
            trade_date.isoformat(), [])
        return order_cost(value, side, self.cost_model,
                          dp_already_charged=ticker in charged)

    def _fill(self, ticker, side, quantity, price, reason,
              trade_date=None, slippage_bps: float = 0.0) -> dict:
        """Fill at a realistic price vs the quote (`price`).

        Declared 2026-12-30: fill = quote +/- (spread 5 bps + any
        gap slippage passed in), adverse by side. Quantity was
        decided at the quote, so buys cost slightly more and sells
        realise slightly less than quoted — the honest drag a real
        market order pays. Quote and fill both logged per order."""
        trade_date = _parse_date(trade_date) if trade_date else \
            datetime.now(IST).date()
        quote_price = price
        spread_bps = _spread_bps()
        total_bps = spread_bps + slippage_bps
        price = quote_price * (1 + total_bps / 1e4 if side == "BUY"
                               else 1 - total_bps / 1e4)
        eq = self.equity({**self.state["last_prices"],
                          ticker: quote_price})
        pos = self.state["positions"].get(ticker, {"qty": 0.0,
                                                    "avg_price": price})
        if side == "BUY":
            # Risk gate: position cap + halt check on proposed weight.
            proposed_w = (pos["qty"] + quantity) * price / max(eq, 1.0)
            allowed = self.gate.apply({ticker: proposed_w}, {}, "demo")
            if ticker not in allowed:
                order = self._record(ticker, side, quantity, price,
                                     "REJECTED_RISK_GATE", reason)
                self._log(f"Risk gate rejected BUY {ticker}")
                self._save()
                return order
            max_qty = allowed[ticker] * eq / price - pos["qty"]
            quantity = min(
                quantity, max(max_qty, 0.0),
                self.state["cash"]
                / (price * (1 + buy_cost_fraction(self.cost_model))))
            if quantity <= 1e-9:
                order = self._record(ticker, side, 0, price,
                                     "REJECTED_NO_CASH_OR_CAP", reason)
                self._save()
                return order
            breakdown = self._cost(ticker, side, quantity * price,
                                   trade_date)
            cost = breakdown["total"]
            new_qty = pos["qty"] + quantity
            avg = (pos["qty"] * pos["avg_price"] + quantity * price) / new_qty
            self.state["positions"][ticker] = {"qty": new_qty,
                                               "avg_price": avg}
            self.state["cash"] -= quantity * price + cost
        else:  # SELL (no shorting in demo)
            quantity = min(quantity, pos["qty"])
            if quantity <= 1e-9:
                order = self._record(ticker, side, 0, price,
                                     "REJECTED_NO_POSITION", reason)
                self._save()
                return order
            breakdown = self._cost(ticker, side, quantity * price,
                                   trade_date)
            cost = breakdown["total"]
            if breakdown.get("dp_charge"):
                ex = self.state.setdefault("execution",
                                           self._fresh_execution())
                ex.setdefault("dp_charged", {}).setdefault(
                    trade_date.isoformat(), []).append(ticker)
            self.state["cash"] += quantity * price - cost
            remaining = pos["qty"] - quantity
            if remaining <= 1e-9:
                self.state["positions"].pop(ticker, None)
            else:
                self.state["positions"][ticker] = {
                    "qty": remaining, "avg_price": pos["avg_price"]}
        order = self._record(ticker, side, quantity, price, "FILLED",
                             reason, cost_breakdown=breakdown,
                             slippage_bps=total_bps,
                             quote_price=quote_price,
                             spread_bps=spread_bps,
                             gap_slippage_bps=slippage_bps)
        self._log(f"{side} {quantity:.2f} {ticker} @ Rs {price:,.2f} "
                  f"(quote Rs {quote_price:,.2f}, {total_bps:.0f}bps "
                  f"fill drag; {reason})")
        self._save()
        return order

    def _record(self, ticker, side, quantity, price, status, reason,
                cost_breakdown=None, slippage_bps: float = 0.0,
                quote_price=None, spread_bps: float = 0.0,
                gap_slippage_bps: float = 0.0):
        if cost_breakdown is None:
            cost_breakdown = {"model": self.cost_model, "total": 0.0}
        quote = quote_price if quote_price is not None else price
        order = {
            "id": len(self.state["orders"]) + 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "ticker": ticker, "side": side,
            "quantity": round(quantity, 4), "price": round(price, 2),
            "quote_price": round(quote, 2),
            "value_inr": round(quantity * price, 2),
            "cost_inr": round(cost_breakdown["total"], 2),
            "cost_breakdown": cost_breakdown,
            "slippage_bps": slippage_bps,
            "spread_bps": spread_bps,
            "gap_slippage_bps": gap_slippage_bps,
            "slippage_cost_inr": round(
                quantity * abs(price - quote), 2)
            if status == "FILLED" else 0.0,
            "status": status, "reason": reason, "mode": "DEMO",
        }
        self.state["orders"].append(order)
        return order

    # ---------- T+1 pending queue (no look-ahead) ----------
    def queue_rebalance(self, target_weights: dict, vols: dict,
                        signal_date, reason: str,
                        blocked_replacement_buys: list | None = None,
                        execute_on_or_after=None,
                        deferred_rotation: bool = False,
                        deferred_count: int = 0) -> dict:
        """Signals dated D execute only from the next trading day.
        Store the target; a later tick executes it at that day's
        prices. Latest signal wins (older pending is replaced)."""
        with self._lock:
            self.state["pending_rebalance"] = {
                "signal_date": _parse_date(signal_date).isoformat(),
                "target_weights": target_weights, "vols": vols,
                "reason": reason,
                "blocked_replacement_buys":
                    blocked_replacement_buys or [],
                "execute_on_or_after": (
                    _parse_date(execute_on_or_after).isoformat()
                    if execute_on_or_after else None),
                "deferred_rotation": deferred_rotation,
                "deferred_count": deferred_count,
                "queued_at": datetime.now(timezone.utc).isoformat()}
            self._log(f"Queued rebalance: signals "
                      f"{self.state['pending_rebalance']['signal_date']} "
                      "execute next trading day (no look-ahead)")
            self._save()
            return self.state["pending_rebalance"]

    def execute_pending(self, prices: dict, trade_date,
                        trade_datetime=None,
                        price_as_of=None) -> list[dict] | None:
        """Execute queued target if trade_date is a later trading day
        than the signal date (and not before a paired-rotation
        deferral date); else leave queued and return None.

        Declared 2026-12-30 (daily mistake review): orders fill at
        the execution day's prices, so the order reason must stamp
        those prices (price_as_of), not the queue-time reason — the
        Wed 09:40 fills at fresh prices were labelled with Tue
        15:25 prices, a false audit trail. Signal date stays the
        queued signal's date."""
        pending = self.state.get("pending_rebalance")
        if not pending:
            return None
        trade_date = _parse_date(trade_date)
        earliest = next_trading_day(_parse_date(pending["signal_date"]))
        if pending.get("execute_on_or_after"):
            earliest = max(earliest,
                           _parse_date(pending["execute_on_or_after"]))
        if trade_date < earliest:
            return None
        self.state["pending_rebalance"] = None
        if price_as_of:
            reason = (f"agent tick, signals as of "
                      f"{pending['signal_date']}, prices as of "
                      f"{price_as_of} [queued T+1 execution]")
        else:
            reason = pending["reason"] + " [queued T+1 execution]"
        return self.rebalance_to_weights(
            pending["target_weights"], prices, pending.get("vols", {}),
            reason=reason,
            signal_date=pending["signal_date"], trade_date=trade_date,
            trade_datetime=trade_datetime,
            blocked_replacement_buys=pending.get(
                "blocked_replacement_buys"),
            deferred_rotation=bool(pending.get("deferred_rotation")),
            deferred_count=int(pending.get("deferred_count", 0)))

    def rebalance_to_weights(self, target_weights: dict, prices: dict,
                             vols: dict, reason: str,
                             signal_date=None, trade_date=None,
                             trade_datetime=None,
                             blocked_replacement_buys: list | None = None,
                             deferred_rotation: bool = False,
                             deferred_count: int = 0) -> list[dict]:
        """Agent tick rebalance: risk-gated, sells first then buys.

        Live execution rules (see constants at top): minimum trade
        size, 2pp no-trade band, flip-flop cooldown, signal-date
        guard (repeat-signal intraday ticks only mark-to-market +
        risk checks; at most one rebalance per trading day), and a
        30%-of-equity daily one-way turnover cap. Full exits and
        risk-gate-forced trades are exempt from size/band/cap rules.
        Paired-rotation deferral: a blocked replacement new buy
        (expiry / fundamentals with no passing replacement / circuit
        / cooldown / daily turnover cap) defers its paired full-exit
        sell to the next trading day and queues the whole rotation;
        risk-forced sells never defer. Skipped/blocked/deferred trades are
        counted in last_execution_report and logged to activity.
        """
        trade_date = _parse_date(trade_date) if trade_date else \
            datetime.now(IST).date()
        signal_date = _parse_date(signal_date) if signal_date else trade_date
        # Session guard uses the PRICE timestamp when supplied.
        status = market_status(trade_datetime) if trade_datetime else None
        expiry = is_expiry_day(trade_date)
        price_time = to_ist(trade_datetime).time() if trade_datetime else None
        with self._lock:
            prev_prices = dict(self.state["last_prices"])
            self.state["last_prices"].update(prices)
            eq = self.equity(prices)
            self.gate.update_equity(eq, "demo")
            weights = self.gate.apply(target_weights, vols, "demo")
            ex = self.state.setdefault("execution",
                                       self._fresh_execution())
            min_trade = max(MIN_TRADE_INR, MIN_TRADE_EQUITY_FRAC * eq)
            repeat_signal = (
                ex.get("last_rebalance_signal_date") == signal_date.isoformat())
            already_today = (
                ex.get("last_rebalance_date") == trade_date.isoformat())
            # No look-ahead: signals dated D trade from next trading day.
            lookahead_blocked = trade_date < next_trading_day(signal_date)
            # Calendar/session guard: holiday, weekend, or price
            # timestamp outside 09:15-15:30 IST -> mark-to-market only.
            market_closed = (not is_trading_day(trade_date)) or (
                status is not None and not status["in_session"])
            hard_mtm = lookahead_blocked or market_closed
            # A deferred rotation executing on its deferred date is
            # not churn: repeat-signal / already-today guards (which
            # it would otherwise trip, same signal date) do not
            # demote it to mark-to-market. Hard guards still apply.
            mtm_only = hard_mtm or (
                not deferred_rotation
                and (repeat_signal or already_today))
            deploying = self.state["cash"] > 0.5 * eq
            day_key = trade_date.isoformat()
            gross_today = float(ex["daily_gross_inr"].get(day_key, 0.0))
            cap_gross = 2 * DAILY_TURNOVER_CAP * eq  # one-way cap, gross terms
            skipped = {"min_trade": 0, "no_trade_band": 0,
                       "signal_guard": 0, "turnover_cap": 0,
                       "flip_flop_cooldown": 0, "insufficient_cash": 0,
                       "circuit_block": 0, "expiry_no_new_buys": 0,
                       "lookahead_block": 0, "market_closed": 0,
                       "paired_rotation_deferred": 0}
            blocked = []
            # Replacement new buys already known blocked before this
            # tick (fundamentals filter, no passing replacement).
            blocked_new_buys = [{
                "ticker": b.get("ticker"),
                "reason": b.get("reason", "fundamentals filter"),
                "value": b.get("value"),
            } for b in (blocked_replacement_buys or [])
                if isinstance(b, dict) and b.get("ticker")]
            gap_moves = {}
            for t, px in prices.items():
                prev = prev_prices.get(t)
                if prev and px:
                    move = px / prev - 1
                    if abs(move) > GAP_SLIPPAGE_THRESHOLD:
                        gap_moves[t] = round(move * 100, 2)

            def risk_forced(ticker):
                # Gate removed a targeted name, halted, cap breach, or
                # stop-loss level vs average cost: always allowed out.
                if self.gate.halted:
                    return True
                if target_weights.get(ticker, 0) > 0 and ticker not in weights:
                    return True
                pos = self.state["positions"].get(ticker)
                if pos and prices.get(ticker):
                    cur_w = pos["qty"] * prices[ticker] / max(eq, 1.0)
                    if cur_w > self.gate.max_position_weight + 1e-9:
                        return True
                    if pos["avg_price"] and \
                            prices[ticker] / pos["avg_price"] - 1 \
                            <= self.gate.stop_loss:
                        return True
                return False

            sells, buys = [], []
            for ticker in list(self.state["positions"]):
                if not prices.get(ticker):
                    continue
                cur_value = self.state["positions"][ticker]["qty"] * prices[ticker]
                target_value = weights.get(ticker, 0.0) * eq
                diff = cur_value - target_value
                if diff <= 1.0:
                    continue
                full_exit = weights.get(ticker, 0.0) <= 0
                forced = risk_forced(ticker)
                drift = abs(diff) / max(eq, 1.0)
                if hard_mtm:
                    skipped["lookahead_block" if lookahead_blocked
                            else "market_closed"] += 1
                    continue
                if abs(gap_moves.get(ticker, 0)) > \
                        CIRCUIT_BLOCK_THRESHOLD * 100:
                    skipped["circuit_block"] += 1
                    blocked.append(
                        f"SELL {ticker} blocked: {gap_moves[ticker]:+.1f}% "
                        "since last tick (circuit-like, stop may not fill)")
                    continue
                if mtm_only and not forced and drift <= INTRADAY_DRIFT_BREACH:
                    skipped["signal_guard"] += 1
                    continue
                if not full_exit and not forced and drift <= NO_TRADE_BAND:
                    skipped["no_trade_band"] += 1
                    continue
                if not full_exit and not forced and diff < min_trade:
                    skipped["min_trade"] += 1
                    continue
                bought = ex["bought_new"].get(ticker)
                if full_exit and not forced and bought and \
                        _parse_date(bought) == trade_date:
                    skipped["flip_flop_cooldown"] += 1
                    blocked.append(f"SELL {ticker} blocked: bought today, "
                                   "same-day full exit cooldown")
                    continue
                sells.append({"ticker": ticker, "side": "SELL",
                              "value": diff, "drift": drift,
                              "full_exit": full_exit, "forced": forced})
            for ticker, w in weights.items():
                if not prices.get(ticker):
                    continue
                cur_value = (self.state["positions"]
                             .get(ticker, {"qty": 0})["qty"] * prices[ticker])
                target_value = w * eq
                diff = target_value - cur_value
                if diff <= 1.0:
                    continue
                new_position = cur_value <= 0
                drift = abs(diff) / max(eq, 1.0)
                if hard_mtm:
                    skipped["lookahead_block" if lookahead_blocked
                            else "market_closed"] += 1
                    continue
                if (new_position and abs(gap_moves.get(ticker, 0)) >
                        CIRCUIT_BLOCK_THRESHOLD * 100):
                    skipped["circuit_block"] += 1
                    blocked.append(
                        f"BUY {ticker} blocked: "
                        f"{gap_moves[ticker]:+.1f}% since last tick "
                        "(circuit-like move, new buy deferred)")
                    blocked_new_buys.append({
                        "ticker": ticker, "value": diff,
                        "reason": "circuit block"})
                    continue
                if (expiry and new_position and price_time is not None
                        and price_time > EXPIRY_NO_NEW_BUYS_AFTER):
                    skipped["expiry_no_new_buys"] += 1
                    blocked.append(
                        f"BUY {ticker} blocked: NIFTY expiry day, no new "
                        "buys after 14:00 IST")
                    blocked_new_buys.append({
                        "ticker": ticker, "value": diff,
                        "reason": "expiry no-new-buys after 14:00 IST"})
                    continue
                if mtm_only and drift <= INTRADAY_DRIFT_BREACH:
                    skipped["signal_guard"] += 1
                    continue
                if drift <= NO_TRADE_BAND:
                    skipped["no_trade_band"] += 1
                    continue
                if diff < min_trade:
                    skipped["min_trade"] += 1
                    continue
                sold = ex["sold_full"].get(ticker)
                if new_position and sold and _business_days_between(
                        _parse_date(sold), trade_date) \
                        < REBUY_COOLDOWN_TRADING_DAYS:
                    skipped["flip_flop_cooldown"] += 1
                    blocked.append(
                        f"BUY {ticker} blocked: fully sold {sold}, "
                        f"{REBUY_COOLDOWN_TRADING_DAYS}-trading-day "
                        "re-buy cooldown")
                    blocked_new_buys.append({
                        "ticker": ticker, "value": diff,
                        "reason": "re-buy cooldown"})
                    continue
                buys.append({"ticker": ticker, "side": "BUY",
                             "value": diff, "drift": drift,
                             "full_exit": False, "forced": False,
                             "new_position": new_position})
            # Priority: risk exits, full exits/new names, then drift.
            sells.sort(key=lambda c: (not c["forced"], not c["full_exit"],
                                      -c["drift"]))
            buys.sort(key=lambda c: (not c["new_position"], -c["drift"]))

            # Turnover-cap pre-check (2026-12-29): the cap is only
            # applied in the execution loop below, after full-exit
            # sells have already filled, so a cap-skipped replacement
            # new buy left idle cash with no paired deferral (Wed
            # 2026-12-30 simulation: SBIN buy cap-skipped, ~Rs 10,436
            # idle, 7 holdings). Simulate the candidate sequence
            # first; a new buy the cap would block is deferred with
            # its paired sell via the paired-rotation rule below
            # instead of half-executing the rotation.
            if (PAIRED_ROTATION_DEFERRAL and not hard_mtm
                    and not mtm_only and not deploying):
                sim_gross = gross_today
                sim_cash = self.state["cash"]
                cap_blocked_new = []
                for cand in sells + buys:
                    exempt = (cand["forced"] or cand["full_exit"]
                              or deploying)
                    value = cand["value"]
                    if cand["side"] == "BUY":
                        affordable = sim_cash / (
                            1 + buy_cost_fraction(self.cost_model))
                        if affordable < min_trade and not cand["forced"]:
                            continue
                        value = min(value, affordable)
                    if not exempt and sim_gross + value > cap_gross:
                        if cand["side"] == "BUY" and \
                                cand.get("new_position"):
                            cap_blocked_new.append(cand)
                        continue
                    sim_gross += value
                    if cand["side"] == "SELL":
                        sim_cash += value
                    else:
                        sim_cash -= value * (
                            1 + buy_cost_fraction(self.cost_model))
                for cand in cap_blocked_new:
                    buys.remove(cand)
                    skipped["turnover_cap"] += 1
                    blocked.append(
                        f"BUY {cand['ticker']} deferred: daily "
                        f"turnover cap ({DAILY_TURNOVER_CAP:.0%} "
                        "one-way) would block this replacement buy "
                        "after its paired sell filled")
                    blocked_new_buys.append({
                        "ticker": cand["ticker"],
                        "value": cand["value"],
                        "reason": "daily turnover cap"})

            # Paired-rotation deferral: each blocked replacement new
            # buy defers one paired non-forced full-exit sell (largest
            # first) to the next trading day; the whole rotation is
            # re-queued below. Risk-forced sells are never paired.
            deferred_rotations = []
            defer_until = None
            if (PAIRED_ROTATION_DEFERRAL and blocked_new_buys
                    and not hard_mtm):
                if deferred_count >= MAX_ROTATION_DEFERRALS:
                    blocked.append(
                        f"Rotation deferral limit reached "
                        f"({MAX_ROTATION_DEFERRALS} trading days): "
                        "paired sell executes despite blocked "
                        "replacement buy(s) "
                        + ", ".join(b["ticker"]
                                    for b in blocked_new_buys))
                else:
                    pairable = sorted(
                        [c for c in sells
                         if c["full_exit"] and not c["forced"]],
                        key=lambda c: -c["value"])
                    for blocked_buy in blocked_new_buys:
                        if not pairable:
                            break
                        sell = pairable.pop(0)
                        sells.remove(sell)
                        defer_until = next_trading_day(trade_date)
                        deferred_rotations.append({
                            "sell_ticker": sell["ticker"],
                            "sell_value_inr": round(sell["value"], 2),
                            "buy_ticker": blocked_buy["ticker"],
                            "buy_value_inr": (
                                round(blocked_buy["value"], 2)
                                if blocked_buy.get("value") else None),
                            "buy_block_reason": blocked_buy["reason"],
                            "deferred_until": defer_until.isoformat(),
                        })
                        skipped["paired_rotation_deferred"] += 1
                        blocked.append(
                            f"SELL {sell['ticker']} deferred to "
                            f"{defer_until.isoformat()}: paired "
                            f"rotation buy {blocked_buy['ticker']} "
                            f"blocked ({blocked_buy['reason']}); "
                            "whole rotation queued, no idle cash")
                    if deferred_rotations:
                        # Re-queue whole rotation (state set directly:
                        # this method already holds the lock).
                        self.state["pending_rebalance"] = {
                            "signal_date": signal_date.isoformat(),
                            "target_weights": target_weights,
                            "vols": vols, "reason": reason,
                            "blocked_replacement_buys":
                                blocked_replacement_buys or [],
                            "execute_on_or_after":
                                defer_until.isoformat(),
                            "deferred_rotation": True,
                            "deferred_count": deferred_count + 1,
                            "queued_at": datetime.now(
                                timezone.utc).isoformat()}

            orders = []
            for cand in sells + buys:
                ticker, price = cand["ticker"], prices[cand["ticker"]]
                value = cand["value"]
                if cand["side"] == "BUY":
                    affordable = self.state["cash"] / (
                        1 + buy_cost_fraction(self.cost_model))
                    if affordable < min_trade and not cand["forced"]:
                        skipped["insufficient_cash"] += 1
                        continue
                    value = min(value, affordable)
                exempt = cand["forced"] or cand["full_exit"] or deploying
                if not exempt and gross_today + value > cap_gross:
                    skipped["turnover_cap"] += 1
                    continue
                pre_qty = self.state["positions"].get(
                    ticker, {"qty": 0.0})["qty"]
                # Gap slippage: adverse fill after a >5% move, on top
                # of the declared 5bps spread (both applied in _fill
                # vs the quote; quantity decided at the quote).
                slip_bps = GAP_SLIPPAGE_BPS if ticker in gap_moves else 0.0
                order = self._fill(ticker, cand["side"], value / price,
                                   price, reason,
                                   trade_date=trade_date,
                                   slippage_bps=slip_bps)
                orders.append(order)
                if order["status"] != "FILLED":
                    continue
                gross_today += order["value_inr"]
                post_qty = self.state["positions"].get(
                    ticker, {"qty": 0.0})["qty"]
                if cand["side"] == "SELL" and pre_qty > 0 and post_qty <= 1e-9:
                    ex["sold_full"][ticker] = day_key
                if cand["side"] == "BUY" and pre_qty <= 1e-9 and post_qty > 0:
                    ex["bought_new"][ticker] = day_key
            ex["daily_gross_inr"][day_key] = round(gross_today, 2)
            ex["last_signal_date"] = signal_date.isoformat()
            if not mtm_only:
                ex["last_rebalance_date"] = day_key
                ex["last_rebalance_signal_date"] = signal_date.isoformat()
            for msg in blocked:
                self._log("Execution guard: " + msg)
            if lookahead_blocked:
                self._log(f"No look-ahead: signals {signal_date} cannot "
                          f"trade on {trade_date}; earliest "
                          f"{next_trading_day(signal_date)}")
            if market_closed:
                self._log(f"Market closed guard: "
                          f"{status['reason'] if status else trade_date} "
                          "- mark-to-market only, no orders")
            report = {
                "signal_date": signal_date.isoformat(),
                "trade_date": day_key,
                "mode": "mark_to_market_only" if mtm_only else "rebalance",
                "market_status": status,
                "expiry_day": expiry,
                "lookahead_blocked": lookahead_blocked,
                "market_closed": market_closed,
                "gap_moves_pct": gap_moves,
                "cost_model": self.cost_model,
                "min_trade_inr": round(min_trade, 2),
                "orders_placed": len([o for o in orders
                                      if o["status"] == "FILLED"]),
                "skipped": skipped,
                "blocked_flip_flops": blocked,
                "blocked": blocked,
                "blocked_replacement_buys": blocked_new_buys,
                "deferred_rotations": deferred_rotations,
                "rotation_deferred_until": (
                    defer_until.isoformat() if defer_until else None),
                "daily_gross_turnover_inr": round(gross_today, 2),
                "daily_oneway_turnover_pct_equity": round(
                    50 * gross_today / max(eq, 1.0), 2),
                "cash_inr": round(self.state["cash"], 2),
            }
            self.state["last_execution_report"] = report
            self.last_execution_report = report
            self.state["ticks"] += 1
            eq = self.equity(prices)
            self.state["peak_equity"] = max(self.state["peak_equity"], eq)
            self.state["equity_history"].append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "equity": round(eq, 2),
                "cash": round(self.state["cash"], 2)})
            self._log(f"Agent tick #{self.state['ticks']}: equity "
                      f"Rs {eq:,.2f}, {report['orders_placed']} paper "
                      f"orders, skipped {sum(skipped.values())} "
                      f"({report['mode']}; {reason})")
            self._save()
            return orders

    def risk_status(self) -> dict:
        return {
            "gate": "hard, non-evolvable",
            "max_position_weight": self.gate.max_position_weight,
            "max_drawdown_kill": self.gate.max_drawdown_kill,
            "halt_cooldown_cycles": self.gate.halt_cooldown_cycles,
            "max_stock_volatility": self.gate.max_stock_volatility,
            "stop_loss": self.gate.stop_loss,
            "halted": self.gate.halted,
            "peak_equity_inr": round(self.state["peak_equity"], 2),
            "veto_log_recent": self.gate.veto_log[-10:],
            "execution_rules": {
                "min_trade": "max(Rs 500, 0.5% equity); full/risk exits exempt",
                "no_trade_band_pp": NO_TRADE_BAND * 100,
                "rebuy_cooldown_trading_days": REBUY_COOLDOWN_TRADING_DAYS,
                "same_day_full_exit_of_new_buy": "blocked unless risk-forced",
                "signal_guard": "repeat-signal intraday ticks mark-to-market "
                                "+ risk checks only; max 1 rebalance/day",
                "daily_oneway_turnover_cap_pct_equity":
                    DAILY_TURNOVER_CAP * 100,
                "paired_rotation_deferral":
                    "blocked replacement new buy (expiry / "
                    "fundamentals no passing replacement / circuit / "
                    "cooldown / turnover cap) defers paired full-exit "
                    "sell to next "
                    "trading day, whole rotation queued; "
                    "risk-forced sells never defer; max "
                    f"{MAX_ROTATION_DEFERRALS} deferrals",
            },
            "indian_market_rules": {
                "cost_model": self.cost_model,
                "delivery_stack": "STT 0.1% both sides, stamp 0.015% buy, "
                                  "NSE txn 0.00307%, SEBI Rs10/cr, GST 18% "
                                  "on brokerage+txn+SEBI, brokerage Rs0, "
                                  "DP Rs15.34/scrip/day on sells; "
                                  "Rs1L round trip = Rs237.82",
                "session": "09:15-15:30 IST Mon-Fri ex NSE holidays; "
                           "outside = mark-to-market only",
                "expiry": "NIFTY Tuesday (prev trading day if holiday); "
                          "no new buys after 14:00 IST on expiry day",
                "gap_circuit": ">5% since last tick = 10bps adverse "
                               "slippage; >10% = sells blocked that tick",
                "realistic_fills": (
                    f"BUY quote+{_spread_bps():.0f}bps, SELL "
                    f"quote-{_spread_bps():.0f}bps spread, plus gap "
                    "slippage; quote/fill/slippage_cost_inr logged "
                    "per order; REALISTIC_FILLS=0 disables spread"),
                "no_lookahead": "signals dated D execute from next "
                                "trading day (queued T+1)",
            },
            "pending_rebalance": self.state.get("pending_rebalance"),
            "last_execution_report": self.state.get("last_execution_report"),
            "real_broker": "NOT CONNECTED (hard-blocked stub)",
        }

"""Broker adapter interface + live DEMO (paper) broker.

The demo broker is a real running account against DEMO money:
state (cash, positions, orders, activity, equity history) persists
to `demo_account.json`, orders fill at the latest available price
with the same 15 bps/side cost as the backtest, and every order
passes through the hard RiskGate before filling.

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
from datetime import datetime, timezone

from risk import RiskGate

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(HERE, "demo_account.json")
COST_BPS = 15.0
STARTING_CASH = 100_000.0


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

    def __init__(self, state_file: str = STATE_FILE):
        self.state_file = state_file
        self._lock = threading.Lock()
        self.gate = RiskGate()
        self.state = self._load()
        self.gate.peak_equity = self.state.get("peak_equity", STARTING_CASH)

    # ---------- persistence ----------
    def _load(self) -> dict:
        if os.path.exists(self.state_file):
            with open(self.state_file) as f:
                return json.load(f)
        return self._fresh()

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
                    price: float, reason: str = "manual") -> dict:
        """Single paper order through the risk gate. Demo money only."""
        side = side.upper()
        if side not in ("BUY", "SELL") or quantity <= 0 or price <= 0:
            raise ValueError("side must be BUY/SELL, qty and price > 0")
        with self._lock:
            return self._fill(ticker, side, quantity, price, reason)

    def _fill(self, ticker, side, quantity, price, reason) -> dict:
        eq = self.equity({**self.state["last_prices"], ticker: price})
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
            quantity = min(quantity, max(max_qty, 0.0),
                           self.state["cash"] / (price * (1 + COST_BPS / 1e4)))
            if quantity <= 1e-9:
                order = self._record(ticker, side, 0, price,
                                     "REJECTED_NO_CASH_OR_CAP", reason)
                self._save()
                return order
            cost = quantity * price * COST_BPS / 1e4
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
            cost = quantity * price * COST_BPS / 1e4
            self.state["cash"] += quantity * price - cost
            remaining = pos["qty"] - quantity
            if remaining <= 1e-9:
                self.state["positions"].pop(ticker, None)
            else:
                self.state["positions"][ticker] = {
                    "qty": remaining, "avg_price": pos["avg_price"]}
        order = self._record(ticker, side, quantity, price, "FILLED",
                             reason)
        self._log(f"{side} {quantity:.2f} {ticker} @ Rs {price:,.2f} "
                  f"({reason})")
        self._save()
        return order

    def _record(self, ticker, side, quantity, price, status, reason):
        order = {
            "id": len(self.state["orders"]) + 1,
            "ts": datetime.now(timezone.utc).isoformat(),
            "ticker": ticker, "side": side,
            "quantity": round(quantity, 4), "price": round(price, 2),
            "value_inr": round(quantity * price, 2),
            "cost_inr": round(quantity * price * COST_BPS / 1e4, 2),
            "status": status, "reason": reason, "mode": "DEMO",
        }
        self.state["orders"].append(order)
        return order

    def rebalance_to_weights(self, target_weights: dict, prices: dict,
                             vols: dict, reason: str) -> list[dict]:
        """Agent tick rebalance: risk-gated, sells first then buys."""
        with self._lock:
            self.state["last_prices"].update(prices)
            eq = self.equity(prices)
            self.gate.update_equity(eq, "demo")
            weights = self.gate.apply(target_weights, vols, "demo")
            orders = []
            # Sells first to free cash.
            for ticker in list(self.state["positions"]):
                target_value = weights.get(ticker, 0.0) * eq
                current_value = (self.state["positions"][ticker]["qty"]
                                 * prices.get(ticker, 0))
                if current_value > target_value + 1.0 and prices.get(ticker):
                    qty = (current_value - target_value) / prices[ticker]
                    orders.append(self._fill(ticker, "SELL", qty,
                                             prices[ticker], reason))
            for ticker, w in weights.items():
                if not prices.get(ticker):
                    continue
                current_value = (self.state["positions"]
                                 .get(ticker, {"qty": 0})["qty"]
                                 * prices[ticker])
                target_value = w * eq
                if target_value > current_value + 1.0:
                    qty = (target_value - current_value) / prices[ticker]
                    orders.append(self._fill(ticker, "BUY", qty,
                                             prices[ticker], reason))
            self.state["ticks"] += 1
            eq = self.equity(prices)
            self.state["peak_equity"] = max(self.state["peak_equity"], eq)
            self.state["equity_history"].append({
                "ts": datetime.now(timezone.utc).isoformat(),
                "equity": round(eq, 2),
                "cash": round(self.state["cash"], 2)})
            self._log(f"Agent tick #{self.state['ticks']}: equity "
                      f"Rs {eq:,.2f}, {len(orders)} paper orders ({reason})")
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
            "real_broker": "NOT CONNECTED (hard-blocked stub)",
        }

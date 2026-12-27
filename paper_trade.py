"""Paper-trading simulator: virtual money only. No broker, no real orders."""
from __future__ import annotations


class PaperTrader:
    def __init__(self, capital: float = 100_000.0, cost_bps: float = 15.0):
        self.capital = capital
        self.equity = capital
        self.cost_rate = cost_bps / 10_000.0  # per rupee traded, each side
        self.weights: dict = {}               # current holdings (fractions)
        self.ledger: list = []                # every trade
        self.equity_curve: list = []          # (date, equity)

    def rebalance(self, date, target_weights: dict, prices: dict) -> float:
        """Trade from current to target weights. Returns turnover fraction."""
        tickers = set(self.weights) | set(target_weights)
        turnover = sum(abs(target_weights.get(t, 0) - self.weights.get(t, 0))
                       for t in tickers)
        cost = turnover * self.cost_rate * self.equity
        for t in sorted(tickers):
            delta = target_weights.get(t, 0) - self.weights.get(t, 0)
            if abs(delta) < 1e-9:
                continue
            self.ledger.append({
                "date": str(date.date()) if hasattr(date, "date") else str(date),
                "ticker": t,
                "action": "BUY" if delta > 0 else "SELL",
                "weight_change": round(delta, 6),
                "value_inr": round(abs(delta) * self.equity, 2),
                "price": round(float(prices.get(t, float("nan"))), 2),
                "cost_inr": round(abs(delta) * self.cost_rate * self.equity, 2),
            })
        self.equity -= cost
        self.weights = dict(target_weights)
        return turnover

    def apply_returns(self, date, stock_returns: dict) -> float:
        """Grow equity by this period's weighted stock returns."""
        port_ret = sum(w * stock_returns.get(t, 0.0)
                       for t, w in self.weights.items())
        self.equity *= (1 + port_ret)
        self.equity_curve.append((date, self.equity))
        return port_ret

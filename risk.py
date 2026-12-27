"""Deterministic risk gate — HARD limits. The evolution layer can NEVER
change these. It can only propose trades; this module can veto them.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class RiskGate:
    max_position_weight: float = 0.25      # no stock > 25% of portfolio
    max_drawdown_kill: float = 0.20        # -20% from peak -> halt trading
    halt_cooldown_cycles: int = 4           # weeks halted after kill-switch
    max_stock_volatility: float = 0.65      # annualised vol above this: veto
    stop_loss: float = -0.12                # weekly loss beyond this: exit+cool off

    peak_equity: float = field(default=0.0, repr=False)
    halted_cycles_left: int = field(default=0, repr=False)
    cooled_off: set = field(default_factory=set, repr=False)
    veto_log: list = field(default_factory=list, repr=False)

    def update_equity(self, equity: float, date) -> None:
        self.peak_equity = max(self.peak_equity, equity)
        if self.halted_cycles_left > 0:
            self.halted_cycles_left -= 1
            if self.halted_cycles_left == 0:
                # Resume with a fresh peak so we don't instantly re-trigger.
                self.peak_equity = equity
                self.veto_log.append(f"{date}: kill-switch cooldown over, resuming")
            return
        if self.peak_equity > 0 and equity / self.peak_equity - 1 <= -self.max_drawdown_kill:
            self.halted_cycles_left = self.halt_cooldown_cycles
            self.veto_log.append(
                f"{date}: KILL-SWITCH drawdown {equity/self.peak_equity-1:.1%} "
                f"<= {-self.max_drawdown_kill:.0%}, halting {self.halt_cooldown_cycles} cycles")

    @property
    def halted(self) -> bool:
        return self.halted_cycles_left > 0

    def apply(self, weights: dict, vols: dict, date) -> dict:
        """Veto/cap proposed weights. Returns safe weights (rest = cash)."""
        if self.halted:
            self.veto_log.append(f"{date}: halted, all trades vetoed (cash)")
            return {}
        safe = {}
        for ticker, w in weights.items():
            if ticker in self.cooled_off:
                self.veto_log.append(f"{date}: {ticker} vetoed (stop-loss cooldown)")
                continue
            if vols.get(ticker, 0) > self.max_stock_volatility:
                self.veto_log.append(
                    f"{date}: {ticker} vetoed (vol {vols[ticker]:.0%} > "
                    f"{self.max_stock_volatility:.0%})")
                continue
            safe[ticker] = min(w, self.max_position_weight)
        self.cooled_off = set()  # cooldown lasts one cycle
        return safe

    def check_stop_losses(self, position_returns: dict, date) -> None:
        for ticker, r in position_returns.items():
            if r <= self.stop_loss:
                self.cooled_off.add(ticker)
                self.veto_log.append(
                    f"{date}: {ticker} stop-loss hit ({r:.1%} in a week), "
                    "excluded next cycle")

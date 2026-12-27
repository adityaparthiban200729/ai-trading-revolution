"""Honest performance metrics from a weekly equity curve."""
from __future__ import annotations

import numpy as np

WEEKS_PER_YEAR = 52


def compute_metrics(equity: list, weekly_returns: list,
                    turnovers: list | None = None) -> dict:
    eq = np.asarray(equity, dtype=float)
    rets = np.asarray(weekly_returns, dtype=float)
    if len(eq) < 2 or len(rets) == 0:
        return {"total_return_pct": 0.0, "sharpe": 0.0, "sortino": 0.0,
                "max_drawdown_pct": 0.0, "win_rate_pct": 0.0,
                "avg_weekly_turnover_pct": 0.0, "final_equity": float(eq[-1]) if len(eq) else 0.0}
    total = eq[-1] / eq[0] - 1
    vol = rets.std(ddof=1) if len(rets) > 1 else 0.0
    sharpe = (rets.mean() / vol * np.sqrt(WEEKS_PER_YEAR)) if vol > 0 else 0.0
    downside = rets[rets < 0]
    dvol = downside.std(ddof=1) if len(downside) > 1 else 0.0
    sortino = (rets.mean() / dvol * np.sqrt(WEEKS_PER_YEAR)) if dvol > 0 else 0.0
    peak = np.maximum.accumulate(eq)
    max_dd = float((eq / peak - 1).min())
    return {
        "total_return_pct": round(float(total * 100), 2),
        "sharpe": round(float(sharpe), 3),
        "sortino": round(float(sortino), 3),
        "max_drawdown_pct": round(max_dd * 100, 2),
        "win_rate_pct": round(float((rets > 0).mean() * 100), 1),
        "avg_weekly_turnover_pct": round(
            float(np.mean(turnovers) * 100), 1) if turnovers else 0.0,
        "final_equity": round(float(eq[-1]), 2),
    }

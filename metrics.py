"""Honest performance metrics + Sharpe significance (PSR / DSR).

Probabilistic Sharpe Ratio (Bailey & Lopez de Prado, 2012): probability
the true Sharpe exceeds a benchmark, accounting for sample length,
skewness and kurtosis. Deflated Sharpe Ratio (2014): same, but the
benchmark is the expected maximum Sharpe from `n_trials` independent
strategy trials — i.e. it penalises multiple testing / selection.
Both use per-period (weekly) Sharpe internally.
"""
from __future__ import annotations

import math

import numpy as np

WEEKS_PER_YEAR = 52
_EULER_GAMMA = 0.5772156649


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _norm_ppf(p: float) -> float:
    # Acklam's approximation, adequate for DSR benchmark.
    a = [-3.969683028665376e+01, 2.209460984245205e+02,
         -2.759285104469687e+02, 1.383577518672690e+02,
         -3.066479806614716e+01, 2.506628277459239e+00]
    b = [-5.447609879822406e+01, 1.615858368580409e+02,
         -1.556989798598866e+02, 6.680131188771972e+01,
         -1.328068155288572e+01]
    c = [-7.784894002430293e-03, -3.223964580411365e-01,
         -2.400758277161838e+00, -2.549732539343734e+00,
         4.374664141464968e+00, 2.938163982698783e+00]
    d = [7.784695709041462e-03, 3.224671290700398e-01,
         2.445134137142996e+00, 3.754408661907416e+00]
    plow, phigh = 0.02425, 1 - 0.02425
    if p < plow:
        q = math.sqrt(-2 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    if p > phigh:
        q = math.sqrt(-2 * math.log(1 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
                 ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1)


def sharpe_significance(weekly_returns, n_trials: int = 1) -> dict:
    """PSR (vs 0) and DSR (vs expected max over n_trials), weekly data."""
    rets = np.asarray(weekly_returns, dtype=float)
    n = len(rets)
    if n < 10 or rets.std(ddof=1) == 0:
        return {"psr_vs_zero": None, "deflated_sharpe_prob": None,
                "n_trials_assumed": n_trials}
    sr = rets.mean() / rets.std(ddof=1)          # per-week Sharpe
    centred = rets - rets.mean()
    sd = rets.std(ddof=0)
    skew = float(np.mean(centred ** 3) / sd ** 3) if sd else 0.0
    kurt = float(np.mean(centred ** 4) / sd ** 4) if sd else 3.0
    denom = math.sqrt(max(1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr ** 2,
                          1e-9))

    def psr(benchmark_sr: float) -> float:
        return _norm_cdf((sr - benchmark_sr) * math.sqrt(n - 1) / denom)

    # Expected maximum per-week Sharpe over n_trials trials whose
    # Sharpe estimates have variance ~ 1/(n-1) (Bailey & LdP approx).
    if n_trials > 1:
        var_sr = 1.0 / (n - 1)
        sr0 = math.sqrt(var_sr) * (
            (1 - _EULER_GAMMA) * _norm_ppf(1 - 1.0 / n_trials)
            + _EULER_GAMMA * _norm_ppf(1 - 1.0 / (n_trials * math.e)))
    else:
        sr0 = 0.0
    return {
        "psr_vs_zero": round(psr(0.0), 4),
        "deflated_sharpe_prob": round(psr(sr0), 4),
        "dsr_benchmark_sharpe_annualised": round(
            sr0 * math.sqrt(WEEKS_PER_YEAR), 3),
        "n_trials_assumed": n_trials,
        "return_skew": round(skew, 3),
        "return_kurtosis": round(kurt, 3),
    }


def compute_metrics(equity: list, weekly_returns: list,
                    turnovers: list | None = None) -> dict:
    eq = np.asarray(equity, dtype=float)
    rets = np.asarray(weekly_returns, dtype=float)
    if len(eq) < 2 or len(rets) == 0:
        return {"total_return_pct": 0.0, "sharpe": 0.0, "sortino": 0.0,
                "max_drawdown_pct": 0.0, "win_rate_pct": 0.0,
                "avg_weekly_turnover_pct": 0.0,
                "final_equity": float(eq[-1]) if len(eq) else 0.0}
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


def bootstrap_ci(weekly_returns, n_boot: int = 2000, block: int = 4,
                 seed: int = 42) -> dict:
    """Block-bootstrap 95% CI for annualised Sharpe and total return."""
    rets = np.asarray(weekly_returns, dtype=float)
    n = len(rets)
    if n < 20:
        return {"sharpe_ci95": None, "return_ci95_pct": None}
    rng = np.random.default_rng(seed)
    sharpes, totals = [], []
    n_blocks = int(np.ceil(n / block))
    for _ in range(n_boot):
        starts = rng.integers(0, n - block + 1, size=n_blocks)
        sample = np.concatenate([rets[s:s + block] for s in starts])[:n]
        sd = sample.std(ddof=1)
        if sd > 0:
            sharpes.append(sample.mean() / sd * np.sqrt(WEEKS_PER_YEAR))
        totals.append((np.prod(1 + sample) - 1) * 100)
    return {
        "sharpe_ci95": [round(float(np.percentile(sharpes, 2.5)), 3),
                        round(float(np.percentile(sharpes, 97.5)), 3)],
        "return_ci95_pct": [round(float(np.percentile(totals, 2.5)), 2),
                            round(float(np.percentile(totals, 97.5)), 2)],
        "prob_sharpe_positive": round(float(np.mean(np.array(sharpes) > 0)), 3),
        "n_bootstrap": n_boot, "block_weeks": block,
    }

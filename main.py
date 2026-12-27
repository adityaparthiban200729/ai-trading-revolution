"""AI Autonomous Algorithmic Trading — self-evolving paper-trading MVP.

Run:  python main.py
Flow:
 1. Download real NIFTY50 daily data (yfinance, cached).
 2. Build no-lookahead features.
 3. SELF-EVOLUTION: for each of the last 6 quarters (generations), a
    population of strategy variants is scored walk-forward WITH costs on
    the trailing 36 months (3 robust sub-periods) (data strictly before that quarter). The
    champion then paper-trades the next quarter OUT-OF-SAMPLE, retraining
    weekly on a rolling window. Every decision goes into agent memory.
 4. Compare honestly vs buy-and-hold, momentum, and a non-evolved
    default XGBoost strategy over the same out-of-sample period.
Paper trading only. No broker. No real money. Not financial advice.
"""
from __future__ import annotations

import json
import os
import random

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from backtest import (COST_BPS, V2_TURNOVER, run_buy_and_hold,
                      run_momentum, run_strategy)
from data import load_data
from evolution import DEFAULT_GENOME, evolve_one_generation, random_genome
from features import build_features
from memory import AgentMemory
from metrics import compute_metrics

HERE = os.path.dirname(os.path.abspath(__file__))
CAPITAL = 100_000.0
POPULATION_SIZE = 8
GENERATIONS = 6          # one generation per quarter, capped on purpose
EVAL_MONTHS = 36         # v2: trailing 36m, 3 robust sub-periods (v1: 12m)
SEED = 42


def quarter_starts(end: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    """Start dates of the last n calendar quarters ending before `end`."""
    starts = []
    cursor = end.normalize().replace(day=1)
    # step back to a quarter start (Jan/Apr/Jul/Oct)
    while cursor.month not in (1, 4, 7, 10):
        cursor = (cursor - pd.Timedelta(days=1)).replace(day=1)
    for _ in range(n):
        starts.append(cursor)
        cursor = (cursor - pd.Timedelta(days=1)).replace(day=1)
        while cursor.month not in (1, 4, 7, 10):
            cursor = (cursor - pd.Timedelta(days=1)).replace(day=1)
    return sorted(starts)


def main():
    rng = random.Random(SEED)
    print("=" * 70)
    print("AI AUTONOMOUS ALGO TRADING — SELF-EVOLVING PAPER-TRADING MVP")
    print("=" * 70)

    df, source = load_data()
    feat = build_features(df)
    data_start, data_end = feat["date"].min(), feat["date"].max()
    stocks = sorted(feat["ticker"].unique())
    print(f"Data: {source}")
    print(f"Stocks ({len(stocks)}): {', '.join(s.replace('.NS','') for s in stocks)}")
    print(f"Period: {data_start.date()} -> {data_end.date()}")

    starts = quarter_starts(data_end, GENERATIONS)
    test_start, test_end = starts[0], data_end
    print(f"Out-of-sample paper-trading period: {test_start.date()} -> "
          f"{test_end.date()} ({GENERATIONS} generations/quarters)\n")

    # ---------- self-evolution + out-of-sample paper trading ----------
    population = [dict(DEFAULT_GENOME)] + [
        random_genome(rng) for _ in range(POPULATION_SIZE - 1)]
    champion = dict(DEFAULT_GENOME)  # v2: default is incumbent; evolution must beat it by margin
    memory = AgentMemory()
    evolution_log, champion_history = [], []
    equity, equity_dates, weekly_returns, turnovers, ledger = [CAPITAL], [], [], [], []
    veto_log = []
    capital = CAPITAL

    for gen, q_start in enumerate(starts, start=1):
        q_end = (starts[gen] - pd.Timedelta(days=1)) if gen < len(starts) else test_end
        eval_end = q_start - pd.Timedelta(days=1)
        eval_start = eval_end - pd.DateOffset(months=EVAL_MONTHS)
        print(f"--- Generation {gen}: evolve on {eval_start.date()}.."
              f"{eval_end.date()}, trade {q_start.date()}..{q_end.date()} ---")
        population, champion, log_rows, info = evolve_one_generation(
            feat, population, eval_start, eval_end, rng, gen, champion)
        evolution_log.extend(log_rows)
        print(f"    best fitness {info['best_fitness']:.3f} "
              f"(champion was {info['champion_fitness']}), "
              f"promoted={info['promoted']}")
        print(f"    champion genome: {champion}")

        # Champion trades this quarter out-of-sample, retraining weekly.
        result = run_strategy(feat, champion, q_start, q_end,
                              capital=capital, retrain_every=1,
                              memory=memory, generation=gen,
                              **V2_TURNOVER)
        m = result["metrics"]
        print(f"    OOS quarter: return {m['total_return_pct']:+.2f}%, "
              f"Sharpe {m['sharpe']}, maxDD {m['max_drawdown_pct']}%, "
              f"win rate {m['win_rate_pct']}%  (self-evaluation)")
        champion_history.append({
            "generation": gen, "trade_start": str(q_start.date()),
            "trade_end": str(q_end.date()),
            "eval_window": [str(eval_start.date()), str(eval_end.date())],
            "promoted_new_champion": info["promoted"],
            "best_fitness": info["best_fitness"],
            "champion_fitness": info["champion_fitness"],
            "promotion_margin": info["promotion_margin"],
            "champion_genome": champion,
            "oos_quarter_metrics": m,
        })
        equity.extend(result["equity"][1:])
        equity_dates.extend(result["equity_dates"][1:])
        weekly_returns.extend(result["weekly_returns"])
        turnovers.extend(result["turnovers"])
        ledger.extend(result["ledger"])
        veto_log.extend(result["veto_log"])
        capital = result["equity"][-1]

    evolved_metrics = compute_metrics(equity, weekly_returns, turnovers)

    # ---------- baselines over the same OOS period ----------
    print("\nRunning baselines (same period, same costs)...")
    default_res = run_strategy(feat, DEFAULT_GENOME, test_start, test_end,
                               capital=CAPITAL, retrain_every=1)
    buyhold_res = run_buy_and_hold(feat, test_start, test_end, CAPITAL)
    momentum_res = run_momentum(feat, test_start, test_end, top_k=5,
                                capital=CAPITAL)

    results = {
        "version": "v2 (evolution overfitting fixes; see README)",
        "v2_fixes_declared_before_run": [
            "Biweekly rebalance + top-k buffer/no-trade band + 60% turnover cap per rebalance",
            "Fitness on trailing 36 months as 3 sub-periods: 0.5*mean + 0.5*worst, DD penalty x1.5, turnover penalty x1.0",
            "Champion promotion hysteresis: challenger must beat incumbent by +0.20 fitness; default genome starts as incumbent",
            "Regularised genome: depth<=3, lr<=0.05, reg_lambda/min_child_weight options, top_k>=4",
            "Slower evolution: mutation 0.15 adjacent-step, 3 elites, champion persistence",
            "Same OOS period, data, costs and baselines as v1; NOT tuned on OOS",
        ],
        "v1_comparison_same_oos": {
            "self_evolving_agent_v1": {"total_return_pct": -16.70, "sharpe": -0.256,
                "sortino": -0.358, "max_drawdown_pct": -26.39, "win_rate_pct": 52.0,
                "avg_weekly_turnover_pct": 103.0, "final_equity": 83299.03,
                "champion_promotions": "6 of 6 generations"},
            "default_xgboost_no_evolution": {"total_return_pct": 5.87, "sharpe": 0.832},
            "buy_and_hold_equal_weight": {"total_return_pct": 3.87, "sharpe": 0.264},
            "momentum_top5": {"total_return_pct": -13.95, "sharpe": -0.382},
        },
        "data_source": source,
        "stocks": stocks,
        "data_period": [str(data_start.date()), str(data_end.date())],
        "oos_paper_trading_period": [str(test_start.date()), str(test_end.date())],
        "starting_capital_inr": CAPITAL,
        "transaction_cost_bps_per_side": COST_BPS,
        "self_evolving_agent": evolved_metrics,
        "default_xgboost_no_evolution": default_res["metrics"],
        "buy_and_hold_equal_weight": buyhold_res["metrics"],
        "momentum_top5": momentum_res["metrics"],
        "agent_memory_summary": memory.summary(),
        "risk_gate_vetoes": veto_log,
        "champion_history": champion_history,
        "honest_note": ("Paper trading on historical data. Past performance "
                        "does not predict future returns. Not financial advice."),
    }

    # ---------- outputs ----------
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    pd.DataFrame(ledger).to_csv(os.path.join(HERE, "trades.csv"), index=False)
    pd.DataFrame(evolution_log).to_csv(
        os.path.join(HERE, "evolution_log.csv"), index=False)
    with open(os.path.join(HERE, "champion_history.json"), "w") as f:
        json.dump(champion_history, f, indent=2, default=str)
    memory.save(HERE)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(equity_dates, equity[1:], label="Self-evolving agent v2", linewidth=2)
    ax.plot(default_res["equity_dates"][1:], default_res["equity"][1:],
            label="Default XGBoost (no evolution)")
    ax.plot(buyhold_res["equity_dates"][1:], buyhold_res["equity"][1:],
            label="Buy & hold (equal weight)")
    ax.plot(momentum_res["equity_dates"][1:], momentum_res["equity"][1:],
            label="Momentum top-5")
    ax.axhline(CAPITAL, color="grey", linestyle="--", linewidth=1)
    ax.set_title("Paper-trading equity curve (Rs 1,00,000 virtual, costs included)")
    ax.set_ylabel("Equity (INR)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "equity_curve.png"), dpi=150)
    plt.close(fig)

    evo = pd.DataFrame(evolution_log)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    grouped = evo.groupby("generation")["fitness"]
    ax.plot(grouped.max().index, grouped.max().values, marker="o",
            label="Best fitness")
    ax.plot(grouped.mean().index, grouped.mean().values, marker="s",
            label="Mean fitness")
    ax.set_xlabel("Generation (quarter)")
    ax.set_ylabel("Robust fitness (0.5 mean + 0.5 worst sub-period)")
    ax.set_title("Self-evolution v2: robust fitness per generation (36m, 3 sub-periods, costs in)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "evolution_fitness.png"), dpi=150)
    plt.close(fig)

    # ---------- report ----------
    print("\n" + "=" * 70)
    print(f"RESULTS  (OOS {test_start.date()} -> {test_end.date()}, "
          f"Rs {CAPITAL:,.0f} virtual, {COST_BPS:.0f} bps/side costs)")
    print("=" * 70)
    rows = [("Self-evolving agent v2", evolved_metrics),
            ("Default XGBoost (no evolution)", default_res["metrics"]),
            ("Buy & hold equal-weight", buyhold_res["metrics"]),
            ("Momentum top-5", momentum_res["metrics"])]
    print(f"{'Strategy':<34}{'Return':>10}{'Sharpe':>8}{'Sortino':>9}"
          f"{'MaxDD':>9}{'Win%':>7}{'Final Rs':>14}")
    for name, m in rows:
        print(f"{name:<34}{m['total_return_pct']:>9.2f}%{m['sharpe']:>8}"
              f"{m['sortino']:>9}{m['max_drawdown_pct']:>8.2f}%"
              f"{m['win_rate_pct']:>7}{m['final_equity']:>14,.0f}")
    print("\nAgent memory:", memory.summary())
    print(f"Risk-gate vetoes: {len(veto_log)}")
    for v in veto_log[:10]:
        print("  -", v)
    print("\nOutputs: results.json, trades.csv, evolution_log.csv,")
    print("champion_history.json, agent_memory.csv/.json,")
    print("equity_curve.png, evolution_fitness.png")
    print("\nHonest note: paper trading on history. Past != future. "
          "Not financial advice.")


if __name__ == "__main__":
    main()

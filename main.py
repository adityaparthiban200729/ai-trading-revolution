"""AI Autonomous Algorithmic Trading — self-evolving paper-trading v4 (mistake rectification).

Run:  python main.py
Flow:
 1. Real NIFTY50 daily data (yfinance, cached), no-lookahead features.
 2. PRE-OOS VALIDATION (validation.py): every v3 design choice —
    ensemble mix, feature set, target, top-k, rebalance cadence,
    weighting, regime filter — is selected on inner walk-forward
    folds ending 2025-06-30. The final OOS period is untouched.
 3. SELF-EVOLUTION over the OOS quarters (2025-07-01 -> 2026-12-24):
    champion starts as the validated default; each generation is
    scored on the trailing 36 months strictly before its quarter,
    then trades that quarter out-of-sample.
 4. Honest comparison vs v3 default ensemble (no evolution), v2/v1
    recorded results, buy-and-hold and momentum — same OOS, same costs.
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

from backtest import COST_BPS, run_buy_and_hold, run_momentum, run_strategy
from data import load_data
from evolution import evolve_one_generation, random_genome
from features import build_features
from memory import AgentMemory
from metrics import bootstrap_ci, compute_metrics, sharpe_significance
from validation import OOS_START, run_validation

HERE = os.path.dirname(os.path.abspath(__file__))
CAPITAL = 100_000.0
POPULATION_SIZE = 6  # declared compute budget
GENERATIONS = 6
EVAL_MONTHS = 36
SEED = 42

# Recorded v1/v2 results on the identical OOS period/costs (see README).
HISTORY = {
    "self_evolving_v1": {"total_return_pct": -16.70, "sharpe": -0.256,
                         "sortino": -0.358, "max_drawdown_pct": -26.39,
                         "win_rate_pct": 52.0,
                         "avg_weekly_turnover_pct": 103.0,
                         "final_equity": 83299.03},
    "self_evolving_v2": {"total_return_pct": -10.51, "sharpe": -0.307,
                         "sortino": -0.555, "max_drawdown_pct": -25.06,
                         "win_rate_pct": 46.7,
                         "avg_weekly_turnover_pct": 33.5,
                         "final_equity": 89491.34},
    "self_evolving_v3": {"total_return_pct": 2.58, "sharpe": 0.417,
                         "sortino": 0.743, "max_drawdown_pct": -9.96,
                         "win_rate_pct": 46.7,
                         "avg_weekly_turnover_pct": 21.8,
                         "final_equity": 102582.84},
    "default_xgboost_v2_no_evolution": {
        "total_return_pct": 5.87, "sharpe": 0.832, "sortino": 1.67,
        "max_drawdown_pct": -18.08, "win_rate_pct": 50.0,
        "avg_weekly_turnover_pct": 121.9, "final_equity": 105868.66},
}


def quarter_starts(start: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    starts, cursor = [], start
    for _ in range(n):
        starts.append(cursor)
        cursor = cursor + pd.DateOffset(months=3)
    return starts


def main():
    rng = random.Random(SEED)
    print("=" * 70)
    print("AI AUTONOMOUS ALGO TRADING v4 — MISTAKE RECTIFICATION")
    print("=" * 70)
    df, source = load_data()
    feat = build_features(df)
    data_start, data_end = feat["date"].min(), feat["date"].max()
    stocks = sorted(feat["ticker"].unique())
    print(f"Data: {source}")
    print(f"Stocks ({len(stocks)}), period {data_start.date()} -> "
          f"{data_end.date()}")

    cache: dict = {}
    validation = run_validation(feat, cache=cache)
    chosen = validation["chosen_genome"]
    with open(os.path.join(HERE, "validation.json"), "w") as f:
        json.dump(validation, f, indent=2, default=str)

    starts = quarter_starts(OOS_START, GENERATIONS)
    test_start, test_end = starts[0], data_end
    print(f"\nOOS paper-trading (evaluated once): {test_start.date()} -> "
          f"{test_end.date()}\n")

    population = [dict(chosen)] + [random_genome(rng)
                                   for _ in range(POPULATION_SIZE - 1)]
    champion = dict(chosen)
    memory = AgentMemory()
    evolution_log, champion_history = [], []
    equity, equity_dates, weekly_returns, turnovers, ledger = [CAPITAL], [], [], [], []
    veto_log, capital = [], CAPITAL

    for gen, q_start in enumerate(starts, start=1):
        q_end = (starts[gen] - pd.Timedelta(days=1)
                 if gen < len(starts) else test_end)
        eval_end = q_start - pd.Timedelta(days=1)
        eval_start = eval_end - pd.DateOffset(months=EVAL_MONTHS)
        print(f"--- Generation {gen}: evolve on {eval_start.date()}.."
              f"{eval_end.date()}, trade {q_start.date()}..{q_end.date()} ---")
        population, champion, log_rows, info = evolve_one_generation(
            feat, population, eval_start, eval_end, rng, gen, champion,
            cache=cache)
        evolution_log.extend(log_rows)
        print(f"    best fitness {info['best_fitness']:.3f} "
              f"(champion was {info['champion_fitness']}), "
              f"promoted={info['promoted']}")
        print(f"    champion: {champion}")
        result = run_strategy(feat, champion, q_start, q_end,
                              capital=capital, retrain_every=4,
                              memory=memory, generation=gen, cache=cache)
        m = result["metrics"]
        print(f"    OOS quarter: {m['total_return_pct']:+.2f}%, "
              f"Sharpe {m['sharpe']}, maxDD {m['max_drawdown_pct']}%, "
              f"win {m['win_rate_pct']}%")
        champion_history.append({
            "generation": gen, "trade_start": str(q_start.date()),
            "trade_end": str(q_end.date()),
            "eval_window": [str(eval_start.date()), str(eval_end.date())],
            "promoted_new_champion": info["promoted"],
            "best_fitness": info["best_fitness"],
            "champion_fitness": info["champion_fitness"],
            "promotion_margin": info["promotion_margin"],
            "champion_genome": champion, "oos_quarter_metrics": m,
        })
        equity.extend(result["equity"][1:])
        equity_dates.extend(result["equity_dates"][1:])
        weekly_returns.extend(result["weekly_returns"])
        turnovers.extend(result["turnovers"])
        ledger.extend(result["ledger"])
        veto_log.extend(result["veto_log"])
        capital = result["equity"][-1]

    evolved_metrics = compute_metrics(equity, weekly_returns, turnovers)

    print("\nBaselines (same OOS, same costs)...")
    default_res = run_strategy(feat, chosen, test_start, test_end,
                               capital=CAPITAL, retrain_every=4, cache=cache)
    buyhold_res = run_buy_and_hold(feat, test_start, test_end, CAPITAL)
    momentum_res = run_momentum(feat, test_start, test_end, top_k=5,
                                capital=CAPITAL)

    # Multiple-testing count for deflated Sharpe: validation configs +
    # evolution variant evaluations (declared approximation).
    # Cumulative multiple testing: v3 tried 55 validation + 36 evolution;
    # v4 adds its validation configs + evolution evaluations.
    n_trials = (55 + 36 + validation["total_configs_tried"]
                + POPULATION_SIZE * GENERATIONS)
    significance = {
        "v4_evolved": sharpe_significance(weekly_returns, n_trials),
        "v4_default_no_evolution": sharpe_significance(
            default_res["weekly_returns"], n_trials),
        "buy_and_hold": sharpe_significance(
            buyhold_res["weekly_returns"], 1),
        "bootstrap_v4_evolved": bootstrap_ci(weekly_returns),
        "bootstrap_buy_and_hold": bootstrap_ci(buyhold_res["weekly_returns"]),
        "note": ("PSR = P(true Sharpe > 0). Deflated Sharpe penalises "
                 f"selection over ~{n_trials} cumulative tried configs; "
                 "below 0.95 is not statistically convincing. Bootstrap "
                 "= block (4w) 95% CI."),
    }

    results = {
        "version": "v4 (mistake rectification, pre-OOS-validated)",
        "design_protocol": validation["protocol"],
        "v4_mistake_rectification": {
            "1_overfitting": "purged+embargoed training (+5d), simpler "
                "genome, stronger ET/Ridge/XGB regularisation options, "
                "fitness penalises fold variance, promotion margin "
                "0.20->0.30, mutation 0.15->0.10",
            "2_weak_prediction": "meta-labelling secondary logistic "
                "filter (calibrated P(beat median)), abstention when "
                "too few names clear hurdle, min_edge hurdle",
            "3_trails_buyhold": "benchmark-aware fitness (excess vs "
                "buy&hold) + core-satellite equal-weight core option",
            "4_costs": "swap margin (entrant must beat held), hard "
                "turnover-cap gene, monthly rebalance option",
            "5_regime_blindness": "continuous exposure scaling vs "
                "200DMA (not just binary half/cash), validated pre-OOS",
            "6_no_sentiment": validation["sentiment_note"],
            "7_statistical_weakness": "PSR + deflated Sharpe with "
                "cumulative trial count + block-bootstrap CIs",
            "fixes_accepted_by_validation":
                validation["fixes_accepted_by_validation"],
        },
        "validation_summary": {
            "stage_a_winner": validation["stage_a_winner"],
            "chosen_genome": chosen,
            "total_configs_tried": validation["total_configs_tried"],
            "multiple_testing_caveat": validation["multiple_testing_caveat"],
        },
        "data_source": source, "stocks": stocks,
        "data_period": [str(data_start.date()), str(data_end.date())],
        "oos_paper_trading_period": [str(test_start.date()),
                                     str(test_end.date())],
        "starting_capital_inr": CAPITAL,
        "transaction_cost_bps_per_side": COST_BPS,
        "self_evolving_agent_v4": evolved_metrics,
        "default_v4_no_evolution": default_res["metrics"],
        "buy_and_hold_equal_weight": buyhold_res["metrics"],
        "momentum_top5": momentum_res["metrics"],
        "recorded_history_same_oos": HISTORY,
        "sharpe_significance": significance,
        "agent_memory_summary": memory.summary(),
        "risk_gate_vetoes": veto_log,
        "champion_history": champion_history,
        "honest_note": ("Paper trading on historical data. Past "
                        "performance does not predict future returns. "
                        "Not financial advice."),
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    pd.DataFrame(ledger).to_csv(os.path.join(HERE, "trades.csv"), index=False)
    pd.DataFrame(evolution_log).to_csv(
        os.path.join(HERE, "evolution_log.csv"), index=False)
    with open(os.path.join(HERE, "champion_history.json"), "w") as f:
        json.dump(champion_history, f, indent=2, default=str)
    memory.save(HERE)

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(equity_dates, equity[1:], label="Self-evolving v4", linewidth=2)
    ax.plot(default_res["equity_dates"][1:], default_res["equity"][1:],
            label="v4 validated default (no evolution)")
    ax.plot(buyhold_res["equity_dates"][1:], buyhold_res["equity"][1:],
            label="Buy & hold (equal weight)")
    ax.plot(momentum_res["equity_dates"][1:], momentum_res["equity"][1:],
            label="Momentum top-5")
    ax.axhline(CAPITAL, color="grey", linestyle="--", linewidth=1)
    ax.set_title("v4 paper-trading equity (Rs 1,00,000 virtual, costs in)")
    ax.set_ylabel("Equity (INR)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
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
    ax.set_ylabel("Robust fitness v4 (benchmark-aware, variance-penalised)")
    ax.set_title("Self-evolution v4 fitness per generation")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(os.path.join(HERE, "evolution_fitness.png"), dpi=150)
    plt.close(fig)

    print("\n" + "=" * 70)
    print(f"RESULTS v4 (OOS {test_start.date()} -> {test_end.date()})")
    print("=" * 70)
    rows = [("Self-evolving v4", evolved_metrics),
            ("v4 validated default", default_res["metrics"]),
            ("Self-evolving v3 (recorded)", HISTORY["self_evolving_v3"]),
            ("Self-evolving v2 (recorded)", HISTORY["self_evolving_v2"]),
            ("Default XGBoost v2 (recorded)",
             HISTORY["default_xgboost_v2_no_evolution"]),
            ("Buy & hold", buyhold_res["metrics"]),
            ("Momentum top-5", momentum_res["metrics"])]
    print(f"{'Strategy':<34}{'Return':>10}{'Sharpe':>8}{'Sortino':>9}"
          f"{'MaxDD':>9}{'Win%':>7}{'Turn/wk':>9}{'Final Rs':>14}")
    for name, m in rows:
        print(f"{name:<34}{m['total_return_pct']:>9.2f}%{m['sharpe']:>8}"
              f"{m['sortino']:>9}{m['max_drawdown_pct']:>8.2f}%"
              f"{m['win_rate_pct']:>7}{m['avg_weekly_turnover_pct']:>8}%"
              f"{m['final_equity']:>14,.0f}")
    print("\nSharpe significance:", json.dumps(significance, indent=1))
    print("Agent memory:", memory.summary())
    print(f"Risk-gate vetoes: {len(veto_log)}")
    print("\nOutputs: results.json, validation.json, trades.csv, "
          "evolution_log.csv, champion_history.json, agent_memory.csv, "
          "equity_curve.png, evolution_fitness.png")
    print("Honest note: paper trading on history. Past != future. "
          "Not financial advice.")


if __name__ == "__main__":
    main()

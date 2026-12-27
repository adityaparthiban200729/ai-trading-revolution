"""Self-evolution layer v2: genetic algorithm over strategy variants.

v1 diagnosis (OOS Jul 2025-Dec 2026): the evolving agent returned
-16.70% vs +5.87% for the non-evolved default. It overfit the trailing
12-month evaluation window each generation, churned ~103% turnover per
week, and replaced its champion every single generation.

v2 principled fixes (declared before running v2, NOT tuned on OOS):
1. Longer, robust evaluation: trailing 36 months split into three
   12-month sub-periods; fitness = 0.5*mean + 0.5*worst sub-period,
   with stronger drawdown (x1.5) and turnover (x1.0) penalties.
2. Champion hysteresis: a challenger must beat the incumbent champion
   by PROMOTION_MARGIN (+0.20 fitness) to replace it. The default
   genome starts as incumbent champion, so evolution must earn its way.
3. Regularised genome: shallower trees (depth <= 3), learning rate
   <= 0.05, stronger reg_lambda / min_child_weight options, top-k >= 4.
4. Slower evolution: mutation rate 0.15 and mutations move to an
   ADJACENT gene value (small steps), top-3 elites, and the champion
   is always carried into the next population (persistence).
5. Turnover controls live in backtest.V2_TURNOVER (biweekly rebalance,
   no-trade buffer band, turnover cap) and apply in both fitness
   evaluation and champion paper trading.

Unchanged honesty guards: fitness is walk-forward WITH costs on data
strictly before the traded quarter; the champion trades the next
quarter out-of-sample; generations capped; the RiskGate hard limits
are NOT in the genome and can never evolve.
"""
from __future__ import annotations

import copy
import random

import pandas as pd

from backtest import V2_TURNOVER, run_strategy

GENE_SPACE = {
    "n_estimators": [200, 300, 500],
    "max_depth": [2, 3],
    "learning_rate": [0.01, 0.03, 0.05],
    "subsample": [0.6, 0.8],
    "colsample_bytree": [0.6, 0.8],
    "reg_lambda": [1.0, 5.0, 10.0, 20.0],
    "min_child_weight": [1.0, 5.0, 10.0],
    "feature_set": ["core", "trend", "all"],
    "top_k": [4, 5, 6, 8],
    "min_edge": [0.0, 0.002, 0.005],
}

DEFAULT_GENOME = {
    "n_estimators": 300, "max_depth": 3, "learning_rate": 0.05,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0,
    "min_child_weight": 1.0,
    "feature_set": "all", "top_k": 5, "min_edge": 0.0,
}

PROMOTION_MARGIN = 0.20   # challenger must beat champion by this much
MUTATION_RATE = 0.15      # v1: 0.30 with jumps to any value
ELITES = 3                # v1: 2


def random_genome(rng: random.Random) -> dict:
    return {k: rng.choice(v) for k, v in GENE_SPACE.items()}


def mutate(genome: dict, rng: random.Random, rate: float = MUTATION_RATE) -> dict:
    """Small-step mutation: move to an adjacent option, never jump."""
    child = copy.deepcopy(genome)
    for gene, options in GENE_SPACE.items():
        if rng.random() < rate and len(options) > 1:
            idx = options.index(child[gene]) if child[gene] in options else 0
            step = rng.choice([-1, 1])
            child[gene] = options[min(max(idx + step, 0), len(options) - 1)]
    return child


def crossover(a: dict, b: dict, rng: random.Random) -> dict:
    return {gene: (a[gene] if rng.random() < 0.5 else b[gene])
            for gene in GENE_SPACE}


def fitness_of(metrics: dict) -> float:
    """One sub-period: Sharpe minus stronger DD/turnover penalties."""
    return (metrics["sharpe"]
            - 1.5 * abs(metrics["max_drawdown_pct"]) / 100.0
            - 1.0 * metrics["avg_weekly_turnover_pct"] / 100.0)


def robust_fitness(sub_metrics: list[dict]) -> float:
    """Average and worst-case across sub-periods, equally weighted."""
    fits = [fitness_of(m) for m in sub_metrics]
    return 0.5 * (sum(fits) / len(fits)) + 0.5 * min(fits)


def sub_periods(eval_start, eval_end, n: int = 3):
    """Split [eval_start, eval_end] into n consecutive sub-periods."""
    bounds = pd.date_range(eval_start, eval_end, periods=n + 1)
    return [(bounds[i], bounds[i + 1] - pd.Timedelta(days=1))
            for i in range(n)]


def evaluate_population(feat, population, eval_start, eval_end):
    """Score every genome robustly over sub-periods, costs included."""
    periods = sub_periods(eval_start, eval_end)
    scored = []
    for genome in population:
        subs = []
        for s, e in periods:
            # Quarterly retraining inside fitness evaluation (speed);
            # the champion retrains every rebalance when paper-trading.
            result = run_strategy(feat, genome, s, e, retrain_every=13,
                                  **V2_TURNOVER)
            subs.append(result["metrics"])
        scored.append({
            "genome": genome,
            "metrics": subs[-1],          # most recent sub-period
            "sub_metrics": subs,
            "sub_fitness": [round(fitness_of(m), 4) for m in subs],
            "fitness": round(robust_fitness(subs), 4),
        })
    scored.sort(key=lambda s: s["fitness"], reverse=True)
    return scored


def evolve_one_generation(feat, population, eval_start, eval_end,
                          rng: random.Random, generation: int,
                          champion: dict | None):
    """Evaluate, select with hysteresis, breed. Champion persists."""
    arena = list(population)
    if champion is not None and champion not in arena:
        arena.append(copy.deepcopy(champion))
    scored = evaluate_population(feat, arena, eval_start, eval_end)
    best = scored[0]
    champion_fitness = None
    if champion is not None:
        for s in scored:
            if s["genome"] == champion:
                champion_fitness = s["fitness"]
    # Hysteresis: no promotion on a marginal/noisy fitness edge.
    promoted = (champion is None or champion_fitness is None
                or best["fitness"] > champion_fitness + PROMOTION_MARGIN)
    new_champion = best["genome"] if promoted else champion

    log_rows = [{
        "generation": generation,
        "eval_start": str(eval_start.date()), "eval_end": str(eval_end.date()),
        "rank": i + 1, "fitness": s["fitness"],
        "sub_fitness": "|".join(str(x) for x in s["sub_fitness"]),
        "sharpe": s["metrics"]["sharpe"],
        "total_return_pct": s["metrics"]["total_return_pct"],
        "max_drawdown_pct": s["metrics"]["max_drawdown_pct"],
        "win_rate_pct": s["metrics"]["win_rate_pct"],
        "avg_weekly_turnover_pct": s["metrics"]["avg_weekly_turnover_pct"],
        "is_champion": s["genome"] == new_champion,
        **{f"gene_{k}": v for k, v in s["genome"].items()},
    } for i, s in enumerate(scored)]

    # Breed: top elites + champion persistence, then crossover+mutate.
    next_pop = [copy.deepcopy(s["genome"]) for s in scored[:ELITES]]
    if new_champion not in next_pop:
        next_pop.append(copy.deepcopy(new_champion))
    pool = [s["genome"] for s in scored[: max(4, len(scored) // 2)]]
    while len(next_pop) < len(population):
        a, b = rng.choice(pool), rng.choice(pool)
        next_pop.append(mutate(crossover(a, b, rng), rng))
    info = {"best_fitness": best["fitness"],
            "champion_fitness": champion_fitness,
            "promoted": promoted,
            "promotion_margin": PROMOTION_MARGIN,
            "best_metrics": best["metrics"]}
    return next_pop, new_champion, log_rows, info

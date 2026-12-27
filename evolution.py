"""Self-evolution layer v4: genetic algorithm over ensemble strategies.

v2 kept its robust fitness (trailing 36m, 3 sub-periods, 0.5 mean +
0.5 worst, DD/turnover penalties), +0.20 promotion hysteresis, slow
adjacent-step mutation, elites and champion persistence — those were
principled fixes and stay. v3 widens the genome to the new design
space (model mix, feature set, rebalance cadence, weighting, regime
filter) and starts the champion as the best *pre-OOS-validated*
default from validation.py, so evolution must beat a validated
ensemble, not an arbitrary default.

Honesty guards unchanged: fitness is walk-forward WITH costs on data
strictly before the traded quarter; champion trades the next quarter
out-of-sample; generations capped; RiskGate hard limits are NOT in
the genome and can never evolve. Design space itself was declared
before the v3 OOS run; nothing here is tuned on the final OOS period.
"""
from __future__ import annotations

import copy
import random

import pandas as pd

from backtest import run_buy_and_hold, run_strategy

GENE_SPACE = {
    # v4: SIMPLER genome (anti-overfit) + rectification genes.
    "model_mix": ["et", "et_ridge", "ens3"],
    "feature_set": ["v4core", "v4", "v3"],
    "et_leaf": [5, 10, 20],
    "et_max_features": [0.5, 0.8],
    "top_k": [5, 6, 8],
    "min_edge": [0.0, 0.05, 0.10],
    "abstain_min_names": [0, 3, 5],
    "swap_margin": [0.0, 0.03, 0.06],
    "core_weight": [0.0, 0.3, 0.5],
    "turnover_cap": [0.30, 0.45, 0.60],
    "rebalance_every": [2, 4],
    "weighting": ["invvol", "equal"],
    "regime": ["none", "scale", "half"],
    "meta_label": [False, True],
}

# Fallback default if validation is skipped; main.py replaces this
# with the pre-OOS-validated winner.
DEFAULT_GENOME = {
    "model_mix": "et", "feature_set": "v4", "target": "target_rank",
    "n_estimators": 150, "max_depth": 3, "learning_rate": 0.03,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0,
    "min_child_weight": 5.0, "et_leaf": 10, "et_max_features": 0.8,
    "top_k": 8, "min_edge": 0.0, "abstain_min_names": 3,
    "swap_margin": 0.03, "core_weight": 0.3, "turnover_cap": 0.45,
    "rebalance_every": 2, "weighting": "invvol", "regime": "scale",
    "meta_label": False,
}

PROMOTION_MARGIN = 0.30  # v4: champion persistence up
MUTATION_RATE = 0.10  # v4: slower evolution
ELITES = 3


def random_genome(rng: random.Random) -> dict:
    genome = {k: rng.choice(v) for k, v in GENE_SPACE.items()}
    genome["target"] = "target_rank"
    genome.update({"n_estimators": 150, "max_depth": 3,
                   "learning_rate": 0.03, "subsample": 0.8,
                   "colsample_bytree": 0.8, "reg_lambda": 5.0,
                   "min_child_weight": 5.0})
    return genome


def mutate(genome: dict, rng: random.Random,
           rate: float = MUTATION_RATE) -> dict:
    child = copy.deepcopy(genome)
    for gene, options in GENE_SPACE.items():
        if rng.random() < rate and len(options) > 1:
            idx = options.index(child[gene]) if child[gene] in options else 0
            step = rng.choice([-1, 1])
            child[gene] = options[min(max(idx + step, 0), len(options) - 1)]
    return child


def crossover(a: dict, b: dict, rng: random.Random) -> dict:
    child = {gene: (a[gene] if rng.random() < 0.5 else b[gene])
             for gene in GENE_SPACE}
    child["target"] = a.get("target", "target_rank")
    return child


def fitness_of(metrics: dict, bench: dict | None = None) -> float:
    """Benchmark-aware fitness: Sharpe + excess vs buy&hold - penalties."""
    excess = ((metrics["total_return_pct"] - bench["total_return_pct"]) / 100.0
              if bench else 0.0)
    return (metrics["sharpe"] + 0.5 * excess
            - 1.5 * abs(metrics["max_drawdown_pct"]) / 100.0
            - 1.0 * metrics["avg_weekly_turnover_pct"] / 100.0)


def robust_fitness(sub_metrics: list[dict],
                   bench_metrics: list[dict] | None = None) -> float:
    """v4: variance across folds penalised harder (anti-overfit)."""
    import statistics
    fits = [fitness_of(m, bench_metrics[i] if bench_metrics else None)
            for i, m in enumerate(sub_metrics)]
    spread = statistics.pstdev(fits) if len(fits) > 1 else 0.0
    return 0.35 * (sum(fits) / len(fits)) + 0.45 * min(fits) - 0.5 * spread


def sub_periods(eval_start, eval_end, n: int = 3):
    bounds = pd.date_range(eval_start, eval_end, periods=n + 1)
    return [(bounds[i], bounds[i + 1] - pd.Timedelta(days=1))
            for i in range(n)]


def evaluate_population(feat, population, eval_start, eval_end,
                        cache=None):
    periods = sub_periods(eval_start, eval_end)
    bench = [run_buy_and_hold(feat, s, e)["metrics"] for s, e in periods]
    scored = []
    for genome in population:
        subs = []
        for s, e in periods:
            # Quarterly retraining inside fitness evaluation (speed);
            # champion retrains monthly when paper-trading.
            result = run_strategy(feat, genome, s, e, retrain_every=13,
                                  cache=cache)
            subs.append(result["metrics"])
        scored.append({
            "genome": genome,
            "metrics": subs[-1],
            "sub_metrics": subs,
            "sub_fitness": [round(fitness_of(m, bench[i]), 4) for i, m in enumerate(subs)],
            "fitness": round(robust_fitness(subs, bench), 4),
        })
    scored.sort(key=lambda s: s["fitness"], reverse=True)
    return scored


def evolve_one_generation(feat, population, eval_start, eval_end,
                          rng: random.Random, generation: int,
                          champion: dict | None, cache=None):
    arena = list(population)
    if champion is not None and champion not in arena:
        arena.append(copy.deepcopy(champion))
    scored = evaluate_population(feat, arena, eval_start, eval_end,
                                 cache=cache)
    best = scored[0]
    champion_fitness = None
    if champion is not None:
        for s in scored:
            if s["genome"] == champion:
                champion_fitness = s["fitness"]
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

    next_pop = [copy.deepcopy(s["genome"]) for s in scored[:ELITES]]
    if new_champion not in next_pop:
        next_pop.append(copy.deepcopy(new_champion))
    pool = [s["genome"] for s in scored[:max(4, len(scored) // 2)]]
    while len(next_pop) < len(population):
        a, b = rng.choice(pool), rng.choice(pool)
        next_pop.append(mutate(crossover(a, b, rng), rng))
    info = {"best_fitness": best["fitness"],
            "champion_fitness": champion_fitness,
            "promoted": promoted,
            "promotion_margin": PROMOTION_MARGIN,
            "best_metrics": best["metrics"]}
    return next_pop, new_champion, log_rows, info

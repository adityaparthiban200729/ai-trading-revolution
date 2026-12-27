"""Pre-OOS design validation for v3 (nested walk-forward).

ALL v3 design choices are selected here using ONLY data before
2025-07-01. The final out-of-sample period (2025-07-01 -> 2026-12-24)
is evaluated once afterwards in main.py and is never used for tuning.

Design: inner walk-forward folds (each fold trades a 12-month window
with models trained only on data realised before each rebalance):
  fold 1: 2021-07-01 -> 2022-06-30
  fold 2: 2022-07-01 -> 2023-06-30
  fold 3: 2023-07-01 -> 2024-06-30
  fold 4: 2024-07-01 -> 2025-06-30

Stage A (model/feature/target): 7 candidate model configs, fixed
portfolio (top-5, biweekly, buffer 3, turnover cap 60%, inverse-vol,
regime=half). Stage B (portfolio): best Stage-A model, grid over
top-k x rebalance x weighting x regime (48 combos, predictions cached
so this is cheap). Selection score = robust fitness across folds
(0.5*mean + 0.5*worst of Sharpe - 1.5*|maxDD| - turnover), the same
fitness evolution uses. Costs (15 bps/side) included everywhere.

Multiple-testing caveat: 55 configs are compared on the same folds, so
the winner's validation score is upward-biased. That is exactly why
the untouched OOS evaluation and deflated Sharpe are reported.
"""
from __future__ import annotations

import itertools

import pandas as pd

from backtest import run_strategy

OOS_START = pd.Timestamp("2025-07-01")
FOLDS = [
    (pd.Timestamp("2021-07-01"), pd.Timestamp("2022-06-30")),
    (pd.Timestamp("2022-07-01"), pd.Timestamp("2023-06-30")),
    (pd.Timestamp("2023-07-01"), pd.Timestamp("2024-06-30")),
    (pd.Timestamp("2024-07-01"), pd.Timestamp("2025-06-30")),
]
assert all(end < OOS_START for _, end in FOLDS)

BASE_GENOME = {
    "n_estimators": 150, "max_depth": 3, "learning_rate": 0.03,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0,
    "min_child_weight": 5.0, "top_k": 5, "min_edge": 0.0,
    "rebalance_every": 2, "weighting": "invvol", "regime": "half",
}

STAGE_A = [
    ("xgb_raw_all (v2-style)", {"model_mix": "xgb", "feature_set": "all",
                                "target": "target"}),
    ("xgb_rank_v3", {"model_mix": "xgb", "feature_set": "v3",
                     "target": "target_rank"}),
    ("et_rank_v3", {"model_mix": "et", "feature_set": "v3",
                    "target": "target_rank"}),
    ("ridge_rank_v3", {"model_mix": "ridge", "feature_set": "v3",
                       "target": "target_rank"}),
    ("xgb+et_rank_v3", {"model_mix": "xgb_et", "feature_set": "v3",
                        "target": "target_rank"}),
    ("ens3_rank_v3", {"model_mix": "ens3", "feature_set": "v3",
                      "target": "target_rank"}),
    ("ens3_rank_v3core", {"model_mix": "ens3", "feature_set": "v3core",
                          "target": "target_rank"}),
]


def _fitness(m: dict) -> float:
    return (m["sharpe"] - 1.5 * abs(m["max_drawdown_pct"]) / 100.0
            - m["avg_weekly_turnover_pct"] / 100.0)


def _robust(fold_metrics: list[dict]) -> float:
    fits = [_fitness(m) for m in fold_metrics]
    return 0.5 * (sum(fits) / len(fits)) + 0.5 * min(fits)


def _evaluate(feat, genome, cache) -> dict:
    folds = []
    for start, end in FOLDS:
        # Quarterly retraining in validation folds (declared; champion
        # and default retrain monthly in the OOS evaluation).
        res = run_strategy(feat, genome, start, end, retrain_every=13,
                           cache=cache)
        folds.append(res["metrics"])
    return {
        "robust_fitness": round(_robust(folds), 4),
        "mean_sharpe": round(sum(m["sharpe"] for m in folds) / len(folds), 3),
        "mean_return_pct": round(
            sum(m["total_return_pct"] for m in folds) / len(folds), 2),
        "worst_maxdd_pct": min(m["max_drawdown_pct"] for m in folds),
        "mean_turnover_pct": round(
            sum(m["avg_weekly_turnover_pct"] for m in folds) / len(folds), 1),
        "fold_returns_pct": [m["total_return_pct"] for m in folds],
        "fold_sharpes": [m["sharpe"] for m in folds],
    }


def run_validation(feat, cache: dict | None = None) -> dict:
    """Select v3 design pre-OOS. Returns chosen genome + full summary."""
    cache = cache if cache is not None else {}
    print("=== Pre-OOS validation (folds end 2025-06-30; OOS untouched) ===")
    stage_a = []
    for name, over in STAGE_A:
        genome = {**BASE_GENOME, **over}
        score = _evaluate(feat, genome, cache)
        stage_a.append({"config": name, "genome_overrides": over, **score})
        print(f"  A {name:<24} fitness {score['robust_fitness']:+.3f} "
              f"meanSharpe {score['mean_sharpe']:+.3f} "
              f"foldReturns {score['fold_returns_pct']}")
    best_a = max(stage_a, key=lambda r: r["robust_fitness"])
    print(f"  -> Stage A winner: {best_a['config']}")

    stage_b = []
    for top_k, reb, weighting, regime in itertools.product(
            (4, 5, 6, 8), (2, 4), ("equal", "invvol"),
            ("none", "half", "cash")):
        genome = {**BASE_GENOME, **best_a["genome_overrides"],
                  "top_k": top_k, "rebalance_every": reb,
                  "weighting": weighting, "regime": regime}
        score = _evaluate(feat, genome, cache)
        stage_b.append({"top_k": top_k, "rebalance_every": reb,
                        "weighting": weighting, "regime": regime, **score})
    stage_b.sort(key=lambda r: r["robust_fitness"], reverse=True)
    for r in stage_b[:5]:
        print(f"  B top{r['top_k']} reb{r['rebalance_every']}w "
              f"{r['weighting']:<7} regime={r['regime']:<5} "
              f"fitness {r['robust_fitness']:+.3f} "
              f"meanSharpe {r['mean_sharpe']:+.3f} "
              f"turnover {r['mean_turnover_pct']}%")
    best_b = stage_b[0]
    chosen = {**BASE_GENOME, **best_a["genome_overrides"],
              "top_k": best_b["top_k"],
              "rebalance_every": best_b["rebalance_every"],
              "weighting": best_b["weighting"], "regime": best_b["regime"]}
    print(f"  -> Chosen v3 default genome: {chosen}")
    return {
        "protocol": ("Nested walk-forward: 4 inner 12m folds "
                     "2021-07..2025-06, all design choices selected "
                     "pre-OOS; final OOS 2025-07-01..2026-12-24 "
                     "evaluated once, never used for tuning."),
        "folds": [[str(s.date()), str(e.date())] for s, e in FOLDS],
        "stage_a_model_configs": stage_a,
        "stage_a_winner": best_a["config"],
        "stage_b_top10": stage_b[:10],
        "stage_b_configs_tried": len(stage_b),
        "total_configs_tried": len(stage_a) + len(stage_b),
        "chosen_genome": chosen,
        "multiple_testing_caveat": (
            "55 configs compared on the same folds; winner's validation "
            "fitness is upward-biased. OOS result + deflated Sharpe "
            "are the honest check."),
    }

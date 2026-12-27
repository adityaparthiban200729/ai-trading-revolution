"""Pre-OOS design validation for v4 (mistake rectification).

Every v4 fix is selected ONLY on inner walk-forward folds ending
2025-06-30, with purged+embargoed training (backtest.EMBARGO_DAYS).
Final OOS 2025-07-01 -> 2026-12-24 is evaluated once in main.py.

Fitness v4 (benchmark-aware, variance-penalised):
  per fold: Sharpe + 0.5*excess_return_vs_buyhold
            - 1.5*|maxDD| - turnover
  robust:   0.35*mean + 0.45*worst - 0.5*std across folds

Stage A: model/event/meta/regularisation configs.
Stage B: core-satellite x regime-mode x abstention.
Stage C: cost rules (turnover cap x swap margin x min_edge/rebalance).
Costs 15 bps/side everywhere. Multiple-testing caveat applies and is
counted into the deflated Sharpe in main.py.
"""
from __future__ import annotations

import itertools

import pandas as pd

from backtest import run_buy_and_hold, run_strategy
from evolution import robust_fitness

OOS_START = pd.Timestamp("2025-07-01")
FOLDS = [
    (pd.Timestamp("2021-07-01"), pd.Timestamp("2022-06-30")),
    (pd.Timestamp("2022-07-01"), pd.Timestamp("2023-06-30")),
    (pd.Timestamp("2023-07-01"), pd.Timestamp("2024-06-30")),
    (pd.Timestamp("2024-07-01"), pd.Timestamp("2025-06-30")),
]
assert all(end < OOS_START for _, end in FOLDS)

BASE_GENOME = {
    "model_mix": "et", "feature_set": "v3", "target": "target_rank",
    "n_estimators": 150, "max_depth": 3, "learning_rate": 0.03,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 5.0,
    "min_child_weight": 5.0, "et_leaf": 5, "et_max_features": 0.8,
    "top_k": 8, "min_edge": 0.0, "abstain_min_names": 0,
    "swap_margin": 0.0, "core_weight": 0.0, "turnover_cap": 0.60,
    "rebalance_every": 2, "weighting": "invvol", "regime": "none",
    "meta_label": False,
}

STAGE_A = [
    ("v3_et_baseline", {}),
    ("v4_et_event_features", {"feature_set": "v4"}),
    ("v4core_et_simpler", {"feature_set": "v4core"}),
    ("v4_et_strong_reg", {"feature_set": "v4", "et_leaf": 20,
                          "et_max_features": 0.5}),
    ("v4_ens3_strong_reg", {"feature_set": "v4", "model_mix": "ens3",
                            "et_leaf": 20, "et_max_features": 0.5,
                            "reg_lambda": 20.0, "ridge_alpha": 50.0}),
    ("v4_et_meta_label", {"feature_set": "v4", "et_leaf": 10,
                          "meta_label": True}),
    ("v4core_et_meta_reg", {"feature_set": "v4core", "et_leaf": 20,
                            "et_max_features": 0.5, "meta_label": True}),
]

_BENCH: list[dict] | None = None


def _bench(feat):
    global _BENCH
    if _BENCH is None:
        _BENCH = [run_buy_and_hold(feat, s, e)["metrics"] for s, e in FOLDS]
    return _BENCH


def _evaluate(feat, genome, cache) -> dict:
    bench = _bench(feat)
    folds = []
    for start, end in FOLDS:
        res = run_strategy(feat, genome, start, end, retrain_every=13,
                           cache=cache)
        folds.append(res["metrics"])
    return {
        "robust_fitness": round(robust_fitness(folds, bench), 4),
        "mean_sharpe": round(sum(m["sharpe"] for m in folds) / len(folds), 3),
        "mean_return_pct": round(
            sum(m["total_return_pct"] for m in folds) / len(folds), 2),
        "mean_excess_vs_buyhold_pct": round(
            sum(m["total_return_pct"] - b["total_return_pct"]
                for m, b in zip(folds, bench)) / len(folds), 2),
        "worst_maxdd_pct": min(m["max_drawdown_pct"] for m in folds),
        "mean_turnover_pct": round(
            sum(m["avg_weekly_turnover_pct"] for m in folds) / len(folds), 1),
        "fold_returns_pct": [m["total_return_pct"] for m in folds],
        "fold_sharpes": [m["sharpe"] for m in folds],
    }


def run_validation(feat, cache: dict | None = None) -> dict:
    cache = cache if cache is not None else {}
    print("=== v4 pre-OOS validation (folds end 2025-06-30; OOS untouched) ===")
    bench = _bench(feat)
    print(f"  buy&hold fold returns: {[b['total_return_pct'] for b in bench]}")

    stage_a = []
    for name, over in STAGE_A:
        genome = {**BASE_GENOME, **over}
        score = _evaluate(feat, genome, cache)
        stage_a.append({"config": name, "genome_overrides": over, **score})
        print(f"  A {name:<24} fitness {score['robust_fitness']:+.3f} "
              f"excess {score['mean_excess_vs_buyhold_pct']:+.2f}% "
              f"foldReturns {score['fold_returns_pct']}")
    best_a = max(stage_a, key=lambda r: r["robust_fitness"])
    print(f"  -> Stage A winner: {best_a['config']}")
    genome_a = {**BASE_GENOME, **best_a["genome_overrides"]}

    stage_b = []
    for core_w, regime, abstain in itertools.product(
            (0.0, 0.3, 0.5), ("none", "scale", "half"), (0, 3, 5)):
        genome = {**genome_a, "core_weight": core_w, "regime": regime,
                  "abstain_min_names": abstain}
        score = _evaluate(feat, genome, cache)
        stage_b.append({"core_weight": core_w, "regime": regime,
                        "abstain_min_names": abstain, **score})
    stage_b.sort(key=lambda r: r["robust_fitness"], reverse=True)
    for r in stage_b[:5]:
        print(f"  B core{r['core_weight']} regime={r['regime']:<5} "
              f"abstain{r['abstain_min_names']} "
              f"fitness {r['robust_fitness']:+.3f} "
              f"excess {r['mean_excess_vs_buyhold_pct']:+.2f}%")
    best_b = stage_b[0]
    genome_b = {**genome_a, "core_weight": best_b["core_weight"],
                "regime": best_b["regime"],
                "abstain_min_names": best_b["abstain_min_names"]}

    stage_c = []
    for cap, margin, edge, reb in itertools.product(
            (0.30, 0.45, 0.60), (0.0, 0.03, 0.06), (0.0, 0.05), (2, 4)):
        genome = {**genome_b, "turnover_cap": cap, "swap_margin": margin,
                  "min_edge": edge, "rebalance_every": reb}
        score = _evaluate(feat, genome, cache)
        stage_c.append({"turnover_cap": cap, "swap_margin": margin,
                        "min_edge": edge, "rebalance_every": reb, **score})
    stage_c.sort(key=lambda r: r["robust_fitness"], reverse=True)
    for r in stage_c[:5]:
        print(f"  C cap{r['turnover_cap']} margin{r['swap_margin']} "
              f"edge{r['min_edge']} reb{r['rebalance_every']}w "
              f"fitness {r['robust_fitness']:+.3f} "
              f"turnover {r['mean_turnover_pct']}%")
    best_c = stage_c[0]
    chosen = {**genome_b, "turnover_cap": best_c["turnover_cap"],
              "swap_margin": best_c["swap_margin"],
              "min_edge": best_c["min_edge"],
              "rebalance_every": best_c["rebalance_every"]}
    print(f"  -> Chosen v4 default genome: {chosen}")

    total = len(stage_a) + len(stage_b) + len(stage_c)
    accepted = {
        "event_features_v4": chosen["feature_set"] in ("v4", "v4core"),
        "strong_regularisation": chosen.get("et_leaf", 5) >= 10,
        "meta_labelling": bool(chosen.get("meta_label")),
        "core_satellite": chosen["core_weight"] > 0,
        "regime_exposure": chosen["regime"] != "none",
        "regime_mode": chosen["regime"],
        "abstention": chosen["abstain_min_names"] > 0,
        "cost_swap_margin": chosen["swap_margin"] > 0,
        "turnover_cap_below_60": chosen["turnover_cap"] < 0.60,
        "min_edge_hurdle": chosen["min_edge"] > 0,
        "monthly_rebalance": chosen["rebalance_every"] == 4,
    }
    print(f"  -> Fixes accepted by validation: {accepted}")
    return {
        "protocol": ("v4 nested walk-forward: 4 inner 12m folds "
                     "2021-07..2025-06, purged+embargoed training, "
                     "benchmark-aware variance-penalised fitness; all "
                     "choices selected pre-OOS; final OOS "
                     "2025-07-01..2026-12-24 evaluated once."),
        "folds": [[str(s.date()), str(e.date())] for s, e in FOLDS],
        "buyhold_fold_returns_pct": [b["total_return_pct"] for b in bench],
        "stage_a_model_configs": stage_a,
        "stage_a_winner": best_a["config"],
        "stage_b_top10": stage_b[:10],
        "stage_b_configs_tried": len(stage_b),
        "stage_c_top10": stage_c[:10],
        "stage_c_configs_tried": len(stage_c),
        "total_configs_tried": total,
        "chosen_genome": chosen,
        "fixes_accepted_by_validation": accepted,
        "sentiment_note": ("No historical news-sentiment feature: checked "
                           "2026-12-27, yfinance news returns only ~10 "
                           "recent items per ticker, no free point-in-time "
                           "archive for NSE 2019-2025. Earnings/vol-event "
                           "proxy features added instead; FinBERT "
                           "sentiment = future work (collect headlines "
                           "point-in-time going forward, lag 1 day, "
                           "validate pre-OOS before use)."),
        "multiple_testing_caveat": (
            f"{total} v4 configs compared on the same folds (plus v3's "
            "55 earlier); winner's validation fitness is upward-biased. "
            "OOS + deflated Sharpe + bootstrap CI are the honest check."),
    }

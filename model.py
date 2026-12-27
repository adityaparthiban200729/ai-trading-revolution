"""Model factory: XGBoost if available, else sklearn gradient boosting."""
from __future__ import annotations


def make_model(params: dict, seed: int = 42):
    """params come from a genome (see evolution.py)."""
    try:
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            subsample=float(params["subsample"]),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            reg_lambda=float(params.get("reg_lambda", 1.0)),
            min_child_weight=float(params.get("min_child_weight", 1.0)),
            objective="reg:squarederror",
            n_jobs=4,
            random_state=seed,
        ), "xgboost"
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingRegressor

        return HistGradientBoostingRegressor(
            max_iter=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            learning_rate=float(params["learning_rate"]),
            random_state=seed,
        ), "sklearn HistGradientBoosting (xgboost unavailable)"

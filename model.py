"""Model factory v3: rank-averaged ensemble.

Members (chosen by genome gene `model_mix`):
- xgb:   XGBoost regressor (sklearn HistGradientBoosting fallback)
- et:    ExtraTrees regressor
- ridge: Ridge regression on standardised features

Ensemble prediction = average of each member's cross-sectional
percentile rank on the prediction date. Rank averaging puts members
on a common scale regardless of target scaling and is robust to one
member producing extreme values. With a single member, its raw
prediction is returned (preserves v1/v2 behaviour for `xgb` alone
when the target is the raw return; for rank targets it is already
on a 0..1-ish scale).
"""
from __future__ import annotations

import numpy as np

MODEL_MIXES = {
    "xgb": ["xgb"],
    "et": ["et"],
    "ridge": ["ridge"],
    "xgb_et": ["xgb", "et"],
    "et_ridge": ["et", "ridge"],
    "ens3": ["xgb", "et", "ridge"],
}


def _make_member(kind: str, params: dict, seed: int):
    if kind == "xgb":
        try:
            from xgboost import XGBRegressor

            return XGBRegressor(
                n_estimators=int(params.get("n_estimators", 250)),
                max_depth=int(params.get("max_depth", 3)),
                learning_rate=float(params.get("learning_rate", 0.03)),
                subsample=float(params.get("subsample", 0.8)),
                colsample_bytree=float(params.get("colsample_bytree", 0.8)),
                reg_lambda=float(params.get("reg_lambda", 5.0)),
                min_child_weight=float(params.get("min_child_weight", 5.0)),
                objective="reg:squarederror",
                n_jobs=2,
                random_state=seed,
            )
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor

            return HistGradientBoostingRegressor(
                max_iter=int(params.get("n_estimators", 250)),
                max_depth=int(params.get("max_depth", 3)),
                learning_rate=float(params.get("learning_rate", 0.03)),
                random_state=seed,
            )
    if kind == "et":
        from sklearn.ensemble import ExtraTreesRegressor

        # v4: stronger regularisation genes (et_leaf / et_max_features).
        return ExtraTreesRegressor(
            n_estimators=int(params.get("et_trees", 80)),
            min_samples_leaf=int(params.get("et_leaf", 5)),
            max_features=float(params.get("et_max_features", 0.8)),
            n_jobs=2, random_state=seed)
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), Ridge(alpha=float(params.get("ridge_alpha", 10.0))))
    raise ValueError(f"unknown member {kind}")


class RankEnsemble:
    """fit(X, y) / predict(X) with rank-averaged member predictions."""

    def __init__(self, params: dict, seed: int = 42):
        mix = params.get("model_mix", "xgb")
        self.kinds = MODEL_MIXES[mix]
        self.members = [_make_member(k, params, seed + i)
                        for i, k in enumerate(self.kinds)]

    def fit(self, X, y):
        for m in self.members:
            m.fit(X, y)
        return self

    def predict(self, X):
        preds = [np.asarray(m.predict(X), dtype=float)
                 for m in self.members]
        if len(preds) == 1:
            return preds[0]
        ranks = []
        for p in preds:
            order = np.argsort(np.argsort(p))
            ranks.append((order + 1) / len(p))
        return np.mean(ranks, axis=0)


def make_model(params: dict, seed: int = 42):
    """Back-compatible factory: returns (model, label)."""
    model = RankEnsemble(params, seed=seed)
    return model, "+".join(model.kinds)

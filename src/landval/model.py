"""Model zoo, spatial block cross-validation, tuning, versioned model registry."""
from __future__ import annotations

import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from xgboost import XGBRegressor

from .config import MODELS, load_config
from .features import SPATIAL_FEATURES
from .schema import encode_ad_features

REGISTRY = MODELS / "registry.json"


def _n_jobs() -> int:
    """Few threads: containers (e.g. Streamlit Cloud) report the host's CPU count, and
    oversubscribing threads makes XGBoost/LightGBM extremely slow on small data."""
    if "LANDVAL_N_JOBS" in os.environ:
        return int(os.environ["LANDVAL_N_JOBS"])
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, min(cpus, 4))


N_JOBS = _n_jobs()

# Hyper-parameter candidates: each model is trained again with every set and the
# best set (lowest spatial-CV RMSE) is kept.
PARAM_GRID = {
    "RandomForest": [
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 1, "max_features": 1.0},
        {"n_estimators": 500, "max_depth": 12, "min_samples_leaf": 2, "max_features": 0.5},
        {"n_estimators": 500, "max_depth": 8, "min_samples_leaf": 4, "max_features": 0.33},
    ],
    "XGBoost": [
        {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "subsample": 1.0, "colsample_bytree": 1.0},
        {"n_estimators": 600, "learning_rate": 0.03, "max_depth": 4, "subsample": 0.8, "colsample_bytree": 0.8},
        {"n_estimators": 800, "learning_rate": 0.02, "max_depth": 3, "subsample": 0.7, "colsample_bytree": 0.7,
         "min_child_weight": 3},
    ],
    "LightGBM": [
        {"n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31, "min_child_samples": 20},
        {"n_estimators": 600, "learning_rate": 0.03, "num_leaves": 15, "min_child_samples": 10,
         "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8},
        {"n_estimators": 800, "learning_rate": 0.02, "num_leaves": 7, "min_child_samples": 15,
         "subsample": 0.7, "subsample_freq": 1, "colsample_bytree": 0.7, "reg_lambda": 1.0},
    ],
}


def make_model(name: str, params: dict):
    rs = load_config()["model"]["random_state"]
    if name == "RandomForest":
        return RandomForestRegressor(random_state=rs, n_jobs=N_JOBS, **params)
    if name == "XGBoost":
        return XGBRegressor(random_state=rs, n_jobs=N_JOBS, tree_method="hist", **params)
    if name == "LightGBM":
        return LGBMRegressor(random_state=rs, n_jobs=N_JOBS, verbose=-1, **params)
    raise ValueError(name)


def build_X(listings: pd.DataFrame, spatial: pd.DataFrame) -> pd.DataFrame:
    ad = encode_ad_features(listings.reset_index(drop=True))
    return pd.concat([ad, spatial.reset_index(drop=True)[SPATIAL_FEATURES]], axis=1)


def feature_columns(X: pd.DataFrame) -> list[str]:
    return list(X.columns)


def spatial_blocks(x, y, size_m: float) -> np.ndarray:
    bx = np.floor(np.asarray(x) / size_m).astype(int)
    by = np.floor(np.asarray(y) / size_m).astype(int)
    _, ids = np.unique(np.c_[bx, by], axis=0, return_inverse=True)
    return ids.ravel()


def _to_target(y):
    return np.log(y) if load_config()["model"]["log_target"] else y


def _from_target(p):
    return np.exp(p) if load_config()["model"]["log_target"] else p


def metrics(y_true, y_pred) -> dict:
    return {
        "r2": float(r2_score(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "mae": float(mean_absolute_error(y_true, y_pred)),
    }


def spatial_cv(name, params, X, y, groups, folds=None):
    """Spatial (block) CV. Returns metrics in TL/m² and the out-of-fold predictions."""
    folds = folds or load_config()["model"]["cv_folds"]
    folds = min(folds, len(np.unique(groups)))
    oof = np.zeros(len(y))
    fold_scores = []
    for tr, te in GroupKFold(n_splits=folds).split(X, y, groups):
        m = make_model(name, params).fit(X.iloc[tr], _to_target(y[tr]))
        oof[te] = _from_target(m.predict(X.iloc[te]))
        fold_scores.append(metrics(y[te], oof[te]))
    res = metrics(y, oof)
    res["r2_fold_sd"] = float(np.std([s["r2"] for s in fold_scores]))
    res["rmse_fold_sd"] = float(np.std([s["rmse"] for s in fold_scores]))
    return res, oof


def tune_and_compare(X, y, groups, progress=None):
    """Train each model with every parameter set; return (tuning table, comparison table, best)."""
    rows, best = [], {}
    total = sum(len(v) for v in PARAM_GRID.values())
    k = 0
    for name, grid in PARAM_GRID.items():
        for i, params in enumerate(grid):
            res, oof = spatial_cv(name, params, X, y, groups)
            rows.append({"model": name, "param_set": i + 1, "params": json.dumps(params), **res})
            if name not in best or res["rmse"] < best[name]["metrics"]["rmse"]:
                best[name] = {"params": params, "metrics": res, "oof": oof}
            k += 1
            if progress:
                progress(k / total, f"{name} set {i + 1}: R²={res['r2']:.3f}, RMSE={res['rmse']:.0f}")
    tuning = pd.DataFrame(rows)
    comp = pd.DataFrame([{"model": n, "best_params": json.dumps(b["params"]), **b["metrics"]}
                         for n, b in best.items()]).sort_values("rmse").reset_index(drop=True)
    return tuning, comp, best


def fit_final(name, params, X, y):
    return make_model(name, params).fit(X, _to_target(y))


def predict_unit(bundle: dict, X: pd.DataFrame) -> np.ndarray:
    X = X.reindex(columns=bundle["features"])
    return _from_target(bundle["model"].predict(X))


# ----------------------------------------------------------------- registry
def _read_registry() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text(encoding="utf-8"))
    return {"current": None, "versions": []}


def save_bundle(model, name, params, features, cv_metrics, n_train, note="") -> dict:
    reg = _read_registry()
    version = f"v{len(reg['versions']) + 1}"
    created = datetime.now().strftime("%Y-%m-%d %H:%M")
    bundle = {"model": model, "name": name, "params": params, "features": features,
              "version": version, "created": created, "cv_metrics": cv_metrics, "n_train": n_train}
    joblib.dump(bundle, MODELS / f"model_{version}.joblib", compress=3)
    reg["versions"].append({"version": version, "created": created, "model": name, "params": params,
                            "n_train": n_train, "note": note, **{f"cv_{k}": v for k, v in cv_metrics.items()}})
    reg["current"] = version
    REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")
    return bundle


def load_bundle(version: str | None = None) -> dict:
    reg = _read_registry()
    version = version or reg["current"]
    return joblib.load(MODELS / f"model_{version}.joblib")


def save_oof(version: str, ids, oof):
    """Out-of-fold (spatial CV) predictions of the training listings for a model version."""
    pd.DataFrame({"ilan_no": list(ids), "oof_pred_tl_m2": oof}).to_csv(MODELS / f"oof_{version}.csv", index=False)


def load_oof(version: str) -> pd.DataFrame | None:
    p = MODELS / f"oof_{version}.csv"
    return pd.read_csv(p) if p.exists() else None


def reset_registry():
    """Start a fresh registry (initial training). Old model files are removed."""
    for f in [*MODELS.glob("model_v*.joblib"), *MODELS.glob("oof_v*.csv")]:
        f.unlink()
    REGISTRY.unlink(missing_ok=True)


def registry() -> dict:
    return _read_registry()


def set_current(version: str):
    reg = _read_registry()
    reg["current"] = version
    REGISTRY.write_text(json.dumps(reg, indent=2, ensure_ascii=False), encoding="utf-8")

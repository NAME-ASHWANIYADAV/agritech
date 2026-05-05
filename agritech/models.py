"""ML models for district-level wheat area estimation.

Provides LightGBM, Random Forest, Ridge Regression, and NDVI threshold
models within a unified experiment framework.  Supports Optuna-based
hyperparameter tuning for LightGBM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
)

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None

try:
    import optuna

    optuna.logging.set_verbosity(optuna.logging.WARNING)
except ImportError:  # pragma: no cover
    optuna = None


# ======================================================================
# Data containers
# ======================================================================


@dataclass
class ModelConfig:
    """Configuration for a single model experiment."""

    name: str
    description: str
    feature_columns: List[str]
    model_type: str  # "lightgbm", "rf", "ridge", "threshold"
    params: Dict[str, Any] = field(default_factory=dict)
    hp_tuning: bool = False
    tuning_trials: int = 50


@dataclass
class ExperimentResult:
    """Container for results of a single model experiment."""

    config: ModelConfig
    train_metrics: Dict[str, float]
    test_metrics: Optional[Dict[str, float]] = None
    feature_importance: Optional[pd.DataFrame] = None
    predictions: Optional[pd.DataFrame] = None
    cv_scores: Optional[List[Dict[str, float]]] = None
    best_params: Optional[Dict[str, Any]] = None
    model: Any = None


# ======================================================================
# Feature matrix preparation
# ======================================================================


def prepare_feature_matrix(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Build aligned X, y arrays from feature and ground-truth DataFrames.

    Parameters
    ----------
    feature_df : pd.DataFrame
        District-level features (from GEE + climate).
    gt_df : pd.DataFrame
        DES ground truth with ``gt_area_ha``.
    feature_columns : list of str
        Which columns to include in X.

    Returns
    -------
    merged : pd.DataFrame
        Joined DataFrame with all columns.
    X : np.ndarray
        Feature matrix (n_samples, n_features).
    y : np.ndarray
        Target vector (gt_area_ha).
    groups : np.ndarray
        Year labels for temporal CV grouping.
    """
    gt_small = gt_df[
        ["state", "district_norm", "year_start", "gt_area_ha"]
    ].drop_duplicates()

    merged = feature_df.merge(
        gt_small,
        on=["state", "district_norm", "year_start"],
        how="inner",
    )

    # Filter to available feature columns
    available = [c for c in feature_columns if c in merged.columns]
    if not available:
        raise ValueError(
            f"None of the requested features are in the DataFrame. "
            f"Available: {sorted(merged.columns.tolist())}"
        )

    X = merged[available].fillna(0).values.astype(np.float64)
    y = merged["gt_area_ha"].values.astype(np.float64)
    groups = merged["year_start"].values

    return merged, X, y, groups


# ======================================================================
# NDVI Threshold Optimizer (Model A)
# ======================================================================


def optimize_threshold(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    threshold_range: Tuple[float, float] = (0.20, 0.65),
    step: float = 0.01,
) -> ExperimentResult:
    """Sweep NDVI thresholds and select best by MAE.

    Requires ``pred_area_ha`` in feature_df (from legacy extraction
    with different thresholds) or uses ``peak_ndvi_value`` to simulate.
    """
    from agritech.metrics import compute_metrics

    gt_small = gt_df[
        ["state", "district_norm", "year_start", "gt_area_ha"]
    ].drop_duplicates()

    merged = feature_df.merge(
        gt_small,
        on=["state", "district_norm", "year_start"],
        how="inner",
    )

    best_mae = float("inf")
    best_threshold = 0.35
    results = []

    thresholds = np.arange(threshold_range[0], threshold_range[1] + step, step)
    for thr in thresholds:
        if "pred_area_ha" in merged.columns:
            # Scale pred_area_ha based on threshold adjustment
            scale_factor = 0.35 / max(thr, 0.01)
            test_df = merged.copy()
            test_df["pred_area_ha"] = test_df["pred_area_ha"] * scale_factor
            m = compute_metrics(test_df)
            results.append({"threshold": thr, "mae": m.mae, "r2": m.r2})
            if m.mae < best_mae:
                best_mae = m.mae
                best_threshold = thr

    config = ModelConfig(
        name="model_a",
        description=f"Calibrated NDVI threshold = {best_threshold:.2f}",
        feature_columns=["pred_area_ha"],
        model_type="threshold",
        params={"threshold": best_threshold},
    )

    return ExperimentResult(
        config=config,
        train_metrics={"mae_ha": best_mae, "best_threshold": best_threshold},
        cv_scores=results,
    )


# ======================================================================
# Ridge Regression (Model B — current baseline)
# ======================================================================


def train_ridge(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    alpha: float = 0.1,
) -> ExperimentResult:
    """Train Ridge regression on district-level features (current method)."""
    from agritech.metrics import compute_metrics

    merged, X, y, groups = prepare_feature_matrix(
        feature_df, gt_df, feature_columns
    )

    # Standardize
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_std[X_std < 1e-8] = 1.0
    X_n = (X - X_mean) / X_std

    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(X_n, y)
    preds = np.maximum(model.predict(X_n), 0)

    pred_df = merged.copy()
    pred_df["pred_area_ha"] = preds
    metrics = compute_metrics(pred_df)

    # Feature importance (absolute coefficients)
    available = [c for c in feature_columns if c in merged.columns]
    importance = pd.DataFrame({
        "feature": available,
        "importance": np.abs(model.coef_),
    }).sort_values("importance", ascending=False)

    config = ModelConfig(
        name="model_b",
        description="Ridge Regression (current baseline)",
        feature_columns=feature_columns,
        model_type="ridge",
        params={"alpha": alpha},
    )

    return ExperimentResult(
        config=config,
        train_metrics=metrics.as_dict(),
        feature_importance=importance,
        predictions=pred_df,
        model=model,
    )


# ======================================================================
# LightGBM (Models C, D, E)
# ======================================================================


def _default_lgbm_params() -> Dict[str, Any]:
    return {
        "objective": "regression",
        "metric": "mae",
        "n_estimators": 500,
        "max_depth": 6,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 10,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 1.0,
        "reg_lambda": 1.0,
        "random_state": 42,
        "verbosity": -1,
        "n_jobs": -1,
    }


def tune_lightgbm(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_trials: int = 50,
) -> Dict[str, Any]:
    """Bayesian hyperparameter optimization with Optuna.

    Uses leave-one-year-out CV as the objective.
    """
    if optuna is None:
        raise ImportError("optuna is required for hyperparameter tuning")
    if lgb is None:
        raise ImportError("lightgbm is required")

    unique_years = np.unique(groups)

    def objective(trial):
        params = {
            "objective": "regression",
            "metric": "mae",
            "verbosity": -1,
            "n_jobs": -1,
            "random_state": 42,
            "n_estimators": trial.suggest_int("n_estimators", 100, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "learning_rate": trial.suggest_float(
                "learning_rate", 0.01, 0.3, log=True
            ),
            "num_leaves": trial.suggest_int("num_leaves", 15, 127),
            "min_child_samples": trial.suggest_int(
                "min_child_samples", 5, 50
            ),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float(
                "colsample_bytree", 0.3, 1.0
            ),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "reg_lambda": trial.suggest_float(
                "reg_lambda", 1e-3, 10, log=True
            ),
        }

        maes = []
        for test_year in unique_years:
            train_mask = groups != test_year
            test_mask = groups == test_year
            if test_mask.sum() < 2:
                continue

            model = lgb.LGBMRegressor(**params)
            model.fit(X[train_mask], y[train_mask])
            preds = model.predict(X[test_mask])
            mae = np.mean(np.abs(y[test_mask] - preds))
            maes.append(mae)

        return np.mean(maes) if maes else float("inf")

    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best = _default_lgbm_params()
    best.update(study.best_params)
    return best


def train_lightgbm(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    params: Optional[Dict[str, Any]] = None,
    hp_tuning: bool = False,
    tuning_trials: int = 50,
    model_name: str = "model_e",
    description: str = "LightGBM",
) -> ExperimentResult:
    """Train a LightGBM regressor on district-level features."""
    if lgb is None:
        raise ImportError(
            "lightgbm is required. Install with: pip install lightgbm"
        )

    from agritech.metrics import compute_metrics

    merged, X, y, groups = prepare_feature_matrix(
        feature_df, gt_df, feature_columns
    )

    # Hyperparameter tuning
    if hp_tuning:
        print(f"[{model_name.upper()}] Running Optuna tuning ({tuning_trials} trials)...")
        best_params = tune_lightgbm(X, y, groups, n_trials=tuning_trials)
    elif params:
        best_params = _default_lgbm_params()
        best_params.update(params)
    else:
        best_params = _default_lgbm_params()

    # Train final model on all data
    model = lgb.LGBMRegressor(**best_params)
    model.fit(X, y)
    preds = np.maximum(model.predict(X), 0)

    pred_df = merged.copy()
    pred_df["pred_area_ha"] = preds
    metrics = compute_metrics(pred_df)

    # Feature importance
    available = [c for c in feature_columns if c in merged.columns]
    importance = pd.DataFrame({
        "feature": available,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    config = ModelConfig(
        name=model_name,
        description=description,
        feature_columns=feature_columns,
        model_type="lightgbm",
        params=best_params,
        hp_tuning=hp_tuning,
        tuning_trials=tuning_trials,
    )

    return ExperimentResult(
        config=config,
        train_metrics=metrics.as_dict(),
        feature_importance=importance,
        predictions=pred_df,
        best_params=best_params,
        model=model,
    )


# ======================================================================
# Random Forest (Model F)
# ======================================================================


def train_random_forest(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    n_estimators: int = 500,
    max_depth: int = 10,
    model_name: str = "model_f",
    description: str = "Random Forest",
) -> ExperimentResult:
    """Train a Random Forest regressor on district-level features."""
    from agritech.metrics import compute_metrics

    merged, X, y, groups = prepare_feature_matrix(
        feature_df, gt_df, feature_columns
    )

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_leaf=5,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X, y)
    preds = np.maximum(model.predict(X), 0)

    pred_df = merged.copy()
    pred_df["pred_area_ha"] = preds
    metrics = compute_metrics(pred_df)

    available = [c for c in feature_columns if c in merged.columns]
    importance = pd.DataFrame({
        "feature": available,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    config = ModelConfig(
        name=model_name,
        description=description,
        feature_columns=feature_columns,
        model_type="rf",
        params={"n_estimators": n_estimators, "max_depth": max_depth},
    )

    return ExperimentResult(
        config=config,
        train_metrics=metrics.as_dict(),
        feature_importance=importance,
        predictions=pred_df,
        model=model,
    )


# ======================================================================
# Model comparison utility
# ======================================================================


def compare_models(results: List[ExperimentResult]) -> pd.DataFrame:
    """Build a comparison table from multiple experiment results."""
    rows = []
    for r in results:
        row = {
            "model": r.config.name,
            "description": r.config.description,
            "model_type": r.config.model_type,
            "n_features": len(r.config.feature_columns),
        }
        if r.train_metrics:
            for k, v in r.train_metrics.items():
                row[f"train_{k}"] = v
        if r.cv_scores and isinstance(r.cv_scores, list):
            # Average CV metrics
            cv_keys = set()
            for s in r.cv_scores:
                if isinstance(s, dict):
                    cv_keys.update(s.keys())
            for k in cv_keys:
                vals = [
                    s[k] for s in r.cv_scores
                    if isinstance(s, dict) and k in s
                    and not (isinstance(s[k], float) and math.isnan(s[k]))
                ]
                if vals:
                    row[f"cv_mean_{k}"] = np.mean(vals)
                    row[f"cv_std_{k}"] = np.std(vals)
        rows.append(row)

    return pd.DataFrame(rows)

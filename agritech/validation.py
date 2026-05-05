"""Cross-validation strategies for robust model evaluation.

Provides temporal, spatial, and state-transfer holdout schemes
plus bootstrap confidence intervals.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover
    lgb = None


# ======================================================================
# Cross-validation strategies
# ======================================================================


def temporal_cv(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Leave-one-year-out cross-validation.

    Trains on all years except one, tests on the held-out year.
    Returns per-fold metrics.
    """
    from agritech.metrics import compute_metrics
    from agritech.models import prepare_feature_matrix

    merged, X, y, groups = prepare_feature_matrix(
        feature_df, gt_df, feature_columns
    )
    unique_years = sorted(np.unique(groups))
    fold_results = []

    for test_year in unique_years:
        train_mask = groups != test_year
        test_mask = groups == test_year

        if test_mask.sum() < 2 or train_mask.sum() < 5:
            continue

        model = _build_model(model_type, model_params)
        model.fit(X[train_mask], y[train_mask])
        preds = np.maximum(model.predict(X[test_mask]), 0)

        test_df = merged[test_mask].copy()
        test_df["pred_area_ha"] = preds
        m = compute_metrics(test_df)

        fold_results.append({
            "fold": f"year_{int(test_year)}",
            "test_year": int(test_year),
            "n_test": int(test_mask.sum()),
            "n_train": int(train_mask.sum()),
            **m.as_dict(),
        })

    return fold_results


def spatial_cv(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None,
    n_folds: int = 5,
) -> List[Dict[str, Any]]:
    """Grouped spatial cross-validation by district.

    Districts are grouped into folds so that each district appears in
    exactly one test fold.
    """
    from agritech.metrics import compute_metrics
    from agritech.models import prepare_feature_matrix

    merged, X, y, groups = prepare_feature_matrix(
        feature_df, gt_df, feature_columns
    )

    # Group by district_norm
    district_groups = merged["district_norm"].values
    unique_districts = np.unique(district_groups)
    district_ids = np.array([
        np.where(unique_districts == d)[0][0] for d in district_groups
    ])

    gkf = GroupKFold(n_splits=min(n_folds, len(unique_districts)))
    fold_results = []

    for fold_idx, (train_idx, test_idx) in enumerate(
        gkf.split(X, y, groups=district_ids)
    ):
        if len(test_idx) < 2:
            continue

        model = _build_model(model_type, model_params)
        model.fit(X[train_idx], y[train_idx])
        preds = np.maximum(model.predict(X[test_idx]), 0)

        test_df = merged.iloc[test_idx].copy()
        test_df["pred_area_ha"] = preds
        m = compute_metrics(test_df)

        test_districts = sorted(
            merged.iloc[test_idx]["district_norm"].unique().tolist()
        )
        fold_results.append({
            "fold": f"spatial_{fold_idx}",
            "n_test": len(test_idx),
            "n_train": len(train_idx),
            "test_districts": test_districts,
            **m.as_dict(),
        })

    return fold_results


def state_transfer(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    train_state: str,
    test_state: str,
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Train on one state, test on another.

    Strict geographic transferability test.
    """
    from agritech.metrics import compute_metrics
    from agritech.models import prepare_feature_matrix

    merged, X, y, groups = prepare_feature_matrix(
        feature_df, gt_df, feature_columns
    )

    train_mask = merged["state"].values == train_state
    test_mask = merged["state"].values == test_state

    if train_mask.sum() < 5 or test_mask.sum() < 2:
        return {
            "fold": f"{train_state}_to_{test_state}",
            "error": "Insufficient samples",
        }

    model = _build_model(model_type, model_params)
    model.fit(X[train_mask], y[train_mask])
    preds = np.maximum(model.predict(X[test_mask]), 0)

    test_df = merged[test_mask].copy()
    test_df["pred_area_ha"] = preds
    m = compute_metrics(test_df)

    return {
        "fold": f"{train_state}_to_{test_state}",
        "train_state": train_state,
        "test_state": test_state,
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        **m.as_dict(),
    }


# ======================================================================
# Bootstrap confidence intervals
# ======================================================================


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap confidence interval for a metric.

    Parameters
    ----------
    metric_fn : callable
        Function(y_true, y_pred) -> float.

    Returns
    -------
    point_estimate, ci_lower, ci_upper
    """
    rng = np.random.default_rng(seed)
    n = len(y_true)
    estimates = []

    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        val = metric_fn(y_true[idx], y_pred[idx])
        if not np.isnan(val):
            estimates.append(val)

    if not estimates:
        return float("nan"), float("nan"), float("nan")

    point = metric_fn(y_true, y_pred)
    alpha = (1 - ci) / 2
    lower = float(np.percentile(estimates, 100 * alpha))
    upper = float(np.percentile(estimates, 100 * (1 - alpha)))
    return point, lower, upper


# ======================================================================
# Run all CV strategies
# ======================================================================


def run_all_cv(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    feature_columns: List[str],
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None,
    strategies: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run multiple CV strategies and return consolidated results."""
    if strategies is None:
        strategies = ["temporal", "spatial", "state"]

    results = {}

    if "temporal" in strategies:
        print("[CV] Running temporal (leave-one-year-out)...")
        results["temporal"] = temporal_cv(
            feature_df, gt_df, feature_columns, model_type, model_params
        )

    if "spatial" in strategies:
        print("[CV] Running spatial (grouped by district)...")
        results["spatial"] = spatial_cv(
            feature_df, gt_df, feature_columns, model_type, model_params
        )

    if "state" in strategies:
        print("[CV] Running state transfer...")
        states = sorted(feature_df["state"].unique().tolist())
        state_results = []
        for i, train_s in enumerate(states):
            for j, test_s in enumerate(states):
                if i != j:
                    r = state_transfer(
                        feature_df, gt_df, feature_columns,
                        train_s, test_s, model_type, model_params,
                    )
                    state_results.append(r)
        results["state"] = state_results

    return results


# ======================================================================
# Internal helpers
# ======================================================================


def _build_model(model_type: str, params: Optional[Dict[str, Any]] = None):
    """Instantiate a scikit-learn-compatible model."""
    params = params or {}

    if model_type == "lightgbm":
        if lgb is None:
            raise ImportError("lightgbm is required")
        defaults = {
            "objective": "regression",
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
        defaults.update(params)
        return lgb.LGBMRegressor(**defaults)

    elif model_type == "rf":
        from sklearn.ensemble import RandomForestRegressor
        defaults = {
            "n_estimators": 500,
            "max_depth": 10,
            "min_samples_leaf": 5,
            "random_state": 42,
            "n_jobs": -1,
        }
        defaults.update(params)
        return RandomForestRegressor(**defaults)

    elif model_type == "ridge":
        defaults = {"alpha": 0.1}
        defaults.update(params)
        return Ridge(**defaults)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

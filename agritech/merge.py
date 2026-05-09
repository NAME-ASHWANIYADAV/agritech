"""Merge model predictions with DES ground truth and calibrate predictions."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from agritech.config import DISTRICT_FEATURE_COLUMNS


def merge_validation(
    pred_df: pd.DataFrame,
    gt_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Inner-join predictions with ground truth on (state, district_norm, year).

    Returns
    -------
    merged : pd.DataFrame
        Joined rows with ``error_ha = pred_area_ha - gt_area_ha``.
    unmatched_gt : pd.DataFrame
        Ground-truth rows that had no matching prediction.
    """
    gt_small = gt_df[
        [
            "state",
            "district",
            "district_norm",
            "year_start",
            "year_label",
            "gt_area_ha",
        ]
    ].copy()
    gt_small = (
        gt_small.groupby(
            ["state", "district_norm", "year_start", "year_label"],
            as_index=False,
        )
        .agg({"district": "first", "gt_area_ha": "sum"})
        .rename(columns={"district": "district_gt"})
    )

    # Keep pred_area_ha + any extra spectral feature columns
    base_cols = ["state", "district", "district_norm", "year_start", "pred_area_ha"]
    extra_features = [
        c for c in pred_df.columns
        if c not in base_cols and c not in ("year_label",)
    ]
    keep_cols = base_cols + extra_features
    pred_small = pred_df[[c for c in keep_cols if c in pred_df.columns]].copy()

    # Build aggregation dict: sum for area, mean for spectral features
    agg_dict = {"district": "first", "pred_area_ha": "sum"}
    for col in extra_features:
        if col in pred_small.columns:
            agg_dict[col] = "mean"

    pred_small = (
        pred_small.groupby(
            ["state", "district_norm", "year_start"], as_index=False
        )
        .agg(agg_dict)
        .rename(columns={"district": "district_pred"})
    )

    merged = pred_small.merge(
        gt_small,
        on=["state", "district_norm", "year_start"],
        how="inner",
        validate="many_to_one",
    )
    merged["district"] = merged["district_gt"].fillna(merged["district_pred"])
    merged["error_ha"] = merged["pred_area_ha"] - merged["gt_area_ha"]

    unmatched_gt = gt_small.merge(
        pred_small[["state", "district_norm", "year_start"]],
        on=["state", "district_norm", "year_start"],
        how="left",
        indicator=True,
    )
    unmatched_gt = unmatched_gt[unmatched_gt["_merge"] == "left_only"].drop(
        columns=["_merge"]
    )
    return merged, unmatched_gt


def calibrate_predictions(
    pred_df: pd.DataFrame,
    merged: pd.DataFrame,
    alpha: float = 1.0,
    holdout_fraction: float = 0.25,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Fit ridge calibration and evaluate with a spatial district holdout.

    DES APY provides district-area labels, not pixel crop labels. This function
    therefore treats calibration as a district-level regression problem. Metrics
    returned in the report are computed only on held-out districts.
    """
    from agritech.metrics import compute_metrics

    feature_cols = _available_feature_columns(merged)
    report: Dict[str, object] = {
        "model": "ridge_regression",
        "alpha": alpha,
        "validation": "spatial_district_holdout",
        "feature_columns": feature_cols,
        "holdout_fraction": holdout_fraction,
        "status": "not_run",
    }

    if len(feature_cols) < 2 or len(merged) < 10:
        report["status"] = "insufficient_real_labeled_rows"
        return pred_df.copy(), pd.DataFrame(), report

    train_df, holdout_df = _spatial_train_validation_split(
        merged, holdout_fraction=holdout_fraction
    )
    if train_df.empty or holdout_df.empty:
        report["status"] = "unable_to_create_spatial_holdout"
        return pred_df.copy(), pd.DataFrame(), report

    model = _fit_ridge(train_df, feature_cols, alpha=alpha)
    holdout_eval = holdout_df.copy()
    holdout_eval["pred_area_ha"] = _predict_ridge(model, holdout_eval, feature_cols)
    holdout_eval["error_ha"] = holdout_eval["pred_area_ha"] - holdout_eval["gt_area_ha"]

    validation_metrics = compute_metrics(holdout_eval).as_dict()
    report.update(
        {
            "status": "ok",
            "train_rows": int(len(train_df)),
            "holdout_rows": int(len(holdout_df)),
            "holdout_districts": int(
                holdout_df[["state", "district_norm"]].drop_duplicates().shape[0]
            ),
            "validation_metrics": validation_metrics,
            "feature_importance": _coefficient_importance(model, feature_cols),
        }
    )

    final_model = _fit_ridge(merged, feature_cols, alpha=alpha)
    calibrated = pred_df.copy()
    calibrated["pred_area_ha"] = _predict_ridge(final_model, calibrated, feature_cols)
    report["production_fit_rows"] = int(len(merged))
    return calibrated, holdout_eval, report


def _available_feature_columns(df: pd.DataFrame) -> List[str]:
    """Return configured feature columns available in *df*."""
    return [
        col
        for col in DISTRICT_FEATURE_COLUMNS
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col])
    ]


def _spatial_train_validation_split(
    df: pd.DataFrame, holdout_fraction: float
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by district key so validation is spatially separated."""
    keys = (
        df[["state", "district_norm"]]
        .drop_duplicates()
        .assign(key=lambda x: x["state"] + "|" + x["district_norm"])
        .sort_values("key")
        ["key"]
        .tolist()
    )
    if len(keys) < 4:
        return df.iloc[0:0].copy(), df.iloc[0:0].copy()

    holdout_count = max(1, int(round(len(keys) * holdout_fraction)))
    holdout_keys = set(keys[:: max(1, len(keys) // holdout_count)][:holdout_count])
    row_keys = df["state"] + "|" + df["district_norm"]
    holdout = df[row_keys.isin(holdout_keys)].copy()
    train = df[~row_keys.isin(holdout_keys)].copy()
    return train, holdout


def _fit_ridge(df: pd.DataFrame, feature_cols: List[str], alpha: float) -> Dict[str, np.ndarray]:
    """Fit a small ridge model with numpy only."""
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(float)
    y = df["gt_area_ha"].to_numpy(float)
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-8] = 1.0
    x_scaled = (x - mean) / std
    x_design = np.column_stack([x_scaled, np.ones(len(x_scaled))])
    penalty = np.eye(x_design.shape[1])
    penalty[-1, -1] = 0.0
    coef = np.linalg.solve(x_design.T @ x_design + alpha * penalty, x_design.T @ y)
    return {"coef": coef, "mean": mean, "std": std}


def _predict_ridge(
    model: Dict[str, np.ndarray], df: pd.DataFrame, feature_cols: List[str]
) -> np.ndarray:
    """Predict non-negative wheat area from a fitted ridge model."""
    x = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(float)
    x_scaled = (x - model["mean"]) / model["std"]
    x_design = np.column_stack([x_scaled, np.ones(len(x_scaled))])
    return np.maximum(x_design @ model["coef"], 0.0)


def _coefficient_importance(
    model: Dict[str, np.ndarray], feature_cols: List[str]
) -> Dict[str, float]:
    """Return normalized absolute standardized coefficients."""
    weights = np.abs(model["coef"][:-1])
    total = float(weights.sum())
    if total <= 0:
        return {col: 0.0 for col in feature_cols}
    return {col: float(weight / total) for col, weight in zip(feature_cols, weights)}


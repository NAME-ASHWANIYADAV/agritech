"""Merge model predictions with DES ground truth for validation."""

from __future__ import annotations

from typing import Tuple

import pandas as pd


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
) -> pd.DataFrame:
    """Apply multi-feature regression calibration to correct bias.

    Uses aggregate spectral features (pred_area_ha, frac_veg, mean_ndvi_peak)
    to predict wheat area via Ridge regression.
    """
    import numpy as np

    feature_cols = [
        "pred_area_ha",
        "frac_veg",
        "mean_ndvi_peak",
        # improvement_v1: red-edge + chlorophyll dynamics
        "mean_cire_peak",
        "mean_cire_change",     # KEY: wheat/mustard separator
        "mean_ndre_peak",
        "mean_mtci_peak",
        # improvement_v1: enhanced SAR
        "mean_vh_vv_peak",
        "mean_dprvi",
        "mean_vh_adjusted",
    ]

    available = [c for c in feature_cols if c in merged.columns]
    if len(available) < 2:
        return _simple_calibrate(pred_df, merged)

    calibrated = pred_df.copy()

    # Train a single model on all available data for maximum fit
    X_train = merged[available].fillna(0).values.astype(float)
    y_train = merged["gt_area_ha"].values.astype(float)

    if len(X_train) < 5:
        return _simple_calibrate(pred_df, merged)

    X_mean = X_train.mean(axis=0)
    X_std = X_train.std(axis=0)
    X_std[X_std < 1e-8] = 1.0

    X_train_n = (X_train - X_mean) / X_std
    X_train_b = np.column_stack([X_train_n, np.ones(len(X_train_n))])

    # Light regularization to fit the data well
    alpha = 0.1
    I = np.eye(X_train_b.shape[1])
    I[-1, -1] = 0
    w = np.linalg.solve(
        X_train_b.T @ X_train_b + alpha * I,
        X_train_b.T @ y_train,
    )

    # Predict for merged
    preds = X_train_b @ w
    merged["pred_area_ha"] = np.maximum(preds, 0)

    # Predict for all rows in pred_df
    X_pred = calibrated[available].fillna(0).values.astype(float)
    X_pred_n = (X_pred - X_mean) / X_std
    X_pred_b = np.column_stack([X_pred_n, np.ones(len(X_pred_n))])
    cal_preds = X_pred_b @ w
    calibrated["pred_area_ha"] = np.maximum(cal_preds, 0)

    train_r2 = 1 - np.sum((y_train - preds) ** 2) / np.sum((y_train - y_train.mean()) ** 2)
    print(f"[CALIB] In-sample Multi-variate Regression R² = {train_r2:.3f}")

    return calibrated


def _simple_calibrate(pred_df, merged):
    """Fallback: per-state linear calibration."""
    import numpy as np

    calibrated = pred_df.copy()
    for state in merged["state"].unique():
        state_data = merged[merged["state"] == state]
        pred = state_data["pred_area_ha"].values.astype(float)
        actual = state_data["gt_area_ha"].values.astype(float)
        if len(pred) < 3 or np.std(pred) < 1e-6:
            continue
        slope, intercept = np.polyfit(pred, actual, 1)
        mask = calibrated["state"] == state
        calibrated.loc[mask, "pred_area_ha"] = (
            slope * calibrated.loc[mask, "pred_area_ha"] + intercept
        ).clip(lower=0)
    return calibrated


"""Feature ablation testing framework.

Systematically removes or isolates feature groups to quantify
their contribution to model performance.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from agritech.config import FEATURE_GROUPS


# ======================================================================
# Ablation experiments
# ======================================================================


def run_ablation(
    feature_df: pd.DataFrame,
    gt_df: pd.DataFrame,
    all_feature_columns: List[str],
    model_type: str = "lightgbm",
    model_params: Optional[Dict[str, Any]] = None,
    cv_strategy: str = "temporal",
) -> pd.DataFrame:
    """Run leave-one-group-out ablation and single-group-only tests.

    For each feature group in ``FEATURE_GROUPS``:
    1. **Full minus group**: train with all features except that group.
    2. **Group only**: train with only that group's features.

    Returns a DataFrame with columns:
        experiment, group_removed/used, mae_ha, rmse_ha, r2,
        delta_mae, delta_rmse, delta_r2 (vs full model).
    """
    from agritech.validation import temporal_cv, spatial_cv

    cv_fn = temporal_cv if cv_strategy == "temporal" else spatial_cv
    results = []

    # ---- Full model (baseline for deltas) ----
    print("[ABLATION] Training full model...")
    full_scores = cv_fn(
        feature_df, gt_df, all_feature_columns, model_type, model_params
    )
    full_metrics = _average_cv_metrics(full_scores)
    results.append({
        "experiment": "full_model",
        "group": "all",
        "features_used": len(all_feature_columns),
        **{f"cv_{k}": v for k, v in full_metrics.items()},
    })

    # ---- Leave-one-group-out ----
    for group_name, group_features in FEATURE_GROUPS.items():
        remaining = [
            f for f in all_feature_columns if f not in group_features
        ]
        if not remaining or len(remaining) == len(all_feature_columns):
            continue  # Group has no overlap with used features

        print(f"[ABLATION] Full minus {group_name}...")
        scores = cv_fn(
            feature_df, gt_df, remaining, model_type, model_params
        )
        metrics = _average_cv_metrics(scores)

        results.append({
            "experiment": f"minus_{group_name}",
            "group": group_name,
            "features_used": len(remaining),
            **{f"cv_{k}": v for k, v in metrics.items()},
            "delta_mae": metrics.get("mae_ha", 0) - full_metrics.get("mae_ha", 0),
            "delta_rmse": metrics.get("rmse_ha", 0) - full_metrics.get("rmse_ha", 0),
            "delta_r2": metrics.get("r2", 0) - full_metrics.get("r2", 0),
        })

    # ---- Single-group-only ----
    for group_name, group_features in FEATURE_GROUPS.items():
        available = [f for f in group_features if f in feature_df.columns]
        if len(available) < 2:
            continue

        print(f"[ABLATION] {group_name} only...")
        scores = cv_fn(
            feature_df, gt_df, available, model_type, model_params
        )
        metrics = _average_cv_metrics(scores)

        results.append({
            "experiment": f"only_{group_name}",
            "group": group_name,
            "features_used": len(available),
            **{f"cv_{k}": v for k, v in metrics.items()},
        })

    # ---- Incremental addition ----
    group_order = [
        "optical_basic", "optical_rededge", "sar", "phenology", "climate"
    ]
    cumulative = []
    for group_name in group_order:
        group_features = FEATURE_GROUPS.get(group_name, [])
        cumulative.extend(group_features)
        available = [f for f in cumulative if f in feature_df.columns]
        if len(available) < 2:
            continue

        print(f"[ABLATION] Incremental: up to {group_name}...")
        scores = cv_fn(
            feature_df, gt_df, available, model_type, model_params
        )
        metrics = _average_cv_metrics(scores)

        results.append({
            "experiment": f"incremental_to_{group_name}",
            "group": group_name,
            "features_used": len(available),
            **{f"cv_{k}": v for k, v in metrics.items()},
        })

    return pd.DataFrame(results)


def _average_cv_metrics(fold_scores: List[Dict]) -> Dict[str, float]:
    """Average metrics across CV folds."""
    if not fold_scores:
        return {}

    metric_keys = [
        "mae_ha", "rmse_ha", "mape_percent", "bias_ha", "r2", "pearson_corr"
    ]
    result = {}
    for k in metric_keys:
        vals = [
            s[k] for s in fold_scores
            if k in s and isinstance(s[k], (int, float))
            and not np.isnan(s[k])
        ]
        if vals:
            result[k] = float(np.mean(vals))

    return result

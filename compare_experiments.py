"""Compare baseline vs Paper 1 (red-edge) with calibration applied.

This script loads predictions from both approaches, applies Ridge
regression calibration with different feature sets, and compares
the resulting accuracy metrics.

Baseline features: pred_area_ha, frac_veg, mean_ndvi_peak (3 features)
Paper 1 features:  + mean_ndre_peak, mean_cire_peak, mean_gndvi_peak (6 features)
"""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from agritech.metrics import compute_metrics


def load_and_merge(pred_csv, gt_csv):
    """Load predictions and ground truth, merge on district+year."""
    pred = pd.read_csv(pred_csv)
    gt = pd.read_csv(gt_csv)
    
    merged = pred.merge(
        gt[['state', 'district_norm', 'year_start', 'gt_area_ha']],
        on=['state', 'district_norm', 'year_start'],
        how='inner'
    )
    return merged


def calibrate_and_score(merged, feature_cols, label=""):
    """Apply Ridge calibration and compute metrics.
    
    Uses K-Fold cross-validation for unbiased evaluation.
    """
    available = [c for c in feature_cols if c in merged.columns]
    X = merged[available].fillna(0).values.astype(float)
    y = merged['gt_area_ha'].values.astype(float)
    
    # --- In-sample calibration (legacy approach) ---
    X_mean = X.mean(axis=0)
    X_std = X.std(axis=0)
    X_std[X_std < 1e-8] = 1.0
    X_n = (X - X_mean) / X_std
    
    ridge = Ridge(alpha=0.1)
    ridge.fit(X_n, y)
    preds_insample = np.maximum(ridge.predict(X_n), 0)
    
    merged_insample = merged.copy()
    merged_insample['pred_area_ha'] = preds_insample
    metrics_insample = compute_metrics(merged_insample)
    
    # --- K-Fold Cross-Validation (proper evaluation) ---
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = np.zeros_like(y)
    
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        
        X_mean_fold = X_train.mean(axis=0)
        X_std_fold = X_train.std(axis=0)
        X_std_fold[X_std_fold < 1e-8] = 1.0
        
        X_train_n = (X_train - X_mean_fold) / X_std_fold
        X_test_n = (X_test - X_mean_fold) / X_std_fold
        
        model = Ridge(alpha=0.1)
        model.fit(X_train_n, y_train)
        cv_preds[test_idx] = np.maximum(model.predict(X_test_n), 0)
    
    merged_cv = merged.copy()
    merged_cv['pred_area_ha'] = cv_preds
    metrics_cv = compute_metrics(merged_cv)
    
    return metrics_insample, metrics_cv


def main():
    # Load data
    gt_csv = 'outputs/baseline_punjab/des_wheat_ground_truth.csv'
    
    print("=" * 70)
    print("COMPARISON: Baseline vs Paper 1 (Red-Edge Indices)")
    print("=" * 70)
    
    # --- RAW (no calibration) ---
    print("\n### 1. RAW METRICS (no calibration)")
    
    for name, pred_csv in [
        ("Baseline", "outputs/baseline_punjab/model_predictions_from_gee.csv"),
        ("Paper 1 ", "outputs/paper1_punjab/model_predictions_from_gee.csv"),
    ]:
        merged = load_and_merge(pred_csv, gt_csv)
        m = compute_metrics(merged)
        print(f"  {name}: N={m.n} | MAE={m.mae:,.0f} | RMSE={m.rmse:,.0f} | "
              f"MAPE={m.mape:.1f}% | R²={m.r2:.4f} | r={m.corr:.4f} | Bias={m.bias:,.0f}")
    
    # --- CALIBRATED (in-sample Ridge) ---
    print("\n### 2. IN-SAMPLE CALIBRATED (Ridge Regression)")
    
    baseline_features = ['pred_area_ha', 'frac_veg', 'mean_ndvi_peak']
    paper1_features = ['pred_area_ha', 'frac_veg', 'mean_ndvi_peak', 
                       'mean_ndre_peak', 'mean_cire_peak', 'mean_gndvi_peak']
    
    # Baseline
    merged_base = load_and_merge("outputs/baseline_punjab/model_predictions_from_gee.csv", gt_csv)
    m_base_is, m_base_cv = calibrate_and_score(merged_base, baseline_features, "Baseline")
    
    # Paper 1
    merged_p1 = load_and_merge("outputs/paper1_punjab/model_predictions_from_gee.csv", gt_csv)
    m_p1_is, m_p1_cv = calibrate_and_score(merged_p1, paper1_features, "Paper 1")
    
    print(f"  Baseline (3 feat): N={m_base_is.n} | MAE={m_base_is.mae:,.0f} | RMSE={m_base_is.rmse:,.0f} | "
          f"MAPE={m_base_is.mape:.1f}% | R²={m_base_is.r2:.4f} | r={m_base_is.corr:.4f}")
    print(f"  Paper 1  (6 feat): N={m_p1_is.n} | MAE={m_p1_is.mae:,.0f} | RMSE={m_p1_is.rmse:,.0f} | "
          f"MAPE={m_p1_is.mape:.1f}% | R²={m_p1_is.r2:.4f} | r={m_p1_is.corr:.4f}")
    
    # --- CALIBRATED (K-Fold CV) ---
    print("\n### 3. 5-FOLD CROSS-VALIDATED (unbiased evaluation)")
    
    print(f"  Baseline (3 feat): N={m_base_cv.n} | MAE={m_base_cv.mae:,.0f} | RMSE={m_base_cv.rmse:,.0f} | "
          f"MAPE={m_base_cv.mape:.1f}% | R²={m_base_cv.r2:.4f} | r={m_base_cv.corr:.4f}")
    print(f"  Paper 1  (6 feat): N={m_p1_cv.n} | MAE={m_p1_cv.mae:,.0f} | RMSE={m_p1_cv.rmse:,.0f} | "
          f"MAPE={m_p1_cv.mape:.1f}% | R²={m_p1_cv.r2:.4f} | r={m_p1_cv.corr:.4f}")
    
    # --- Improvement ---
    print("\n### 4. IMPROVEMENT (Paper 1 vs Baseline)")
    mape_diff = m_p1_cv.mape - m_base_cv.mape
    r2_diff = m_p1_cv.r2 - m_base_cv.r2
    mae_diff = m_p1_cv.mae - m_base_cv.mae
    print(f"  MAPE change:  {mape_diff:+.2f}% {'(BETTER ✅)' if mape_diff < 0 else '(WORSE ❌)'}")
    print(f"  R² change:    {r2_diff:+.4f} {'(BETTER ✅)' if r2_diff > 0 else '(WORSE ❌)'}")
    print(f"  MAE change:   {mae_diff:+,.0f} ha {'(BETTER ✅)' if mae_diff < 0 else '(WORSE ❌)'}")
    
    # Save results
    results = {
        "experiment": "Paper 1: Red-Edge Indices (Yang et al., 2023)",
        "states": ["Punjab"],
        "years": "2020-2022",
        "raw_metrics": {
            "baseline": compute_metrics(load_and_merge("outputs/baseline_punjab/model_predictions_from_gee.csv", gt_csv)).as_dict(),
            "paper1": compute_metrics(load_and_merge("outputs/paper1_punjab/model_predictions_from_gee.csv", gt_csv)).as_dict(),
        },
        "calibrated_insample": {
            "baseline_3feat": m_base_is.as_dict(),
            "paper1_6feat": m_p1_is.as_dict(),
        },
        "calibrated_cv5fold": {
            "baseline_3feat": m_base_cv.as_dict(),
            "paper1_6feat": m_p1_cv.as_dict(),
        },
        "improvement_cv": {
            "mape_change": round(mape_diff, 2),
            "r2_change": round(r2_diff, 4),
            "mae_change": round(mae_diff, 0),
        }
    }
    
    with open('outputs/paper1_comparison.json', 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to outputs/paper1_comparison.json")


if __name__ == '__main__':
    main()

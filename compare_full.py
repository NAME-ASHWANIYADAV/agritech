"""Full comparison: Baseline vs Paper 1 for Punjab + UP with calibration."""

import json
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from agritech.metrics import compute_metrics


def load_and_merge(pred_csv, gt_csv):
    pred = pd.read_csv(pred_csv)
    gt = pd.read_csv(gt_csv)
    merged = pred.merge(
        gt[['state', 'district_norm', 'year_start', 'gt_area_ha']],
        on=['state', 'district_norm', 'year_start'],
        how='inner'
    )
    return merged


def calibrate_cv(merged, feature_cols):
    available = [c for c in feature_cols if c in merged.columns]
    X = merged[available].fillna(0).values.astype(float)
    y = merged['gt_area_ha'].values.astype(float)
    
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = np.zeros_like(y)
    
    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train = y[train_idx]
        m, s = X_train.mean(0), X_train.std(0)
        s[s < 1e-8] = 1.0
        model = Ridge(alpha=0.1)
        model.fit((X_train - m) / s, y_train)
        cv_preds[test_idx] = np.maximum(model.predict((X_test - m) / s), 0)
    
    merged_cv = merged.copy()
    merged_cv['pred_area_ha'] = cv_preds
    return compute_metrics(merged_cv)


def fmt(m, label):
    return (f"  {label}: N={m.n} | MAE={m.mae:,.0f} | RMSE={m.rmse:,.0f} | "
            f"MAPE={m.mape:.1f}% | R2={m.r2:.4f} | r={m.corr:.4f} | Bias={m.bias:,.0f}")


base_feat = ['pred_area_ha', 'frac_veg', 'mean_ndvi_peak']
p1_feat = ['pred_area_ha', 'frac_veg', 'mean_ndvi_peak', 
           'mean_ndre_peak', 'mean_cire_peak', 'mean_gndvi_peak']

print("=" * 75)
print("FULL COMPARISON: Baseline vs Paper 1 (Red-Edge)")
print("=" * 75)

for state, abbr in [("Punjab", "punjab"), ("Uttar Pradesh", "up")]:
    print(f"\n--- {state} ---")
    
    gt_csv = f'outputs/baseline_{abbr}/des_wheat_ground_truth.csv'
    
    # Raw
    mb = load_and_merge(f'outputs/baseline_{abbr}/model_predictions_from_gee.csv', gt_csv)
    mp = load_and_merge(f'outputs/paper1_{abbr}/model_predictions_from_gee.csv', gt_csv)
    
    mr_b = compute_metrics(mb)
    mr_p = compute_metrics(mp)
    
    print("\n  RAW (no calibration):")
    print(fmt(mr_b, "Baseline"))
    print(fmt(mr_p, "Paper 1 "))
    
    # CV calibrated
    mc_b = calibrate_cv(mb, base_feat)
    mc_p = calibrate_cv(mp, p1_feat)
    
    print("\n  5-FOLD CV CALIBRATED:")
    print(fmt(mc_b, "Baseline"))
    print(fmt(mc_p, "Paper 1 "))
    
    dm = mc_p.mape - mc_b.mape
    dr = mc_p.r2 - mc_b.r2
    print(f"\n  Delta: MAPE {dm:+.1f}% | R2 {dr:+.4f}")

# Combined
print(f"\n--- COMBINED (Punjab + UP) ---")
mb_all = pd.concat([
    load_and_merge('outputs/baseline_punjab/model_predictions_from_gee.csv', 
                   'outputs/baseline_punjab/des_wheat_ground_truth.csv'),
    load_and_merge('outputs/baseline_up/model_predictions_from_gee.csv',
                   'outputs/baseline_up/des_wheat_ground_truth.csv'),
])
mp_all = pd.concat([
    load_and_merge('outputs/paper1_punjab/model_predictions_from_gee.csv',
                   'outputs/baseline_punjab/des_wheat_ground_truth.csv'),
    load_and_merge('outputs/paper1_up/model_predictions_from_gee.csv',
                   'outputs/baseline_up/des_wheat_ground_truth.csv'),
])

print("\n  RAW:")
print(fmt(compute_metrics(mb_all), "Baseline"))
print(fmt(compute_metrics(mp_all), "Paper 1 "))

mc_b_all = calibrate_cv(mb_all, base_feat)
mc_p_all = calibrate_cv(mp_all, p1_feat)

print("\n  5-FOLD CV CALIBRATED:")
print(fmt(mc_b_all, "Baseline"))
print(fmt(mc_p_all, "Paper 1 "))

dm = mc_p_all.mape - mc_b_all.mape
dr = mc_p_all.r2 - mc_b_all.r2
print(f"\n  Delta: MAPE {dm:+.1f}% | R2 {dr:+.4f}")

# Save
results = {
    "punjab_cv": {"baseline": calibrate_cv(
        load_and_merge('outputs/baseline_punjab/model_predictions_from_gee.csv',
                       'outputs/baseline_punjab/des_wheat_ground_truth.csv'), base_feat).as_dict(),
        "paper1": calibrate_cv(
        load_and_merge('outputs/paper1_punjab/model_predictions_from_gee.csv',
                       'outputs/baseline_punjab/des_wheat_ground_truth.csv'), p1_feat).as_dict()},
    "up_cv": {"baseline": calibrate_cv(
        load_and_merge('outputs/baseline_up/model_predictions_from_gee.csv',
                       'outputs/baseline_up/des_wheat_ground_truth.csv'), base_feat).as_dict(),
        "paper1": calibrate_cv(
        load_and_merge('outputs/paper1_up/model_predictions_from_gee.csv',
                       'outputs/baseline_up/des_wheat_ground_truth.csv'), p1_feat).as_dict()},
    "combined_cv": {"baseline": mc_b_all.as_dict(), "paper1": mc_p_all.as_dict()},
}
with open('outputs/paper1_full_comparison.json', 'w') as f:
    json.dump(results, f, indent=2)
print("\nSaved: outputs/paper1_full_comparison.json")

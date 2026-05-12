"""Compare baseline vs Paper 2 (MTCI/S2REP) for Punjab + UP."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from agritech.metrics import compute_metrics


def load_and_merge(pred_csv, gt_csv):
    pred = pd.read_csv(pred_csv)
    gt = pd.read_csv(gt_csv)
    return pred.merge(
        gt[['state', 'district_norm', 'year_start', 'gt_area_ha']],
        on=['state', 'district_norm', 'year_start'], how='inner')


def calibrate_cv(merged, feature_cols):
    available = [c for c in feature_cols if c in merged.columns]
    X = merged[available].fillna(0).values.astype(float)
    y = merged['gt_area_ha'].values.astype(float)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_preds = np.zeros_like(y)
    for train_idx, test_idx in kf.split(X):
        X_tr, X_te = X[train_idx], X[test_idx]
        m, s = X_tr.mean(0), X_tr.std(0); s[s < 1e-8] = 1.0
        model = Ridge(alpha=0.1)
        model.fit((X_tr - m) / s, y[train_idx])
        cv_preds[test_idx] = np.maximum(model.predict((X_te - m) / s), 0)
    merged_cv = merged.copy()
    merged_cv['pred_area_ha'] = cv_preds
    return compute_metrics(merged_cv)


def fmt(m, label):
    return (f"  {label}: N={m.n} | MAE={m.mae:,.0f} | RMSE={m.rmse:,.0f} | "
            f"MAPE={m.mape:.1f}% | R2={m.r2:.4f} | r={m.corr:.4f} | Bias={m.bias:,.0f}")


base_feat = ['pred_area_ha', 'frac_veg', 'mean_ndvi_peak']
p2_feat = ['pred_area_ha', 'frac_veg', 'mean_ndvi_peak', 'mean_mtci_peak', 'mean_s2rep_peak']

print("=" * 75)
print("COMPARISON: Baseline vs Paper 2 (MTCI/S2REP + wheat mask)")
print("=" * 75)

for state, abbr in [("Punjab", "punjab"), ("Uttar Pradesh", "up")]:
    print(f"\n--- {state} ---")
    gt_csv = f'outputs/baseline_{abbr}/des_wheat_ground_truth.csv'
    mb = load_and_merge(f'outputs/baseline_{abbr}/model_predictions_from_gee.csv', gt_csv)
    mp = load_and_merge(f'outputs/paper2_{abbr}/model_predictions_from_gee.csv', gt_csv)
    
    print("\n  RAW:")
    print(fmt(compute_metrics(mb), "Baseline"))
    print(fmt(compute_metrics(mp), "Paper 2 "))
    
    mc_b = calibrate_cv(mb, base_feat)
    mc_p = calibrate_cv(mp, p2_feat)
    print("\n  5-FOLD CV CALIBRATED:")
    print(fmt(mc_b, "Baseline"))
    print(fmt(mc_p, "Paper 2 "))
    print(f"\n  Delta: MAPE {mc_p.mape - mc_b.mape:+.1f}% | R2 {mc_p.r2 - mc_b.r2:+.4f}")

# Combined
print(f"\n--- COMBINED ---")
mb_all = pd.concat([
    load_and_merge('outputs/baseline_punjab/model_predictions_from_gee.csv', 'outputs/baseline_punjab/des_wheat_ground_truth.csv'),
    load_and_merge('outputs/baseline_up/model_predictions_from_gee.csv', 'outputs/baseline_up/des_wheat_ground_truth.csv')])
mp_all = pd.concat([
    load_and_merge('outputs/paper2_punjab/model_predictions_from_gee.csv', 'outputs/baseline_punjab/des_wheat_ground_truth.csv'),
    load_and_merge('outputs/paper2_up/model_predictions_from_gee.csv', 'outputs/baseline_up/des_wheat_ground_truth.csv')])

print("\n  RAW:")
print(fmt(compute_metrics(mb_all), "Baseline"))
print(fmt(compute_metrics(mp_all), "Paper 2 "))

mc_b_all = calibrate_cv(mb_all, base_feat)
mc_p_all = calibrate_cv(mp_all, p2_feat)
print("\n  5-FOLD CV CALIBRATED:")
print(fmt(mc_b_all, "Baseline"))
print(fmt(mc_p_all, "Paper 2 "))
dm = mc_p_all.mape - mc_b_all.mape
dr = mc_p_all.r2 - mc_b_all.r2
print(f"\n  Delta: MAPE {dm:+.1f}% | R2 {dr:+.4f}")

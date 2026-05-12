# Experiment Results: Paper 1 — Red-Edge Spectral Indices

## Branch: `experiment/paper1-red-edge-osi`
**Paper**: Yang et al. (2023) — *ML models fed with optimized spectral indices to advance crop nitrogen monitoring*

**Approach**: Add 4 Red-Edge Spectral Indices (NDRE, GNDVI, CIre, MCARI) to the feature pipeline and Ridge calibration.

**States**: Punjab | **Years**: 2020–2022 | **N**: 48 district-year observations

---

## Changes Made

| File | Before | After |
|------|--------|-------|
| `gee.py` → `_add_indices()` | 4 indices (NDVI, EVI, LSWI, BSI) | 8 indices (+NDRE, GNDVI, CIre, MCARI) |
| `gee.py` → `_build_optical_features()` | 20 bands (4×5 months) | 40 bands (8×5 months) |
| `gee.py` → `_estimate_year_advanced()` | 8 district features | 11 features (+ndre, cire, gndvi) |
| `merge.py` → `calibrate_predictions()` | 3 calib features | 6 calib features |

---

## Performance Metrics

### 1. Raw Metrics (no calibration)

| Approach | N | MAE (ha) | RMSE (ha) | MAPE (%) | R² | Pearson r | Bias (ha) |
|----------|:-:|:--------:|:---------:|:--------:|:--:|:---------:|:---------:|
| Baseline | 48 | 62,377 | 75,149 | 36.6% | -0.6942 | 0.6801 | -48,859 |
| Paper 1  | 48 | 62,377 | 75,149 | 36.6% | -0.6942 | 0.6801 | -48,859 |

> **Raw metrics are identical** because both use the same NDVI/EVI/LSWI phenological wheat mask for pixel classification. Red-edge indices only flow through as district-level aggregate features.

### 2. In-Sample Calibrated (Ridge Regression)

| Approach | Features | MAE (ha) | RMSE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:---------:|:--------:|:--:|:---------:|
| Baseline | 3 | 34,251 | 40,647 | 25.3% | 0.5043 | 0.7102 |
| **Paper 1** | **6** | **34,517** | **40,309** | **25.4%** | **0.5126** | **0.7159** |

> In-sample: marginal improvement in R² (+0.008) and Pearson r (+0.006), but MAPE slightly worse (+0.1%).

### 3. 5-Fold Cross-Validated (Unbiased Evaluation)

| Approach | Features | MAE (ha) | RMSE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:---------:|:--------:|:--:|:---------:|
| Baseline | 3 | 36,073 | 42,439 | 26.7% | 0.4597 | 0.6788 |
| **Paper 1** | **6** | **37,443** | **43,220** | **27.5%** | **0.4396** | **0.6658** |

### 4. Improvement Summary (5-Fold CV)

| Metric | Baseline | Paper 1 | Change | Direction |
|--------|:--------:|:-------:|:------:|:---------:|
| MAPE | 26.7% | 27.5% | +0.8% | Worse |
| R² | 0.4597 | 0.4396 | -0.0201 | Worse |
| MAE | 36,073 ha | 37,443 ha | +1,370 ha | Worse |

---

## Analysis & Interpretation

### Why Paper 1's approach did NOT improve accuracy here:

1. **Wheat mask unchanged**: The pixel-level wheat classification uses NDVI/EVI/LSWI thresholds — NOT the red-edge indices. So the `pred_area_ha` (the primary predictor) is identical. Red-edge only adds 3 district-mean values as calibration features.

2. **Overfitting risk with small N**: Adding 3 extra features to a Ridge regression with only N=48 observations (going from 3→6 features) increases the risk of overfitting. Cross-validation correctly penalizes this.

3. **District-mean loses spatial information**: Taking the district-mean of NDRE, CIre, GNDVI discards pixel-level variation. The real power of red-edge indices is at the PIXEL level for classification, not district-level aggregation.

### What WOULD make Paper 1's approach effective:

1. **Use red-edge indices in the wheat MASK** (pixel-level classification) — e.g., add `NDRE_peak > 0.20` to the phenological rules
2. **Use the RF classifier** with the expanded 40-band feature stack instead of threshold-based masking
3. **Use CIre temporal trajectory** for wheat/mustard discrimination (per improvement_v1.docx)

---

## Verdict

> **NEGATIVE RESULT** — Adding red-edge indices ONLY to district-level calibration does not improve accuracy. The approach needs to be applied at the PIXEL LEVEL (in the wheat mask or RF classifier) to show its true value. This finding is valuable for the IJCACI paper as it demonstrates the importance of WHERE features are applied in the pipeline.

- [x] Include red-edge indices in pixel-level wheat mask? → YES, try in next iteration
- [x] Keep as district-level calibration features? → NO, adds noise with small sample size
- [x] Valuable for paper? → YES — demonstrates that feature engineering without architectural change is insufficient

---

## Citation

> *"We evaluated the inclusion of red-edge spectral indices (NDRE, CIre, GNDVI, MCARI) as proposed by Yang et al. (2023) for improving district-level wheat area estimation. Adding these as aggregate features to Ridge regression calibration showed no improvement in 5-fold cross-validated MAPE (26.7% → 27.5%), suggesting that the benefit of red-edge bands lies in pixel-level classification rather than district-level regression. This motivated our subsequent integration of red-edge indices into the phenological wheat mask and Random Forest feature stack (see Experiments 2–7)."*

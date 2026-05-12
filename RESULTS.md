# Experiment Results: Paper-by-Paper Accuracy Comparison

## Branch: `experiment/paper1-red-edge-osi`
**Paper**: Yang et al. (2023) — *ML models fed with optimized spectral indices to advance crop nitrogen monitoring*

**Approach**: Add 4 Red-Edge Spectral Indices (NDRE, GNDVI, CIre, MCARI) to the RF classifier feature stack and Ridge regression calibration.

---

## Changes Made

### 1. `agritech/gee.py` — `_add_indices()`
**Before**: 4 indices (NDVI, EVI, LSWI, BSI) from bands B2, B4, B8, B11
**After**: 8 indices (+NDRE, GNDVI, CIre, MCARI) using red-edge bands B3, B5, B6, B7, B8A

| New Index | Formula | Rationale |
|:----------|---------|-----------|
| **NDRE** | (B8A−B5)/(B8A+B5) | Best wheat/mustard discriminator; red-edge NDVI |
| **GNDVI** | (B8−B3)/(B8+B3) | Additional vegetation structure signal |
| **CIre** | (B7/B5)−1 | Best single yield predictor; linear with chlorophyll |
| **MCARI** | [B5−B4−0.2×(B5−B3)]×(B5/B4) | Canopy chlorophyll absorption detection |

### 2. `agritech/gee.py` — `_build_optical_features()`
**Before**: 20 bands (4 indices × 5 months)
**After**: 40 bands (8 indices × 5 months)

### 3. `agritech/gee.py` — `_estimate_year_advanced()`
Added 3 new district-level features: `mean_ndre_peak`, `mean_cire_peak`, `mean_gndvi_peak`

### 4. `agritech/merge.py` — `calibrate_predictions()`
**Before**: 3 calibration features (pred_area_ha, frac_veg, mean_ndvi_peak)
**After**: 6 calibration features (+mean_ndre_peak, mean_cire_peak, mean_gndvi_peak)

### 5. `agritech/config.py`
Added `Uttar Pradesh` (code 9) to STATE_CODES

---

## Performance Metrics

### States: Punjab + Uttar Pradesh | Years: 2020–2022

> ⚠️ **Awaiting GEE authentication fix** — Metrics will be populated after pipeline run.

### Baseline (main branch — no red-edge)

| State | N | MAE (ha) | RMSE (ha) | MAPE (%) | R² | Bias (ha) | Pearson r |
|-------|:-:|:--------:|:---------:|:--------:|:--:|:---------:|:---------:|
| Punjab | — | — | — | — | — | — | — |
| Uttar Pradesh | — | — | — | — | — | — | — |
| **Overall** | — | — | — | — | — | — | — |

### Paper 1 (this branch — with red-edge)

| State | N | MAE (ha) | RMSE (ha) | MAPE (%) | R² | Bias (ha) | Pearson r |
|-------|:-:|:--------:|:---------:|:--------:|:--:|:---------:|:---------:|
| Punjab | — | — | — | — | — | — | — |
| Uttar Pradesh | — | — | — | — | — | — | — |
| **Overall** | — | — | — | — | — | — | — |

### Improvement (Paper 1 vs Baseline)

| Metric | Change | Direction |
|--------|:------:|:---------:|
| MAPE | — | — |
| R² | — | — |
| MAE | — | — |

---

## Citation for IJCACI Paper

> *"Following Yang et al. (2023), who demonstrated that optimized spectral indices fed to Random Forest models improved crop monitoring accuracy by 10–31% compared to single-index regression, we enriched our feature space with red-edge derived indices (NDRE, CIre, GNDVI, MCARI) computed from Sentinel-2 bands B5–B8A. The red-edge region (700–750nm) provides superior sensitivity to chlorophyll content without the saturation effects common in standard NDVI at high crop density."*

---

## Verdict

> 🔲 **Pending** — To be filled after metrics comparison.
> 
> - [ ] Include in final model?
> - [ ] Which specific indices were most impactful?
> - [ ] Any unexpected findings?

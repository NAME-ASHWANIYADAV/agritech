# Experiment Results — Paper 5: SAR DpRVI

## Branch: `experiment/paper5-sar-dprvi`
**Paper**: Krishnan et al. (2023) — *Semi-empirical SAR vegetation index for crop discrimination*

**Approach**: Add DpRVI = 4*VH_lin/(VV_lin+VH_lin) as SAR-derived vegetation index + temporal DpRVI change feature.

### Combined Punjab + UP (N=243) — 5-Fold CV Calibrated

| Approach | MAE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:--:|:---------:|
| Baseline | 37,246 | 32.4% | 0.4152 | 0.6445 |
| **Paper 5** | **36,723** | **31.6%** | **0.4288** | **0.6551** |
| **Delta** | **-523** | **-0.8%** | **+0.014** | **+0.011** |

### Per-State

| State | Baseline MAPE | Paper 5 MAPE | Change |
|-------|:---:|:---:|:---:|
| Punjab (N=48) | 26.7% | 27.7% | +1.1% (worse) |
| **UP (N=195)** | **33.4%** | **31.5%** | **-1.8% (BEST single-paper improvement!)** |

**Verdict**: DpRVI is the BEST single feature addition for UP. SAR captures vegetation structure that NDVI misses.

# Experiment Results — Paper 3: Spectral Unmixing

## Branch: `experiment/paper3-spectral-unmixing`
**Paper**: Rauf et al. (2022) — *Pixel classification using spectral unmixing from Sentinel-2*

**Approach**: Replace NDVI-based sub-pixel fraction with constrained Linear Spectral Unmixing (ee.Image.unmix) using vegetation/soil/water endmembers.

### Combined Punjab + UP (N=243) — 5-Fold CV Calibrated

| Approach | MAE (ha) | RMSE | MAPE (%) | R² | Pearson r |
|----------|:--------:|:----:|:--------:|:--:|:---------:|
| Baseline | 37,246 | 45,736 | 32.4% | 0.4152 | 0.6445 |
| **Paper 3** | **37,066** | - | **32.3%** | **0.4216** | **0.6502** |
| **Delta** | **-180** | | **-0.1%** | **+0.006** | **+0.006** |

### Per-State

| State | Baseline MAPE | Paper 3 MAPE | Change |
|-------|:---:|:---:|:---:|
| Punjab (N=48) | 26.7% | 27.7% | +1.0% (worse) |
| UP (N=195) | 33.4% | 32.7% | -0.7% (better) |

**Verdict**: Marginal combined improvement. Unmixing helps UP but hurts Punjab.

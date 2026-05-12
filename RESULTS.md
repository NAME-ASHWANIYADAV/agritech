# Experiment Results — Paper 7: VH/VV Ratio

## Branch: `experiment/paper7-vh-vv-ratio`
**Paper**: Canisius et al. (2018, RSE) — *Tracking crop phenological development using polarimetric SAR*

**Approach**: VH/VV ratio (#1 wheat feature R²=0.77) + 45-day temporal smoothing + VH/VV trend for wheat/mustard discrimination.

### Combined Punjab + UP (N=243) — 5-Fold CV Calibrated

| Approach | MAE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:--:|:---------:|
| Baseline | 37,246 | 32.4% | 0.4152 | 0.6445 |
| **Paper 7** | **36,839** | **31.7%** | **0.4281** | **0.6545** |
| **Delta** | **-407** | **-0.7%** | **+0.013** | **+0.010** |

### Per-State

| State | Baseline MAPE | Paper 7 MAPE | Change |
|-------|:---:|:---:|:---:|
| Punjab (N=48) | 26.7% | 28.1% | +1.5% |
| **UP (N=195)** | **33.4%** | **32.0%** | **-1.4%** |

**Verdict**: Good improvement. VH/VV ratio + trend captures wheat structural features.

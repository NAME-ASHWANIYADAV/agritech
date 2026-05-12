# Experiment Results — Paper 6: Adjusted VH

## Branch: `experiment/paper6-adjusted-vh`
**Paper**: Wang et al. (2023, RSE IF=13.5) — *SAR co+cross-pol scheme for LAI retrieval*

**Approach**: Remove soil moisture contamination from VH using VV baseline. Pure vegetation signal.

### Combined Punjab + UP (N=243) — 5-Fold CV Calibrated

| Approach | MAE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:--:|:---------:|
| Baseline | 37,246 | 32.4% | 0.4152 | 0.6445 |
| **Paper 6** | **36,529** | **31.3%** | **0.4321** | **0.6576** |
| **Delta** | **-717** | **-1.1%** | **+0.017** | **+0.013** |

### Per-State

| State | Baseline MAPE | Paper 6 MAPE | Change |
|-------|:---:|:---:|:---:|
| Punjab (N=48) | 26.7% | 27.8% | +1.1% |
| **UP (N=195)** | **33.4%** | **31.7%** | **-1.7%** |

**Verdict**: Tied with Paper 2 for BEST combined MAPE (-1.1%), and BEST R² improvement (+0.017).

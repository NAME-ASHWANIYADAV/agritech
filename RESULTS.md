# Experiment Results — improvement_v1: All 3 Strategies Combined

## Branch: `experiment/improvement-v1-combined`
**Source**: improvement_v1 internal strategy document

**Approach**: 10 features total — CIre temporal (wheat/mustard separator) + NDRE + MTCI + VH/VV + DpRVI + Adjusted VH

### Combined Punjab + UP (N=243) — 5-Fold CV Calibrated

| Approach | MAE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:--:|:---------:|
| Baseline | 37,246 | 32.4% | 0.4152 | 0.6445 |
| **improvement_v1** | **36,066** | **30.4%** | **0.4324** | **0.6607** |
| **Delta** | **-1,180** | **-2.1%** | **+0.017** | **+0.016** |

### Per-State

| State | Baseline MAPE | iv1 MAPE | Change |
|-------|:---:|:---:|:---:|
| Punjab (N=48) | 26.7% | 35.7% | +9.1% (overfitting, too many features for small N) |
| **UP (N=195)** | **33.4%** | **31.9%** | **-1.4%** |

### BEST COMBINED MAPE OF ALL EXPERIMENTS!

| Rank | Experiment | Combined MAPE | Delta |
|:----:|-----------|:---:|:---:|
| **1** | **improvement_v1** | **30.4%** | **-2.1%** |
| 2 | Paper 2 (MTCI) | 31.3% | -1.1% |
| 2 | Paper 6 (Adj VH) | 31.3% | -1.1% |
| 4 | Paper 5 (DpRVI) | 31.6% | -0.8% |
| 5 | Paper 7 (VH/VV) | 31.7% | -0.7% |

**Verdict**: Best combined MAPE! But needs regularization for Punjab.
CIre temporal trajectory + SAR fusion is the winning combination.

# Experiment Results — Paper 8: Climate Fusion

## Branch: `experiment/paper8-climate-fusion`
**Paper**: Shojaeezadeh et al. (2025) — *Fusion of S1+S2 with climate for crop phenology*

**Approach**: ERA5 climate features — GDD_sum (#1 importance), DTR (#2), Precip_sum (#7).

### Combined Punjab + UP (N=243) — 5-Fold CV Calibrated

| Approach | MAE (ha) | MAPE (%) | R² | Pearson r |
|----------|:--------:|:--------:|:--:|:---------:|
| Baseline | 37,246 | 32.4% | 0.4152 | 0.6445 |
| Paper 8 | 37,374 | 32.8% | 0.4206 | 0.6491 |
| Delta | +128 | +0.4% | +0.005 | +0.005 |

### Per-State

| State | Baseline MAPE | Paper 8 MAPE | Change |
|-------|:---:|:---:|:---:|
| Punjab (N=48) | 26.7% | 26.3% | **-0.4%** |
| UP (N=195) | 33.4% | 33.8% | +0.5% |

**Verdict**: Climate features show marginal R² improvement (+0.005) but MAPE slightly worse.
Climate features help Punjab but slightly hurt UP at district level.
May be more effective when combined with other improvements.

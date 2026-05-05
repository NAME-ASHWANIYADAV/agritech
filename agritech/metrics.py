"""Validation metrics: MAE, RMSE, MAPE, R², bias, Pearson correlation.

Extended with calibration slope, bootstrap CI, and residual summaries
for research-grade evaluation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


@dataclass
class Metrics:
    """Container for district-level validation statistics."""

    n: int
    mae: float
    rmse: float
    mape: float
    bias: float
    r2: float
    corr: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "n": self.n,
            "mae_ha": self.mae,
            "rmse_ha": self.rmse,
            "mape_percent": self.mape,
            "bias_ha": self.bias,
            "r2": self.r2,
            "pearson_corr": self.corr,
        }


@dataclass
class ExtendedMetrics(Metrics):
    """Extended metrics with calibration and confidence intervals."""

    cal_slope: float = math.nan
    cal_intercept: float = math.nan
    pct_within_10: float = math.nan
    pct_within_20: float = math.nan
    pct_within_30: float = math.nan
    mae_ci_lower: float = math.nan
    mae_ci_upper: float = math.nan
    rmse_ci_lower: float = math.nan
    rmse_ci_upper: float = math.nan

    def as_dict(self) -> Dict[str, float]:
        d = super().as_dict()
        d.update({
            "cal_slope": self.cal_slope,
            "cal_intercept": self.cal_intercept,
            "pct_within_10": self.pct_within_10,
            "pct_within_20": self.pct_within_20,
            "pct_within_30": self.pct_within_30,
            "mae_ci_95_lower": self.mae_ci_lower,
            "mae_ci_95_upper": self.mae_ci_upper,
            "rmse_ci_95_lower": self.rmse_ci_lower,
            "rmse_ci_95_upper": self.rmse_ci_upper,
        })
        return d


def compute_metrics(df: pd.DataFrame) -> Metrics:
    """Compute validation metrics from a merged DataFrame.

    Expects columns ``pred_area_ha`` and ``gt_area_ha``.
    """
    valid = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["pred_area_ha", "gt_area_ha"]
    )
    if valid.empty:
        return Metrics(0, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan)

    y_true = valid["gt_area_ha"].to_numpy(dtype=float)
    y_pred = valid["pred_area_ha"].to_numpy(dtype=float)

    err = y_pred - y_true
    abs_err = np.abs(err)
    pct = np.where(y_true != 0, abs_err / np.abs(y_true) * 100.0, np.nan)

    mae = float(np.mean(abs_err))
    rmse = float(np.sqrt(np.mean(err**2)))
    mape = float(np.nanmean(pct))
    bias = float(np.mean(err))

    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0 else math.nan
    corr = float(np.corrcoef(y_true, y_pred)[0, 1]) if len(valid) > 1 else math.nan

    return Metrics(len(valid), mae, rmse, mape, bias, r2, corr)


def compute_extended_metrics(
    df: pd.DataFrame,
    n_bootstrap: int = 1000,
) -> ExtendedMetrics:
    """Compute extended validation metrics with calibration and bootstrap CI.

    Expects columns ``pred_area_ha`` and ``gt_area_ha``.
    """
    base = compute_metrics(df)
    if base.n == 0:
        return ExtendedMetrics(
            n=0, mae=math.nan, rmse=math.nan, mape=math.nan,
            bias=math.nan, r2=math.nan, corr=math.nan,
        )

    valid = df.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["pred_area_ha", "gt_area_ha"]
    )
    y_true = valid["gt_area_ha"].to_numpy(dtype=float)
    y_pred = valid["pred_area_ha"].to_numpy(dtype=float)

    # Calibration slope & intercept (OLS: actual = slope * pred + intercept)
    cal_slope = math.nan
    cal_intercept = math.nan
    if len(y_true) > 2 and np.std(y_pred) > 1e-6:
        coeffs = np.polyfit(y_pred, y_true, 1)
        cal_slope = float(coeffs[0])
        cal_intercept = float(coeffs[1])

    # Percentage within error bands
    abs_pct = np.where(
        y_true != 0, np.abs(y_pred - y_true) / np.abs(y_true) * 100, np.nan
    )
    valid_pct = abs_pct[~np.isnan(abs_pct)]
    pct_within_10 = float(np.mean(valid_pct <= 10) * 100) if len(valid_pct) else math.nan
    pct_within_20 = float(np.mean(valid_pct <= 20) * 100) if len(valid_pct) else math.nan
    pct_within_30 = float(np.mean(valid_pct <= 30) * 100) if len(valid_pct) else math.nan

    # Bootstrap CI for MAE and RMSE
    mae_ci = _bootstrap_metric(y_true, y_pred, _mae_fn, n_bootstrap)
    rmse_ci = _bootstrap_metric(y_true, y_pred, _rmse_fn, n_bootstrap)

    return ExtendedMetrics(
        n=base.n, mae=base.mae, rmse=base.rmse, mape=base.mape,
        bias=base.bias, r2=base.r2, corr=base.corr,
        cal_slope=cal_slope, cal_intercept=cal_intercept,
        pct_within_10=pct_within_10, pct_within_20=pct_within_20,
        pct_within_30=pct_within_30,
        mae_ci_lower=mae_ci[0], mae_ci_upper=mae_ci[1],
        rmse_ci_lower=rmse_ci[0], rmse_ci_upper=rmse_ci[1],
    )


def residual_summary_by(
    df: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """Compute per-group residual statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Must have ``pred_area_ha``, ``gt_area_ha``, and *group_col*.
    group_col : str
        Column to group by (e.g., ``"state"``, ``"year_start"``, ``"district"``).

    Returns
    -------
    pd.DataFrame with per-group MAE, RMSE, bias, R², MAPE, n.
    """
    rows = []
    for name, group in df.groupby(group_col):
        m = compute_metrics(group)
        rows.append({group_col: name, **m.as_dict()})
    return pd.DataFrame(rows)


# ======================================================================
# Internal helpers
# ======================================================================


def _mae_fn(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def _rmse_fn(y_true, y_pred):
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def _bootstrap_metric(
    y_true, y_pred, metric_fn, n_bootstrap=1000, ci=0.95, seed=42
) -> Tuple[float, float]:
    """Return (ci_lower, ci_upper) for a metric via bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    estimates = []
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        val = metric_fn(y_true[idx], y_pred[idx])
        if not np.isnan(val):
            estimates.append(val)

    if not estimates:
        return (math.nan, math.nan)

    alpha = (1 - ci) / 2
    return (
        float(np.percentile(estimates, 100 * alpha)),
        float(np.percentile(estimates, 100 * (1 - alpha))),
    )

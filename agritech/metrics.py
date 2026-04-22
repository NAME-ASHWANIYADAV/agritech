"""Validation metrics: MAE, RMSE, MAPE, R², bias, Pearson correlation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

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

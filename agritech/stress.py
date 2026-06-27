"""Composite Moisture Stress Index computation and validation.

Combines three independent stress indicators:
1. NDVI anomaly — optical vegetation deficit vs historical baseline
2. LSWI deficit — canopy water content below crop-specific threshold
3. SAR soil moisture deficit — VH-adjusted backscatter below threshold

The composite index ranges from 0 (no stress) to 1 (extreme stress)
and can be computed at pixel level for stress heatmap generation.

Validated against NADAMS drought assessments for known stress events.

References:
- Vreugdenhil et al. (2020): Soil-moisture-adjusted VH approach
- Our IJCACI 2026 paper: SAR feature engineering (DpRVI, Adj VH, VH/VV)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from agritech.config import STRESS_THRESHOLDS, GROWTH_STAGES

try:
    import ee
except ImportError:
    ee = None


# ======================================================================
# GEE Server-Side Stress Computation
# ======================================================================


def compute_stress_index_gee(
    ndvi_current,
    ndvi_historical_mean,
    lswi_current,
    vh_adjusted,
    crop_type_image,
    growth_stage: str = "peak",
    w_ndvi: float = 0.40,
    w_lswi: float = 0.30,
    w_sar: float = 0.30,
):
    """Compute pixel-level composite moisture stress index on GEE.

    Stress = w1 × NDVI_anomaly + w2 × LSWI_deficit + w3 × SAR_SM_deficit

    Args:
        ndvi_current: Current NDVI (ee.Image)
        ndvi_historical_mean: Multi-year average NDVI for this period (ee.Image)
        lswi_current: Current LSWI (ee.Image)
        vh_adjusted: Soil-moisture-adjusted VH backscatter (ee.Image)
        crop_type_image: Classified crop type (ee.Image)
        growth_stage: Current phenological stage key
        w_ndvi: Weight for NDVI anomaly component
        w_lswi: Weight for LSWI deficit component
        w_sar: Weight for SAR moisture deficit component

    Returns:
        ee.Image with band 'STRESS_INDEX' (0-1, higher = more stressed)
    """
    # ---- Component 1: NDVI Anomaly ----
    # How much is current NDVI below historical average?
    # Positive anomaly = stress (current < historical)
    ndvi_anomaly = (
        ndvi_historical_mean.subtract(ndvi_current)
        .divide(ndvi_historical_mean.max(0.01))
        .clamp(0, 1)
        .rename("ndvi_anomaly")
    )

    # ---- Component 2: LSWI Deficit ----
    # Low LSWI = low canopy water content = moisture stress
    # Threshold varies by crop and growth stage
    # Default thresholds from config.py
    lswi_threshold = 0.05  # Average threshold
    lswi_deficit = (
        ee.Image(lswi_threshold).subtract(lswi_current)
        .divide(ee.Image(lswi_threshold).abs().max(0.01))
        .clamp(0, 1)
        .rename("lswi_deficit")
    )

    # ---- Component 3: SAR Soil Moisture Deficit ----
    # VH_adjusted correlates with vegetation water content and soil moisture
    # Low VH_adjusted = dry conditions
    # Normalize using historical range
    vh_norm = vh_adjusted.unitScale(-25, -5).clamp(0, 1)
    sar_deficit = (
        ee.Image(1).subtract(vh_norm)
        .clamp(0, 1)
        .rename("sar_deficit")
    )

    # ---- Composite Stress Index ----
    stress = (
        ndvi_anomaly.multiply(w_ndvi)
        .add(lswi_deficit.multiply(w_lswi))
        .add(sar_deficit.multiply(w_sar))
        .clamp(0, 1)
        .rename("STRESS_INDEX")
    )

    return stress


def compute_historical_baseline_gee(
    fc_geom,
    year_start: int,
    n_years: int = 5,
    cloud_max: float = 30,
):
    """Compute multi-year historical NDVI/LSWI baseline for anomaly detection.

    Averages NDVI and LSWI across the past n_years for the same phenological
    period to establish a "normal" reference.

    Args:
        fc_geom: Study area geometry
        year_start: Current crop year
        n_years: Number of historical years to average (default 5)
        cloud_max: Maximum cloud percentage filter

    Returns:
        Tuple of (historical_ndvi_mean, historical_lswi_mean) as ee.Images
    """
    ndvi_images = []
    lswi_images = []

    for offset in range(1, n_years + 1):
        hist_year = year_start - offset
        s2 = (
            ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(fc_geom)
            .filterDate(f"{hist_year + 1}-01-01", f"{hist_year + 1}-02-28")
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
        )

        # Compute NDVI and LSWI from median composite
        median = s2.median()
        b4 = median.select("B4")
        b8 = median.select("B8")
        b11 = median.select("B11")

        ndvi = b8.subtract(b4).divide(b8.add(b4).max(1)).rename("NDVI")
        lswi = b8.subtract(b11).divide(b8.add(b11).max(1)).rename("LSWI")

        ndvi_images.append(ndvi)
        lswi_images.append(lswi)

    hist_ndvi = ee.ImageCollection(ndvi_images).mean().rename("NDVI_historical")
    hist_lswi = ee.ImageCollection(lswi_images).mean().rename("LSWI_historical")

    return hist_ndvi, hist_lswi


# ======================================================================
# Local (Numpy) Stress Computation — For Dashboard
# ======================================================================


def compute_stress_local(
    ndvi_current: np.ndarray,
    ndvi_historical: np.ndarray,
    lswi_current: np.ndarray,
    sar_moisture: np.ndarray,
    crop_type: str = "wheat",
    growth_stage: str = "tillering_heading",
    weights: Tuple[float, float, float] = (0.40, 0.30, 0.30),
) -> np.ndarray:
    """Compute stress index locally on numpy arrays.

    Args:
        ndvi_current: Current NDVI array
        ndvi_historical: Historical mean NDVI array
        lswi_current: Current LSWI array
        sar_moisture: SAR-derived moisture proxy (VH_adjusted normalized 0-1)
        crop_type: Crop name for stage-specific thresholds
        growth_stage: Growth stage for thresholds
        weights: Tuple of (w_ndvi, w_lswi, w_sar)

    Returns:
        Stress index array (0-1)
    """
    w_ndvi, w_lswi, w_sar = weights

    # Get crop-specific thresholds
    thresholds = STRESS_THRESHOLDS.get(crop_type, {}).get(growth_stage, {})
    lswi_min = thresholds.get("lswi_min", 0.0)

    # Component 1: NDVI anomaly
    ndvi_hist_safe = np.maximum(ndvi_historical, 0.01)
    ndvi_anomaly = np.clip(
        (ndvi_hist_safe - ndvi_current) / ndvi_hist_safe, 0, 1
    )

    # Component 2: LSWI deficit
    lswi_ref = max(abs(lswi_min), 0.01)
    lswi_deficit = np.clip(
        (lswi_min - lswi_current) / lswi_ref, 0, 1
    )

    # Component 3: SAR moisture deficit
    sar_deficit = np.clip(1.0 - sar_moisture, 0, 1)

    # Composite
    stress = (
        w_ndvi * ndvi_anomaly
        + w_lswi * lswi_deficit
        + w_sar * sar_deficit
    )

    return np.clip(stress, 0, 1)


# ======================================================================
# Stress Classification and Summary
# ======================================================================


def classify_stress_level(stress_value: float) -> str:
    """Convert numeric stress index to categorical level."""
    if stress_value < 0.3:
        return "OK"
    elif stress_value < 0.5:
        return "MODERATE"
    elif stress_value < 0.7:
        return "HIGH"
    else:
        return "CRITICAL"


def stress_summary_per_district(
    stress_array: np.ndarray,
    crop_mask: np.ndarray,
    district_name: str,
) -> Dict:
    """Compute district-level stress summary statistics.

    Args:
        stress_array: Pixel-level stress index [H, W]
        crop_mask: Binary crop mask [H, W]
        district_name: Name of the district

    Returns:
        Dictionary with stress statistics
    """
    crop_pixels = stress_array[crop_mask > 0]

    if len(crop_pixels) == 0:
        return {
            "district": district_name,
            "mean_stress": 0.0,
            "max_stress": 0.0,
            "pct_stressed": 0.0,
            "pct_critical": 0.0,
            "level": "OK",
            "total_crop_pixels": 0,
        }

    mean_stress = float(np.mean(crop_pixels))
    max_stress = float(np.max(crop_pixels))
    pct_stressed = float(np.mean(crop_pixels > 0.5) * 100)
    pct_critical = float(np.mean(crop_pixels > 0.7) * 100)

    return {
        "district": district_name,
        "mean_stress": round(mean_stress, 3),
        "max_stress": round(max_stress, 3),
        "pct_stressed": round(pct_stressed, 1),
        "pct_critical": round(pct_critical, 1),
        "level": classify_stress_level(mean_stress),
        "total_crop_pixels": int(len(crop_pixels)),
    }


# ======================================================================
# NADAMS Drought Validation
# ======================================================================


def validate_against_nadams(
    stress_df: pd.DataFrame,
    nadams_drought_districts: List[str],
    stress_col: str = "mean_stress",
    threshold: float = 0.5,
) -> Dict:
    """Validate stress detection against NADAMS drought classifications.

    Compares our satellite-derived stress index against districts that
    were officially classified as drought-affected by NADAMS.

    Args:
        stress_df: DataFrame with district-level stress values
        nadams_drought_districts: List of district names classified as
                                  drought-affected by NADAMS
        stress_col: Column name for stress values
        threshold: Threshold for our "stressed" classification

    Returns:
        Validation metrics (accuracy, precision, recall, F1)
    """
    stress_df = stress_df.copy()

    # Our prediction: stressed if mean_stress > threshold
    stress_df["predicted_drought"] = stress_df[stress_col] > threshold

    # Ground truth from NADAMS
    stress_df["nadams_drought"] = stress_df["district"].str.lower().isin(
        [d.lower() for d in nadams_drought_districts]
    )

    tp = int(((stress_df["predicted_drought"]) & (stress_df["nadams_drought"])).sum())
    fp = int(((stress_df["predicted_drought"]) & (~stress_df["nadams_drought"])).sum())
    fn = int(((~stress_df["predicted_drought"]) & (stress_df["nadams_drought"])).sum())
    tn = int(((~stress_df["predicted_drought"]) & (~stress_df["nadams_drought"])).sum())

    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    accuracy = (tp + tn) / max(tp + fp + fn + tn, 1)

    return {
        "accuracy": round(accuracy, 3),
        "precision": round(precision, 3),
        "recall": round(recall, 3),
        "f1_score": round(f1, 3),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "true_negatives": tn,
        "total_districts": len(stress_df),
    }

"""ERA5-Land climate feature extraction via Google Earth Engine.

Extracts district-level climate covariates for the Rabi wheat season:
- Monthly mean/min/max temperature
- Diurnal temperature range
- Growing Degree Days (GDD)
- Monthly and cumulative precipitation
- Temperature and rainfall anomalies vs. historical baseline
"""

from __future__ import annotations

from typing import Dict, List, Optional

import pandas as pd

from agritech.config import (
    ERA5_BASELINE_END_YEAR,
    ERA5_BASELINE_START_YEAR,
    GDD_BASE_TEMP_C,
    GEE_ERA5_MONTHLY,
)

try:
    import ee
except ImportError:  # pragma: no cover
    ee = None


# ======================================================================
# Internal helpers
# ======================================================================


def _kelvin_to_celsius(image, band: str) -> "ee.Image":
    """Convert an ERA5 temperature band from Kelvin to Celsius."""
    return image.select(band).subtract(273.15)


def _monthly_era5(collection, year: int, month: int, band: str) -> "ee.Image":
    """Extract a single band from a monthly ERA5-Land aggregate."""
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(1, "month")
    return collection.filterDate(start, end).first().select(band)


# ======================================================================
# Historical baseline (for anomalies)
# ======================================================================


def _compute_historical_means(
    fc_geom,
    reduce_scale: float,
    baseline_start: int = ERA5_BASELINE_START_YEAR,
    baseline_end: int = ERA5_BASELINE_END_YEAR,
) -> Dict[str, float]:
    """Compute long-term mean temperature and precipitation for Nov-Mar.

    Used as the reference for anomaly features.  Returns a dict with
    keys ``temp_mean_baseline`` and ``precip_mean_baseline``.
    """
    era5 = ee.ImageCollection(GEE_ERA5_MONTHLY).filterBounds(fc_geom)

    # Collect Nov-Mar images across baseline years
    images = []
    for yr in range(baseline_start, baseline_end):
        for mo, yr_offset in [(11, 0), (12, 0), (1, 1), (2, 1), (3, 1)]:
            actual_yr = yr + yr_offset
            start = ee.Date.fromYMD(actual_yr, mo, 1)
            end = start.advance(1, "month")
            img = era5.filterDate(start, end).first()
            if img is not None:
                images.append(img)

    if not images:
        return {"temp_mean_baseline": float("nan"), "precip_mean_baseline": float("nan")}

    baseline_col = ee.ImageCollection(images)

    # Mean temperature across all baseline months
    mean_temp = (
        baseline_col.select("temperature_2m")
        .mean()
        .subtract(273.15)
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=fc_geom,
            scale=reduce_scale,
            maxPixels=1e9,
        )
        .getInfo()
    )

    # Mean precipitation across all baseline months
    mean_precip = (
        baseline_col.select("total_precipitation_sum")
        .mean()
        .multiply(1000)  # m → mm
        .reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=fc_geom,
            scale=reduce_scale,
            maxPixels=1e9,
        )
        .getInfo()
    )

    return {
        "temp_mean_baseline": float(
            mean_temp.get("temperature_2m", 0) or 0
        ),
        "precip_mean_baseline": float(
            mean_precip.get("total_precipitation_sum", 0) or 0
        ),
    }


# ======================================================================
# Season-level climate features
# ======================================================================


def build_climate_features(
    fc: "ee.FeatureCollection",
    fc_geom: "ee.Geometry",
    year_start: int,
    reduce_scale: float,
    historical_means: Optional[Dict[str, float]] = None,
) -> Dict[str, float]:
    """Extract district-averaged climate features for one Rabi season.

    Parameters
    ----------
    fc : ee.FeatureCollection
        District feature collection.
    fc_geom : ee.Geometry
        Geometry of the district feature collection.
    year_start : int
        Calendar year when the Rabi season begins (Nov of *year_start*).
    reduce_scale : float
        Spatial scale in metres for ``reduceRegion``.
    historical_means : dict, optional
        Pre-computed baseline means for anomaly calculation.  If *None*,
        anomalies are set to NaN to save compute.

    Returns
    -------
    dict
        Climate feature dict with keys matching ``FEATURE_GROUPS["climate"]``.
    """
    era5 = ee.ImageCollection(GEE_ERA5_MONTHLY).filterBounds(fc_geom)

    # ---- Monthly temperature ----
    rabi_months = [
        ("nov", year_start, 11),
        ("dec", year_start, 12),
        ("jan", year_start + 1, 1),
        ("feb", year_start + 1, 2),
        ("mar", year_start + 1, 3),
    ]

    features: Dict[str, float] = {}
    gdd_sum = 0.0
    season_temps: List[float] = []
    season_precips: List[float] = []

    for suffix, yr, mo in rabi_months:
        start = ee.Date.fromYMD(yr, mo, 1)
        end = start.advance(1, "month")
        monthly = era5.filterDate(start, end)

        # Temperature: 2m air temperature
        try:
            t2m_img = monthly.select("temperature_2m").first()
            t2m_c = t2m_img.subtract(273.15)

            t2m_stats = t2m_c.reduceRegion(
                reducer=ee.Reducer.mean().combine(
                    ee.Reducer.min(), sharedInputs=True
                ).combine(
                    ee.Reducer.max(), sharedInputs=True
                ),
                geometry=fc_geom,
                scale=max(reduce_scale, 1000),  # ERA5 is ~11km
                maxPixels=1e9,
            ).getInfo()

            tmean = float(t2m_stats.get("temperature_2m_mean", 0) or 0)
            tmin = float(t2m_stats.get("temperature_2m_min", 0) or 0)
            tmax = float(t2m_stats.get("temperature_2m_max", 0) or 0)

            features[f"tmean_{suffix}"] = tmean
            season_temps.append(tmean)

            # GDD: max(Tmean - base, 0) × ~30 days
            gdd_month = max(tmean - GDD_BASE_TEMP_C, 0) * 30
            gdd_sum += gdd_month

            # Extra features for peak month (Jan)
            if suffix == "jan":
                features["tmin_jan"] = tmin
                features["tmax_jan"] = tmax
                features["dtr_jan"] = tmax - tmin

        except Exception:
            features[f"tmean_{suffix}"] = float("nan")
            if suffix == "jan":
                features["tmin_jan"] = float("nan")
                features["tmax_jan"] = float("nan")
                features["dtr_jan"] = float("nan")

        # Precipitation
        try:
            precip_img = monthly.select("total_precipitation_sum").first()
            precip_mm = precip_img.multiply(1000)  # m → mm

            precip_stats = precip_mm.reduceRegion(
                reducer=ee.Reducer.mean(),
                geometry=fc_geom,
                scale=max(reduce_scale, 1000),
                maxPixels=1e9,
            ).getInfo()

            precip_val = float(
                precip_stats.get("total_precipitation_sum", 0) or 0
            )
            season_precips.append(precip_val)

        except Exception:
            season_precips.append(0.0)

    # ---- Cumulative / windowed features ----
    features["gdd_cumulative"] = gdd_sum
    features["precip_cumulative_mm"] = sum(season_precips)

    # Early (Nov-Dec), Peak (Jan-Feb), Late (Mar)
    features["precip_early_mm"] = sum(season_precips[:2])
    features["precip_peak_mm"] = sum(season_precips[2:4])
    features["precip_late_mm"] = sum(season_precips[4:])

    # ---- Anomalies ----
    if historical_means is not None:
        season_tmean = (
            sum(season_temps) / len(season_temps) if season_temps else 0
        )
        features["temp_anomaly"] = (
            season_tmean - historical_means.get("temp_mean_baseline", 0)
        )

        # Per-month mean precipitation for the season
        season_precip_mean = (
            features["precip_cumulative_mm"] / 5 if season_precips else 0
        )
        features["precip_anomaly"] = (
            season_precip_mean
            - historical_means.get("precip_mean_baseline", 0)
        )
    else:
        features["temp_anomaly"] = float("nan")
        features["precip_anomaly"] = float("nan")

    return features

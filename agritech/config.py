"""Centralised constants, URLs, and lookup tables."""

from __future__ import annotations

from typing import Dict, List

# ---------------------------------------------------------------------------
# External data sources
# ---------------------------------------------------------------------------

DES_REPORT_URL = (
    "https://data.desagri.gov.in/report/crop/crops-printdraft-apy-report"
)

DISTRICT_GEOJSON_URL = (
    "https://raw.githubusercontent.com/divya-akula/GeoJson-Data-India/master/"
    "India_State_District.geojson"
)

# ---------------------------------------------------------------------------
# DES lookup codes
# ---------------------------------------------------------------------------

STATE_CODES: Dict[str, int] = {
    "Punjab": 3,
    "Haryana": 6,
}

SEASON_CODES: Dict[str, str] = {
    "Rabi": "R",
    "Kharif": "K",
    "Autumn": "A",
    "Winter": "W",
    "Summer": "S",
    "Whole Year": "Y",
}

# ---------------------------------------------------------------------------
# Satellite / prediction defaults
# ---------------------------------------------------------------------------

S2_FIRST_RABI_YEAR = 2015

PRED_COLUMNS = [
    "state",
    "district",
    "district_norm",
    "year_start",
    "year_label",
    "pred_area_ha",
]

# ---------------------------------------------------------------------------
# GEE collection identifiers
# ---------------------------------------------------------------------------

GEE_S2_COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
GEE_S1_COLLECTION = "COPERNICUS/S1_GRD"
GEE_ERA5_MONTHLY = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
GEE_SRTM = "USGS/SRTMGL1_003"
GEE_GAUL_L2 = "FAO/GAUL/2015/level2"

# ---------------------------------------------------------------------------
# Feature group definitions (for ablation and experiment control)
# ---------------------------------------------------------------------------

FEATURE_GROUPS: Dict[str, List[str]] = {
    "optical_basic": [
        # Monthly NDVI, EVI, LSWI, BSI (5 months × 4 indices = 20)
        "NDVI_nov", "EVI_nov", "LSWI_nov", "BSI_nov",
        "NDVI_dec", "EVI_dec", "LSWI_dec", "BSI_dec",
        "NDVI_jan", "EVI_jan", "LSWI_jan", "BSI_jan",
        "NDVI_feb", "EVI_feb", "LSWI_feb", "BSI_feb",
        "NDVI_mar", "EVI_mar", "LSWI_mar", "BSI_mar",
        # Additional indices monthly
        "NDWI_nov", "NDMI_nov", "SAVI_nov",
        "NDWI_jan", "NDMI_jan", "SAVI_jan",
        "NDWI_mar", "NDMI_mar", "SAVI_mar",
    ],
    "optical_rededge": [
        # Red-edge indices (3 months × 4 indices)
        "NDRE_nov", "CIre_nov", "MTCI_nov", "NDRE2_nov",
        "NDRE_jan", "CIre_jan", "MTCI_jan", "NDRE2_jan",
        "NDRE_mar", "CIre_mar", "MTCI_mar", "NDRE2_mar",
    ],
    "sar": [
        # SAR polarisations + derived (3 months × 5 features + temporal stats)
        "VH_nov", "VV_nov", "VH_VV_ratio_nov", "VV_VH_diff_nov", "RVI_nov",
        "VH_jan", "VV_jan", "VH_VV_ratio_jan", "VV_VH_diff_jan", "RVI_jan",
        "VH_mar", "VV_mar", "VH_VV_ratio_mar", "VV_VH_diff_mar", "RVI_mar",
        "VH_change_pre_peak", "VV_change_pre_peak",
        "DpRVI_jan",
    ],
    "phenology": [
        # Phenological timing and shape features
        "peak_ndvi_month",  # proxy for date of max NDVI
        "ndvi_amplitude",   # max - min NDVI
        "greenup_slope",    # (peak - Nov) / days
        "senescence_slope", # (peak - Mar) / days
        "integrated_ndvi",  # sum of monthly NDVI
        "peak_ndvi_value",
        "pixel_area_ha",
        "frac_veg",
    ],
    "climate": [
        # ERA5-Land climate features
        "gdd_cumulative",
        "precip_cumulative_mm",
        "precip_early_mm", "precip_peak_mm", "precip_late_mm",
        "tmean_nov", "tmean_dec", "tmean_jan", "tmean_feb", "tmean_mar",
        "tmin_jan", "tmax_jan",
        "dtr_jan",  # diurnal temperature range
        "temp_anomaly",
        "precip_anomaly",
    ],
}

# Flat list of all feature names (order matters for feature matrix)
ALL_FEATURE_NAMES: List[str] = []
for _group_features in FEATURE_GROUPS.values():
    ALL_FEATURE_NAMES.extend(_group_features)

# ---------------------------------------------------------------------------
# Model stage identifiers
# ---------------------------------------------------------------------------

MODEL_STAGES: Dict[str, str] = {
    "baseline":  "Fixed NDVI threshold (max NDVI > 0.35)",
    "model_a":   "Calibrated NDVI threshold (optimized per state/year)",
    "model_b":   "Ridge Regression on 8 spectral features (current)",
    "model_c":   "LightGBM — Sentinel-2 optical + phenology only",
    "model_d":   "LightGBM — Sentinel-2 + Sentinel-1 SAR",
    "model_e":   "LightGBM — Full fusion (S2 + S1 + Climate)",
    "model_f":   "Random Forest — Full fusion (comparison)",
}

# ---------------------------------------------------------------------------
# Cross-validation strategy identifiers
# ---------------------------------------------------------------------------

CV_TEMPORAL = "temporal"    # Leave-one-year-out
CV_SPATIAL = "spatial"      # Leave-one-district-out (grouped)
CV_STATE = "state"          # Train Punjab → test Haryana, and vice versa
CV_KFOLD = "kfold"          # Standard 5-fold

# ---------------------------------------------------------------------------
# Rabi season windows (for windowed feature summaries)
# ---------------------------------------------------------------------------

RABI_WINDOWS = {
    "early": {"label": "Nov-Dec", "months": [(11, 30), (12, 31)]},
    "peak":  {"label": "Jan-Feb", "months": [(1, 31), (2, 28)]},
    "late":  {"label": "Mar-Apr", "months": [(3, 31), (4, 10)]},
}

# ---------------------------------------------------------------------------
# ERA5-Land defaults
# ---------------------------------------------------------------------------

ERA5_BASELINE_START_YEAR = 2000
ERA5_BASELINE_END_YEAR = 2020
GDD_BASE_TEMP_C = 0.0  # Growing degree day base temperature for wheat

"""Centralised constants, URLs, lookup tables, and crop/stress configuration.

Extended for BAH 2026 Challenge 6: Multi-crop classification, moisture stress
detection, and irrigation advisory across Rabi and Kharif seasons.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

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
    "Uttar Pradesh": 9,
    "Madhya Pradesh": 23,
    "Rajasthan": 8,
    "Maharashtra": 27,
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
# Crop type configuration
# ---------------------------------------------------------------------------

# Crop class IDs for pixel-level classification
CROP_CLASSES: Dict[str, int] = {
    "fallow":     0,
    "wheat":      1,
    "mustard":    2,
    "rice":       3,
    "sugarcane":  4,
    "cotton":     5,
    "other_crop": 6,
}

CROP_COLORS: Dict[str, str] = {
    "fallow":     "#8B4513",   # Brown
    "wheat":      "#228B22",   # Green
    "mustard":    "#FFD700",   # Gold
    "rice":       "#00CED1",   # Dark turquoise
    "sugarcane":  "#9400D3",   # Purple
    "cotton":     "#FF6347",   # Tomato
    "other_crop": "#808080",   # Gray
}

CROP_NAMES_HINDI: Dict[str, str] = {
    "fallow":     "परती भूमि",
    "wheat":      "गेहूं",
    "mustard":    "सरसों",
    "rice":       "धान",
    "sugarcane":  "गन्ना",
    "cotton":     "कपास",
    "other_crop": "अन्य फसल",
}

# ---------------------------------------------------------------------------
# Seasonal windows (phenological periods)
# ---------------------------------------------------------------------------

RABI_WINDOWS: Dict[str, Tuple[str, str]] = {
    "pre":  ("11-01", "12-15"),    # Sowing / Germination
    "peak": ("01-01", "02-28"),    # Tillering / Heading
    "late": ("03-01", "04-10"),    # Grain filling / Maturity
}

KHARIF_WINDOWS: Dict[str, Tuple[str, str]] = {
    "pre":  ("06-01", "07-15"),    # Pre-monsoon / Nursery
    "peak": ("08-01", "09-30"),    # Vegetative / Flowering
    "late": ("10-15", "11-30"),    # Maturity / Harvest
}

# Growth stages per crop (maps to phenological windows)
GROWTH_STAGES: Dict[str, Dict[str, str]] = {
    "wheat": {
        "pre":  "sowing_germination",
        "peak": "tillering_heading",
        "late": "grain_filling",
    },
    "mustard": {
        "pre":  "vegetative",
        "peak": "flowering_pod",
        "late": "maturity",
    },
    "rice": {
        "pre":  "nursery_transplant",
        "peak": "vegetative_flowering",
        "late": "maturity_harvest",
    },
    "sugarcane": {
        "pre":  "establishment",
        "peak": "grand_growth",
        "late": "maturity",
    },
}

# ---------------------------------------------------------------------------
# Moisture stress thresholds (crop-specific, growth-stage-specific)
# ---------------------------------------------------------------------------

# Stress level: 0.0 = no stress, 1.0 = extreme stress
STRESS_THRESHOLDS: Dict[str, Dict[str, Dict[str, float]]] = {
    "wheat": {
        "sowing_germination":  {"ndvi_min": 0.15, "lswi_min": -0.10, "sm_min": 0.20},
        "tillering_heading":   {"ndvi_min": 0.40, "lswi_min":  0.05, "sm_min": 0.30},
        "grain_filling":       {"ndvi_min": 0.30, "lswi_min":  0.00, "sm_min": 0.25},
    },
    "mustard": {
        "vegetative":          {"ndvi_min": 0.30, "lswi_min": -0.05, "sm_min": 0.20},
        "flowering_pod":       {"ndvi_min": 0.35, "lswi_min":  0.00, "sm_min": 0.25},
        "maturity":            {"ndvi_min": 0.20, "lswi_min": -0.10, "sm_min": 0.15},
    },
    "rice": {
        "nursery_transplant":  {"ndvi_min": 0.20, "lswi_min":  0.10, "sm_min": 0.40},
        "vegetative_flowering":{"ndvi_min": 0.45, "lswi_min":  0.15, "sm_min": 0.35},
        "maturity_harvest":    {"ndvi_min": 0.30, "lswi_min":  0.05, "sm_min": 0.25},
    },
}

# ---------------------------------------------------------------------------
# Irrigation advisory rules
# ---------------------------------------------------------------------------

# Water requirements per crop per growth stage (mm per irrigation event)
WATER_REQUIREMENTS: Dict[str, Dict[str, float]] = {
    "wheat": {
        "sowing_germination": 30.0,
        "tillering_heading":  50.0,   # Critical water-demanding stage
        "grain_filling":      40.0,
    },
    "mustard": {
        "vegetative":         25.0,
        "flowering_pod":      35.0,
        "maturity":           20.0,
    },
    "rice": {
        "nursery_transplant": 60.0,   # Flooded conditions needed
        "vegetative_flowering":50.0,
        "maturity_harvest":   30.0,
    },
}

# Urgency levels based on stress index ranges
URGENCY_LEVELS: Dict[str, Tuple[float, float]] = {
    "OK":       (0.0, 0.3),
    "MODERATE": (0.3, 0.5),
    "HIGH":     (0.5, 0.7),
    "CRITICAL": (0.7, 1.0),
}

# ---------------------------------------------------------------------------
# ISRO Program Alignment
# ---------------------------------------------------------------------------

ISRO_PROGRAMS = {
    "FASAL": "Forecasting Agricultural output using Space, Agro-meteorology and Land-based observations",
    "NADAMS": "National Agricultural Drought Assessment and Monitoring System",
    "CHAMAN": "Coordinated Horticulture Assessment and Management using Geoinformatics",
    "MNCFC": "Mahalanobis National Crop Forecast Centre",
    "SASYA": "SAR-based AI crop mapping tool",
    "PMFBY": "Pradhan Mantri Fasal Bima Yojana (Crop Insurance)",
}

# Sensor mapping: demonstrate portability to ISRO sensors
SENSOR_MAPPING = {
    "Sentinel-2": "Resourcesat-2A LISS-III (23.5m, 4 bands)",
    "Sentinel-1": "EOS-04/RISAT-1A (C-band SAR, HH+HV)",
}

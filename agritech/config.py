"""Centralised constants, URLs, and lookup tables."""

from __future__ import annotations

from typing import Dict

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

GEE_DATASETS = {
    "districts": "FAO/GAUL/2015/level2",
    "sentinel2_sr": "COPERNICUS/S2_SR_HARMONIZED",
    "sentinel1_grd": "COPERNICUS/S1_GRD",
    "chirps_daily": "UCSB-CHG/CHIRPS/DAILY",
    "srtm": "USGS/SRTMGL1_003",
}

RABI_WINDOWS = {
    "season": ("10-15", "04-15"),
    "sowing": ("11-01", "12-15"),
    "peak": ("01-01", "02-28"),
    "late": ("03-01", "04-10"),
}

DISTRICT_FEATURE_COLUMNS = [
    "pred_area_ha",
    "mean_ndvi_peak",
    "mean_evi_peak",
    "mean_lswi_peak",
    "mean_ndwi_peak",
    "mean_savi_peak",
    "mean_ndre_peak",
    "frac_veg",
    "vh_change_mean",
    "vv_change_mean",
    "vh_vv_peak_mean",
    "mean_ndvi_max",
    "mean_amplitude",
    "season_precip_mm",
    "mean_elevation_m",
    "mean_slope_deg",
]

PRED_COLUMNS = [
    "state",
    "district",
    "district_norm",
    "year_start",
    "year_label",
    "pred_area_ha",
]

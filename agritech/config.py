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
    "Uttar Pradesh": 9,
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

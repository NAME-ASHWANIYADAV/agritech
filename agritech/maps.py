"""GeoJSON preparation and Plotly choropleth map generation."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import requests

from agritech.config import DISTRICT_GEOJSON_URL
from agritech.normalize import normalize_district_name

try:
    import plotly.express as px
except ImportError:  # pragma: no cover
    px = None


def _ensure_plotly() -> None:
    if px is None:
        raise RuntimeError(
            "plotly is required for map generation. "
            "Install it with: pip install plotly"
        )


# ---------------------------------------------------------------------------
# GeoJSON
# ---------------------------------------------------------------------------


def prepare_geojson(
    states: Iterable[str],
) -> Tuple[dict, pd.DataFrame]:
    """Download India district GeoJSON and filter to *states*."""
    resp = requests.get(DISTRICT_GEOJSON_URL, timeout=180)
    resp.raise_for_status()
    raw = resp.json()

    selected_states = set(states)
    features = []
    feature_rows = []

    for feat in raw.get("features", []):
        props = feat.get("properties", {})
        state = props.get("NAME_1")
        district = props.get("NAME_2")
        if state not in selected_states:
            continue
        district_norm = normalize_district_name(str(district))
        feature_id = f"{state}|{district_norm}"

        features.append(
            {
                "type": "Feature",
                "geometry": feat.get("geometry"),
                "properties": {
                    "feature_id": feature_id,
                    "state": state,
                    "district_shape": district,
                    "district_norm": district_norm,
                },
            }
        )
        feature_rows.append(
            {
                "state": state,
                "district_shape": district,
                "district_norm": district_norm,
                "feature_id": feature_id,
            }
        )

    geojson = {"type": "FeatureCollection", "features": features}
    feature_df = pd.DataFrame(feature_rows).drop_duplicates()
    return geojson, feature_df


# ---------------------------------------------------------------------------
# Choropleth writers
# ---------------------------------------------------------------------------


def write_ground_truth_map(
    gt_df: pd.DataFrame,
    geojson: dict,
    map_year: int,
    output_html: Path,
) -> pd.DataFrame:
    """Write an interactive ground-truth wheat-area choropleth to *output_html*."""
    _ensure_plotly()
    subset = gt_df[gt_df["year_start"] == map_year].copy()
    subset["feature_id"] = subset["state"] + "|" + subset["district_norm"]
    subset = subset.sort_values(["state", "district", "year_start"])
    subset = subset.drop_duplicates(subset=["feature_id"], keep="last")

    fig = px.choropleth(
        subset,
        geojson=geojson,
        locations="feature_id",
        featureidkey="properties.feature_id",
        color="gt_area_ha",
        hover_name="district",
        hover_data={
            "state": True,
            "year_label": True,
            "gt_area_ha": ":,.0f",
            "gt_production_tonnes": ":,.0f",
            "gt_yield_tpha": ":.2f",
            "feature_id": False,
        },
        color_continuous_scale="YlGn",
        title=f"Official DES Wheat Area (ha) - {map_year}-{map_year + 1} (Rabi)",
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    fig.write_html(str(output_html), include_plotlyjs="cdn")
    return subset


def write_prediction_map(
    pred_df: pd.DataFrame,
    geojson: dict,
    map_year: int,
    output_html: Path,
    state: Optional[str] = None,
) -> pd.DataFrame:
    """Write an interactive predicted wheat-area choropleth."""
    _ensure_plotly()
    subset = pred_df[pred_df["year_start"] == map_year].copy()
    if state:
        subset = subset[subset["state"] == state].copy()
    subset["feature_id"] = subset["state"] + "|" + subset["district_norm"]
    subset = subset.sort_values(["state", "district", "year_start"])
    subset = subset.drop_duplicates(subset=["feature_id"], keep="last")
    title_state = state if state else "Punjab-Haryana"

    fig = px.choropleth(
        subset,
        geojson=geojson,
        locations="feature_id",
        featureidkey="properties.feature_id",
        color="pred_area_ha",
        hover_name="district",
        hover_data={
            "state": True,
            "year_label": True,
            "pred_area_ha": ":,.0f",
            "feature_id": False,
        },
        color_continuous_scale="YlGn",
        title=f"Predicted Wheat Area (ha) - {title_state} - {map_year}-{map_year + 1}",
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    fig.write_html(str(output_html), include_plotlyjs="cdn")
    return subset


def write_validation_error_map(
    merged: pd.DataFrame,
    geojson: dict,
    map_year: int,
    output_html: Path,
) -> pd.DataFrame:
    """Write an interactive validation-error choropleth to *output_html*."""
    _ensure_plotly()
    subset = merged[merged["year_start"] == map_year].copy()
    subset["feature_id"] = subset["state"] + "|" + subset["district_norm"]
    subset["abs_pct_error"] = np.where(
        subset["gt_area_ha"] != 0,
        np.abs(subset["error_ha"]) / subset["gt_area_ha"] * 100,
        np.nan,
    )
    subset["signed_pct_error"] = np.where(
        subset["gt_area_ha"] != 0,
        subset["error_ha"] / subset["gt_area_ha"] * 100,
        np.nan,
    )

    fig = px.choropleth(
        subset,
        geojson=geojson,
        locations="feature_id",
        featureidkey="properties.feature_id",
        color="abs_pct_error",
        hover_name="district",
        hover_data={
            "state": True,
            "year_label": True,
            "pred_area_ha": ":,.0f",
            "gt_area_ha": ":,.0f",
            "error_ha": ":,.0f",
            "abs_pct_error": ":.2f",
            "signed_pct_error": ":.2f",
            "feature_id": False,
        },
        color_continuous_scale="RdYlGn_r",
        title=f"District Validation Error (%) - {map_year}-{map_year + 1} (Wheat Rabi)",
    )
    fig.update_geos(fitbounds="locations", visible=False)
    fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    fig.write_html(str(output_html), include_plotlyjs="cdn")
    return subset

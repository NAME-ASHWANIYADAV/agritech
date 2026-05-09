"""Google Earth Engine integration for district-level wheat monitoring.

The default pipeline is a research-derived, rule-assisted feature extractor:
Sentinel-2 phenology/red-edge indices, Sentinel-1 polarization dynamics,
CHIRPS seasonal rainfall, and SRTM terrain are aggregated to district-year
records. The supervised step is handled at district level against DES APY
area labels; no pixel-level crop accuracy is claimed without field labels.
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from agritech.config import GEE_DATASETS, PRED_COLUMNS, RABI_WINDOWS, S2_FIRST_RABI_YEAR
from agritech.normalize import normalize_district_name, parse_number

try:
    import ee
except ImportError:  # pragma: no cover
    ee = None


# ======================================================================
# Helpers
# ======================================================================


def init_ee(project: str) -> None:
    """Initialise the Earth Engine API with the given cloud project."""
    if ee is None:
        raise RuntimeError(
            "earthengine-api is not installed. "
            "Install with: pip install earthengine-api"
        )
    ee.Initialize(project=project)


def district_fc(states: List[str]):
    """Return a GEE FeatureCollection of Indian districts for *states*."""
    return (
        ee.FeatureCollection(GEE_DATASETS["districts"])
        .filter(ee.Filter.eq("ADM0_NAME", "India"))
        .filter(ee.Filter.inList("ADM1_NAME", states))
    )


# ======================================================================
# Layer 1: SCL Cloud Masking
# ======================================================================


def _mask_s2_clouds(image):
    """Mask clouds and shadows using Sentinel-2 Scene Classification Layer.

    Keeps: vegetation (4), bare soil (5), water (6), unclassified (7).
    Removes: cloud shadow (3), clouds (8, 9, 10), snow/ice (11), etc.
    """
    scl = image.select("SCL")
    clear = scl.eq(4).Or(scl.eq(5)).Or(scl.eq(6)).Or(scl.eq(7))
    return image.updateMask(clear)


# ======================================================================
# Layer 2 + 3: Monthly Composites & Multi-Spectral Indices
# ======================================================================


def _add_indices(image):
    """Compute optical indices used in the papers and wheat phenology.

    Sentinel-2 SR integer reflectance is scaled by 1e4. Ratio indices are
    scale-invariant except EVI/SAVI constants, where the scaled constants are
    used explicitly.
    """
    b2 = image.select("B2")   # Blue
    b4 = image.select("B4")   # Red
    b5 = image.select("B5")   # Red edge 1
    b8 = image.select("B8")   # NIR
    b11 = image.select("B11")  # SWIR-1

    ndvi = b8.subtract(b4).divide(b8.add(b4)).rename("NDVI")

    # EVI = 2.5 * (NIR - Red) / (NIR + 6*Red - 7.5*Blue + 1e4)
    # Sentinel-2 SR values are scaled by 1e4, so the L constant = 1e4
    evi_num = b8.subtract(b4).multiply(2.5)
    evi_den = b8.add(b4.multiply(6)).subtract(b2.multiply(7.5)).add(1e4)
    evi = evi_num.divide(evi_den).rename("EVI")

    # LSWI = (NIR - SWIR1) / (NIR + SWIR1)
    lswi = b8.subtract(b11).divide(b8.add(b11)).rename("LSWI")

    # Gao-style NDWI/NDMI moisture signal: (NIR - SWIR1) / (NIR + SWIR1).
    ndwi = lswi.rename("NDWI")

    # Soil-adjusted vegetation index, L = 0.5. Scale L by 1e4 for S2 SR.
    savi = (
        b8.subtract(b4)
        .multiply(1.5)
        .divide(b8.add(b4).add(5000))
        .rename("SAVI")
    )

    # Red-edge index highlighted by the nitrogen-monitoring paper.
    ndre = b8.subtract(b5).divide(b8.add(b5)).rename("NDRE")

    # BSI = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))
    bsi_num = b11.add(b4).subtract(b8.add(b2))
    bsi_den = b11.add(b4).add(b8).add(b2)
    bsi = bsi_num.divide(bsi_den).rename("BSI")

    return image.addBands([ndvi, evi, lswi, ndwi, savi, ndre, bsi])


def _monthly_composite(collection, year, month, duration_days=31):
    """Create a median composite for a given month."""
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(duration_days, "day")
    monthly = collection.filterDate(start, end)
    return monthly.median()


def _prop_float(properties: Dict[str, object], key: str) -> float:
    """Safely convert an Earth Engine feature property to float."""
    value = properties.get(key)
    return float(value) if value is not None else float("nan")


def _build_optical_features(fc_geom, year_start: int, cloud_max: float):
    """Build a 20-band optical feature stack from monthly S2 composites.

    Returns an ee.Image with monthly spectral index bands.
    """
    s2 = (
        ee.ImageCollection(GEE_DATASETS["sentinel2_sr"])
        .filterBounds(fc_geom)
        .filterDate(f"{year_start}-10-15", f"{year_start + 1}-04-15")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
        .map(_mask_s2_clouds)
        .map(_add_indices)
    )

    indices = ["NDVI", "EVI", "LSWI", "NDWI", "SAVI", "NDRE", "BSI"]
    months = [
        ("nov", year_start, 11),
        ("dec", year_start, 12),
        ("jan", year_start + 1, 1),
        ("feb", year_start + 1, 2),
        ("mar", year_start + 1, 3),
    ]

    bands = []
    for suffix, yr, mo in months:
        composite = _monthly_composite(s2, yr, mo)
        for idx in indices:
            band = composite.select(idx).rename(f"{idx}_{suffix}")
            bands.append(band)

    return ee.Image.cat(bands)


# ======================================================================
# Layer 4: Sentinel-1 SAR Fusion
# ======================================================================


def _build_sar_features(fc_geom, year_start: int):
    """Build a 6-band SAR feature stack from monthly S1 composites.

    Returns an ee.Image with bands:
        VH_nov, VV_nov, VH_jan, VV_jan, VH_mar, VV_mar
    Also computes VH/VV cross-ratio for peak month.
    """
    s1 = (
        ee.ImageCollection(GEE_DATASETS["sentinel1_grd"])
        .filterBounds(fc_geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VH")
        )
        .filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
        )
        .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        .select(["VH", "VV"])
    )

    sar_months = [
        ("nov", year_start, 11),
        ("jan", year_start + 1, 1),
        ("mar", year_start + 1, 3),
    ]

    bands = []
    for suffix, yr, mo in sar_months:
        start = ee.Date.fromYMD(yr, mo, 1)
        end = start.advance(31, "day")
        monthly = s1.filterDate(start, end).median()
        bands.append(monthly.select("VH").rename(f"VH_{suffix}"))
        bands.append(monthly.select("VV").rename(f"VV_{suffix}"))

    # Cross-ratio for peak month (Jan)
    jan_comp = s1.filterDate(
        ee.Date.fromYMD(year_start + 1, 1, 1),
        ee.Date.fromYMD(year_start + 1, 2, 1),
    ).median()
    vh_vv = jan_comp.select("VH").subtract(jan_comp.select("VV")).rename(
        "VH_VV_jan"
    )
    bands.append(vh_vv)

    return ee.Image.cat(bands)


def _season_dates(year_start: int, window_name: str) -> tuple[str, str]:
    """Return ISO dates for a named Rabi window."""
    start_mmdd, end_mmdd = RABI_WINDOWS[window_name]
    start_year = year_start if start_mmdd[:2] >= "10" else year_start + 1
    end_year = year_start if end_mmdd[:2] >= "10" else year_start + 1
    return f"{start_year}-{start_mmdd}", f"{end_year}-{end_mmdd}"


def _build_context_features(fc_geom, year_start: int):
    """Build rainfall and terrain context features from public GEE datasets."""
    season_start, season_end = _season_dates(year_start, "season")
    rainfall = (
        ee.ImageCollection(GEE_DATASETS["chirps_daily"])
        .filterBounds(fc_geom)
        .filterDate(season_start, season_end)
        .select("precipitation")
        .sum()
        .rename("season_precip_mm")
    )

    elevation = ee.Image(GEE_DATASETS["srtm"]).select("elevation")
    slope = ee.Terrain.slope(elevation).rename("mean_slope_deg")
    return ee.Image.cat([
        rainfall,
        elevation.rename("mean_elevation_m"),
        slope,
    ])


# ======================================================================
# Layer 5: Phenological Rule-Based Wheat Mask (pseudo-labels)
# ======================================================================


def _phenology_wheat_mask(optical_stack):
    """Apply calibrated phenological rules for wheat in Punjab/Haryana.

    Thresholds tuned via iterative validation against DES ground truth:
    - Peak NDVI (Jan-Feb) > 0.50 (active crop, not grassland)
    - Nov NDVI < 0.25 (recently sown, excludes forests/orchards)
    - NDVI amplitude (peak - Nov) > 0.30 (meaningful crop green-up)
    - Mar NDVI drop from peak > 0.15 (harvest/senescence signal)
    - Peak EVI > 0.30 (biomass confirmation)
    - Peak LSWI > 0.0 (irrigated crop canopy moisture)
    - Feb NDVI > Dec NDVI (wheat peaks later than mustard/rapeseed)
    - Dec NDVI < 0.50 (excludes early-peaking Rabi crops)
    """
    ndvi_nov = optical_stack.select("NDVI_nov")
    ndvi_dec = optical_stack.select("NDVI_dec")
    ndvi_jan = optical_stack.select("NDVI_jan")
    ndvi_feb = optical_stack.select("NDVI_feb")
    ndvi_mar = optical_stack.select("NDVI_mar")
    evi_jan = optical_stack.select("EVI_jan")
    evi_feb = optical_stack.select("EVI_feb")
    lswi_jan = optical_stack.select("LSWI_jan")
    lswi_feb = optical_stack.select("LSWI_feb")

    # Wheat peaks in late Jan - Feb
    peak_ndvi = ndvi_jan.max(ndvi_feb)
    peak_evi = evi_jan.max(evi_feb)
    peak_lswi = lswi_jan.max(lswi_feb)

    # Amplitude = peak - Nov (green-up strength)
    amplitude = peak_ndvi.subtract(ndvi_nov)

    # Senescence = peak - Mar (harvest signal)
    senescence = peak_ndvi.subtract(ndvi_mar)

    wheat = (
        # Core growth (moderate thresholds)
        peak_ndvi.gt(0.50)
        .And(ndvi_nov.lt(0.25))
        .And(amplitude.gt(0.30))
        .And(senescence.gt(0.15))
        # Biomass & moisture
        .And(peak_evi.gt(0.30))
        .And(peak_lswi.gt(0.0))
        # Mustard discrimination: wheat peaks later
        .And(ndvi_feb.gt(ndvi_dec))
        .And(ndvi_dec.lt(0.50))
    )

    return wheat.rename("WHEAT_PHENO")


def _phenology_nonwheat_mask(optical_stack):
    """Identify high-confidence NON-wheat pixels for negative training.

    Non-wheat if ANY of:
    - Peak NDVI < 0.20 (bare soil / urban / water)
    - Nov NDVI > 0.50 (evergreen forest / orchard)
    - NDVI amplitude < 0.05 (no seasonal crop cycle)
    - Peak BSI > 0.15 (bare soil / built-up)
    """
    ndvi_nov = optical_stack.select("NDVI_nov")
    ndvi_jan = optical_stack.select("NDVI_jan")
    ndvi_feb = optical_stack.select("NDVI_feb")
    bsi_jan = optical_stack.select("BSI_jan")

    peak_ndvi = ndvi_jan.max(ndvi_feb)
    amplitude = peak_ndvi.subtract(ndvi_nov)

    non_wheat = (
        peak_ndvi.lt(0.20)
        .Or(ndvi_nov.gt(0.50))
        .Or(amplitude.lt(0.05))
        .Or(bsi_jan.gt(0.15))
    )

    return non_wheat.rename("NON_WHEAT")


# ======================================================================
# Layer 6: Random Forest Classifier
# ======================================================================


def _train_and_classify(
    feature_stack,
    wheat_mask,
    nonwheat_mask,
    region,
    n_trees: int = 200,
    samples_per_class: int = 3000,
    scale: int = 100,
):
    """Train a Random Forest on pseudo-labels and classify the full region.

    Parameters
    ----------
    feature_stack : ee.Image
        All optical + SAR bands stacked.
    wheat_mask, nonwheat_mask : ee.Image
        Binary masks for positive (wheat) and negative (non-wheat) pseudo-labels.
    region : ee.Geometry
        Sampling region.
    n_trees : int
        Number of trees in the Random Forest.
    samples_per_class : int
        Training samples per class.
    scale : int
        Sampling scale in metres.
    """
    # Create labelled images
    wheat_label = wheat_mask.selfMask().multiply(0).add(1).rename("class")
    nonwheat_label = nonwheat_mask.selfMask().multiply(0).rename("class")

    # Sample training points
    wheat_samples = (
        feature_stack.addBands(wheat_label)
        .stratifiedSample(
            numPoints=samples_per_class,
            classBand="class",
            region=region,
            scale=scale,
            geometries=False,
            tileScale=4,
        )
    )
    nonwheat_samples = (
        feature_stack.addBands(nonwheat_label)
        .stratifiedSample(
            numPoints=samples_per_class,
            classBand="class",
            region=region,
            scale=scale,
            geometries=False,
            tileScale=4,
        )
    )

    training = wheat_samples.merge(nonwheat_samples)

    input_bands = feature_stack.bandNames()
    classifier = (
        ee.Classifier.smileRandomForest(numberOfTrees=n_trees)
        .train(
            features=training,
            classProperty="class",
            inputProperties=input_bands,
        )
    )

    classified = feature_stack.classify(classifier)
    return classified.eq(1).rename("WHEAT_RF")


# ======================================================================
# Advanced Prediction (combines all 6 layers)
# ======================================================================


def _estimate_year_advanced(
    fc,
    year_start: int,
    cloud_max: float,
    reduce_scale: float,
) -> pd.DataFrame:
    """Estimate wheat area using multi-feature district-level approach.

    Computes per-district aggregate spectral features that serve as
    predictors for a regression model:
    - pixel_area_ha: area from phenological classification
    - mean_ndvi_peak: mean peak-season NDVI across district
    - frac_veg: fraction of district with NDVI > 0.3
    - mean_evi_peak: mean peak-season EVI
    - mean_lswi_peak: mean peak-season LSWI
    - vh_change_mean: mean SAR VH backscatter change (pre→peak)
    """
    fc_geom = fc.geometry()

    print(
        f"[INFO] Building seasonal features for "
        f"{year_start}-{year_start + 1}..."
    )

    # ---- Optical: cloud-masked S2 ----
    season_start, season_end = _season_dates(year_start, "season")
    sowing_start, sowing_end = _season_dates(year_start, "sowing")
    peak_start, peak_end = _season_dates(year_start, "peak")
    late_start, late_end = _season_dates(year_start, "late")

    s2 = (
        ee.ImageCollection(GEE_DATASETS["sentinel2_sr"])
        .filterBounds(fc_geom)
        .filterDate(season_start, season_end)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
        .map(_mask_s2_clouds)
        .map(_add_indices)
    )
    img_count = int(s2.size().getInfo())
    if img_count == 0:
        print(
            f"[WARN] No usable Sentinel-2 images for {year_start}-{year_start + 1}. "
            "Skipping this year."
        )
        return pd.DataFrame(columns=PRED_COLUMNS)

    # ---- Seasonal optical composites ----
    pre = s2.filterDate(sowing_start, sowing_end).median()
    peak = s2.filterDate(peak_start, peak_end).median()
    late = s2.filterDate(late_start, late_end).median()

    ndvi_pre = pre.select("NDVI").rename("NDVI_pre")
    ndvi_peak = peak.select("NDVI").rename("NDVI_peak")
    evi_peak = peak.select("EVI").rename("EVI_peak")
    lswi_peak = peak.select("LSWI").rename("LSWI_peak")
    ndwi_peak = peak.select("NDWI").rename("NDWI_peak")
    savi_peak = peak.select("SAVI").rename("SAVI_peak")
    ndre_peak = peak.select("NDRE").rename("NDRE_peak")
    ndvi_late = late.select("NDVI").rename("NDVI_late")
    ndvi_max = s2.select("NDVI").max().rename("NDVI_max")

    # ---- SAR ----
    print(
        f"[INFO] Adding SAR features for "
        f"{year_start}-{year_start + 1}..."
    )
    s1 = (
        ee.ImageCollection(GEE_DATASETS["sentinel1_grd"])
        .filterBounds(fc_geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VH")
        )
        .filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
        )
        .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        .select(["VH", "VV"])
    )
    s1_pre = s1.filterDate(sowing_start, sowing_end).median()
    s1_peak = s1.filterDate(peak_start, peak_end).median()
    vh_change = s1_peak.select("VH").subtract(s1_pre.select("VH")).rename("VH_change")
    vv_change = s1_peak.select("VV").subtract(s1_pre.select("VV")).rename("VV_change")
    vh_vv_peak = s1_peak.select("VH").subtract(s1_peak.select("VV")).rename("VH_VV_peak")

    # ---- Phenological wheat classification (for pixel-area feature) ----
    amplitude = ndvi_peak.subtract(ndvi_pre)
    senescence = ndvi_peak.subtract(ndvi_late)

    print(
        f"[INFO] Computing district features for "
        f"{year_start}-{year_start + 1}..."
    )

    wheat_mask = (
        ndvi_peak.gt(0.42)
        .And(ndvi_max.gt(0.46))
        .And(ndvi_pre.lt(0.30))
        .And(amplitude.gt(0.20))
        .And(senescence.gt(0.10))
        .And(evi_peak.gt(0.22))
        .And(lswi_peak.gt(-0.05))
        .And(ndre_peak.gt(0.10))
    )

    # Sub-pixel fractional cover
    ndvi_soil = 0.15
    ndvi_veg = 0.80
    wheat_frac = (
        ndvi_peak.subtract(ndvi_soil)
        .divide(ndvi_veg - ndvi_soil)
        .clamp(0.0, 1.0)
    )

    # Pixel-based area (one feature)
    pixel_area = (
        wheat_mask.multiply(wheat_frac)
        .multiply(ee.Image.pixelArea())
        .divide(10000)
        .rename("pixel_area_ha")
    )

    # Vegetation fraction (NDVI > 0.3) across entire district
    veg_mask = ndvi_peak.gt(0.3).rename("veg_frac")

    # Stack all features for district-level reduction
    feature_stack = ee.Image.cat([
        pixel_area,
        ndvi_peak.rename("mean_ndvi_peak"),
        evi_peak.rename("mean_evi_peak"),
        lswi_peak.rename("mean_lswi_peak"),
        ndwi_peak.rename("mean_ndwi_peak"),
        savi_peak.rename("mean_savi_peak"),
        ndre_peak.rename("mean_ndre_peak"),
        veg_mask,
        vh_change.rename("vh_change_mean"),
        vv_change.rename("vv_change_mean"),
        vh_vv_peak.rename("vh_vv_peak_mean"),
        ndvi_max.rename("mean_ndvi_max"),
        amplitude.rename("mean_amplitude"),
        _build_context_features(fc_geom, year_start),
    ])

    # Reduce to district level
    retry_pairs = [
        (float(reduce_scale), 4),
        (max(float(reduce_scale), 120.0), 8),
        (max(float(reduce_scale), 250.0), 16),
    ]
    retry_pairs = list(dict.fromkeys(retry_pairs))

    features = None
    last_err = None
    for scale, tile_scale in retry_pairs:
        try:
            reduced = feature_stack.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.sum().combine(
                    ee.Reducer.mean(), sharedInputs=True
                ),
                scale=scale,
                tileScale=tile_scale,
            )
            features = reduced.getInfo().get("features", [])
            break
        except Exception as exc:
            msg = str(exc)
            last_err = exc
            if (
                "Computation timed out" in msg
                or "memory capacity exceeded" in msg
            ):
                print(
                    f"[WARN] Timeout at scale={scale}, tileScale={tile_scale}. "
                    f"Retrying …"
                )
                continue
            raise

    if features is None:
        raise RuntimeError(
            f"Failed for {year_start}-{year_start + 1}: {last_err}"
        )

    rows: List[Dict[str, object]] = []
    for feat in features:
        prop = feat.get("properties", {})
        district = str(prop.get("ADM2_NAME", "")).strip()
        state = str(prop.get("ADM1_NAME", "")).strip()
        rows.append(
            {
                "state": state,
                "district": district,
                "district_norm": normalize_district_name(district),
                "year_start": int(year_start),
                "year_label": f"{year_start}-{year_start + 1}",
                "pred_area_ha": _prop_float(prop, "pixel_area_ha_sum"),
                "mean_ndvi_peak": _prop_float(prop, "mean_ndvi_peak_mean"),
                "mean_evi_peak": _prop_float(prop, "mean_evi_peak_mean"),
                "mean_lswi_peak": _prop_float(prop, "mean_lswi_peak_mean"),
                "mean_ndwi_peak": _prop_float(prop, "mean_ndwi_peak_mean"),
                "mean_savi_peak": _prop_float(prop, "mean_savi_peak_mean"),
                "mean_ndre_peak": _prop_float(prop, "mean_ndre_peak_mean"),
                "frac_veg": _prop_float(prop, "veg_frac_mean"),
                "vh_change_mean": _prop_float(prop, "vh_change_mean_mean"),
                "vv_change_mean": _prop_float(prop, "vv_change_mean_mean"),
                "vh_vv_peak_mean": _prop_float(prop, "vh_vv_peak_mean_mean"),
                "mean_ndvi_max": _prop_float(prop, "mean_ndvi_max_mean"),
                "mean_amplitude": _prop_float(prop, "mean_amplitude_mean"),
                "season_precip_mm": _prop_float(prop, "season_precip_mm_mean"),
                "mean_elevation_m": _prop_float(prop, "mean_elevation_m_mean"),
                "mean_slope_deg": _prop_float(prop, "mean_slope_deg_mean"),
            }
        )

    return pd.DataFrame(rows)


# ======================================================================
# Legacy Prediction (simple NDVI thresholding)
# ======================================================================


def _estimate_year_legacy(
    fc,
    year_start: int,
    ndvi_threshold: float,
    cloud_max: float,
    reduce_scale: float,
) -> pd.DataFrame:
    """Estimate wheat area using the original simple NDVI thresholding."""
    start_date = f"{year_start}-11-01"
    end_date = f"{year_start + 1}-04-30"

    s2 = (
        ee.ImageCollection(GEE_DATASETS["sentinel2_sr"])
        .filterBounds(fc.geometry())
        .filterDate(start_date, end_date)
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
    )
    img_count = int(s2.size().getInfo())
    if img_count == 0:
        print(
            f"[WARN] No Sentinel-2 images for {year_start}-{year_start + 1} "
            f"(cloud_max={cloud_max}). Skipping this year."
        )
        return pd.DataFrame(columns=PRED_COLUMNS)

    ndvi = s2.map(
        lambda img: img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    )
    wheat_mask = ndvi.max().gt(ndvi_threshold).rename("WHEAT")
    area_img = (
        wheat_mask.multiply(ee.Image.pixelArea())
        .divide(10000)
        .rename("pred_area_ha")
    )

    return _reduce_to_districts(fc, area_img, year_start, reduce_scale)


# ======================================================================
# District-level reduction (shared by both methods)
# ======================================================================


def _reduce_to_districts(
    fc,
    area_img,
    year_start: int,
    reduce_scale: float,
) -> pd.DataFrame:
    """Aggregate pixel-level area to district totals with auto-retry."""
    retry_pairs = [
        (float(reduce_scale), 4),
        (max(float(reduce_scale), 120.0), 8),
        (max(float(reduce_scale), 250.0), 16),
    ]
    retry_pairs = list(dict.fromkeys(retry_pairs))

    features = None
    last_err = None
    for scale, tile_scale in retry_pairs:
        try:
            reduced = area_img.reduceRegions(
                collection=fc,
                reducer=ee.Reducer.sum(),
                scale=scale,
                tileScale=tile_scale,
            )
            features = reduced.getInfo().get("features", [])
            if (scale, tile_scale) != retry_pairs[0]:
                print(
                    f"[INFO] Year {year_start}-{year_start + 1} succeeded "
                    f"with fallback scale={scale}, tileScale={tile_scale}."
                )
            break
        except Exception as exc:
            msg = str(exc)
            last_err = exc
            if (
                "Computation timed out" in msg
                or "memory capacity exceeded" in msg
            ):
                print(
                    f"[WARN] Timeout at scale={scale}, tileScale={tile_scale} "
                    f"for {year_start}-{year_start + 1}. Retrying …"
                )
                continue
            raise

    if features is None:
        raise RuntimeError(
            f"Failed to compute area for {year_start}-{year_start + 1} "
            f"after retries: {last_err}"
        )

    rows: List[Dict[str, object]] = []
    for feat in features:
        prop = feat.get("properties", {})
        district = str(prop.get("ADM2_NAME", "")).strip()
        state = str(prop.get("ADM1_NAME", "")).strip()
        pred = prop.get("sum")
        rows.append(
            {
                "state": state,
                "district": district,
                "district_norm": normalize_district_name(district),
                "year_start": int(year_start),
                "year_label": f"{year_start}-{year_start + 1}",
                "pred_area_ha": (
                    float(pred) if pred is not None else float("nan")
                ),
            }
        )

    return pd.DataFrame(rows)


# ======================================================================
# Public API: generate_predictions
# ======================================================================


def generate_predictions(
    states: List[str],
    start_year: int,
    end_year: int,
    gee_project: str,
    ndvi_threshold: float = 0.35,
    cloud_max: float = 60.0,
    reduce_scale: float = 60.0,
    use_legacy: bool = False,
) -> pd.DataFrame:
    """Run wheat prediction for every year in the requested range.

    Parameters
    ----------
    use_legacy : bool
        If True, use the old simple NDVI thresholding method.
        If False (default), use the advanced multi-layer pipeline.
    """
    init_ee(gee_project)
    fc = district_fc(states)
    pred_start_year = max(start_year, S2_FIRST_RABI_YEAR)

    if end_year < pred_start_year:
        raise ValueError(
            f"No Sentinel-2 prediction window available for range "
            f"{start_year}-{end_year}. Use end-year >= {S2_FIRST_RABI_YEAR}."
        )

    method = (
        "LEGACY (NDVI threshold)"
        if use_legacy
        else "ADVANCED (phenology + red-edge + SAR + rainfall + terrain)"
    )
    print(f"[INFO] Prediction method: {method}")

    all_frames = []
    if start_year < S2_FIRST_RABI_YEAR:
        print(
            f"[INFO] Predictions are satellite-limited. "
            f"Using {pred_start_year}-{end_year} for prediction "
            f"(requested {start_year}-{end_year})."
        )

    for year in range(pred_start_year, end_year + 1):
        if use_legacy:
            year_df = _estimate_year_legacy(
                fc=fc,
                year_start=year,
                ndvi_threshold=ndvi_threshold,
                cloud_max=cloud_max,
                reduce_scale=reduce_scale,
            )
        else:
            year_df = _estimate_year_advanced(
                fc=fc,
                year_start=year,
                cloud_max=cloud_max,
                reduce_scale=reduce_scale,
            )
        if not year_df.empty:
            all_frames.append(year_df)

    if not all_frames:
        raise RuntimeError(
            "Prediction dataframe is empty after filtering no-imagery years. "
            "Try a higher --cloud-max or a later year range."
        )
    pred_df = pd.concat(all_frames, ignore_index=True)
    pred_df = pred_df.sort_values(
        ["state", "district", "year_start"]
    ).reset_index(drop=True)
    return pred_df


def estimate_pred_area_with_gee(
    states: List[str],
    start_year: int,
    end_year: int,
    gee_project: str,
    ndvi_threshold: float = 0.35,
    use_legacy: bool = False,
) -> pd.DataFrame:
    """Generate district-level predictions directly from Earth Engine.

    Convenience wrapper (used by the validate CLI).
    """
    return generate_predictions(
        states=states,
        start_year=max(start_year, S2_FIRST_RABI_YEAR),
        end_year=end_year,
        gee_project=gee_project,
        ndvi_threshold=ndvi_threshold,
        cloud_max=60.0,
        reduce_scale=60.0,
        use_legacy=use_legacy,
    )

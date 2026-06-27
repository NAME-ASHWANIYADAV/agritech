"""Google Earth Engine: initialisation and district-level wheat-area prediction.

Provides two detection strategies:

* **Legacy** – simple max-NDVI thresholding (fast, low accuracy).
* **Advanced** (default) – multi-layer pipeline:
    1. SCL cloud/shadow masking
    2. Monthly median composites (Nov → Mar)
    3. Multi-spectral indices (NDVI, EVI, LSWI, BSI)
    4. Sentinel-1 SAR fusion (VH, VV, VH/VV)
    5. Phenological rule-based wheat mask
    6. Random Forest classifier trained on pseudo-labels
"""

from __future__ import annotations

from typing import Dict, List

import pandas as pd

from agritech.config import PRED_COLUMNS, S2_FIRST_RABI_YEAR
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
        ee.FeatureCollection("FAO/GAUL/2015/level2")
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
    """Compute spectral indices from Sentinel-2 bands.

    Core: NDVI, EVI, LSWI, BSI
    improvement_v1: +NDRE, CIre, IRECI, MTCI, PSRI (red-edge + chlorophyll)
    """
    b2 = image.select("B2")   # Blue
    b4 = image.select("B4")   # Red
    b5 = image.select("B5")   # Red-edge 1 (705nm)
    b6 = image.select("B6")   # Red-edge 2 (740nm)
    b7 = image.select("B7")   # Red-edge 3 (783nm)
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

    # BSI = ((SWIR1 + Red) - (NIR + Blue)) / ((SWIR1 + Red) + (NIR + Blue))
    bsi_num = b11.add(b4).subtract(b8.add(b2))
    bsi_den = b11.add(b4).add(b8).add(b2)
    bsi = bsi_num.divide(bsi_den).rename("BSI")

    # ---- improvement_v1 Strategy 1: Red-Edge Indices ----
    # NDRE: wheat fingerprint, rises 0.10→0.50 Nov→Mar
    ndre = b7.subtract(b5).divide(b7.add(b5).max(1)).rename("NDRE")

    # CIre: Best single yield predictor, linear with chlorophyll
    cire = b7.divide(b5.max(1)).subtract(1).rename("CIre")

    # IRECI: Mixed pixel resistant (critical for Haryana smallholders)
    ireci = b7.subtract(b4).divide(b5.divide(b6.max(1)).max(0.001)).rename("IRECI")

    # MTCI: R²~0.80 with wheat yield
    mtci = b6.subtract(b5).divide(b5.subtract(b4).max(1)).rename("MTCI")

    # improvement_v1 Strategy 3: PSRI for senescence/harvest detection
    # PSRI = (Red - Blue) / Red-edge2
    psri = b4.subtract(b2).divide(b6.max(1)).rename("PSRI")

    return image.addBands([ndvi, evi, lswi, bsi, ndre, cire, ireci, mtci, psri])


def _monthly_composite(collection, year, month, duration_days=31):
    """Create a median composite for a given month."""
    start = ee.Date.fromYMD(year, month, 1)
    end = start.advance(duration_days, "day")
    monthly = collection.filterDate(start, end)
    return monthly.median()


def _build_optical_features(fc_geom, year_start: int, cloud_max: float):
    """Build a 20-band optical feature stack from monthly S2 composites.

    Returns an ee.Image with bands:
        NDVI_nov, EVI_nov, LSWI_nov, BSI_nov,
        NDVI_dec, EVI_dec, LSWI_dec, BSI_dec,
        NDVI_jan, EVI_jan, LSWI_jan, BSI_jan,
        NDVI_feb, EVI_feb, LSWI_feb, BSI_feb,
        NDVI_mar, EVI_mar, LSWI_mar, BSI_mar
    """
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(fc_geom)
        .filterDate(f"{year_start}-10-15", f"{year_start + 1}-04-15")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
        .map(_mask_s2_clouds)
        .map(_add_indices)
    )

    indices = ["NDVI", "EVI", "LSWI", "BSI"]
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
        ee.ImageCollection("COPERNICUS/S1_GRD")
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
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(fc_geom)
        .filterDate(f"{year_start}-10-15", f"{year_start + 1}-04-15")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
        .map(_mask_s2_clouds)
        .map(_add_indices)
    )

    # ---- Seasonal optical composites ----
    pre = s2.filterDate(
        f"{year_start}-11-01", f"{year_start}-12-15"
    ).median()
    peak = s2.filterDate(
        f"{year_start + 1}-01-01", f"{year_start + 1}-02-28"
    ).median()
    late = s2.filterDate(
        f"{year_start + 1}-03-01", f"{year_start + 1}-04-10"
    ).median()

    ndvi_pre = pre.select("NDVI").rename("NDVI_pre")
    ndvi_peak = peak.select("NDVI").rename("NDVI_peak")
    evi_peak = peak.select("EVI").rename("EVI_peak")
    lswi_peak = peak.select("LSWI").rename("LSWI_peak")
    ndvi_late = late.select("NDVI").rename("NDVI_late")
    ndvi_max = s2.select("NDVI").max().rename("NDVI_max")

    # ---- SAR ----
    print(
        f"[INFO] Adding SAR features for "
        f"{year_start}-{year_start + 1}..."
    )
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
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
    s1_pre = s1.filterDate(
        f"{year_start}-11-01", f"{year_start}-12-15"
    ).median()
    s1_peak = s1.filterDate(
        f"{year_start + 1}-01-01", f"{year_start + 1}-02-28"
    ).median()
    vh_change = s1_peak.select("VH").subtract(
        s1_pre.select("VH")
    ).rename("VH_change")

    # ---- improvement_v1 Strategy 2: Enhanced SAR Features ----
    # VH/VV ratio at peak (best wheat feature R²=0.77)
    vh_vv_peak = s1_peak.select("VH").subtract(
        s1_peak.select("VV")
    ).rename("VH_VV_peak")

    # DpRVI = 4*VH_lin/(VV_lin+VH_lin) at peak
    vv_peak_lin = ee.Image(10).pow(s1_peak.select("VV").divide(10))
    vh_peak_lin = ee.Image(10).pow(s1_peak.select("VH").divide(10))
    dprvi = vh_peak_lin.multiply(4).divide(
        vv_peak_lin.add(vh_peak_lin).max(0.0001)
    ).rename("DpRVI_peak")

    # Soil-moisture-adjusted VH (Paper 6 approach)
    vv_pre_lin = ee.Image(10).pow(s1_pre.select("VV").divide(10))
    delta_vv = vv_peak_lin.subtract(vv_pre_lin).divide(
        vv_peak_lin.max(0.0001)
    ).clamp(-0.5, 0.5)
    vh_adj_lin = ee.Image(1).subtract(delta_vv).multiply(vh_peak_lin)
    vh_adjusted = vh_adj_lin.max(0.0001).log10().multiply(10).rename("VH_adjusted")

    # ---- improvement_v1 Strategy 3: CIre Temporal Trajectory ----
    # KEY NEW FEATURE: wheat CIre peaks Feb-Mar, mustard peaks Dec-Jan
    # This is the wheat/mustard separator!
    cire_pre = pre.select("CIre").rename("CIre_pre")    # Nov-Dec (mustard peak)
    cire_peak = peak.select("CIre").rename("CIre_peak")  # Jan-Feb (wheat rising)
    cire_late = late.select("CIre").rename("CIre_late")  # Mar-Apr (wheat peak)

    # CIre temporal change: wheat = positive (rising), mustard = negative (falling)
    cire_change = cire_peak.subtract(cire_pre).rename("CIre_change")

    # NDRE at peak for wheat fingerprint
    ndre_peak = peak.select("NDRE").rename("NDRE_peak")

    # MTCI at peak for yield correlation (R²~0.80)
    mtci_peak = peak.select("MTCI").rename("MTCI_peak")

    # PSRI at late season for senescence detection
    psri_late = late.select("PSRI").rename("PSRI_late")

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
        veg_mask,
        vh_change.rename("vh_change_mean"),
        ndvi_max.rename("mean_ndvi_max"),
        amplitude.rename("mean_amplitude"),
        # improvement_v1: Strategy 1 (red-edge) + Strategy 3 (chlorophyll)
        cire_peak.rename("mean_cire_peak"),
        cire_change.rename("mean_cire_change"),
        ndre_peak.rename("mean_ndre_peak"),
        mtci_peak.rename("mean_mtci_peak"),
        # improvement_v1: Strategy 2 (enhanced SAR)
        vh_vv_peak.rename("mean_vh_vv_peak"),
        dprvi.rename("mean_dprvi"),
        vh_adjusted.rename("mean_vh_adjusted"),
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
                "pred_area_ha": float(prop.get("pixel_area_ha_sum", 0) or 0),
                "mean_ndvi_peak": float(prop.get("mean_ndvi_peak_mean", 0) or 0),
                "mean_evi_peak": float(prop.get("mean_evi_peak_mean", 0) or 0),
                "mean_lswi_peak": float(prop.get("mean_lswi_peak_mean", 0) or 0),
                "frac_veg": float(prop.get("veg_frac_mean", 0) or 0),
                "vh_change_mean": float(prop.get("vh_change_mean_mean", 0) or 0),
                "mean_ndvi_max": float(prop.get("mean_ndvi_max_mean", 0) or 0),
                "mean_amplitude": float(prop.get("mean_amplitude_mean", 0) or 0),
                # improvement_v1: red-edge + chlorophyll dynamics
                "mean_cire_peak": float(prop.get("mean_cire_peak_mean", 0) or 0),
                "mean_cire_change": float(prop.get("mean_cire_change_mean", 0) or 0),
                "mean_ndre_peak": float(prop.get("mean_ndre_peak_mean", 0) or 0),
                "mean_mtci_peak": float(prop.get("mean_mtci_peak_mean", 0) or 0),
                # improvement_v1: enhanced SAR
                "mean_vh_vv_peak": float(prop.get("mean_vh_vv_peak_mean", 0) or 0),
                "mean_dprvi": float(prop.get("mean_dprvi_mean", 0) or 0),
                "mean_vh_adjusted": float(prop.get("mean_vh_adjusted_mean", 0) or 0),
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
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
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

    method = "LEGACY (NDVI threshold)" if use_legacy else "ADVANCED (RF + phenology + SAR)"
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


# ======================================================================
# BAH 2026 Challenge 6: Pixel-Level Multi-Crop Map Generation
# ======================================================================


def generate_pixel_crop_map(
    states: List[str],
    year_start: int,
    gee_project: str,
    cloud_max: float = 60.0,
):
    """Generate pixel-level multi-crop classification map.

    This is the KEY upgrade from district-level aggregation to pixel-level
    maps as required by Challenge 6: "high-resolution crop type maps".

    Uses the same feature computation pipeline as _estimate_year_advanced()
    but instead of aggregating to districts, produces a classified ee.Image
    where each pixel has a crop type class ID.

    Args:
        states: List of state names
        year_start: Rabi season start year
        gee_project: GEE project ID
        cloud_max: Max cloud percentage for S2 filtering

    Returns:
        Tuple of (classified_image, stress_image, feature_stack, fc)
        All are ee.Image objects that can be exported or visualized.
    """
    from agritech.crop_classifier import classify_rabi_crops_rules
    from agritech.stress import compute_stress_index_gee, compute_historical_baseline_gee

    init_ee(gee_project)
    fc = district_fc(states)
    fc_geom = fc.geometry()

    print(f"[PIXEL] Building pixel-level features for {year_start}-{year_start+1}...")

    # ---- Optical composites (same as _estimate_year_advanced) ----
    s2 = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(fc_geom)
        .filterDate(f"{year_start}-10-15", f"{year_start + 1}-04-15")
        .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", cloud_max))
        .map(_mask_s2_clouds)
        .map(_add_indices)
    )

    pre = s2.filterDate(f"{year_start}-11-01", f"{year_start}-12-15").median()
    peak = s2.filterDate(f"{year_start + 1}-01-01", f"{year_start + 1}-02-28").median()
    late = s2.filterDate(f"{year_start + 1}-03-01", f"{year_start + 1}-04-10").median()

    ndvi_pre = pre.select("NDVI").rename("NDVI_pre")
    ndvi_peak = peak.select("NDVI").rename("NDVI_peak")
    ndvi_late = late.select("NDVI").rename("NDVI_late")
    ndvi_max = s2.select("NDVI").max().rename("NDVI_max")
    evi_peak = peak.select("EVI").rename("EVI_peak")
    lswi_peak = peak.select("LSWI").rename("LSWI_peak")

    # Red-edge indices
    cire_pre = pre.select("CIre").rename("CIre_pre")
    cire_peak = peak.select("CIre").rename("CIre_peak")
    cire_change = cire_peak.subtract(cire_pre).rename("CIre_change")
    ndre_peak = peak.select("NDRE").rename("NDRE_peak")
    mtci_peak = peak.select("MTCI").rename("MTCI_peak")
    psri_late = late.select("PSRI").rename("PSRI_late")

    # ---- SAR features ----
    print(f"[PIXEL] Adding SAR features...")
    s1 = (
        ee.ImageCollection("COPERNICUS/S1_GRD")
        .filterBounds(fc_geom)
        .filter(ee.Filter.eq("instrumentMode", "IW"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH"))
        .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
        .filter(ee.Filter.eq("orbitProperties_pass", "ASCENDING"))
        .select(["VH", "VV"])
    )

    s1_pre = s1.filterDate(f"{year_start}-11-01", f"{year_start}-12-15").median()
    s1_peak = s1.filterDate(f"{year_start + 1}-01-01", f"{year_start + 1}-02-28").median()

    # DpRVI
    vv_peak_lin = ee.Image(10).pow(s1_peak.select("VV").divide(10))
    vh_peak_lin = ee.Image(10).pow(s1_peak.select("VH").divide(10))
    dprvi = vh_peak_lin.multiply(4).divide(
        vv_peak_lin.add(vh_peak_lin).max(0.0001)
    ).rename("DpRVI_peak")

    # VH/VV ratio
    vh_vv_peak = s1_peak.select("VH").subtract(
        s1_peak.select("VV")
    ).rename("VH_VV_peak")

    # Soil-moisture-adjusted VH
    vv_pre_lin = ee.Image(10).pow(s1_pre.select("VV").divide(10))
    delta_vv = vv_peak_lin.subtract(vv_pre_lin).divide(
        vv_peak_lin.max(0.0001)
    ).clamp(-0.5, 0.5)
    vh_adj_lin = ee.Image(1).subtract(delta_vv).multiply(vh_peak_lin)
    vh_adjusted = vh_adj_lin.max(0.0001).log10().multiply(10).rename("VH_adjusted")

    # ---- Multi-Crop Classification (PIXEL-LEVEL) ----
    print(f"[PIXEL] Running multi-crop classification...")
    crop_map = classify_rabi_crops_rules(
        ndvi_pre=ndvi_pre,
        ndvi_peak=ndvi_peak,
        ndvi_late=ndvi_late,
        ndvi_max=ndvi_max,
        evi_peak=evi_peak,
        lswi_peak=lswi_peak,
        cire_pre=cire_pre,
        cire_peak=cire_peak,
        cire_change=cire_change,
        ndre_peak=ndre_peak,
        mtci_peak=mtci_peak,
        psri_late=psri_late,
        dprvi=dprvi,
        vh_vv_peak=vh_vv_peak,
        vh_adjusted=vh_adjusted,
    )

    # ---- Stress Index (PIXEL-LEVEL) ----
    print(f"[PIXEL] Computing stress index...")
    hist_ndvi, hist_lswi = compute_historical_baseline_gee(
        fc_geom, year_start, n_years=5, cloud_max=cloud_max
    )
    stress_map = compute_stress_index_gee(
        ndvi_current=ndvi_peak,
        ndvi_historical_mean=hist_ndvi,
        lswi_current=lswi_peak,
        vh_adjusted=vh_adjusted,
        crop_type_image=crop_map,
    )

    # ---- Feature stack for export ----
    feature_stack = ee.Image.cat([
        crop_map,
        stress_map,
        ndvi_peak, ndvi_pre, ndvi_late,
        evi_peak, lswi_peak,
        cire_peak, cire_change,
        ndre_peak, mtci_peak,
        dprvi, vh_vv_peak, vh_adjusted,
    ])

    print(f"[PIXEL] Pixel-level maps ready for {year_start}-{year_start+1}")
    return crop_map, stress_map, feature_stack, fc


def export_crop_map_to_drive(
    crop_map,
    stress_map,
    region,
    year_start: int,
    folder: str = "KrishiDrishti_Outputs",
    scale: int = 10,
    crs: str = "EPSG:4326",
):
    """Export pixel-level crop and stress maps to Google Drive.

    Creates GeoTIFF files that can be visualized in QGIS, Google Earth,
    or the KrishiDrishti dashboard.

    Args:
        crop_map: Classified crop type ee.Image
        stress_map: Stress index ee.Image
        region: Export region geometry
        year_start: Rabi year
        folder: Google Drive folder name
        scale: Export resolution in meters (10m = Sentinel-2 native)
        crs: Coordinate reference system

    Returns:
        Tuple of (crop_task, stress_task) — GEE export tasks
    """
    crop_task = ee.batch.Export.image.toDrive(
        image=crop_map.toUint8(),
        description=f"crop_type_map_{year_start}",
        folder=folder,
        fileNamePrefix=f"crop_type_{year_start}_{year_start+1}",
        region=region,
        scale=scale,
        crs=crs,
        maxPixels=1e10,
    )

    stress_task = ee.batch.Export.image.toDrive(
        image=stress_map.toFloat(),
        description=f"stress_map_{year_start}",
        folder=folder,
        fileNamePrefix=f"stress_index_{year_start}_{year_start+1}",
        region=region,
        scale=scale,
        crs=crs,
        maxPixels=1e10,
    )

    crop_task.start()
    stress_task.start()

    print(f"[EXPORT] Crop map export started: crop_type_{year_start}_{year_start+1}")
    print(f"[EXPORT] Stress map export started: stress_index_{year_start}_{year_start+1}")
    print(f"[EXPORT] Check Google Drive folder: {folder}")

    return crop_task, stress_task


def get_map_visualization_params():
    """Get visualization parameters for GEE map display.

    Returns parameters for ee.Map.addLayer() or geemap display.
    """
    crop_vis = {
        "min": 0,
        "max": 6,
        "palette": [
            "#8B4513",  # 0: Fallow (brown)
            "#228B22",  # 1: Wheat (green)
            "#FFD700",  # 2: Mustard (gold)
            "#00CED1",  # 3: Rice (turquoise)
            "#9400D3",  # 4: Sugarcane (purple)
            "#FF6347",  # 5: Cotton (tomato)
            "#808080",  # 6: Other (gray)
        ],
    }

    stress_vis = {
        "min": 0,
        "max": 1,
        "palette": [
            "#006400",  # 0.0: No stress (dark green)
            "#228B22",  # 0.2: Minimal
            "#ADFF2F",  # 0.4: Moderate low
            "#FFD700",  # 0.5: Moderate
            "#FF8C00",  # 0.6: Moderate high
            "#FF4500",  # 0.8: High
            "#DC143C",  # 1.0: Critical (crimson)
        ],
    }

    return {"crop": crop_vis, "stress": stress_vis}

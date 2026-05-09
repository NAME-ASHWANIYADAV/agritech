# AgriTech: Punjab-Haryana Crop Monitoring with Google Earth Engine

This repository implements a reproducible Google Earth Engine pipeline for
wheat-area prediction and agriculture monitoring over Punjab and Haryana.

The current implementation uses only real public data sources:

- Sentinel-2 Surface Reflectance for optical phenology and red-edge indices.
- Sentinel-1 GRD for SAR polarization dynamics.
- CHIRPS daily rainfall for seasonal precipitation context.
- SRTM elevation for terrain context.
- DES APY reports for district-level wheat area ground truth.
- Public district boundary data for map visualization.

No synthetic labels or random crop classes are generated.

## What the Pipeline Does

1. Loads Punjab and Haryana district boundaries from GEE.
2. Builds Rabi-season satellite composites.
3. Computes optical, red-edge, moisture, SAR, rainfall, and terrain features.
4. Produces district-year wheat-area estimates.
5. Downloads official DES APY wheat-area records.
6. Validates predictions using a spatial district holdout regression protocol.
7. Writes CSV reports and interactive HTML maps.

## Repository Structure

```text
agritech/
  cli/
    pipeline.py      End-to-end GEE prediction + DES validation runner
    validate.py      Standalone validation runner
  config.py          Dataset IDs, season windows, lookup tables
  gee.py             Earth Engine preprocessing and feature extraction
  groundtruth.py     DES APY PDF download and parsing
  maps.py            Plotly district choropleth maps
  merge.py           Prediction/ground-truth join and ridge calibration
  metrics.py         Regression metrics
  normalize.py       District-name normalization
legacy/
  argitechini_legacy_colab.py
MODEL_ANALYSIS.md
```

## Datasets

| Purpose | Dataset |
| --- | --- |
| District boundaries | `FAO/GAUL/2015/level2` |
| Optical satellite features | `COPERNICUS/S2_SR_HARMONIZED` |
| SAR polarization features | `COPERNICUS/S1_GRD` |
| Rainfall context | `UCSB-CHG/CHIRPS/DAILY` |
| Elevation/slope context | `USGS/SRTMGL1_003` |
| Official validation labels | DES APY reports |

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
earthengine authenticate
```

Use a Google Earth Engine Cloud project that has Earth Engine enabled.

## Run

```powershell
python -m agritech.cli.pipeline `
  --states Punjab Haryana `
  --start-year 2015 `
  --end-year 2022 `
  --map-year 2022 `
  --gee-project YOUR_GEE_PROJECT_ID `
  --cloud-max 60 `
  --reduce-scale 120 `
  --output-dir outputs
```

For a faster baseline:

```powershell
python -m agritech.cli.pipeline `
  --states Punjab Haryana `
  --start-year 2020 `
  --end-year 2022 `
  --gee-project YOUR_GEE_PROJECT_ID `
  --use-legacy `
  --output-dir outputs
```

## Outputs

The pipeline writes files under `outputs/`:

- `model_predictions_from_argitechini.csv`
- `des_wheat_ground_truth.csv`
- `district_validation_joined.csv`
- `model_predictions_calibrated.csv`
- `district_validation_calibrated.csv`
- `spatial_holdout_validation.csv`
- `argitechini_validation_summary.json`
- `prediction_map_combined_<year>.html`
- `prediction_map_punjab_<year>.html`
- `prediction_map_haryana_<year>.html`
- `ground_truth_wheat_area_map_<year>.html`
- `validation_error_map_<year>.html`

Open maps with:

```powershell
start .\outputs\prediction_map_combined_2022.html
start .\outputs\validation_error_map_2022.html
```

## Model Design

The production pipeline is district-level regression, not pixel-level crop
classification. This is because the repository and provided papers do not
include real Punjab-Haryana pixel labels or field polygons for wheat/non-wheat
classification.

Feature groups:

- Optical phenology: NDVI, EVI, LSWI/NDWI, SAVI, amplitude, senescence.
- Red-edge signal: NDRE.
- SAR polarization: VH change, VV change, VH-VV peak contrast.
- Climate/terrain context: CHIRPS Rabi rainfall, SRTM elevation and slope.
- Rule-assisted area prior: phenological wheat mask multiplied by fractional vegetation cover.

The calibration model is ridge regression trained against official DES APY
district wheat area. Validation metrics are computed on held-out districts.

## Evaluation

Regression metrics reported in `argitechini_validation_summary.json`:

- MAE
- RMSE
- MAPE
- Bias
- R2
- Pearson correlation

Classification metrics are reported as unavailable unless real pixel-level
labels are supplied. The code does not fabricate confusion matrices or crop
classification accuracy.

## Verified Result Snapshot

A real GEE run for Punjab and Haryana over 2020-2022 is documented in
`RESULTS_2020_2022.md`.

Spatial district holdout metrics from that run:

- MAE: 28,344.00 ha
- RMSE: 42,742.62 ha
- MAPE: 31.66%
- R2: 0.6943
- Pearson correlation: 0.8598

These metrics are not hardcoded into the pipeline. They are recorded from the
run command shown in the results report.

## Limitations

- Sentinel-2 based prediction begins from the Sentinel-2 era; earlier years
  require Landsat-era feature engineering.
- DES APY is district-level area ground truth, not pixel-level crop labels.
- District boundary versions can differ from DES district names, so a small
  number of historical districts may remain unmatched.
- Reported accuracy should be trusted only after running the pipeline for the
  selected years and inspecting the generated summary JSON.

## Future Work

- Add Landsat 8/9 or Landsat archive features for pre-2015 analysis.
- Add field-survey polygon ingestion for supervised pixel classification.
- Add optional GEE export tasks for GeoTIFF probability/area maps.
- Compare ridge calibration with other real-label district regression models.

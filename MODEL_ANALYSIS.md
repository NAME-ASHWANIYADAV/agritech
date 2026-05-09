# Model Analysis

This document summarizes the provided research papers and explains how their
transferable techniques were implemented for Punjab-Haryana wheat monitoring.

## Papers Reviewed

### 1. Machine learning models fed with optimized spectral indices to advance crop nitrogen monitoring

Source file: `D:/agritech/papers/1 (1).pdf`

The paper compares PLSR, Random Forest, SVR, and ANN for plant nitrogen
concentration prediction across wheat, maize, rice, and potato. It reports
that optimized spectral indices (OSI) were the strongest input representation,
and OSI-based Random Forest performed consistently well. The paper lists
vegetation and chlorophyll/red-edge indices including NDVI, NDRE, GNDVI,
MCARI/OSAVI, CCCI, and related optimized spectral forms.

Reported paper results include validation R2 values in the range 0.51 to 0.85
and RMSE values in the range 0.15% to 0.34% for OSI-based RF models, depending
on crop and validation setup. For wheat specifically, the extracted table shows
RF validation performance for OSI input with R2 = 0.82, RE = 9.91%, and
RMSE = 0.34%.

Transferable techniques:

- Use optimized spectral/index features rather than raw bands alone.
- Include red-edge information where Sentinel-2 supports it.
- Prefer robust, explainable tree or regularized models over unnecessary model
  complexity when label volume is limited.

Limitations for this project:

- The target variable is plant nitrogen concentration, not wheat area.
- The paper uses field trials and hyperspectral/simulated spectra, not DES
  district area labels for Punjab-Haryana.

### 2. A new method for pixel classification for rice variety identification using spectral and time series data from Sentinel-2 satellite imagery

Source file: `D:/agritech/papers/3.pdf`

The paper uses Sentinel-2 spectral and time-series data for rice variety
classification in Punjab, Pakistan. It uses 16 time instances across the season
and 15 spectral features per pixel, including 12 Sentinel-2 bands and three
radiometric indices. The paper identifies NDVI, NDWI, and NDMI as the three
indices used. It also uses linear spectral unmixing to estimate water, soil,
and vegetation content for pixel labeling.

Reported paper results include 98.6% overall accuracy, 98.6% F1-score, and a
kappa score of 0.946 for the rice variety classification task.

Transferable techniques:

- Use multi-temporal Sentinel-2 features rather than a single image.
- Include water/moisture indices for crop-stage discrimination.
- Treat pixel-level classification accuracy as valid only when pixel labels or
  field survey polygons exist.

Limitations for this project:

- The paper studies rice varieties, not wheat.
- The high classification accuracy depends on labeled rice fields and spectral
  unmixing labels that are not available in this repository for
  Punjab-Haryana wheat.

### 3. Semi-empirical SAR vegetation index for crop discrimination based on biomass in semi-arid region

Source file: `D:/agritech/papers/5_polarization.pdf`

The paper proposes an Integrated SAR Vegetation Index (ISVI) based on
relationships between DPSVI and DpRVI, using a deviation factor of 0.5 for
Kharif and Rabi harvest-stage assessment. It evaluates SAR-derived biomass
against Sentinel-2 NDVI and reports Rabi ISVI R2 = 0.87. It also reports Rabi
crop classification capability of 84%, with kappa values of 0.72 and 0.80 for
Kharif and Rabi seasons respectively.

Transferable techniques:

- Include Sentinel-1 SAR polarization features because they are less affected
  by cloud cover than optical imagery.
- Use VH, VV, and polarization contrast/dynamics as biomass and crop-structure
  proxies.
- Combine SAR and optical features for monitoring rather than relying on NDVI
  alone.

Limitations for this project:

- The study is in Perambalur district, Tamil Nadu, not Punjab-Haryana.
- The ISVI formulation depends on biomass/crop samples not provided here.
- The reported classification accuracy cannot be transferred to wheat mapping
  without local labels.

## Method Comparison

| Method family | Evidence from papers | Applicability here |
| --- | --- | --- |
| Sentinel-2 time-series CNN | Strong in rice paper with field labels | Not implemented because Punjab-Haryana pixel labels are missing |
| OSI / red-edge ML | Strong for nitrogen monitoring | Implemented as Sentinel-2 NDRE and multi-index features |
| SAR polarization index | Strong biomass/crop discrimination signal | Implemented as Sentinel-1 VH/VV dynamics and contrast |
| Random Forest pixel classifier | Suitable when labels exist | Not used for accuracy claims because no real pixel labels are available |
| District regression against DES | Supported by available real labels | Implemented as ridge calibration with spatial holdout |

## Final Model Selected

The final implementation is a district-level ridge regression calibration over
real GEE features. This choice is conservative and deployable because DES APY
provides real district-level wheat area labels, while no real pixel-level
wheat labels are available.

The pipeline first computes a rule-assisted wheat area prior from phenology,
then adds satellite and environmental features. Ridge regression is used to
calibrate district predictions against DES APY labels. Metrics are calculated
on spatially held-out districts.

## GEE Datasets Used

- `FAO/GAUL/2015/level2`
- `COPERNICUS/S2_SR_HARMONIZED`
- `COPERNICUS/S1_GRD`
- `UCSB-CHG/CHIRPS/DAILY`
- `USGS/SRTMGL1_003`

## Feature Engineering

Optical features:

- NDVI
- EVI
- LSWI / NDWI
- SAVI
- NDRE
- NDVI amplitude
- Peak NDVI
- Senescence proxy

SAR features:

- VH change from sowing to peak season
- VV change from sowing to peak season
- VH-VV peak contrast

Context features:

- Rabi-season CHIRPS rainfall total
- SRTM mean elevation
- SRTM mean slope

## Validation Design

Real labels:

- DES APY district-level wheat area in hectares.

Validation protocol:

- Join predictions and ground truth by state, normalized district name, and
  year.
- Split by district for spatial holdout validation.
- Train ridge regression on training districts.
- Report metrics only on held-out districts.

Metrics:

- MAE
- RMSE
- MAPE
- Bias
- R2
- Pearson correlation

Classification metrics:

- Not reported by default because real pixel-level wheat/non-wheat labels are
  not available.

## Actual Accuracy Results

No accuracy values are hardcoded in the pipeline. A verified GEE run for
Punjab-Haryana, 2020-2022, is documented in `RESULTS_2020_2022.md`.

Spatial holdout metrics from that run:

- MAE: 28,344.00 ha
- RMSE: 42,742.62 ha
- MAPE: 31.66%
- R2: 0.6943
- Pearson correlation: 0.8598

Run the pipeline again and read `outputs/argitechini_validation_summary.json`
to obtain metrics for any other selected year range, cloud threshold, or
reduction scale.

## Outputs

Expected outputs after a successful run:

- Punjab prediction map
- Haryana prediction map
- Combined Punjab-Haryana prediction map
- Ground-truth map
- Validation error map
- Prediction CSV
- Ground-truth CSV
- Spatial holdout validation CSV
- Summary JSON with actual metrics

## Known Missing Information

- Real Punjab-Haryana pixel-level wheat labels or field polygons.
- Local biomass measurements needed to directly reproduce the SAR ISVI paper.
- Local nitrogen concentration measurements needed to directly reproduce the
  nitrogen-monitoring paper.
- Landsat-era implementation for pre-2015 model predictions.

## Future Improvements

- Add field-polygon ingestion and supervised Random Forest classification when
  labels become available.
- Add Landsat archive features for pre-2015 monitoring.
- Add optional GeoTIFF export tasks for map rasters.
- Compare ridge with additional real-label regression models after sufficient
  labelled district-year records are generated.

"""KrishiDrishti: AI-Powered Multi-Sensor Crop Intelligence System.

BAH 2026 Challenge 6 — Automated Crop Type, Moisture Stress Detection,
and Irrigation Advisory using Optical & Microwave Satellite Data.

Modules:
    gee             — Google Earth Engine pipeline (Sentinel-1 + Sentinel-2)
    crop_classifier — Pixel-level multi-crop classification
    stress          — Composite moisture stress index
    advisory        — Growth-stage-aware irrigation advisory (Hindi + English)
    kharif          — Kharif season SAR-based crop detection
    dashboard       — Streamlit interactive dashboard
    merge           — Regression calibration (Ridge / Gradient Boosting)
    metrics         — Validation metrics (MAE, MAPE, R², Pearson)
    maps            — Interactive HTML map generation
    groundtruth     — DES ground truth data parsing
    config          — Centralised configuration
    normalize       — District name fuzzy matching
"""

__version__ = "2.0.0"
__project__ = "KrishiDrishti"
__hackathon__ = "Bharatiya Antariksh Hackathon 2026 — Challenge 6"

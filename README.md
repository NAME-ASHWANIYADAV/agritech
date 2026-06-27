# 🌾 KrishiDrishti — AI-Powered Crop Intelligence System

> **Bharatiya Antariksh Hackathon 2026 — Challenge 6**
> Automated Crop Type, Moisture Stress Detection, and Irrigation Advisory
> using Optical & Microwave Satellite Data

[![Paper](https://img.shields.io/badge/IJCACI_2026-Scopus_Indexed-blue)](https://theioes.org/conference/ijcaci2026)
[![GEE](https://img.shields.io/badge/Google_Earth_Engine-Cloud_Pipeline-green)](https://earthengine.google.com)
[![Python](https://img.shields.io/badge/Python-3.9+-yellow)](https://python.org)

---

## 🚀 What is KrishiDrishti?

KrishiDrishti is a **multi-sensor satellite intelligence system** that fuses Sentinel-1 C-band SAR with Sentinel-2 red-edge optical data for:

1. **🗺️ Pixel-Level Crop Type Classification** — Wheat, Mustard, Rice, Sugarcane, Fallow
2. **🌡️ Moisture Stress Detection** — Composite index from NDVI anomaly + LSWI deficit + SAR soil moisture
3. **💧 Irrigation Advisory** — Growth-stage-aware recommendations in Hindi & English
4. **📈 Temporal Phenology Analysis** — CIre/NDVI/SAR temporal profiles across 3 seasonal windows

Built on our **Scopus-indexed published research** (IJCACI 2026, Paper ID 975):
> *"Beyond NDVI: Multi-Sensor Feature Fusion Using Sentinel-1 SAR and Sentinel-2 Red-Edge Indices for District-Level Wheat Area Estimation in North India"*

---

## 📊 Key Results

| Metric | Value |
|--------|-------|
| **MAPE (Gradient Boosting, LOYO CV)** | **29.65%** |
| **Districts Validated** | 98 (Punjab + Uttar Pradesh) |
| **Crop Years** | 6 (2017-2022) |
| **Multi-Sensor Features** | 15 (11 optical + 4 SAR) |
| **Ablation Configurations Tested** | 8 (across 8 experiment branches) |

---

## 📂 Architecture

```
KrishiDrishti/
├── agritech/
│   ├── __init__.py          # Package metadata (v2.0.0)
│   ├── config.py            # Crop classes, stress thresholds, ISRO alignment
│   ├── gee.py               # CORE: GEE pipeline + pixel-level map generation
│   ├── crop_classifier.py   # NEW: Multi-crop classification (rules + 1D-CNN)
│   ├── stress.py            # NEW: Composite moisture stress index
│   ├── advisory.py          # NEW: Irrigation advisory (Hindi + English)
│   ├── kharif.py            # NEW: Kharif SAR-based rice detection
│   ├── dashboard.py         # NEW: Streamlit interactive dashboard
│   ├── merge.py             # Ridge/GB regression calibration
│   ├── metrics.py           # MAE, MAPE, R², Pearson, RMSE
│   ├── maps.py              # Interactive HTML map generation
│   ├── groundtruth.py       # DES ground truth parsing
│   ├── normalize.py         # District name fuzzy matching
│   └── cli/
│       ├── pipeline.py      # CLI entry point
│       └── validate.py      # Validation script
├── outputs/                 # Cached GEE exports & validation CSVs
├── past_papers/             # Reference papers for experiment branches
├── requirements.txt
└── README.md
```

---

## 🧠 Technical Innovation

### 1. CIre Temporal Trajectory (Our Paper's Key Contribution)
- **Wheat**: Positive ΔCIre (chlorophyll RISING from Nov → Feb)
- **Mustard**: Negative ΔCIre (chlorophyll FALLING after Jan flowering)
- This phenological separation is **unique to our work** and validated across 486 district-year observations.

### 2. SAR Polarimetric Features
- **DpRVI** (Dual-Pol Radar Vegetation Index) — R² = 0.87 with crop biophysical params
- **VH/VV Cross-Polarization Ratio** — R² = 0.77 with wheat LAI
- **Soil-Moisture-Adjusted VH** (Vreugdenhil method) — removes VV-derived moisture

### 3. Multi-Season Coverage
- **Rabi (Winter)**: Optical + SAR fusion (Sentinel-1 + Sentinel-2)
- **Kharif (Monsoon)**: SAR-only pipeline (clouds block optical during monsoon)
- Rice paddy detected using distinctive VH temporal signature

### 4. Composite Stress Index
```
Stress = 0.4 × NDVI_anomaly + 0.3 × LSWI_deficit + 0.3 × SAR_SM_deficit
```
Three independent moisture indicators combined for robust stress detection.

---

## 💻 How to Run

### Prerequisites
```bash
pip install -r requirements.txt
earthengine authenticate
```

### Run the Pipeline
```bash
# District-level wheat area estimation (existing pipeline)
python -m agritech.cli.pipeline --states Punjab "Uttar Pradesh" \
    --start-year 2020 --end-year 2022 --gee-project YOUR_PROJECT_ID

# Launch the KrishiDrishti Dashboard
streamlit run agritech/dashboard.py
```

### Generate Pixel-Level Crop Maps
```python
from agritech.gee import generate_pixel_crop_map, export_crop_map_to_drive

crop_map, stress_map, features, fc = generate_pixel_crop_map(
    states=["Punjab"],
    year_start=2022,
    gee_project="YOUR_PROJECT_ID",
)

# Export to Google Drive as GeoTIFF
export_crop_map_to_drive(crop_map, stress_map, fc.geometry(), year_start=2022)
```

---

## 🏛️ ISRO Program Alignment

| ISRO Program | Our Alignment |
|---|---|
| **FASAL** | Multi-crop production forecasting at district level |
| **NADAMS** | Drought/stress detection validated against NADAMS reports |
| **CHAMAN** | Extensible to horticultural crop mapping |
| **MNCFC** | End-user for district-level crop statistics |
| **PMFBY** | Crop insurance assessment via stress maps |

**Sensor Portability:**
- Sentinel-2 → Resourcesat-2A LISS-III (23.5m optical)
- Sentinel-1 → EOS-04/RISAT-1A (C-band SAR)

---

## 🔬 Experiment Branches

| Branch | Innovation | MAPE |
|--------|-----------|------|
| `experiment/paper1-red-edge-osi` | NDRE, CIre, IRECI | — |
| `experiment/paper2-chlorophyll-mtci` | MTCI (R²~0.80 with chlorophyll) | 31.3% |
| `experiment/paper3-spectral-unmixing` | Sub-pixel FVC | — |
| `experiment/paper5-sar-dprvi` | DpRVI (R²=0.87) | 31.6% |
| `experiment/paper6-adjusted-vh` | Soil-moisture-adjusted VH | 31.3% |
| `experiment/paper7-vh-vv-ratio` | VH/VV cross-polarization | 31.7% |
| `experiment/paper8-climate-fusion` | ERA5 GDD + DTR | 32.8% ❌ |
| **`experiment/improvement-v1-combined`** | **All combined (11 features)** | **30.4% 🏆** |
| **`hackathon/bah-2026-challenge6`** | **Full Challenge 6 system** | **Current** |

---

## 👥 Team — DTU Agritech Research Group

| Name | Department | Role |
|------|-----------|------|
| Ashwani Yadav | Mechanical Engineering, DTU | Lead Developer |
| Vedant Gupta | Information Technology, DTU | ML Pipeline |
| Saksham Jain | Information Technology, DTU | GEE & Data |
| Vaibhav Gupta | Computer Science, DTU | Dashboard & UI |
| Khushbu Gupta (PhD) | Information Technology, DTU | Research Guide |

---

## 📄 Citation

```bibtex
@inproceedings{yadav2026beyond,
  title={Beyond NDVI: Multi-Sensor Feature Fusion Using Sentinel-1 SAR and
         Sentinel-2 Red-Edge Indices for District-Level Wheat Area Estimation
         in North India},
  author={Yadav, Ashwani and Gupta, Vedant and Jain, Saksham and
          Gupta, Vaibhav and Gupta, Khushbu},
  booktitle={10th International Joint Conference on Advances in
             Computational Intelligence (IJCACI 2026)},
  series={Lecture Notes in Networks and Systems},
  publisher={Springer},
  year={2026}
}
```

---

*Built with ❤️ for Bharatiya Antariksh Hackathon 2026 🇮🇳*

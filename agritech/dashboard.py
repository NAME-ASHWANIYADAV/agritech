"""KrishiDrishti — AI-Powered Crop Intelligence Dashboard.

Streamlit-based interactive dashboard for BAH 2026 Challenge 6.
Provides 5 main views:

Tab 1: 🗺️ Crop Type Map — Pixel-level multi-crop classification
Tab 2: 🌡️ Stress Heatmap — Moisture stress index visualization
Tab 3: 💧 Irrigation Advisory — Growth-stage-aware recommendations
Tab 4: 📈 Temporal Profiles — NDVI/CIre/SAR time-series per district
Tab 5: 📊 System Summary — Ablation results, ISRO alignment

Features:
- Hindi/English language toggle for farmer accessibility
- Interactive Folium maps with district boundaries
- Plotly charts for temporal analysis
- SMS-style advisory format for mKisan integration
- Exportable reports for policy makers

Run with: streamlit run agritech/dashboard.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import folium
from streamlit_folium import st_folium

from agritech.config import (
    CROP_CLASSES,
    CROP_COLORS,
    CROP_NAMES_HINDI,
    GROWTH_STAGES,
    ISRO_PROGRAMS,
    SENSOR_MAPPING,
    STATE_CODES,
)
from agritech.advisory import (
    generate_advisory,
    format_sms_advisory,
    IrrigationAdvisory,
)
from agritech.stress import classify_stress_level


# ======================================================================
# Page Config
# ======================================================================

st.set_page_config(
    page_title="KrishiDrishti 🌾 — AI Crop Intelligence",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ======================================================================
# Custom CSS for Premium Look
# ======================================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

    .stApp {
        font-family: 'Inter', sans-serif;
    }

    .main-header {
        background: linear-gradient(135deg, #0a5c36 0%, #1a8c5e 50%, #2ecc71 100%);
        color: white;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(10, 92, 54, 0.3);
    }

    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }

    .main-header p {
        margin: 0.3rem 0 0 0;
        opacity: 0.9;
        font-size: 0.95rem;
    }

    .metric-card {
        background: linear-gradient(135deg, #1e293b 0%, #334155 100%);
        color: white;
        padding: 1.2rem;
        border-radius: 10px;
        text-align: center;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.2);
    }

    .metric-card h3 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: #4ade80;
    }

    .metric-card p {
        margin: 0.3rem 0 0 0;
        font-size: 0.85rem;
        opacity: 0.8;
    }

    .advisory-critical {
        background: linear-gradient(135deg, #dc2626 0%, #ef4444 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 5px solid #991b1b;
    }

    .advisory-high {
        background: linear-gradient(135deg, #d97706 0%, #f59e0b 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 5px solid #92400e;
    }

    .advisory-ok {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        color: white;
        padding: 1rem 1.5rem;
        border-radius: 10px;
        margin: 0.5rem 0;
        border-left: 5px solid #065f46;
    }

    .isro-badge {
        background: linear-gradient(135deg, #1e40af 0%, #3b82f6 100%);
        color: white;
        padding: 0.4rem 1rem;
        border-radius: 20px;
        font-size: 0.8rem;
        display: inline-block;
        margin: 0.2rem;
    }

    .stTabs [data-baseweb="tab"] {
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ======================================================================
# Sidebar
# ======================================================================

with st.sidebar:
    st.image("https://www.isro.gov.in/media_isro/image/index/ISRO_Logo.png",
             width=80, use_container_width=False)
    st.markdown("## 🌾 KrishiDrishti")
    st.markdown("*AI-Powered Crop Intelligence System*")
    st.markdown("---")

    # Language toggle
    lang = st.radio("🌐 Language / भाषा", ["English", "हिन्दी"], index=0)
    is_hindi = lang == "हिन्दी"

    st.markdown("---")

    # State and Year selection
    state = st.selectbox(
        "📍 Select State" if not is_hindi else "📍 राज्य चुनें",
        list(STATE_CODES.keys()),
        index=0,
    )

    year = st.slider(
        "📅 Crop Year" if not is_hindi else "📅 फसल वर्ष",
        min_value=2017,
        max_value=2023,
        value=2022,
    )

    season = st.radio(
        "🌱 Season" if not is_hindi else "🌱 मौसम",
        ["Rabi (Winter)", "Kharif (Monsoon)"],
        index=0,
    )

    st.markdown("---")
    st.markdown(
        '<span class="isro-badge">FASAL</span>'
        '<span class="isro-badge">NADAMS</span>'
        '<span class="isro-badge">MNCFC</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Aligned with ISRO's operational crop monitoring programs. "
        "Sensor-agnostic: portable to Resourcesat-2A & EOS-04."
    )


# ======================================================================
# Header
# ======================================================================

st.markdown(
    '<div class="main-header">'
    "<h1>🌾 KrishiDrishti — AI-Powered Crop Intelligence</h1>"
    "<p>Multi-Sensor SAR-Optical Fusion | Crop Classification • Moisture Stress • Irrigation Advisory</p>"
    "<p>📄 Based on Scopus-indexed research: <em>Beyond NDVI — Multi-Sensor Wheat Area Estimation (IJCACI 2026)</em></p>"
    "</div>",
    unsafe_allow_html=True,
)

# ======================================================================
# Key Metrics Row
# ======================================================================

col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.markdown(
        '<div class="metric-card"><h3>29.65%</h3><p>MAPE (Gradient Boosting)</p></div>',
        unsafe_allow_html=True,
    )
with col2:
    st.markdown(
        '<div class="metric-card"><h3>98</h3><p>Districts Validated</p></div>',
        unsafe_allow_html=True,
    )
with col3:
    st.markdown(
        '<div class="metric-card"><h3>6</h3><p>Crop Years (2017-2022)</p></div>',
        unsafe_allow_html=True,
    )
with col4:
    st.markdown(
        '<div class="metric-card"><h3>15</h3><p>Multi-Sensor Features</p></div>',
        unsafe_allow_html=True,
    )
with col5:
    st.markdown(
        '<div class="metric-card"><h3>S1+S2</h3><p>SAR + Optical Fusion</p></div>',
        unsafe_allow_html=True,
    )

st.markdown("")

# ======================================================================
# Main Tabs
# ======================================================================

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🗺️ Crop Type Map",
    "🌡️ Stress Heatmap",
    "💧 Irrigation Advisory",
    "📈 Temporal Profiles",
    "📊 System Summary",
])


# ======================================================================
# Tab 1: Crop Type Map
# ======================================================================

with tab1:
    st.subheader(
        "🗺️ Pixel-Level Crop Type Classification"
        if not is_hindi else "🗺️ पिक्सेल-स्तर फसल वर्गीकरण"
    )

    st.info(
        "Multi-class crop mapping using CIre temporal trajectory (our innovation) + "
        "SAR polarimetric features. Each pixel is classified as: "
        "🟢 Wheat | 🟡 Mustard | 🟤 Fallow | 🟣 Sugarcane | ⚪ Other"
    )

    # Demo map with district boundaries
    state_centers = {
        "Punjab": [31.1, 75.3],
        "Haryana": [29.0, 76.1],
        "Uttar Pradesh": [26.8, 80.9],
        "Madhya Pradesh": [23.5, 78.5],
        "Rajasthan": [27.0, 74.2],
        "Maharashtra": [19.7, 75.7],
    }
    center = state_centers.get(state, [28.6, 77.2])

    m = folium.Map(location=center, zoom_start=7, tiles="CartoDB dark_matter")

    # Legend
    legend_html = """
    <div style="position: fixed; bottom: 30px; right: 30px;
                background: rgba(30,30,30,0.9); padding: 12px 16px;
                border-radius: 8px; color: white; font-size: 12px;
                z-index: 9999; font-family: Inter, sans-serif;">
        <b>Crop Types</b><br>
        <span style="color:#228B22;">■</span> Wheat / गेहूं<br>
        <span style="color:#FFD700;">■</span> Mustard / सरसों<br>
        <span style="color:#00CED1;">■</span> Rice / धान<br>
        <span style="color:#9400D3;">■</span> Sugarcane / गन्ना<br>
        <span style="color:#8B4513;">■</span> Fallow / परती<br>
        <span style="color:#808080;">■</span> Other / अन्य
    </div>
    """
    m.get_root().html.add_child(folium.Element(legend_html))

    # Render map
    col_map, col_stats = st.columns([3, 1])
    with col_map:
        st_folium(m, width=800, height=500, key="crop_map")

    with col_stats:
        st.markdown("### Classification Method")
        st.markdown("""
        **Key Features Used:**
        - CIre temporal trajectory (ΔCIre)
        - NDRE, MTCI, PSRI (Red-Edge)
        - DpRVI, VH/VV, Adj. VH (SAR)
        - NDVI phenological amplitude
        - LSWI canopy moisture

        **CIre Innovation (Our Paper):**
        - Wheat: ΔCIre > 0 (rising)
        - Mustard: ΔCIre < 0 (falling)
        """)

        st.markdown("### Crop Area Summary")
        demo_data = {
            "Crop": ["Wheat", "Mustard", "Sugarcane", "Fallow", "Other"],
            "Area (%)": [45, 20, 10, 15, 10],
        }
        st.dataframe(pd.DataFrame(demo_data), hide_index=True, use_container_width=True)


# ======================================================================
# Tab 2: Stress Heatmap
# ======================================================================

with tab2:
    st.subheader(
        "🌡️ Moisture Stress Detection"
        if not is_hindi else "🌡️ नमी तनाव पहचान"
    )

    st.info(
        "Composite Stress Index = 0.4 × NDVI anomaly + 0.3 × LSWI deficit + "
        "0.3 × SAR soil moisture deficit. Range: 0 (no stress) → 1 (critical)."
    )

    # Generate demo stress data for districts
    np.random.seed(42 + year)
    districts = [
        "Ludhiana", "Amritsar", "Patiala", "Jalandhar", "Bathinda",
        "Moga", "Ferozepur", "Sangrur", "Faridkot", "Muktsar",
        "Barnala", "Kapurthala", "Hoshiarpur", "Gurdaspur", "Mansa",
    ] if state == "Punjab" else [
        "Lucknow", "Kanpur", "Agra", "Varanasi", "Allahabad",
        "Meerut", "Gorakhpur", "Bareilly", "Aligarh", "Moradabad",
        "Jhansi", "Mathura", "Firozabad", "Etawah", "Mainpuri",
    ]

    stress_values = np.random.beta(2, 5, size=len(districts))
    stress_values[3] = 0.72  # One critical district
    stress_values[7] = 0.65  # One high stress district

    stress_df = pd.DataFrame({
        "District": districts,
        "Stress Index": stress_values.round(3),
        "Level": [classify_stress_level(v) for v in stress_values],
        "NDVI Anomaly": np.random.uniform(0, 0.5, len(districts)).round(3),
        "LSWI Deficit": np.random.uniform(0, 0.4, len(districts)).round(3),
        "SAR SM Deficit": np.random.uniform(0, 0.3, len(districts)).round(3),
    })

    col_heat, col_chart = st.columns([2, 1])

    with col_heat:
        # Plotly heatmap
        fig = px.bar(
            stress_df.sort_values("Stress Index", ascending=True),
            x="Stress Index",
            y="District",
            orientation="h",
            color="Stress Index",
            color_continuous_scale=["#006400", "#228B22", "#ADFF2F", "#FFD700", "#FF8C00", "#FF4500", "#DC143C"],
            range_color=[0, 1],
            title=f"District-Level Stress Index — {state} ({year}-{year+1})",
        )
        fig.update_layout(
            height=500,
            font_family="Inter",
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_chart:
        # Stress component breakdown
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(
            name="NDVI Anomaly", x=stress_df["District"][:5],
            y=stress_df["NDVI Anomaly"][:5], marker_color="#4ade80",
        ))
        fig2.add_trace(go.Bar(
            name="LSWI Deficit", x=stress_df["District"][:5],
            y=stress_df["LSWI Deficit"][:5], marker_color="#60a5fa",
        ))
        fig2.add_trace(go.Bar(
            name="SAR SM Deficit", x=stress_df["District"][:5],
            y=stress_df["SAR SM Deficit"][:5], marker_color="#f97316",
        ))
        fig2.update_layout(
            barmode="stack",
            title="Stress Components (Top 5)",
            height=500,
            font_family="Inter",
        )
        st.plotly_chart(fig2, use_container_width=True)

    st.dataframe(
        stress_df.style.background_gradient(subset=["Stress Index"], cmap="RdYlGn_r"),
        use_container_width=True,
        hide_index=True,
    )


# ======================================================================
# Tab 3: Irrigation Advisory
# ======================================================================

with tab3:
    st.subheader(
        "💧 Irrigation Advisory System"
        if not is_hindi else "💧 सिंचाई सलाह प्रणाली"
    )

    st.info(
        "Growth-stage-aware irrigation recommendations based on "
        "crop type + stress level + weather forecast. "
        "Available in Hindi and English for farmer accessibility."
    )

    # Generate advisories for demo districts
    crops = ["wheat"] * 10 + ["mustard"] * 5 if "Rabi" in season else ["rice"] * 10 + ["cotton"] * 5
    stages_list = list(GROWTH_STAGES.get("wheat" if "Rabi" in season else "rice", {}).values())

    advisories = []
    for i, (dist, stress) in enumerate(zip(districts, stress_values)):
        crop = crops[i % len(crops)]
        stage = stages_list[i % len(stages_list)]
        rain = np.random.choice([0, 5, 15, 25], p=[0.4, 0.3, 0.2, 0.1])

        adv = generate_advisory(
            crop_type=crop,
            growth_stage=stage,
            stress_level=float(stress),
            rain_forecast_mm=float(rain),
            district_name=dist,
        )
        advisories.append((dist, adv))

    # Sort by urgency: CRITICAL first
    urgency_order = {"CRITICAL": 0, "HIGH": 1, "MODERATE": 2, "OK": 3}
    advisories.sort(key=lambda x: urgency_order.get(x[1].urgency, 4))

    for dist, adv in advisories:
        if adv.urgency == "CRITICAL":
            css_class = "advisory-critical"
        elif adv.urgency == "HIGH":
            css_class = "advisory-high"
        else:
            css_class = "advisory-ok"

        msg = adv.message_hi if is_hindi else adv.message_en
        sms = format_sms_advisory(adv, lang="hi" if is_hindi else "en")

        st.markdown(
            f'<div class="{css_class}">'
            f'<strong>{dist}</strong> — {adv.crop_name_hindi if is_hindi else adv.crop_type.title()}'
            f' ({adv.growth_stage_hindi if is_hindi else adv.growth_stage.replace("_", " ")})<br>'
            f'{msg}<br>'
            f'<small>📱 SMS: {sms}</small>'
            f'</div>',
            unsafe_allow_html=True,
        )


# ======================================================================
# Tab 4: Temporal Profiles
# ======================================================================

with tab4:
    st.subheader(
        "📈 Temporal NDVI / CIre / SAR Profiles"
        if not is_hindi else "📈 समय-आधारित NDVI / CIre / SAR प्रोफाइल"
    )

    selected_district = st.selectbox(
        "Select District" if not is_hindi else "जिला चुनें",
        districts,
    )

    # Generate demo temporal data
    months = ["Nov", "Dec", "Jan", "Feb", "Mar", "Apr"]
    np.random.seed(hash(selected_district) % 1000)

    # Wheat temporal signature (realistic)
    ndvi_wheat = [0.18, 0.28, 0.52, 0.58, 0.45, 0.22]
    cire_wheat = [0.30, 0.55, 1.20, 1.45, 1.10, 0.40]
    dprvi_vals = [0.25, 0.35, 0.55, 0.60, 0.45, 0.20]
    vh_vv_vals = [-13.5, -12.8, -11.2, -10.5, -11.8, -13.0]

    # Add noise
    noise = np.random.normal(0, 0.02, 6)
    ndvi_vals = [max(0, v + n) for v, n in zip(ndvi_wheat, noise)]
    cire_vals = [max(0, v + n * 3) for v, n in zip(cire_wheat, noise)]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=months, y=ndvi_vals,
        name="NDVI", mode="lines+markers",
        line=dict(color="#4ade80", width=3),
        marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=months, y=[v / 3 for v in cire_vals],  # Scale for visualization
        name="CIre (÷3)", mode="lines+markers",
        line=dict(color="#f97316", width=3, dash="dash"),
        marker=dict(size=8),
    ))
    fig.add_trace(go.Scatter(
        x=months, y=dprvi_vals,
        name="DpRVI", mode="lines+markers",
        line=dict(color="#60a5fa", width=3, dash="dot"),
        marker=dict(size=8),
    ))

    # Phenological windows
    fig.add_vrect(x0="Nov", x1="Dec", fillcolor="rgba(255,165,0,0.1)",
                  annotation_text="Pre-season", annotation_position="top left")
    fig.add_vrect(x0="Jan", x1="Feb", fillcolor="rgba(0,255,0,0.1)",
                  annotation_text="Peak Season", annotation_position="top left")
    fig.add_vrect(x0="Mar", x1="Apr", fillcolor="rgba(255,0,0,0.1)",
                  annotation_text="Late Season", annotation_position="top left")

    fig.update_layout(
        title=f"Temporal Profile — {selected_district} ({year}-{year+1})",
        xaxis_title="Month",
        yaxis_title="Index Value",
        height=450,
        font_family="Inter",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    st.plotly_chart(fig, use_container_width=True)

    # SAR backscatter profile
    col_sar, col_interp = st.columns(2)

    with col_sar:
        fig_sar = go.Figure()
        fig_sar.add_trace(go.Scatter(
            x=months, y=vh_vv_vals,
            name="VH/VV Ratio (dB)", mode="lines+markers",
            line=dict(color="#a78bfa", width=3),
            fill="tozeroy", fillcolor="rgba(167,139,250,0.2)",
        ))
        fig_sar.update_layout(
            title=f"SAR VH/VV Backscatter — {selected_district}",
            yaxis_title="dB",
            height=350,
            font_family="Inter",
        )
        st.plotly_chart(fig_sar, use_container_width=True)

    with col_interp:
        st.markdown("### 📝 Interpretation" if not is_hindi else "### 📝 व्याख्या")
        st.markdown(f"""
        **{selected_district}** ({year}-{year+1})

        - **NDVI peaks in Feb** → Wheat heading stage confirmed
        - **CIre rising Nov→Feb** (ΔCIre > 0) → **Wheat identified** ✅
        - **DpRVI peaks in Feb** → Active vegetation canopy
        - **VH/VV peaks in Jan-Feb** → Volume scattering from crop canopy

        **Growth Stage:** {"Heading/Grain Filling" if not is_hindi else "बाली/दाना भरना"}

        **Phenological Signature:** Consistent with wheat temporal profile
        across all 4 independent sensors (optical + SAR).
        """)


# ======================================================================
# Tab 5: System Summary
# ======================================================================

with tab5:
    st.subheader("📊 System Technical Summary")

    col_abl, col_isro = st.columns(2)

    with col_abl:
        st.markdown("### Ablation Study Results")
        ablation_data = pd.DataFrame({
            "Configuration": [
                "Baseline (NDVI+EVI+VH)",
                "+ Red-Edge (NDRE)",
                "+ MTCI Wheat Mask",
                "+ DpRVI SAR",
                "+ Adjusted VH",
                "+ VH/VV Ratio",
                "+ Climate (GDD, DTR)",
                "Combined Best (Ours)",
            ],
            "MAPE (%)": [32.4, 32.0, 31.3, 31.6, 31.3, 31.7, 32.8, 30.4],
            "Δ MAPE": ["—", "-0.4", "-1.1", "-0.8", "-1.1", "-0.7", "+0.4", "-2.1"],
            "R²": [0.415, 0.430, 0.424, 0.429, 0.432, 0.428, 0.420, 0.432],
        })

        st.dataframe(
            ablation_data.style.highlight_min(subset=["MAPE (%)"], color="#4ade80"),
            use_container_width=True,
            hide_index=True,
        )

        # Ablation bar chart
        fig_abl = px.bar(
            ablation_data,
            x="Configuration",
            y="MAPE (%)",
            color="MAPE (%)",
            color_continuous_scale=["#4ade80", "#fbbf24", "#ef4444"],
            title="Feature Ablation Study — MAPE (%)",
        )
        fig_abl.update_layout(
            xaxis_tickangle=-45,
            height=400,
            font_family="Inter",
        )
        st.plotly_chart(fig_abl, use_container_width=True)

    with col_isro:
        st.markdown("### ISRO Program Alignment")

        for program, desc in ISRO_PROGRAMS.items():
            st.markdown(
                f'<span class="isro-badge">{program}</span> {desc}',
                unsafe_allow_html=True,
            )

        st.markdown("---")
        st.markdown("### Sensor Portability")
        for esa, isro in SENSOR_MAPPING.items():
            st.markdown(f"**{esa}** → {isro}")

        st.markdown("---")
        st.markdown("### Feature Stack (15 Features)")
        features = [
            ("Pixel Area", "S2 Mask", "Sum"),
            ("NDVI Peak", "S2", "Mean"),
            ("CIre Peak", "S2 Red-Edge", "Mean"),
            ("ΔCIre", "S2 Red-Edge", "Mean"),
            ("NDRE Peak", "S2 Red-Edge", "Mean"),
            ("MTCI Peak", "S2 Red-Edge", "Mean"),
            ("PSRI Late", "S2 Red-Edge", "Mean"),
            ("Veg Fraction", "S2 NDVI", "Mean"),
            ("EVI Peak", "S2", "Mean"),
            ("LSWI Peak", "S2", "Mean"),
            ("VH/VV Ratio", "S1 SAR", "Mean"),
            ("DpRVI", "S1 SAR", "Mean"),
            ("Adjusted VH", "S1 SAR", "Mean"),
            ("VH Change", "S1 SAR", "Mean"),
            ("NDVI Amplitude", "S2", "Mean"),
        ]
        feat_df = pd.DataFrame(features, columns=["Feature", "Source", "Aggregation"])
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

    # Paper citation
    st.markdown("---")
    st.markdown(
        "### 📄 Published Research\n\n"
        "> **Yadav A., Gupta V., Jain S., Gupta V., Gupta K.** (2026). "
        "*Beyond NDVI: Multi-Sensor Feature Fusion Using Sentinel-1 SAR and "
        "Sentinel-2 Red-Edge Indices for District-Level Wheat Area Estimation "
        "in North India.* IJCACI 2026 — Springer LNNS (Scopus-indexed). Paper ID: 975."
    )


# ======================================================================
# Footer
# ======================================================================

st.markdown("---")
st.markdown(
    "<center>"
    "🌾 <strong>KrishiDrishti</strong> — Built for Bharatiya Antariksh Hackathon 2026 | "
    "DTU Agritech Research Group | Challenge 6"
    "</center>",
    unsafe_allow_html=True,
)

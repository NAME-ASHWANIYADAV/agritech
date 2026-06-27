"""Growth-stage-aware irrigation advisory engine.

Generates actionable, farmer-friendly irrigation recommendations based on:
1. Crop type (from crop_classifier.py)
2. Growth stage (from phenological window mapping)
3. Moisture stress level (from stress.py)
4. Weather forecast (optional, from IMD/ERA5)

Outputs advisories in both Hindi and English for farmer accessibility.

Advisory Logic:
- Maps stress severity × growth stage → urgency + water amount + deadline
- Critical growth stages (e.g., wheat heading, rice flowering) get elevated urgency
- Weather forecast integration: suppress irrigation if rain predicted within 48 hrs

Aligns with ISRO's vision for FASAL/NADAMS integration and last-mile
farmer connectivity through PMFBY and mKisan advisory frameworks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Dict, List, Optional

from agritech.config import (
    CROP_NAMES_HINDI,
    GROWTH_STAGES,
    URGENCY_LEVELS,
    WATER_REQUIREMENTS,
)


@dataclass
class IrrigationAdvisory:
    """Single irrigation advisory for a field/pixel/district."""

    crop_type: str
    crop_name_hindi: str
    growth_stage: str
    growth_stage_hindi: str
    stress_level: float
    urgency: str
    message_en: str
    message_hi: str
    water_mm: float
    deadline_hours: Optional[int]
    rain_forecast: bool = False
    advisory_type: str = "irrigation"  # irrigation, no_action, wait
    generated_at: str = field(default_factory=lambda: datetime.now().isoformat())

    def to_dict(self) -> Dict:
        return {
            "crop_type": self.crop_type,
            "crop_name_hindi": self.crop_name_hindi,
            "growth_stage": self.growth_stage,
            "growth_stage_hindi": self.growth_stage_hindi,
            "stress_level": round(self.stress_level, 3),
            "urgency": self.urgency,
            "message_en": self.message_en,
            "message_hi": self.message_hi,
            "water_mm": self.water_mm,
            "deadline_hours": self.deadline_hours,
            "rain_forecast": self.rain_forecast,
            "advisory_type": self.advisory_type,
            "generated_at": self.generated_at,
        }


# Growth stage names in Hindi
STAGE_NAMES_HINDI: Dict[str, str] = {
    "sowing_germination": "बुवाई/अंकुरण",
    "tillering_heading": "कल्ले/बाली निकलना",
    "grain_filling": "दाना भरना",
    "vegetative": "वानस्पतिक वृद्धि",
    "flowering_pod": "फूल/फली बनना",
    "maturity": "पकाव",
    "nursery_transplant": "नर्सरी/रोपाई",
    "vegetative_flowering": "वानस्पतिक/फूल",
    "maturity_harvest": "पकाव/कटाई",
    "establishment": "स्थापना",
    "grand_growth": "तेज वृद्धि",
}

# Critical growth stages where water stress causes maximum yield loss
CRITICAL_STAGES: Dict[str, List[str]] = {
    "wheat": ["tillering_heading", "grain_filling"],
    "mustard": ["flowering_pod"],
    "rice": ["vegetative_flowering", "nursery_transplant"],
    "sugarcane": ["grand_growth"],
}


def generate_advisory(
    crop_type: str,
    growth_stage: str,
    stress_level: float,
    rain_forecast_mm: float = 0.0,
    rain_within_hours: int = 72,
    district_name: str = "",
) -> IrrigationAdvisory:
    """Generate a single irrigation advisory.

    Args:
        crop_type: Crop class name (e.g., 'wheat', 'mustard', 'rice')
        growth_stage: Growth stage key (e.g., 'tillering_heading')
        stress_level: Composite stress index (0-1)
        rain_forecast_mm: Expected rainfall in next rain_within_hours
        rain_within_hours: Hours until expected rain
        district_name: Optional district name for context

    Returns:
        IrrigationAdvisory with bilingual recommendations
    """
    crop_hindi = CROP_NAMES_HINDI.get(crop_type, crop_type)
    stage_hindi = STAGE_NAMES_HINDI.get(growth_stage, growth_stage)
    water_req = WATER_REQUIREMENTS.get(crop_type, {}).get(growth_stage, 30.0)

    # Check if this is a critical growth stage
    is_critical_stage = growth_stage in CRITICAL_STAGES.get(crop_type, [])

    # Determine urgency based on stress level + growth stage criticality
    if stress_level >= 0.7:
        urgency = "CRITICAL"
    elif stress_level >= 0.5:
        urgency = "CRITICAL" if is_critical_stage else "HIGH"
    elif stress_level >= 0.3:
        urgency = "HIGH" if is_critical_stage else "MODERATE"
    else:
        urgency = "OK"

    # ---- Rain forecast suppression ----
    significant_rain = rain_forecast_mm >= 10.0  # 10mm+ expected
    if significant_rain and stress_level < 0.6:
        return IrrigationAdvisory(
            crop_type=crop_type,
            crop_name_hindi=crop_hindi,
            growth_stage=growth_stage,
            growth_stage_hindi=stage_hindi,
            stress_level=stress_level,
            urgency="OK",
            message_en=(
                f"✅ No irrigation needed for {crop_type} ({growth_stage.replace('_', ' ')}). "
                f"Rain of {rain_forecast_mm:.0f}mm expected within {rain_within_hours} hours."
            ),
            message_hi=(
                f"✅ {crop_hindi} ({stage_hindi}) में सिंचाई की जरूरत नहीं। "
                f"{rain_within_hours} घंटे में {rain_forecast_mm:.0f}mm बारिश का पूर्वानुमान है।"
            ),
            water_mm=0.0,
            deadline_hours=None,
            rain_forecast=True,
            advisory_type="no_action",
        )

    # ---- Generate advisory based on urgency ----
    if urgency == "CRITICAL":
        deadline = 24
        water = water_req * 1.2  # Extra water for critical stress
        msg_en = (
            f"🔴 CRITICAL: {crop_type.title()} at {growth_stage.replace('_', ' ')} stage "
            f"is under SEVERE moisture stress (index: {stress_level:.2f}). "
            f"Irrigate {water:.0f}mm IMMEDIATELY within {deadline} hours! "
            f"Yield loss risk is HIGH if delayed."
        )
        msg_hi = (
            f"🔴 गंभीर: {crop_hindi} ({stage_hindi}) में भीषण पानी की कमी "
            f"(सूचकांक: {stress_level:.2f})। "
            f"तुरंत {water:.0f}mm सिंचाई करें — {deadline} घंटे के अंदर! "
            f"देरी से फसल को भारी नुकसान होगा।"
        )
        advisory_type = "irrigation"

    elif urgency == "HIGH":
        deadline = 48
        water = water_req
        stage_note = " (critical growth stage)" if is_critical_stage else ""
        msg_en = (
            f"⚠️ HIGH: {crop_type.title()} at {growth_stage.replace('_', ' ')}{stage_note} "
            f"shows significant moisture stress (index: {stress_level:.2f}). "
            f"Irrigate {water:.0f}mm within {deadline} hours."
        )
        msg_hi = (
            f"⚠️ उच्च: {crop_hindi} ({stage_hindi}) में काफी पानी की कमी "
            f"(सूचकांक: {stress_level:.2f})। "
            f"{deadline} घंटे में {water:.0f}mm सिंचाई करें।"
        )
        advisory_type = "irrigation"

    elif urgency == "MODERATE":
        deadline = 72
        water = water_req * 0.8
        msg_en = (
            f"⚡ MODERATE: {crop_type.title()} at {growth_stage.replace('_', ' ')} "
            f"has mild moisture stress (index: {stress_level:.2f}). "
            f"Schedule {water:.0f}mm irrigation within {deadline} hours."
        )
        msg_hi = (
            f"⚡ मध्यम: {crop_hindi} ({stage_hindi}) में हल्की पानी की कमी "
            f"(सूचकांक: {stress_level:.2f})। "
            f"{deadline} घंटे में {water:.0f}mm सिंचाई की योजना बनाएं।"
        )
        advisory_type = "irrigation"

    else:  # OK
        deadline = None
        water = 0.0
        msg_en = (
            f"✅ OK: {crop_type.title()} at {growth_stage.replace('_', ' ')} "
            f"has adequate moisture (index: {stress_level:.2f}). "
            f"No irrigation needed at this time."
        )
        msg_hi = (
            f"✅ ठीक: {crop_hindi} ({stage_hindi}) में पर्याप्त नमी है "
            f"(सूचकांक: {stress_level:.2f})। "
            f"अभी सिंचाई की जरूरत नहीं।"
        )
        advisory_type = "no_action"

    return IrrigationAdvisory(
        crop_type=crop_type,
        crop_name_hindi=crop_hindi,
        growth_stage=growth_stage,
        growth_stage_hindi=stage_hindi,
        stress_level=stress_level,
        urgency=urgency,
        message_en=msg_en,
        message_hi=msg_hi,
        water_mm=water,
        deadline_hours=deadline,
        rain_forecast=significant_rain,
        advisory_type=advisory_type,
    )


def generate_district_advisories(
    district_stress_data: List[Dict],
    season: str = "rabi",
    rain_forecast: Optional[Dict[str, float]] = None,
) -> List[IrrigationAdvisory]:
    """Generate advisories for all districts in the dataset.

    Args:
        district_stress_data: List of dicts with keys:
            {district, crop_type, growth_stage, mean_stress}
        season: 'rabi' or 'kharif'
        rain_forecast: Optional dict of {district_name: rain_mm}

    Returns:
        List of IrrigationAdvisory objects
    """
    advisories = []

    for entry in district_stress_data:
        district = entry.get("district", "")
        crop = entry.get("crop_type", "wheat" if season == "rabi" else "rice")
        stage = entry.get("growth_stage", "")
        stress = entry.get("mean_stress", 0.0)
        rain_mm = 0.0
        if rain_forecast and district in rain_forecast:
            rain_mm = rain_forecast[district]

        adv = generate_advisory(
            crop_type=crop,
            growth_stage=stage,
            stress_level=stress,
            rain_forecast_mm=rain_mm,
            district_name=district,
        )
        advisories.append(adv)

    return advisories


def format_advisory_table(advisories: List[IrrigationAdvisory]) -> str:
    """Format advisories as a markdown table for display.

    Returns:
        Markdown-formatted table string
    """
    lines = [
        "| District | Crop | Stage | Stress | Urgency | Action | Water (mm) | Deadline |",
        "|----------|------|-------|--------|---------|--------|------------|----------|",
    ]

    for adv in advisories:
        emoji = {"CRITICAL": "🔴", "HIGH": "⚠️", "MODERATE": "⚡", "OK": "✅"}.get(
            adv.urgency, ""
        )
        deadline_str = f"{adv.deadline_hours}h" if adv.deadline_hours else "—"
        lines.append(
            f"| {adv.crop_type.title()} | {adv.crop_name_hindi} | "
            f"{adv.growth_stage_hindi} | {adv.stress_level:.2f} | "
            f"{emoji} {adv.urgency} | {adv.advisory_type} | "
            f"{adv.water_mm:.0f} | {deadline_str} |"
        )

    return "\n".join(lines)


def format_sms_advisory(advisory: IrrigationAdvisory, lang: str = "hi") -> str:
    """Format advisory as SMS-style short message (< 160 chars).

    Designed for integration with mKisan / PMFBY SMS advisory frameworks.

    Args:
        advisory: IrrigationAdvisory object
        lang: 'hi' for Hindi, 'en' for English

    Returns:
        SMS-formatted string (< 160 characters)
    """
    if lang == "hi":
        if advisory.urgency in ("CRITICAL", "HIGH"):
            return (
                f"KrishiDrishti: {advisory.crop_name_hindi} "
                f"({advisory.growth_stage_hindi}) - "
                f"{advisory.water_mm:.0f}mm सिंचाई करें, "
                f"{advisory.deadline_hours}घंटे में। "
                f"तनाव: {advisory.stress_level:.1f}"
            )[:160]
        else:
            return (
                f"KrishiDrishti: {advisory.crop_name_hindi} "
                f"({advisory.growth_stage_hindi}) - "
                f"फसल ठीक है, सिंचाई की जरूरत नहीं।"
            )[:160]
    else:
        if advisory.urgency in ("CRITICAL", "HIGH"):
            return (
                f"KrishiDrishti: {advisory.crop_type.title()} "
                f"({advisory.growth_stage.replace('_',' ')}) - "
                f"Irrigate {advisory.water_mm:.0f}mm within "
                f"{advisory.deadline_hours}hrs. "
                f"Stress: {advisory.stress_level:.1f}"
            )[:160]
        else:
            return (
                f"KrishiDrishti: {advisory.crop_type.title()} "
                f"({advisory.growth_stage.replace('_',' ')}) - "
                f"Crop OK, no irrigation needed."
            )[:160]

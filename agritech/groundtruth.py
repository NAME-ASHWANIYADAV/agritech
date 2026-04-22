"""DES APY ground-truth: PDF download, parsing, and dataset construction."""

from __future__ import annotations

import re
from io import BytesIO
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pandas as pd
import requests
from pypdf import PdfReader

from agritech.config import DES_REPORT_URL, SEASON_CODES, STATE_CODES
from agritech.normalize import (
    normalize_district_name,
    normalize_whitespace,
    parse_number,
)

# ---------------------------------------------------------------------------
# Regex patterns for the DES PDF's multi-line tabular format
# ---------------------------------------------------------------------------

COMBINED_ROW_RE = re.compile(
    r"^\d+\.\s+(?P<district>.+?)\s+"
    r"(?P<y1>\d{4})\s*-\s*(?P<y2>\d{4})\s+"
    r"(?P<season>[A-Za-z ]+)\s+"
    r"(?P<area>[-\d,\.]+)\s+(?P<production>[-\d,\.]+)\s+(?P<yield>[-\d,\.]+)$"
)
DISTRICT_ONLY_RE = re.compile(r"^\d+\.\s+(?P<district>.+?)$")
YEAR_ONLY_RE = re.compile(
    r"^(?P<y1>\d{4})\s*-\s*(?P<y2>\d{4})\s+"
    r"(?P<season>[A-Za-z ]+)\s+"
    r"(?P<area>[-\d,\.]+)\s+(?P<production>[-\d,\.]+)\s+(?P<yield>[-\d,\.]+)$"
)


# ---------------------------------------------------------------------------
# URL builder
# ---------------------------------------------------------------------------


def build_des_pdf_url(
    state_code: int,
    crop_code: int,
    season_code: str,
    start_year: int,
    end_year: int,
) -> str:
    """Construct the DES APY PDF download URL."""
    params = {
        "reportformat": "horizontal_crop_vertical_year",
        "fltrstates": str(state_code),
        "fltrdistricts": "",
        "fltrcrops": str(crop_code),
        "fltrseason": season_code,
        "fltrstartyear": str(start_year),
        "fltrendyear": str(end_year),
    }
    query = "&".join(f"{k}={v}" for k, v in params.items())
    return f"{DES_REPORT_URL}?{query}"


# ---------------------------------------------------------------------------
# PDF download + parse
# ---------------------------------------------------------------------------


def fetch_pdf_bytes(url: str, timeout: int = 180) -> bytes:
    """Download a PDF from *url* and return raw bytes."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    content_type = (resp.headers.get("content-type") or "").lower()
    if "pdf" not in content_type:
        raise RuntimeError(
            f"Expected PDF from {url}, got content-type={content_type!r}"
        )
    return resp.content


def parse_des_pdf(
    pdf_bytes: bytes, state_name: str, source_url: str
) -> pd.DataFrame:
    """Extract district-year records from a DES APY PDF."""
    reader = PdfReader(BytesIO(pdf_bytes))
    records: List[Dict[str, object]] = []
    current_district: Optional[str] = None

    for page in reader.pages:
        raw_text = page.extract_text() or ""
        lines = [
            normalize_whitespace(line)
            for line in raw_text.splitlines()
            if line.strip()
        ]
        for line in lines:
            if line.startswith("*Cotton 1 Bale"):
                continue
            if line in {
                "Crop Production Statistics",
                "State/Crop/District Year Season Area",
                "(Hectare)",
                "Production",
                "(Tonne)",
                "Yield",
                "(Tonne/Hectare)",
                state_name,
                "1. Wheat",
            }:
                continue
            if line.lower().startswith("total wheat"):
                continue

            m_combined = COMBINED_ROW_RE.match(line)
            if m_combined:
                district = normalize_whitespace(m_combined.group("district"))
                y1 = int(m_combined.group("y1"))
                y2 = int(m_combined.group("y2"))
                season = normalize_whitespace(m_combined.group("season"))
                area = parse_number(m_combined.group("area"))
                production = parse_number(m_combined.group("production"))
                yield_val = parse_number(m_combined.group("yield"))
                current_district = district
                records.append(
                    {
                        "state": state_name,
                        "district": district,
                        "district_norm": normalize_district_name(district),
                        "year_start": y1,
                        "year_end": y2,
                        "year_label": f"{y1}-{y2}",
                        "season": season,
                        "gt_area_ha": area,
                        "gt_production_tonnes": production,
                        "gt_yield_tpha": yield_val,
                        "source_url": source_url,
                    }
                )
                continue

            m_district = DISTRICT_ONLY_RE.match(line)
            if m_district:
                district = normalize_whitespace(m_district.group("district"))
                if district.lower() in {"wheat"}:
                    continue
                if district.lower().startswith("total"):
                    continue
                current_district = district
                continue

            m_year = YEAR_ONLY_RE.match(line)
            if m_year and current_district:
                y1 = int(m_year.group("y1"))
                y2 = int(m_year.group("y2"))
                season = normalize_whitespace(m_year.group("season"))
                area = parse_number(m_year.group("area"))
                production = parse_number(m_year.group("production"))
                yield_val = parse_number(m_year.group("yield"))
                records.append(
                    {
                        "state": state_name,
                        "district": current_district,
                        "district_norm": normalize_district_name(
                            current_district
                        ),
                        "year_start": y1,
                        "year_end": y2,
                        "year_label": f"{y1}-{y2}",
                        "season": season,
                        "gt_area_ha": area,
                        "gt_production_tonnes": production,
                        "gt_yield_tpha": yield_val,
                        "source_url": source_url,
                    }
                )

    if not records:
        raise RuntimeError(f"No district rows parsed for state={state_name}.")

    df = pd.DataFrame(records).drop_duplicates(
        subset=["state", "district_norm", "year_start", "season"], keep="last"
    )
    return df.sort_values(["state", "district", "year_start"]).reset_index(
        drop=True
    )


# ---------------------------------------------------------------------------
# High-level fetchers
# ---------------------------------------------------------------------------


def fetch_ground_truth(
    states: Iterable[str],
    crop_code: int,
    season_name: str,
    start_year: int,
    end_year: int,
) -> pd.DataFrame:
    """Download and parse DES APY ground-truth for the given states/years."""
    if season_name not in SEASON_CODES:
        raise ValueError(
            f"Unsupported season={season_name!r}. "
            f"Use one of: {list(SEASON_CODES)}"
        )
    season_code = SEASON_CODES[season_name]
    frames: List[pd.DataFrame] = []
    for state in states:
        if state not in STATE_CODES:
            raise ValueError(
                f"Unsupported state={state!r}. Add its code in STATE_CODES."
            )
        code = STATE_CODES[state]
        url = build_des_pdf_url(
            state_code=code,
            crop_code=crop_code,
            season_code=season_code,
            start_year=start_year,
            end_year=end_year,
        )
        pdf_bytes = fetch_pdf_bytes(url)
        frames.append(
            parse_des_pdf(pdf_bytes, state_name=state, source_url=url)
        )
    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["state", "district", "year_start"]).reset_index(
        drop=True
    )


def load_model_predictions(path: Path) -> pd.DataFrame:
    """Load a model-predictions CSV and normalise columns."""
    df = pd.read_csv(path)
    required = {"state", "district", "year_start", "pred_area_ha"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"{path} is missing required columns: {sorted(missing)}. "
            "Expected columns include: state,district,year_start,pred_area_ha"
        )
    out = df.copy()
    out["district_norm"] = out["district"].map(normalize_district_name)
    out["year_start"] = out["year_start"].astype(int)
    out["pred_area_ha"] = pd.to_numeric(out["pred_area_ha"], errors="coerce")
    return out

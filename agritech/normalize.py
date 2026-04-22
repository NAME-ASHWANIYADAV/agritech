"""Text normalisation and district-name mapping utilities."""

from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# Known district-name aliases (DES ↔ GeoJSON / GAUL mismatches)
# ---------------------------------------------------------------------------

_DISTRICT_ALIASES = {
    "gurgaon": "gurugram",
    "mewat": "nuh",
    "nawanshahr": "shahidbhagatsinghnagar",
    "sbsnagar": "shahidbhagatsinghnagar",
    "sahibzadaajitsinghnagar": "sasnagar",
    "sasnagar": "sasnagar",
    "firozepur": "firozpur",
    "ferozepur": "firozpur",
    "charkidadri": "charkidadri",
    "charkhidari": "charkidadri",
}


def normalize_whitespace(value: str) -> str:
    """Collapse runs of whitespace into single spaces and strip."""
    return " ".join(value.split()).strip()


def parse_number(value: str) -> float:
    """Parse a numeric string that may contain commas, dashes, or NA markers."""
    if value is None:
        return float("nan")
    text = value.strip().replace(",", "")
    if text in {"", "-", "NA", "N/A"}:
        return float("nan")
    return float(text)


def normalize_district_name(name: str) -> str:
    """Return a canonical, lower-case, alpha-numeric-only district key."""
    base = re.sub(r"[^a-z0-9]+", "", (name or "").lower())
    return _DISTRICT_ALIASES.get(base, base)

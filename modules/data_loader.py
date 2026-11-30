"""Dataset loading, validation, and cleaning utilities for CarDekho Car Details V3."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: List[str] = [
    "name",
    "year",
    "selling_price",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "seats",
]

FEATURE_COLUMNS: List[str] = [
    "name",
    "year",
    "km_driven",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
    "mileage",
    "engine",
    "max_power",
    "seats",
]

NUMERIC_FEATURES: List[str] = [
    "year",
    "km_driven",
    "mileage",
    "engine",
    "max_power",
    "seats",
]

CATEGORICAL_FEATURES: List[str] = [
    "name",
    "fuel",
    "seller_type",
    "transmission",
    "owner",
]

TARGET_COLUMN: str = "selling_price"

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = BASE_DIR / "data" / "Car details v3.csv"


def extract_numeric_value(value: Any) -> float:
    """Extract the leading numeric value from strings with units.

    Examples: '21.1 kmpl' -> 21.1, '1248 CC' -> 1248.0, '74 bhp' -> 74.0
    """
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.number)):
        val = float(value)
        return val if np.isfinite(val) else np.nan

    text = str(value).strip()
    if not text:
        return np.nan

    match = re.search(r"[-+]?\d*\.?\d+", text.replace(",", ""))
    if not match:
        return np.nan

    try:
        val = float(match.group())
        return val if np.isfinite(val) else np.nan
    except ValueError:
        return np.nan


def validate_columns(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Check whether all required columns exist in the dataframe."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    return len(missing) == 0, missing


def clean_car_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Clean and normalize the CarDekho dataset.

    Does NOT fit any imputers/encoders (no leakage).
    """
    is_valid, missing_cols = validate_columns(df)
    if not is_valid:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing_cols)}")

    stats: Dict[str, int] = {
        "raw_rows": int(len(df)),
        "duplicates_removed": 0,
        "invalid_rows_removed": 0,
        "final_rows": 0,
    }

    cleaned = df.copy()

    # Remove exact duplicates
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates()
    stats["duplicates_removed"] = int(before_dedup - len(cleaned))

    # Strip whitespace in string columns and normalise empty strings
    for col in CATEGORICAL_FEATURES:
        cleaned[col] = cleaned[col].astype(str).str.strip()
        cleaned.loc[cleaned[col].isin(["", "nan", "None", "NaN"]), col] = np.nan

    # Parse numeric columns from unit strings (e.g. "21.1 kmpl" -> 21.1)
    for col in ["mileage", "engine", "max_power"]:
        cleaned[col] = cleaned[col].apply(extract_numeric_value)

    for col in ["year", "km_driven", "seats", TARGET_COLUMN]:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Filter out invalid target prices, years, and negative odometer readings
    valid_mask = (
        cleaned[TARGET_COLUMN].notna()
        & (cleaned[TARGET_COLUMN] > 0)
        & cleaned["year"].notna()
        & (cleaned["year"] >= 1980)
        & cleaned["km_driven"].notna()
        & (cleaned["km_driven"] >= 0)
    )
    before_filter = len(cleaned)
    cleaned = cleaned.loc[valid_mask].copy()
    stats["invalid_rows_removed"] = int(before_filter - len(cleaned))

    # Drop rows missing essential categorical target-defining fields
    cleaned = cleaned.dropna(subset=["name", "fuel", "transmission"]).copy()
    cleaned["year"] = cleaned["year"].astype(int)
    cleaned["km_driven"] = cleaned["km_driven"].astype(float)
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(float)

    # Zero mileage/engine/power values are often missing placeholders
    for col in ["mileage", "engine", "max_power"]:
        cleaned.loc[cleaned[col] <= 0, col] = np.nan

    stats["final_rows"] = int(len(cleaned))
    return cleaned.reset_index(drop=True), stats


def load_and_clean_dataset(csv_path: Optional[Path | str] = None) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Load CSV from disk and return cleaned DataFrame and cleaning summary."""
    path = Path(csv_path) if csv_path is not None else DEFAULT_DATASET_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found at '{path}'. "
            "Please place 'Car details v3.csv' in the data/ directory."
        )
    raw_df = pd.read_csv(path)
    return clean_car_dataset(raw_df)


def infer_vehicle_segment(name: str, engine_cc: float = 1200.0, seats: float = 5.0) -> str:
    """Heuristically classify a car into Hatchback, Sedan, or SUV."""
    lowered = (name or "").lower()
    suv_keywords = [
        "suv", "fortuner", "innova", "scorpio", "xuv", "safari", "harrier",
        "creta", "seltos", "brezza", "nexon", "ecosport", "duster", "compass",
        "endeavour", "thar", "bolero", "ertiga", "hector", "venue", "sonet",
        "tucson", "kicks", "xylo", "tuv", "kuv", "wr-v", "br-v", "cr-v",
        "gloster", "alcazar",
    ]
    sedan_keywords = [
        "sedan", "city", "dzire", "verna", "ciaz", "amaze", "rapid", "vento",
        "civic", "corolla", "octavia", "superb", "camry", "accord", "elantra",
        "aspire", "tigor", "aura", "xcent", "sunny", "sx4", "linea", "manza",
        "etios", "cruze", "jetta", "passat", "c-class", "e-class",
        "3 series", "a4",
    ]

    if any(kw in lowered for kw in suv_keywords) or seats >= 7 or engine_cc >= 1900:
        return "SUV"
    if any(kw in lowered for kw in sedan_keywords) or (1350 <= engine_cc < 1900):
        return "Sedan"
    return "Hatchback"


def validate_single_car_input(car_specs: Dict[str, Any]) -> Tuple[bool, List[str]]:
    """Validate a single car's input dictionary. Returns (is_valid, list_of_issues)."""
    from datetime import datetime

    issues: List[str] = []
    current_year = datetime.now().year

    # Check required fields
    for col in FEATURE_COLUMNS:
        if col not in car_specs:
            issues.append(f"Missing required field: '{col}'.")

    if issues:
        return False, issues

    # Numeric range checks
    try:
        year = int(car_specs["year"])
        if year < 1980 or year > current_year + 1:
            issues.append(f"Manufacturing year {year} is outside the valid range (1980–{current_year}).")
    except (TypeError, ValueError):
        issues.append("Manufacturing year must be a valid integer.")

    try:
        km = float(car_specs["km_driven"])
        if km < 0:
            issues.append("Kilometres driven cannot be negative.")
        if not np.isfinite(km):
            issues.append("Kilometres driven must be a finite number.")
    except (TypeError, ValueError):
        issues.append("Kilometres driven must be a valid number.")

    for field, lo, hi, unit in [
        ("mileage", 1.0, 60.0, "kmpl"),
        ("engine", 100.0, 7000.0, "CC"),
        ("max_power", 10.0, 700.0, "bhp"),
    ]:
        try:
            val = float(car_specs[field])
            if not np.isfinite(val):
                issues.append(f"{field} must be a finite number.")
            elif val < lo or val > hi:
                issues.append(f"{field} ({val} {unit}) is outside expected range ({lo}–{hi}).")
        except (TypeError, ValueError):
            issues.append(f"{field} must be a valid number.")

    # Categorical checks
    name = str(car_specs.get("name", "")).strip()
    if not name:
        issues.append("Car model name cannot be empty.")

    return len(issues) == 0, issues

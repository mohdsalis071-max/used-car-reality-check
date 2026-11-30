"""Configurable annual and monthly maintenance cost estimator."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from modules.data_loader import BASE_DIR, infer_vehicle_segment

DEFAULT_RATES_PATH = BASE_DIR / "data" / "maintenance_rates.csv"

DEFAULT_FALLBACK_RATES = pd.DataFrame(
    [
        {
            "segment": "Hatchback",
            "base_annual_service": 5500,
            "age_rate_per_year": 900,
            "mileage_rate_per_10k_km": 1200,
            "tyres_annual_reserve": 3500,
            "brakes_annual_reserve": 1800,
            "battery_annual_reserve": 1400,
            "suspension_annual_reserve": 2000,
            "other_repair_reserve": 2500,
            "uncertainty_pct": 0.20,
        },
        {
            "segment": "Sedan",
            "base_annual_service": 8500,
            "age_rate_per_year": 1400,
            "mileage_rate_per_10k_km": 1700,
            "tyres_annual_reserve": 5000,
            "brakes_annual_reserve": 2600,
            "battery_annual_reserve": 1800,
            "suspension_annual_reserve": 3200,
            "other_repair_reserve": 4000,
            "uncertainty_pct": 0.22,
        },
        {
            "segment": "SUV",
            "base_annual_service": 12000,
            "age_rate_per_year": 2000,
            "mileage_rate_per_10k_km": 2400,
            "tyres_annual_reserve": 7500,
            "brakes_annual_reserve": 3600,
            "battery_annual_reserve": 2400,
            "suspension_annual_reserve": 4800,
            "other_repair_reserve": 5500,
            "uncertainty_pct": 0.25,
        },
    ]
)


def load_maintenance_rates(rates_path: Optional[Path | str] = None) -> pd.DataFrame:
    """Load configurable maintenance rates CSV, falling back to built-in prototype defaults if missing."""
    path = Path(rates_path) if rates_path is not None else DEFAULT_RATES_PATH
    if not path.exists():
        return DEFAULT_FALLBACK_RATES.copy()
    df = pd.read_csv(path)
    return df


def _fuel_multiplier(fuel: str) -> float:
    lowered = (fuel or "").strip().lower()
    if lowered == "diesel":
        return 1.12
    if lowered in {"cng", "lpg"}:
        return 1.08
    if lowered == "electric":
        return 0.65
    return 1.00


def _engine_multiplier(engine_cc: float) -> float:
    if engine_cc <= 0:
        return 1.00
    if engine_cc < 1000:
        return 0.92
    if engine_cc <= 1500:
        return 1.00
    if engine_cc <= 2000:
        return 1.12
    return 1.25


def estimate_maintenance_costs(
    car_specs: Dict[str, Any],
    rates_df: Optional[pd.DataFrame] = None,
    segment_override: Optional[str] = None,
) -> Dict[str, Any]:
    """Estimate annual and monthly maintenance ranges across 6 categories using configurable rates."""
    df_rates = rates_df if rates_df is not None else load_maintenance_rates()

    name = str(car_specs.get("name", ""))
    current_year = datetime.now().year
    year = int(car_specs.get("year", current_year))
    vehicle_age = max(0, current_year - year)
    km_driven = max(0.0, float(car_specs.get("km_driven", 0.0)))
    engine_cc = float(car_specs.get("engine", 1200.0))
    seats = float(car_specs.get("seats", 5.0))
    fuel = str(car_specs.get("fuel", "Petrol"))

    segment = segment_override or infer_vehicle_segment(name, engine_cc=engine_cc, seats=seats)
    matched = df_rates[df_rates["segment"].str.lower() == segment.lower()]
    if matched.empty:
        matched = df_rates.iloc[[0]]
    row = matched.iloc[0]

    fuel_mult = _fuel_multiplier(fuel)
    engine_mult = _engine_multiplier(engine_cc)
    combined_mult = round(fuel_mult * engine_mult, 3)

    # Core allowances
    base_service = float(row["base_annual_service"]) * fuel_mult * engine_mult
    age_allowance = float(row["age_rate_per_year"]) * min(vehicle_age, 20)
    mileage_allowance = float(row["mileage_rate_per_10k_km"]) * (min(km_driven, 350_000.0) / 10_000.0)

    # Wear factor scales tyre/brake/suspension/other reserves gently with age & km
    wear_factor = 1.0 + min(0.65, (vehicle_age * 0.03) + (km_driven / 100_000.0) * 0.25)

    categories = [
        ("Regular Servicing", base_service + 0.30 * age_allowance),
        ("Tyres", float(row["tyres_annual_reserve"]) * wear_factor),
        ("Brakes", float(row["brakes_annual_reserve"]) * wear_factor),
        ("Battery", float(row["battery_annual_reserve"]) * (1.0 + min(0.30, vehicle_age * 0.02))),
        ("Suspension", float(row["suspension_annual_reserve"]) * wear_factor + 0.35 * mileage_allowance),
        ("Other Repair Allowance", float(row["other_repair_reserve"]) + 0.70 * age_allowance + 0.65 * mileage_allowance),
    ]

    uncertainty = float(row.get("uncertainty_pct", 0.20))
    uncertainty = min(max(uncertainty, 0.05), 0.50)

    breakdown: List[Dict[str, Any]] = []
    total_mid = 0.0
    total_min = 0.0
    total_max = 0.0

    for cat_name, mid_val in categories:
        mid_rounded = round(max(0.0, mid_val), 2)
        min_val = round(mid_rounded * (1.0 - uncertainty), 2)
        max_val = round(mid_rounded * (1.0 + uncertainty), 2)
        breakdown.append(
            {
                "category": cat_name,
                "min_cost": min_val,
                "mid_cost": mid_rounded,
                "max_cost": max_val,
            }
        )
        total_mid += mid_rounded
        total_min += min_val
        total_max += max_val

    return {
        "segment": segment,
        "annual_min": round(total_min, 2),
        "annual_mid": round(total_mid, 2),
        "annual_max": round(total_max, 2),
        "monthly_min": round(total_min / 12.0, 2),
        "monthly_mid": round(total_mid / 12.0, 2),
        "monthly_max": round(total_max / 12.0, 2),
        "breakdown": breakdown,
        "cost_contributors": {
            "vehicle_age_years": vehicle_age,
            "km_driven": km_driven,
            "engine_cc": engine_cc,
            "fuel_type": fuel,
            "fuel_multiplier": fuel_mult,
            "engine_multiplier": engine_mult,
            "combined_spec_multiplier": combined_mult,
            "wear_factor": round(wear_factor, 3),
        },
        "assumptions_note": (
            "Illustrative prototype assumptions based on configurable segment rate cards "
            "(not verified workshop quotations). Edit data/maintenance_rates.csv or adjust rates "
            "in the UI to match local garage or authorised service-centre quotes."
        ),
    }

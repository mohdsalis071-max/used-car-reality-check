"""Unit tests for configurable maintenance cost estimation."""

from datetime import datetime

from modules.maintenance_estimator import estimate_maintenance_costs, load_maintenance_rates


def test_load_maintenance_rates_has_all_segments():
    df = load_maintenance_rates()
    segments = set(df["segment"].tolist())
    assert {"Hatchback", "Sedan", "SUV"}.issubset(segments)


def test_maintenance_ranges_and_categories():
    car = {
        "name": "Honda City i-VTEC",
        "year": datetime.now().year - 5,
        "km_driven": 60000,
        "fuel": "Petrol",
        "engine": 1498,
        "seats": 5,
    }
    est = estimate_maintenance_costs(car)
    assert est["segment"] == "Sedan"
    assert len(est["breakdown"]) == 6
    assert 0 < est["annual_min"] < est["annual_mid"] < est["annual_max"]
    assert est["monthly_min"] < est["monthly_mid"] < est["monthly_max"]


def test_suv_diesel_higher_than_hatchback_petrol():
    year = datetime.now().year - 4
    hatch = estimate_maintenance_costs(
        {"name": "Maruti Swift", "year": year, "km_driven": 40000, "fuel": "Petrol", "engine": 1197, "seats": 5}
    )
    suv = estimate_maintenance_costs(
        {"name": "Toyota Fortuner", "year": year, "km_driven": 40000, "fuel": "Diesel", "engine": 2755, "seats": 7}
    )
    assert suv["annual_mid"] > hatch["annual_mid"]

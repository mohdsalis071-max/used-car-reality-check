"""Unit tests for data loading, validation, and cleaning."""

import numpy as np
import pandas as pd
import pytest

from modules.data_loader import (
    clean_car_dataset,
    extract_numeric_value,
    infer_vehicle_segment,
    validate_columns,
    validate_single_car_input,
)


def test_extract_numeric_value_with_units():
    assert extract_numeric_value("21.1 kmpl") == pytest.approx(21.1)
    assert extract_numeric_value("1248 CC") == pytest.approx(1248.0)
    assert extract_numeric_value("74.02 bhp") == pytest.approx(74.02)
    assert np.isnan(extract_numeric_value("bhp"))
    assert np.isnan(extract_numeric_value(None))


def test_validate_columns_detects_missing():
    df = pd.DataFrame({"name": ["Swift"], "year": [2018]})
    ok, missing = validate_columns(df)
    assert not ok
    assert "selling_price" in missing


def test_clean_car_dataset_removes_duplicates_and_invalid_prices():
    raw = pd.DataFrame(
        [
            {
                "name": "Maruti Swift VXI",
                "year": 2018,
                "selling_price": 450000,
                "km_driven": 40000,
                "fuel": "Petrol",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
                "mileage": "21.2 kmpl",
                "engine": "1197 CC",
                "max_power": "81.8 bhp",
                "seats": 5,
            },
            # Exact duplicate
            {
                "name": "Maruti Swift VXI",
                "year": 2018,
                "selling_price": 450000,
                "km_driven": 40000,
                "fuel": "Petrol",
                "seller_type": "Individual",
                "transmission": "Manual",
                "owner": "First Owner",
                "mileage": "21.2 kmpl",
                "engine": "1197 CC",
                "max_power": "81.8 bhp",
                "seats": 5,
            },
            # Invalid non-positive price
            {
                "name": "Hyundai i20",
                "year": 2017,
                "selling_price": -100,
                "km_driven": 50000,
                "fuel": "Petrol",
                "seller_type": "Dealer",
                "transmission": "Manual",
                "owner": "First Owner",
                "mileage": "18.6 kmpl",
                "engine": "1197 CC",
                "max_power": "82 bhp",
                "seats": 5,
            },
        ]
    )
    cleaned, stats = clean_car_dataset(raw)
    assert stats["duplicates_removed"] == 1
    assert stats["invalid_rows_removed"] == 1
    assert len(cleaned) == 1
    assert cleaned.loc[0, "mileage"] == pytest.approx(21.2)
    assert cleaned.loc[0, "engine"] == pytest.approx(1197.0)
    assert cleaned.loc[0, "max_power"] == pytest.approx(81.8)


def test_infer_vehicle_segment():
    assert infer_vehicle_segment("Toyota Fortuner 4x2", 2755, 7) == "SUV"
    assert infer_vehicle_segment("Honda City i-VTEC", 1498, 5) == "Sedan"
    assert infer_vehicle_segment("Maruti Swift VXI", 1197, 5) == "Hatchback"


def test_validate_single_car_input_rejects_nan_and_negative_km():
    valid_car = {
        "name": "Maruti Swift VXI",
        "year": 2018,
        "km_driven": 40000,
        "fuel": "Petrol",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
        "mileage": 21.0,
        "engine": 1197,
        "max_power": 82,
        "seats": 5,
    }
    ok, issues = validate_single_car_input(valid_car)
    assert ok and not issues

    bad_car = dict(valid_car, km_driven=-100, mileage=float("nan"), year=2099)
    ok_bad, issues_bad = validate_single_car_input(bad_car)
    assert not ok_bad
    assert len(issues_bad) >= 3

import pytest

from app import _parse_saved_cars_export


def test_parse_saved_cars_export_accepts_valid_listing():
    payload = {
        "version": 1,
        "cars": [{
            "id": "car-1",
            "name": "Honda City VX",
            "year": 2018,
            "km": 45000,
            "price": 450000,
            "fuel": "Petrol",
            "transmission": "Manual",
        }],
    }

    cars = _parse_saved_cars_export(payload)

    assert cars == [{
        "id": "car-1",
        "name": "Honda City VX",
        "year": 2018,
        "km": 45000.0,
        "price": 450000.0,
        "fuel": "Petrol",
        "transmission": "Manual",
    }]


def test_parse_saved_cars_export_rejects_non_string_fuel():
    payload = {
        "version": 1,
        "cars": [{
            "id": "car-1",
            "name": "Honda City VX",
            "year": 2018,
            "km": 45000,
            "price": 450000,
            "fuel": ["Petrol"],
            "transmission": "Manual",
        }],
    }

    with pytest.raises(ValueError, match="unsupported fuel"):
        _parse_saved_cars_export(payload)


def test_parse_saved_cars_export_rejects_duplicate_ids():
    car = {
        "id": "car-1",
        "name": "Honda City VX",
        "year": 2018,
        "km": 45000,
        "price": 450000,
        "fuel": "Petrol",
        "transmission": "Manual",
    }

    with pytest.raises(ValueError, match="duplicate ID"):
        _parse_saved_cars_export({"version": 1, "cars": [car, car.copy()]})

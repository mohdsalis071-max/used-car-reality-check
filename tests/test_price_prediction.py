"""Unit tests for ML price prediction training, saving, loading, and inference."""

import pandas as pd
import pytest

from modules.data_loader import clean_car_dataset
from modules.price_predictor import load_model_bundle, predict_fair_price, train_and_save_model


def _sample_dataframe(n: int = 30) -> pd.DataFrame:
    rows = []
    for i in range(n):
        year = 2012 + (i % 10)
        km = 20000 + (i * 3000)
        is_suv = i % 3 == 0
        rows.append(
            {
                "name": "Hyundai Creta SX" if is_suv else "Maruti Swift VXI",
                "year": year,
                "selling_price": (750000 if is_suv else 350000) + (year - 2012) * 35000 - km * 0.8,
                "km_driven": km,
                "fuel": "Diesel" if is_suv else "Petrol",
                "seller_type": "Dealer" if i % 2 == 0 else "Individual",
                "transmission": "Automatic" if is_suv else "Manual",
                "owner": "First Owner",
                "mileage": "17.0 kmpl" if is_suv else "21.0 kmpl",
                "engine": "1582 CC" if is_suv else "1197 CC",
                "max_power": "126 bhp" if is_suv else "82 bhp",
                "seats": 5,
            }
        )
    cleaned, _ = clean_car_dataset(pd.DataFrame(rows))
    return cleaned


def test_train_save_load_and_predict(tmp_path):
    df = _sample_dataframe(30)
    model_path = tmp_path / "car_price_model.joblib"
    bundle = train_and_save_model(df, model_path=model_path)

    assert model_path.exists()
    assert bundle["metrics"]["train_size"] + bundle["metrics"]["test_size"] == len(df)
    assert bundle["metrics"]["mae"] >= 0

    loaded = load_model_bundle(model_path)
    known_car = {
        "name": "Maruti Swift VXI",
        "year": 2019,
        "km_driven": 35000,
        "fuel": "Petrol",
        "seller_type": "Individual",
        "transmission": "Manual",
        "owner": "First Owner",
        "mileage": 21.0,
        "engine": 1197,
        "max_power": 82,
        "seats": 5,
    }
    pred = predict_fair_price(known_car, loaded)
    assert pred["predicted_price"] > 0
    assert pred["indicative_low"] <= pred["predicted_price"] <= pred["indicative_high"]
    assert pred["is_known_model"] is True

    unseen_car = dict(known_car, name="Unseen Prototype Car 9000")
    pred_unseen = predict_fair_price(unseen_car, loaded)
    assert pred_unseen["is_known_model"] is False


def test_invalid_car_input_raises(tmp_path):
    df = _sample_dataframe(20)
    model_path = tmp_path / "car_price_model.joblib"
    bundle = train_and_save_model(df, model_path=model_path)

    with pytest.raises(ValueError):
        predict_fair_price({"name": "Maruti Swift VXI"}, bundle)

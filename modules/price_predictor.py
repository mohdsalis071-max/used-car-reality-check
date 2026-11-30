"""Machine learning fair-price prediction and anomaly-model training/inference module."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from modules.data_loader import (
    BASE_DIR,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)

DEFAULT_MODEL_PATH = BASE_DIR / "models" / "car_price_model.joblib"


def build_price_pipeline(random_state: int = 42) -> Pipeline:
    """Create the scikit-learn Pipeline with ColumnTransformer and RandomForestRegressor."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    regressor = RandomForestRegressor(
        n_estimators=200,
        random_state=random_state,
        min_samples_leaf=2,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def _compute_grouped_feature_importances(pipeline: Pipeline) -> List[Dict[str, Any]]:
    """Aggregate OneHotEncoded RandomForest feature importances back to original input features."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor: RandomForestRegressor = pipeline.named_steps["regressor"]
    importances = regressor.feature_importances_

    try:
        feature_names = preprocessor.get_feature_names_out()
    except Exception:
        return []

    grouped: Dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for fname, imp in zip(feature_names, importances):
        if fname.startswith("num__"):
            orig = fname.replace("num__", "", 1)
            if orig in grouped:
                grouped[orig] += float(imp)
        elif fname.startswith("cat__"):
            rest = fname.replace("cat__", "", 1)
            matched = False
            for col in CATEGORICAL_FEATURES:
                if rest.startswith(f"{col}_"):
                    grouped[col] += float(imp)
                    matched = True
                    break
            if not matched:
                grouped[rest] = grouped.get(rest, 0.0) + float(imp)

    total = sum(grouped.values()) or 1.0
    result = [
        {"feature": feat, "importance": round(val / total, 4), "importance_pct": round((val / total) * 100, 2)}
        for feat, val in grouped.items()
    ]
    result.sort(key=lambda item: item["importance"], reverse=True)
    return result


def _build_anomaly_detector(X_train: pd.DataFrame, random_state: int = 42) -> Pipeline:
    """Fit an IsolationForest on numeric vehicle specs + age + km_per_year (training split only)."""
    current_year = datetime.now().year
    df_anom = pd.DataFrame()
    df_anom["age"] = np.maximum(1, current_year - X_train["year"].astype(float))
    df_anom["km_driven"] = X_train["km_driven"].astype(float)
    df_anom["km_per_year"] = df_anom["km_driven"] / df_anom["age"]
    df_anom["mileage"] = X_train["mileage"].astype(float)
    df_anom["engine"] = X_train["engine"].astype(float)
    df_anom["max_power"] = X_train["max_power"].astype(float)
    df_anom["seats"] = X_train["seats"].astype(float)

    anom_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("iforest", IsolationForest(contamination=0.05, random_state=random_state)),
        ]
    )
    anom_pipeline.fit(df_anom)
    return anom_pipeline


def _compute_model_defaults(cleaned_df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Compute typical specs per car model name for auto-filling the Streamlit form."""
    global_mileage = float(np.nanmedian(cleaned_df["mileage"]))
    global_engine = float(np.nanmedian(cleaned_df["engine"]))
    global_power = float(np.nanmedian(cleaned_df["max_power"]))

    defaults: Dict[str, Dict[str, Any]] = {}
    for name, grp in cleaned_df.groupby("name", sort=False):
        fuel_mode = grp["fuel"].mode()
        trans_mode = grp["transmission"].mode()
        seats_mode = grp["seats"].dropna().mode()

        mileage_val = float(grp["mileage"].median()) if grp["mileage"].notna().any() else global_mileage
        engine_val = float(grp["engine"].median()) if grp["engine"].notna().any() else global_engine
        power_val = float(grp["max_power"].median()) if grp["max_power"].notna().any() else global_power
        seats_val = int(seats_mode.iloc[0]) if not seats_mode.empty else 5
        year_val = int(round(float(grp["year"].median())))
        price_val = int(round(float(grp["selling_price"].median()), -3))

        defaults[str(name)] = {
            "fuel": str(fuel_mode.iloc[0]) if not fuel_mode.empty else "Petrol",
            "transmission": str(trans_mode.iloc[0]) if not trans_mode.empty else "Manual",
            "mileage": round(mileage_val, 1),
            "engine": round(engine_val, 0),
            "max_power": round(power_val, 1),
            "seats": seats_val,
            "year": year_val,
            "median_price": max(50_000, price_val),
        }
    return defaults


def train_and_save_model(
    cleaned_df: pd.DataFrame,
    model_path: Optional[Path | str] = None,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train RandomForestRegressor & IsolationForest on train split, evaluate on test split, and save bundle."""
    if len(cleaned_df) < 10:
        raise ValueError("At least 10 valid rows are required to train and evaluate the model.")

    X = cleaned_df[FEATURE_COLUMNS].copy()
    y = cleaned_df[TARGET_COLUMN].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    pipeline = build_price_pipeline(random_state=random_state)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    r2 = float(r2_score(y_test, y_pred))

    anomaly_pipeline = _build_anomaly_detector(X_train, random_state=random_state)

    current_year = datetime.now().year
    train_ages = np.maximum(1, current_year - X_train["year"].astype(float))
    train_km_per_year = X_train["km_driven"].astype(float) / train_ages

    sample_count = min(400, len(y_test))
    eval_sample = pd.DataFrame(
        {
            "actual_price": y_test.iloc[:sample_count].values,
            "predicted_price": y_pred[:sample_count],
        }
    )

    bundle: Dict[str, Any] = {
        "pipeline": pipeline,
        "anomaly_pipeline": anomaly_pipeline,
        "metrics": {
            "mae": mae,
            "rmse": rmse,
            "r2": r2,
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "total_records": int(len(cleaned_df)),
        },
        "feature_importances": _compute_grouped_feature_importances(pipeline),
        "known_models": sorted(cleaned_df["name"].dropna().unique().tolist()),
        "model_defaults": _compute_model_defaults(cleaned_df),
        "category_options": {
            col: sorted(cleaned_df[col].dropna().unique().tolist())
            for col in ["fuel", "seller_type", "transmission", "owner"]
        },
        "dataset_stats": {
            "year_min": int(cleaned_df["year"].min()),
            "year_max": int(cleaned_df["year"].max()),
            "seats_options": sorted(cleaned_df["seats"].dropna().astype(int).unique().tolist()),
            "median_km_per_year": float(np.nanmedian(train_km_per_year)),
            "p95_km_per_year": float(np.nanpercentile(train_km_per_year, 95)),
            "p05_km_per_year": float(np.nanpercentile(train_km_per_year, 5)),
            "median_mileage": float(np.nanmedian(X_train["mileage"])),
            "median_engine": float(np.nanmedian(X_train["engine"])),
            "median_max_power": float(np.nanmedian(X_train["max_power"])),
        },
        "eval_sample": eval_sample.to_dict(orient="list"),
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "feature_columns": FEATURE_COLUMNS,
    }

    target_path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    target_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target_path)
    return bundle


def load_model_bundle(model_path: Optional[Path | str] = None) -> Dict[str, Any]:
    """Load and validate the saved model bundle from disk."""
    path = Path(model_path) if model_path is not None else DEFAULT_MODEL_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{path}'. Run train_model.py or train from the Dashboard."
        )

    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("Saved model file is corrupted or missing the prediction pipeline.")
    return bundle


def validate_car_input(car_specs: Dict[str, Any]) -> pd.DataFrame:
    """Validate and format a single vehicle input dictionary into a 1-row DataFrame matching training columns."""
    missing = [col for col in FEATURE_COLUMNS if col not in car_specs]
    if missing:
        raise ValueError(f"Missing required car input fields: {', '.join(missing)}")

    row: Dict[str, Any] = {}
    for col in CATEGORICAL_FEATURES:
        val = str(car_specs[col]).strip()
        if not val:
            raise ValueError(f"Field '{col}' cannot be empty.")
        row[col] = val

    for col in NUMERIC_FEATURES:
        try:
            num = float(car_specs[col])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Field '{col}' must be a valid number.") from exc
        if not np.isfinite(num):
            raise ValueError(f"Field '{col}' must be a finite number.")
        row[col] = num

    return pd.DataFrame([row], columns=FEATURE_COLUMNS)


def predict_fair_price(
    car_specs: Dict[str, Any],
    model_bundle: Dict[str, Any],
) -> Dict[str, Any]:
    """Predict fair market price, indicative error range, and model familiarity flag."""
    input_df = validate_car_input(car_specs)
    pipeline: Pipeline = model_bundle["pipeline"]

    predicted_price = float(pipeline.predict(input_df)[0])
    predicted_price = max(0.0, predicted_price)

    mae = float(model_bundle.get("metrics", {}).get("mae", 0.0))
    lower_bound = max(0.0, predicted_price - mae)
    upper_bound = predicted_price + mae

    known_models = set(model_bundle.get("known_models", []))
    is_known_model = str(car_specs["name"]).strip() in known_models

    # Optional IsolationForest anomaly check
    anomaly_flag = False
    anomaly_score: Optional[float] = None
    anom_pipeline = model_bundle.get("anomaly_pipeline")
    if anom_pipeline is not None:
        current_year = datetime.now().year
        age = max(1.0, float(current_year - float(car_specs["year"])))
        km_driven = max(0.0, float(car_specs["km_driven"]))
        anom_df = pd.DataFrame(
            [
                {
                    "age": age,
                    "km_driven": km_driven,
                    "km_per_year": km_driven / age,
                    "mileage": float(car_specs["mileage"]),
                    "engine": float(car_specs["engine"]),
                    "max_power": float(car_specs["max_power"]),
                    "seats": float(car_specs["seats"]),
                }
            ]
        )
        pred_label = int(anom_pipeline.predict(anom_df)[0])
        anomaly_flag = pred_label == -1
        try:
            anomaly_score = float(anom_pipeline.decision_function(anom_df)[0])
        except Exception:
            anomaly_score = None

    return {
        "predicted_price": round(predicted_price, 2),
        "indicative_low": round(lower_bound, 2),
        "indicative_high": round(upper_bound, 2),
        "mae_used": round(mae, 2),
        "is_known_model": is_known_model,
        "top_price_factors": model_bundle.get("feature_importances", [])[:5],
        "anomaly_detected": anomaly_flag,
        "anomaly_score": anomaly_score,
    }

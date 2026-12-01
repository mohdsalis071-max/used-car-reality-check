# USED-CAR REALITY CHECK

**Tagline:** *Know the car before you buy the car.*

An AI-powered used-car evaluation platform for first-time used-car buyers in India. Built with Python, Streamlit, Scikit-learn, Plotly, and ReportLab.

---

## Problem Statement

First-time used-car buyers in India often struggle to verify whether a seller's asking price is fair, whether the vehicle's age and odometer reading are consistent, and how much annual maintenance the car may require after purchase. **USED-CAR REALITY CHECK** combines machine-learning valuation, rule-based and ML anomaly screening, configurable maintenance forecasting, plain-English explanations, and downloadable PDF reports in one dashboard.

## Features

1. **Fair Market Price Estimation:** Trains a `RandomForestRegressor` (`n_estimators=200`, `min_samples_leaf=2`, `random_state=42`) inside a leakage-free Scikit-learn `Pipeline` (`ColumnTransformer` + `SimpleImputer` + `OneHotEncoder`). Displays predicted fair price in ₹ and an indicative range based on historical test MAE.
2. **Red-Flag & Anomaly Detection:** Screens for suspiciously low asking prices, overpriced listings, unusual annual mileage (`km_per_year`), negative/extreme odometer readings, future/invalid manufacturing years, multiple previous owners, unseen car models, and `IsolationForest` specification anomalies.
3. **Maintenance Cost Estimator:** Estimates annual and monthly maintenance ranges across 6 categories (Regular Servicing, Tyres, Brakes, Battery, Suspension, Other Repair Allowance) using an editable rate card (`data/maintenance_rates.csv`) for Hatchbacks, Sedans, and SUVs.
4. **Explainable AI (Deterministic Plain-English):** Explains every valuation, red flag, mileage pattern, and maintenance driver in clear language without hallucinating vehicle history.
5. **Two-Car Comparison:** Side-by-side comparison of two vehicles across fair price, asking price, age, mileage, ownership, maintenance, and risk flags.
6. **Model Insights:** Displays train/test split sizes, MAE, RMSE, R², grouped feature importances, Actual vs Predicted scatter plot, and residual distribution.
7. **Buyer Inspection Checklist & PDF Report:** Interactive user-confirmed checklist and one-click ReportLab PDF export (`Download Vehicle Evaluation Report`).
8. **Saved-Car Shortlist:** Save listing details for the active Streamlit session, compare two saved cars side by side, and import/export a JSON backup.

## Technology Stack

- **Language:** Python 3.10+
- **Frontend & Visualisation:** Streamlit, Plotly, Matplotlib, custom HTML/CSS
- **Data & ML:** Pandas, NumPy, Scikit-learn (`RandomForestRegressor`, `IsolationForest`), Joblib
- **PDF Reporting:** ReportLab
- **Testing:** Pytest

## Project Folder Structure

```text
used-car-reality-check/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── data/
│   ├── Car details v3.csv          # Place CarDekho dataset here (or upload in UI)
│   └── maintenance_rates.csv       # Configurable prototype maintenance rate card
├── models/
│   └── car_price_model.joblib      # Generated after running train_model.py or UI training
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── price_predictor.py
│   ├── red_flag_detector.py
│   ├── maintenance_estimator.py
│   ├── explanation_generator.py
│   └── report_generator.py
└── tests/
    ├── test_data_processing.py
    ├── test_price_prediction.py
    ├── test_red_flags.py
    └── test_maintenance.py
```

## Dataset Instructions

1. Download the **CarDekho Car Details V3** dataset (`Car details v3.csv`).
2. Place it at:
   `data/Car details v3.csv`
   *(Alternatively, launch the Streamlit app and upload the CSV directly from the Dashboard.)*

## Installation & Running on Windows (VS Code PowerShell)

```powershell
# 1. Navigate to the project folder
cd used-car-reality-check

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train the ML model (requires data/Car details v3.csv)
python train_model.py

# 5. Run unit tests
pytest

# 6. Launch the Streamlit application
streamlit run app.py

```

Open **Saved Cars** from the Streamlit navigation to add listings and compare two at a time. Shortlist data stays in the active Streamlit session; download a JSON backup to keep it between sessions, then upload that backup when needed.

## Machine Learning Approach & Evaluation Metrics

- **Preprocessing:** Duplicate removal, unit extraction (`kmpl`, `CC`, `bhp`), removal of non-positive `selling_price`, `train_test_split` (`test_size=0.2`, `random_state=42`). Imputation (`SimpleImputer`) and encoding (`OneHotEncoder(handle_unknown="ignore")`) are fit strictly inside the training pipeline to prevent data leakage.
- **Metrics Reported:** Mean Absolute Error (MAE), Root Mean Squared Error (RMSE), and R² Score computed on the held-out test set.

## Limitations & Disclaimer

- Predictions reflect historical CarDekho listing patterns and do not account for physical condition, accident history, or regional price fluctuations.
- Indicative price ranges use historical test MAE as a guide, not a formal confidence interval.
- Maintenance estimates are illustrative prototype assumptions, not verified workshop quotations.
- The app does **not** verify RC records, insurance claims, service history, or odometer authenticity.

## Future Enhancements

- Integration with regional price indices and city-level demand adjustments.
- Support for verified service-record parsing and OBD-II diagnostic summary import.

"""USED-CAR REALITY CHECK — Streamlit Application."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.data_loader import (
    DEFAULT_DATASET_PATH,
    clean_car_dataset,
    load_and_clean_dataset,
)
from modules.explanation_generator import generate_explanations
from modules.maintenance_estimator import (
    DEFAULT_RATES_PATH,
    estimate_maintenance_costs,
    load_maintenance_rates,
)
from modules.price_predictor import (
    DEFAULT_MODEL_PATH,
    load_model_bundle,
    predict_fair_price,
    train_and_save_model,
)
from modules.red_flag_detector import detect_red_flags
from modules.report_generator import generate_evaluation_pdf

st.set_page_config(
    page_title="USED-CAR REALITY CHECK",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Automotive Dashboard Styling
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F4F7FB;
        color: #0F172A;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    h1, h2, h3, h4 {
        color: #0F2744 !important;
        font-family: 'Inter', 'Segoe UI', sans-serif;
        font-weight: 700;
    }
    .hero-card {
        background: linear-gradient(135deg, #0F2744 0%, #1D4ED8 65%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.75rem 2.1rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 8px 24px rgba(15, 39, 68, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.12);
    }
    .hero-card h1 {
        color: #FFFFFF !important;
        margin: 0;
        font-size: 2rem;
        letter-spacing: 0.4px;
    }
    .hero-card p {
        color: #E0F2FE;
        margin: 0.45rem 0 0 0;
        font-size: 1.05rem;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 1rem 1.15rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    div[data-testid="stMetricLabel"] {
        color: #475569 !important;
        font-weight: 600;
    }
    div[data-testid="stMetricValue"] {
        color: #0F2744 !important;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.15s ease-in-out;
    }
    .badge-green {
        display: inline-block;
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #BBF7D0;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .badge-amber {
        display: inline-block;
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .badge-red {
        display: inline-block;
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FECACA;
        padding: 0.3rem 0.85rem;
        border-radius: 999px;
        font-weight: 600;
        font-size: 0.88rem;
    }
    .flag-box {
        border-left: 4px solid #CBD5E1;
        border-radius: 10px;
        padding: 0.95rem 1.15rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04);
        color: #1E293B;
    }
    .flag-High {
        background-color: #FEF2F2;
        border-left-color: #DC2626;
    }
    .flag-Medium {
        background-color: #FFFBEB;
        border-left-color: #D97706;
    }
    .flag-Low {
        background-color: #EFF6FF;
        border-left-color: #2563EB;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


DEFAULT_CHECKLIST_LABELS: List[str] = [
    "Registration Certificate (RC) verified",
    "Insurance documents checked",
    "Service history checked",
    "Engine inspection completed",
    "Test drive completed",
    "Tyres inspected",
    "Odometer reading checked",
    "Accident damage inspection completed",
    "Independent mechanic inspection completed",
]


def _init_session_state() -> None:
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "Dashboard"
    if "checklist" not in st.session_state:
        st.session_state["checklist"] = {label: False for label in DEFAULT_CHECKLIST_LABELS}
    if "rates_df" not in st.session_state:
        st.session_state["rates_df"] = load_maintenance_rates()


@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(mtime: float) -> Optional[Dict[str, Any]]:
    """Load saved model bundle, keyed by file modification time so retraining invalidates cache."""
    if not DEFAULT_MODEL_PATH.exists():
        return None
    try:
        return load_model_bundle(DEFAULT_MODEL_PATH)
    except Exception:
        return None


def _get_model_bundle() -> Optional[Dict[str, Any]]:
    if not DEFAULT_MODEL_PATH.exists():
        return None
    mtime = DEFAULT_MODEL_PATH.stat().st_mtime
    return get_cached_model_bundle(mtime)


def _fmt_inr(amount: float) -> str:
    return f"₹{amount:,.0f}"


def _badge_html(label: str) -> str:
    lower = label.lower()
    if any(k in lower for k in ["low risk", "fairly priced", "reasonable"]):
        cls = "badge-green"
    elif any(k in lower for k in ["high risk", "suspiciously", "invalid"]):
        cls = "badge-red"
    else:
        cls = "badge-amber"
    return f'<span class="{cls}">{label}</span>'


def _render_setup_panel() -> None:
    """Dataset upload and model training UI when dataset or model is missing or user wants to retrain."""
    st.subheader("Dataset & Model Training Setup")
    dataset_exists = DEFAULT_DATASET_PATH.exists()
    model_exists = DEFAULT_MODEL_PATH.exists()

    if not dataset_exists:
        st.warning(
            "Dataset `data/Car details v3.csv` was not found. Upload the CarDekho Car Details V3 CSV file below "
            "to train the fair-price prediction model. The application does not generate fake training data."
        )

    uploaded = st.file_uploader(
        "Upload CarDekho Dataset (Car details v3.csv)",
        type=["csv"],
        key="dataset_uploader",
    )
    if uploaded is not None:
        try:
            raw_df = pd.read_csv(uploaded)
            cleaned_df, stats = clean_car_dataset(raw_df)
            DEFAULT_DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)
            raw_df.to_csv(DEFAULT_DATASET_PATH, index=False)
            st.success(
                f"Saved dataset to `{DEFAULT_DATASET_PATH}` ({stats['final_rows']:,} valid rows after cleaning)."
            )
            dataset_exists = True
        except Exception as exc:
            st.error(f"Uploaded CSV failed validation: {exc}")

    if dataset_exists:
        btn_label = "Retrain Fair-Price Model" if model_exists else "Train Fair-Price Model Now"
        if st.button(btn_label, type="primary"):
            with st.spinner("Cleaning dataset and training RandomForestRegressor + IsolationForest..."):
                try:
                    cleaned_df, stats = load_and_clean_dataset(DEFAULT_DATASET_PATH)
                    bundle = train_and_save_model(cleaned_df, DEFAULT_MODEL_PATH)
                    get_cached_model_bundle.clear()
                    st.success(
                        f"Model trained on {bundle['metrics']['train_size']:,} rows and saved! "
                        f"Test MAE: {_fmt_inr(bundle['metrics']['mae'])} | R²: {bundle['metrics']['r2']:.3f}"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")


def _car_input_form(
    prefix: str,
    model_bundle: Dict[str, Any],
    default_year: int = 2018,
    default_km: int = 45000,
    default_asking: int = 450000,
) -> Dict[str, Any]:
    """Render reusable vehicle specification inputs."""
    known_models = model_bundle.get("known_models", [])
    model_defaults = model_bundle.get("model_defaults", {})
    cat_opts = model_bundle.get("category_options", {})
    stats = model_bundle.get("dataset_stats", {})
    current_year = datetime.now().year

    fuel_opts = cat_opts.get("fuel", ["Petrol", "Diesel", "CNG", "LPG", "Electric"])
    trans_opts = cat_opts.get("transmission", ["Manual", "Automatic"])
    seats_opts = stats.get("seats_options", [4, 5, 6, 7, 8])

    use_custom_name = st.checkbox(
        "Enter a custom car model name (not in dropdown)",
        value=False,
        key=f"{prefix}_custom_toggle",
    )
    if use_custom_name or not known_models:
        car_name = st.text_input(
            "Car Model Name",
            value=known_models[0] if known_models else "Maruti Swift Dzire VXI",
            key=f"{prefix}_name_text",
        )
    else:
        car_name = st.selectbox(
            "Car Model (searchable)",
            options=known_models,
            index=0,
            key=f"{prefix}_name_select",
        )

    # Auto-fill specs from dataset whenever the selected car model changes
    prev_key = f"{prefix}_prev_model"
    if not use_custom_name and car_name in model_defaults and st.session_state.get(prev_key) != car_name:
        md = model_defaults[car_name]
        st.session_state[f"{prefix}_year"] = min(max(1985, int(md["year"])), current_year)
        if md["fuel"] in fuel_opts:
            st.session_state[f"{prefix}_fuel"] = md["fuel"]
        if md["transmission"] in trans_opts:
            st.session_state[f"{prefix}_transmission"] = md["transmission"]
        st.session_state[f"{prefix}_mileage"] = float(min(max(1.0, float(md["mileage"])), 60.0))
        st.session_state[f"{prefix}_engine"] = float(min(max(500.0, float(md["engine"])), 6000.0))
        st.session_state[f"{prefix}_power"] = float(min(max(20.0, float(md["max_power"])), 600.0))
        if md["seats"] in seats_opts:
            st.session_state[f"{prefix}_seats"] = md["seats"]
        st.session_state[f"{prefix}_asking"] = int(md.get("median_price", default_asking))
        st.session_state[prev_key] = car_name

    if not use_custom_name and car_name in model_defaults:
        st.caption(
            f"Auto-filled typical dataset specs for **{car_name}** (Fuel, Transmission, Mileage, Engine CC, BHP, Seats). "
            "Adjust any field—especially **Asking Price**, **Year**, and **Kilometres Driven**—to match the listing."
        )

    # Ensure widget defaults exist in session_state to avoid Streamlit default-vs-session warnings
    st.session_state.setdefault(f"{prefix}_year", min(default_year, current_year))
    st.session_state.setdefault(f"{prefix}_fuel", fuel_opts[0])
    st.session_state.setdefault(f"{prefix}_mileage", float(round(stats.get("median_mileage", 19.0), 1)))
    st.session_state.setdefault(f"{prefix}_km", default_km)
    st.session_state.setdefault(f"{prefix}_transmission", trans_opts[0])
    st.session_state.setdefault(f"{prefix}_engine", float(round(stats.get("median_engine", 1197.0), 0)))
    st.session_state.setdefault(f"{prefix}_power", float(round(stats.get("median_max_power", 82.0), 1)))
    st.session_state.setdefault(f"{prefix}_seats", 5 if 5 in seats_opts else seats_opts[0])
    st.session_state.setdefault(f"{prefix}_asking", default_asking)

    c1, c2, c3 = st.columns(3)
    with c1:
        year = st.number_input(
            "Manufacturing Year",
            min_value=1985,
            max_value=current_year + 2,
            step=1,
            key=f"{prefix}_year",
        )
        fuel = st.selectbox(
            "Fuel Type",
            options=fuel_opts,
            key=f"{prefix}_fuel",
        )
        mileage = st.number_input(
            "Mileage (kmpl)",
            min_value=1.0,
            max_value=60.0,
            step=0.5,
            key=f"{prefix}_mileage",
        )

    with c2:
        km_driven = st.number_input(
            "Kilometres Driven",
            min_value=-1000,
            max_value=1_000_000,
            step=1000,
            key=f"{prefix}_km",
        )
        transmission = st.selectbox(
            "Transmission",
            options=trans_opts,
            key=f"{prefix}_transmission",
        )
        engine = st.number_input(
            "Engine Capacity (CC)",
            min_value=500.0,
            max_value=6000.0,
            step=50.0,
            key=f"{prefix}_engine",
        )

    with c3:
        seller_type = st.selectbox(
            "Seller Type",
            options=cat_opts.get("seller_type", ["Individual", "Dealer", "Trustmark Dealer"]),
            key=f"{prefix}_seller",
        )
        owner = st.selectbox(
            "Previous Ownership",
            options=cat_opts.get(
                "owner",
                ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"],
            ),
            key=f"{prefix}_owner",
        )
        max_power = st.number_input(
            "Maximum Power (bhp)",
            min_value=20.0,
            max_value=600.0,
            step=1.0,
            key=f"{prefix}_power",
        )

    c4, c5 = st.columns(2)
    with c4:
        seats = st.selectbox("Number of Seats", options=seats_opts, key=f"{prefix}_seats")
    with c5:
        asking_price = st.number_input(
            "Seller's Asking Price (₹)",
            min_value=0,
            max_value=50_000_000,
            step=10_000,
            key=f"{prefix}_asking",
        )

    specs = {
        "name": car_name,
        "year": int(year),
        "km_driven": float(km_driven),
        "fuel": fuel,
        "seller_type": seller_type,
        "transmission": transmission,
        "owner": owner,
        "mileage": float(mileage),
        "engine": float(engine),
        "max_power": float(max_power),
        "seats": float(seats),
    }
    return {"specs": specs, "asking_price": float(asking_price)}


def page_dashboard(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.markdown(
        """
        <div class="hero-card">
            <h1>USED-CAR REALITY CHECK</h1>
            <p>Know the car before you buy the car. AI-assisted fair valuation, risk screening, and maintenance forecasting for first-time buyers in India.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if model_bundle is None:
        st.info("No trained ML model is currently loaded. Provide the CarDekho dataset below to train the model.")
        _render_setup_panel()
        return

    metrics = model_bundle["metrics"]
    cat_opts = model_bundle.get("category_options", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records (Clean)", f"{metrics['total_records']:,}")
    c2.metric("Model Status", "Trained & Ready")
    c3.metric("Test MAE", _fmt_inr(metrics["mae"]))
    c4.metric("Test R² Score", f"{metrics['r2']:.4f}")

    st.markdown("---")
    left, right = st.columns([2, 1])
    with left:
        st.subheader("Available Dataset Categories")
        cat_rows = [
            {"Category": "Car Models Covered", "Details": f"{len(model_bundle.get('known_models', [])):,} distinct models/variants"},
            {"Category": "Fuel Types", "Details": ", ".join(cat_opts.get("fuel", []))},
            {"Category": "Transmissions", "Details": ", ".join(cat_opts.get("transmission", []))},
            {"Category": "Seller Types", "Details": ", ".join(cat_opts.get("seller_type", []))},
            {"Category": "Ownership Tiers", "Details": ", ".join(cat_opts.get("owner", []))},
        ]
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    with right:
        st.subheader("Quick Actions")
        st.write("Ready to evaluate a used car listing or compare two shortlisted vehicles?")
        if st.button("Analyse a Car →", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "Analyse a Car"
            st.rerun()
        if st.button("Compare Two Cars", use_container_width=True):
            st.session_state["nav_page"] = "Compare Cars"
            st.rerun()

    with st.expander("Dataset & Model Retraining Options"):
        _render_setup_panel()


def page_analyse_car(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("Analyse a Car")
    if model_bundle is None:
        st.warning("Please train the ML model on the Dashboard first before analysing a vehicle.")
        _render_setup_panel()
        return

    with st.expander("Screening Thresholds & Editable Maintenance Rate Card"):
        price_thresh_pct = st.slider(
            "Price Divergence Threshold (%)",
            min_value=10,
            max_value=50,
            value=25,
            step=5,
            help="Asking prices deviating by more than this percentage from the ML estimate trigger a pricing flag.",
        ) / 100.0
        st.caption(
            "Illustrative Prototype Maintenance Rates (editable — replace with local garage or service-centre quotes):"
        )
        edited_rates = st.data_editor(
            st.session_state["rates_df"],
            use_container_width=True,
            hide_index=True,
            key="rates_editor",
        )
        st.session_state["rates_df"] = edited_rates

    form_data = _car_input_form("single", model_bundle)
    analyse_clicked = st.button("Analyse This Car", type="primary")

    if analyse_clicked:
        try:
            specs = form_data["specs"]
            asking = form_data["asking_price"]
            prediction = predict_fair_price(specs, model_bundle)
            risk_report = detect_red_flags(
                car_specs=specs,
                asking_price=asking,
                prediction_result=prediction,
                dataset_stats=model_bundle.get("dataset_stats"),
                price_threshold_pct=price_thresh_pct,
            )
            maintenance = estimate_maintenance_costs(specs, rates_df=st.session_state["rates_df"])
            explanations = generate_explanations(specs, asking, prediction, risk_report, maintenance)

            st.session_state["last_analysis"] = {
                "specs": specs,
                "asking_price": asking,
                "prediction": prediction,
                "risk_report": risk_report,
                "maintenance": maintenance,
                "explanations": explanations,
            }
        except Exception as exc:
            st.error(f"Could not analyse this vehicle: {exc}")
            return

    result = st.session_state.get("last_analysis")
    if not result:
        return

    specs = result["specs"]
    asking = result["asking_price"]
    prediction = result["prediction"]
    risk_report = result["risk_report"]
    maintenance = result["maintenance"]
    explanations = result["explanations"]

    st.markdown("---")
    st.subheader("Valuation & Risk Summary")

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated Fair Price", _fmt_inr(prediction["predicted_price"]))
    m2.metric("Seller's Asking Price", _fmt_inr(asking))
    m3.metric(
        "Price Difference",
        _fmt_inr(risk_report["price_diff_amount"]),
        delta=f"{risk_report['price_diff_pct']:+.1f}%",
        delta_color="inverse",
    )
    m4.metric(
        "Annual Maintenance (Est.)",
        f"{_fmt_inr(maintenance['annual_min'])} - {_fmt_inr(maintenance['annual_max'])}",
    )

    b1, b2 = st.columns(2)
    with b1:
        st.markdown(f"**Price Verdict:** {_badge_html(risk_report['price_classification'])}", unsafe_allow_html=True)
    with b2:
        st.markdown(f"**Overall Risk Level:** {_badge_html(risk_report['overall_risk'])}", unsafe_allow_html=True)

    st.caption(
        f"Indicative price range based on historical test MAE: "
        f"{_fmt_inr(prediction['indicative_low'])} to {_fmt_inr(prediction['indicative_high'])} "
        "(indicative guide, not a guaranteed confidence interval)."
    )

    # Charts row
    ch1, ch2 = st.columns(2)
    with ch1:
        price_fig = go.Figure(
            data=[
                go.Bar(
                    x=["Indicative Low", "ML Fair Estimate", "Indicative High", "Seller Asking"],
                    y=[
                        prediction["indicative_low"],
                        prediction["predicted_price"],
                        prediction["indicative_high"],
                        asking,
                    ],
                    marker_color=["#93C5FD", "#1D4ED8", "#93C5FD", "#0F2744"],
                )
            ]
        )
        price_fig.update_layout(
            title="Price Comparison (₹)",
            yaxis_title="Price (₹)",
            template="plotly_white",
            height=340,
        )
        st.plotly_chart(price_fig, use_container_width=True)

    with ch2:
        bdf = pd.DataFrame(maintenance["breakdown"])
        maint_fig = px.bar(
            bdf,
            x="mid_cost",
            y="category",
            orientation="h",
            title=f"Estimated Annual Maintenance Breakdown ({maintenance['segment']})",
            labels={"mid_cost": "Estimated Annual Cost (₹)", "category": ""},
            color_discrete_sequence=["#1D4ED8"],
            template="plotly_white",
        )
        maint_fig.update_layout(height=340, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(maint_fig, use_container_width=True)

    # Red Flags
    st.subheader("Red-Flag & Anomaly Screening")
    flags = risk_report["flags"]
    if not flags:
        st.success("No automated pricing, odometer, year, or ownership red flags were triggered.")
    else:
        for flag in flags:
            sev = flag["severity"]
            st.markdown(
                f"""
                <div class="flag-box flag-{sev}">
                    <strong>[{sev}] {flag['title']}</strong><br/>
                    <span>{flag['reason']}</span><br/>
                    <small><strong>Recommended Action:</strong> {flag['action']}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Maintenance Details
    with st.expander("Detailed Maintenance Forecast & Cost Contributors"):
        st.write(
            f"**Monthly Reserve:** {_fmt_inr(maintenance['monthly_min'])} – {_fmt_inr(maintenance['monthly_max'])} / month"
        )
        st.dataframe(
            pd.DataFrame(maintenance["breakdown"]).rename(
                columns={
                    "category": "Category",
                    "min_cost": "Min Annual (₹)",
                    "mid_cost": "Mid Annual (₹)",
                    "max_cost": "Max Annual (₹)",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(maintenance["assumptions_note"])

    # Plain-English Explanations & Recommendation
    st.subheader("Plain-English Explanations & Recommendation")
    st.write(f"**Valuation:** {explanations['price_explanation']}")
    st.write(f"**Price Verdict:** {explanations['price_verdict_text']}")
    st.write(f"**Mileage Pattern:** {explanations['mileage_explanation']}")
    st.write(f"**Maintenance:** {explanations['maintenance_explanation']}")
    st.info(f"**Final Buyer Recommendation:** {explanations['final_recommendation']}")

    # PDF Download
    pdf_bytes = generate_evaluation_pdf(
        car_specs=specs,
        asking_price=asking,
        prediction=prediction,
        risk_report=risk_report,
        maintenance=maintenance,
        explanations=explanations,
        checklist_items=st.session_state.get("checklist"),
    )
    st.download_button(
        label="Download Vehicle Evaluation Report (PDF)",
        data=pdf_bytes,
        file_name=f"car_reality_check_{specs['name'].replace(' ', '_')[:30]}.pdf",
        mime="application/pdf",
        type="primary",
    )


def page_compare_cars(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("Compare Two Used Cars")
    if model_bundle is None:
        st.warning("Please train the ML model on the Dashboard first.")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Car A")
        car_a = _car_input_form("cmp_a", model_bundle, default_year=2018, default_km=42000, default_asking=450000)
    with col_b:
        st.subheader("Car B")
        car_b = _car_input_form("cmp_b", model_bundle, default_year=2016, default_km=68000, default_asking=390000)

    if st.button("Compare Vehicles", type="primary"):
        res = []
        for label, item in [("Car A", car_a), ("Car B", car_b)]:
            pred = predict_fair_price(item["specs"], model_bundle)
            risk = detect_red_flags(item["specs"], item["asking_price"], pred, model_bundle.get("dataset_stats"))
            maint = estimate_maintenance_costs(item["specs"], rates_df=st.session_state["rates_df"])
            res.append((label, item, pred, risk, maint))

        (la, ia, pa, ra, ma), (lb, ib, pb, rb, mb) = res

        comp_df = pd.DataFrame(
            [
                {
                    "Metric": "Model",
                    "Car A": ia["specs"]["name"],
                    "Car B": ib["specs"]["name"],
                },
                {
                    "Metric": "Age (years)",
                    "Car A": ra["vehicle_age"],
                    "Car B": rb["vehicle_age"],
                },
                {
                    "Metric": "Kilometres Driven",
                    "Car A": f"{ia['specs']['km_driven']:,.0f} km ({ra['km_per_year']:,.0f}/yr)",
                    "Car B": f"{ib['specs']['km_driven']:,.0f} km ({rb['km_per_year']:,.0f}/yr)",
                },
                {
                    "Metric": "Ownership",
                    "Car A": ia["specs"]["owner"],
                    "Car B": ib["specs"]["owner"],
                },
                {
                    "Metric": "Asking Price",
                    "Car A": _fmt_inr(ia["asking_price"]),
                    "Car B": _fmt_inr(ib["asking_price"]),
                },
                {
                    "Metric": "Predicted Fair Price",
                    "Car A": _fmt_inr(pa["predicted_price"]),
                    "Car B": _fmt_inr(pb["predicted_price"]),
                },
                {
                    "Metric": "Price Verdict",
                    "Car A": ra["price_classification"],
                    "Car B": rb["price_classification"],
                },
                {
                    "Metric": "Annual Maintenance (Est.)",
                    "Car A": f"{_fmt_inr(ma['annual_min'])} - {_fmt_inr(ma['annual_max'])}",
                    "Car B": f"{_fmt_inr(mb['annual_min'])} - {_fmt_inr(mb['annual_max'])}",
                },
                {
                    "Metric": "Overall Risk & Flags",
                    "Car A": f"{ra['overall_risk']} ({len(ra['flags'])} flags)",
                    "Car B": f"{rb['overall_risk']} ({len(rb['flags'])} flags)",
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame(
            {
                "Metric": ["Asking Price", "Predicted Fair Price", "Annual Maintenance (Mid)"] * 2,
                "Amount": [
                    ia["asking_price"],
                    pa["predicted_price"],
                    ma["annual_mid"],
                    ib["asking_price"],
                    pb["predicted_price"],
                    mb["annual_mid"],
                ],
                "Vehicle": ["Car A", "Car A", "Car A", "Car B", "Car B", "Car B"],
            }
        )
        fig = px.bar(
            chart_df,
            x="Metric",
            y="Amount",
            color="Vehicle",
            barmode="group",
            title="Side-by-Side Financial Comparison (₹)",
            color_discrete_sequence=["#1D4ED8", "#0F2744"],
            template="plotly_white",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Balanced comparison summary considering price fairness, risk, maintenance, age & mileage
        st.subheader("Comparison Summary")
        summary_points = []
        if ra["overall_risk"] != rb["overall_risk"]:
            summary_points.append(
                f"Risk profile differs: Car A is **{ra['overall_risk']}** while Car B is **{rb['overall_risk']}**."
            )
        if ma["annual_mid"] != mb["annual_mid"]:
            lower_maint = "Car A" if ma["annual_mid"] < mb["annual_mid"] else "Car B"
            summary_points.append(
                f"{lower_maint} has lower illustrative annual maintenance (~{_fmt_inr(min(ma['annual_mid'], mb['annual_mid']))}/yr vs ~{_fmt_inr(max(ma['annual_mid'], mb['annual_mid']))}/yr)."
            )
        summary_points.append(
            f"Car A is {ra['vehicle_age']} yr(s) old with {ra['km_per_year']:,.0f} km/yr; "
            f"Car B is {rb['vehicle_age']} yr(s) old with {rb['km_per_year']:,.0f} km/yr."
        )
        summary_points.append(
            "Do not choose solely on a lower sticker price — weigh the asking price gap against risk flags, "
            "remaining component life, and annual maintenance."
        )
        for pt in summary_points:
            st.write(f"- {pt}")


def page_model_insights(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("Model Insights & Evaluation")
    if model_bundle is None:
        st.warning("No trained model found. Train the model from the Dashboard to inspect real evaluation metrics.")
        return

    m = model_bundle["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Train Samples", f"{m['train_size']:,}")
    c2.metric("Test Samples", f"{m['test_size']:,}")
    c3.metric("MAE", _fmt_inr(m["mae"]))
    c4.metric("RMSE", _fmt_inr(m["rmse"]))
    c5.metric("R² Score", f"{m['r2']:.4f}")

    fi_df = pd.DataFrame(model_bundle.get("feature_importances", []))
    if not fi_df.empty:
        fig_fi = px.bar(
            fi_df,
            x="importance_pct",
            y="feature",
            orientation="h",
            title="Feature Importance (% Contribution to RandomForest Valuation)",
            labels={"importance_pct": "Importance (%)", "feature": "Feature"},
            color_discrete_sequence=["#1D4ED8"],
            template="plotly_white",
        )
        fig_fi.update_layout(yaxis={"categoryorder": "total ascending"}, height=380)
        st.plotly_chart(fig_fi, use_container_width=True)

    eval_sample = model_bundle.get("eval_sample", {})
    if eval_sample and eval_sample.get("actual_price"):
        eval_df = pd.DataFrame(eval_sample)
        eval_df["residual"] = eval_df["actual_price"] - eval_df["predicted_price"]

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_scatter = px.scatter(
                eval_df,
                x="actual_price",
                y="predicted_price",
                title="Actual vs Predicted Selling Price (Test Sample)",
                labels={"actual_price": "Actual Price (₹)", "predicted_price": "Predicted Price (₹)"},
                opacity=0.65,
                color_discrete_sequence=["#1D4ED8"],
                template="plotly_white",
            )
            max_val = max(eval_df["actual_price"].max(), eval_df["predicted_price"].max())
            fig_scatter.add_trace(
                go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines", name="Ideal (y=x)", line=dict(color="#0F2744", dash="dash"))
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with ch2:
            fig_res = px.histogram(
                eval_df,
                x="residual",
                nbins=30,
                title="Prediction Residual Distribution (Actual - Predicted)",
                labels={"residual": "Residual Error (₹)"},
                color_discrete_sequence=["#0F2744"],
                template="plotly_white",
            )
            st.plotly_chart(fig_res, use_container_width=True)


def page_inspection_checklist() -> None:
    st.title("Buyer Inspection Checklist")
    st.info(
        "These items are **user-confirmed checklist items** for your own tracking — they are NOT independently "
        "verified by this application. Checked items are also included in your downloadable PDF report."
    )

    checklist = st.session_state["checklist"]
    for label in list(checklist.keys()):
        checklist[label] = st.checkbox(label, value=checklist[label], key=f"chk_{label}")

    done_count = sum(1 for v in checklist.values() if v)
    total_count = len(checklist)
    st.progress(done_count / total_count if total_count else 0.0)
    st.write(f"**User-Confirmed Progress:** {done_count} of {total_count} items checked.")


def page_about() -> None:
    st.title("About USED-CAR REALITY CHECK")
    st.write(
        """
        **USED-CAR REALITY CHECK** (*Know the car before you buy the car*) is an AI/ML decision-support platform built
        to help first-time used-car buyers in India evaluate asking prices, screen for red flags, and budget for
        ongoing maintenance.
        """
    )
    st.subheader("Technology Stack")
    st.markdown(
        """
        - **Frontend:** Streamlit & Plotly
        - **Data Processing:** Pandas & NumPy (leakage-free preprocessing inside scikit-learn Pipelines)
        - **Machine Learning:** `RandomForestRegressor` (200 trees) for fair-price estimation & `IsolationForest` for specification/usage anomaly screening
        - **PDF Reporting:** ReportLab
        """
    )
    st.subheader("Transparent Limitations")
    st.markdown(
        """
        - Price estimates reflect historical CarDekho listing patterns and may not capture recent regional market shifts, cosmetic condition, or rare variants.
        - Indicative valuation ranges are derived from historical test MAE and are not formal statistical confidence intervals.
        - Maintenance estimates use configurable prototype rate assumptions (`data/maintenance_rates.csv`), not verified workshop quotations.
        - The application **does not** verify accident history, insurance claims, RTO registration records, service history, or odometer authenticity.
        """
    )


def main() -> None:
    _init_session_state()
    model_bundle = _get_model_bundle()

    with st.sidebar:
        st.markdown("## 🚗 Reality Check")
        st.caption("Know the car before you buy the car.")
        pages = [
            "Dashboard",
            "Analyse a Car",
            "Compare Cars",
            "Model Insights",
            "Inspection Checklist",
            "About the Project",
        ]
        current_idx = pages.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in pages else 0
        selected = st.radio("Navigation", pages, index=current_idx)
        st.session_state["nav_page"] = selected

        st.markdown("---")
        if model_bundle is not None:
            st.success("ML Model: Loaded")
        else:
            st.warning("ML Model: Not Trained")

    page = st.session_state["nav_page"]
    if page == "Dashboard":
        page_dashboard(model_bundle)
    elif page == "Analyse a Car":
        page_analyse_car(model_bundle)
    elif page == "Compare Cars":
        page_compare_cars(model_bundle)
    elif page == "Model Insights":
        page_model_insights(model_bundle)
    elif page == "Inspection Checklist":
        page_inspection_checklist()
    elif page == "About the Project":
        page_about()


if __name__ == "__main__":
    main()

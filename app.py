"""USED-CAR REALITY CHECK — Streamlit Application (v2.0 Polished)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.data_loader import (
    DEFAULT_DATASET_PATH,
    clean_car_dataset,
    load_and_clean_dataset,
    validate_single_car_input,
)
from modules.explanation_generator import generate_explanations
from modules.maintenance_estimator import (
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

# ───────────────────────────────────────── Page Config ─────────────────────────
st.set_page_config(
    page_title="USED-CAR REALITY CHECK",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ───────────────────────────────────────── Custom Theme CSS ───────────────────
st.markdown("""
<style>
/* ── Global ── */
.stApp { background-color: #F1F5F9; }
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0F172A 0%, #1E293B 100%);
}
section[data-testid="stSidebar"] * { color: #CBD5E1 !important; }
section[data-testid="stSidebar"] .stRadio label[data-checked="true"] { color: #FFFFFF !important; font-weight: 700; }
section[data-testid="stSidebar"] h1, section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 { color: #FFFFFF !important; }
h1, h2, h3, h4 { color: #0F172A !important; font-family: 'Inter','Segoe UI',system-ui,sans-serif; font-weight: 700; }

/* ── Metric Cards ── */
div[data-testid="stMetric"] {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 1rem 1.15rem; box-shadow: 0 1px 3px rgba(15,23,42,0.06);
}
div[data-testid="stMetricLabel"] { color: #64748B !important; font-size: 0.82rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.03em; }
div[data-testid="stMetricValue"] { color: #0F172A !important; font-weight: 700; }

/* ── Buttons ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%);
    border: none; border-radius: 8px; font-weight: 600;
    box-shadow: 0 2px 8px rgba(37,99,235,0.25);
    transition: all 0.15s ease;
}
.stButton > button[kind="primary"]:hover { box-shadow: 0 4px 14px rgba(37,99,235,0.35); transform: translateY(-1px); }
.stButton > button { border-radius: 8px; font-weight: 600; }

/* ── Hero Card ── */
.hero-card {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A5F 50%, #1D4ED8 100%);
    color: #FFF; padding: 2rem 2.25rem; border-radius: 16px; margin-bottom: 1.5rem;
    box-shadow: 0 8px 32px rgba(15,23,42,0.18); position: relative; overflow: hidden;
}
.hero-card::after {
    content: '🚗'; position: absolute; right: 2rem; top: 50%; transform: translateY(-50%);
    font-size: 4rem; opacity: 0.12;
}
.hero-card h1 { color: #FFF !important; margin: 0; font-size: 2rem; letter-spacing: 0.3px; }
.hero-card p { color: #BFDBFE; margin: 0.5rem 0 0 0; font-size: 1.05rem; }

/* ── Status Badges ── */
.badge-green {
    display: inline-block; background: #DCFCE7; color: #166534; border: 1px solid #BBF7D0;
    padding: 0.3rem 0.85rem; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
}
.badge-amber {
    display: inline-block; background: #FEF3C7; color: #92400E; border: 1px solid #FDE68A;
    padding: 0.3rem 0.85rem; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
}
.badge-red {
    display: inline-block; background: #FEE2E2; color: #991B1B; border: 1px solid #FECACA;
    padding: 0.3rem 0.85rem; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
}
.badge-blue {
    display: inline-block; background: #DBEAFE; color: #1E40AF; border: 1px solid #BFDBFE;
    padding: 0.3rem 0.85rem; border-radius: 999px; font-weight: 600; font-size: 0.85rem;
}

/* ── Risk Flag Cards ── */
.flag-box {
    border-left: 4px solid #CBD5E1; border-radius: 10px;
    padding: 1rem 1.15rem; margin-bottom: 0.75rem;
    box-shadow: 0 1px 3px rgba(15,23,42,0.05);
}
.flag-High { background: #FEF2F2; border-left-color: #DC2626; }
.flag-Medium { background: #FFFBEB; border-left-color: #D97706; }
.flag-Low { background: #EFF6FF; border-left-color: #2563EB; }

/* ── Section Cards ── */
.section-card {
    background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
    padding: 1.25rem 1.5rem; margin-bottom: 1rem;
    box-shadow: 0 1px 4px rgba(15,23,42,0.04);
}

/* ── Checklist ── */
.checklist-header { background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 0.85rem 1rem; margin-bottom: 0.5rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────── INSPECTION CHECKLIST DATA ────────────────────
CHECKLIST_CATEGORIES = {
    "🔧 Engine & Mechanical": [
        "Engine starts smoothly (no unusual sounds)",
        "No excessive exhaust smoke (white/blue/black)",
        "Engine oil level and colour checked",
        "Coolant level and condition checked",
        "Clutch and gearbox operation (smooth shifts)",
        "No fluid leaks under the vehicle",
    ],
    "🛞 Tyres & Brakes": [
        "Tyre tread depth adequate (>1.6mm)",
        "All four tyres same brand/size",
        "Spare tyre present and inflated",
        "Brake pads/discs condition checked",
        "ABS warning light off after start",
    ],
    "🔩 Suspension & Steering": [
        "No unusual sounds over bumps",
        "Vehicle tracks straight (no pulling)",
        "Power steering operates smoothly",
        "No excessive play in steering wheel",
    ],
    "🚗 Exterior & Body": [
        "Consistent paint colour (no mismatched panels)",
        "Panel gaps uniform (no accident repair signs)",
        "No visible rust or corrosion",
        "All lights and indicators functional",
        "Windshield and windows intact",
    ],
    "🪑 Interior & Electricals": [
        "Air conditioning cools effectively",
        "All power windows operate",
        "Instrument cluster lights and gauges functional",
        "Infotainment system works",
        "Seat adjustments and seat belts functional",
    ],
    "📄 Documents & History": [
        "Original Registration Certificate (RC) verified",
        "Insurance policy active and valid",
        "Service history/records available",
        "No pending loans/hypothecation (NOC obtained)",
        "Chassis/VIN matches RC",
        "PUC certificate valid",
    ],
    "🚙 Test Drive": [
        "Test drive completed on varied roads",
        "Engine performance adequate under load",
        "No unusual vibrations at speed",
        "Braking response satisfactory",
    ],
}

CHECKLIST_STATUS_OPTIONS = ["Not Checked", "Pass ✅", "Warning ⚠️", "Fail ❌"]


# ──────────────────────────────── Session State ──────────────────────────────
def _init_session_state() -> None:
    if "nav_page" not in st.session_state:
        st.session_state["nav_page"] = "🏠 Dashboard"
    if "checklist" not in st.session_state:
        st.session_state["checklist"] = {
            item: "Not Checked"
            for items in CHECKLIST_CATEGORIES.values()
            for item in items
        }
    if "rates_df" not in st.session_state:
        st.session_state["rates_df"] = load_maintenance_rates()


# ──────────────────────────────── Model Loading ──────────────────────────────
@st.cache_resource(show_spinner=False)
def get_cached_model_bundle(mtime: float) -> Optional[Dict[str, Any]]:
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


# ──────────────────────────────── Helpers ─────────────────────────────────────
def _fmt_inr(amount: float) -> str:
    return f"₹{amount:,.0f}"


def _badge_html(label: str) -> str:
    lower = label.lower()
    if any(k in lower for k in ["low risk", "fairly priced", "reasonable"]):
        return f'<span class="badge-green">{label}</span>'
    elif any(k in lower for k in ["high risk", "suspiciously", "invalid"]):
        return f'<span class="badge-red">{label}</span>'
    else:
        return f'<span class="badge-amber">{label}</span>'


def _render_setup_panel() -> None:
    """Dataset upload and model training UI."""
    st.subheader("Dataset & Model Training Setup")
    dataset_exists = DEFAULT_DATASET_PATH.exists()
    model_exists = DEFAULT_MODEL_PATH.exists()

    if not dataset_exists:
        st.warning(
            "Dataset `data/Car details v3.csv` was not found. Upload the CarDekho CSV below "
            "to train the prediction model. This app does not generate fake training data."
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
            st.success(f"Saved dataset ({stats['final_rows']:,} valid rows after cleaning).")
            dataset_exists = True
        except Exception as exc:
            st.error(f"Uploaded CSV failed validation: {exc}")

    if dataset_exists:
        btn_label = "🔄 Retrain Model" if model_exists else "🚀 Train Model Now"
        if st.button(btn_label, type="primary"):
            with st.spinner("Training RandomForestRegressor + IsolationForest..."):
                try:
                    cleaned_df, stats = load_and_clean_dataset(DEFAULT_DATASET_PATH)
                    bundle = train_and_save_model(cleaned_df, DEFAULT_MODEL_PATH)
                    get_cached_model_bundle.clear()
                    st.success(
                        f"Model trained on {bundle['metrics']['train_size']:,} rows! "
                        f"Test MAE: {_fmt_inr(bundle['metrics']['mae'])} | R²: {bundle['metrics']['r2']:.4f}"
                    )
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")


# ──────────────────────────── Car Input Form ─────────────────────────────────
def _car_input_form(
    prefix: str,
    model_bundle: Dict[str, Any],
    default_year: int = 2018,
    default_km: int = 45000,
    default_asking: int = 450000,
) -> Dict[str, Any]:
    """Render reusable vehicle specification inputs with auto-fill."""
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
        value=False, key=f"{prefix}_custom_toggle",
    )
    if use_custom_name or not known_models:
        car_name = st.text_input(
            "Car Model Name",
            value=known_models[0] if known_models else "Maruti Swift Dzire VXI",
            key=f"{prefix}_name_text",
        )
    else:
        car_name = st.selectbox(
            "🔍 Car Model (searchable)",
            options=known_models, index=0, key=f"{prefix}_name_select",
        )

    # Auto-fill specs from dataset when car model changes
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
            f"📋 Auto-filled typical specs for **{car_name}**. "
            "Adjust **Asking Price**, **Year**, and **KM Driven** to match the listing."
        )

    # Widget defaults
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
        year = st.number_input("Manufacturing Year", min_value=1985, max_value=current_year + 1, step=1, key=f"{prefix}_year")
        fuel = st.selectbox("Fuel Type", options=fuel_opts, key=f"{prefix}_fuel")
        mileage = st.number_input("Mileage (kmpl)", min_value=1.0, max_value=60.0, step=0.5, key=f"{prefix}_mileage")

    with c2:
        km_driven = st.number_input("Kilometres Driven", min_value=0, max_value=1_000_000, step=1000, key=f"{prefix}_km")
        transmission = st.selectbox("Transmission", options=trans_opts, key=f"{prefix}_transmission")
        engine = st.number_input("Engine Capacity (CC)", min_value=500.0, max_value=6000.0, step=50.0, key=f"{prefix}_engine")

    with c3:
        seller_type = st.selectbox("Seller Type", options=cat_opts.get("seller_type", ["Individual", "Dealer", "Trustmark Dealer"]), key=f"{prefix}_seller")
        owner = st.selectbox("Previous Ownership", options=cat_opts.get("owner", ["First Owner", "Second Owner", "Third Owner", "Fourth & Above Owner", "Test Drive Car"]), key=f"{prefix}_owner")
        max_power = st.number_input("Maximum Power (bhp)", min_value=20.0, max_value=600.0, step=1.0, key=f"{prefix}_power")

    c4, c5 = st.columns(2)
    with c4:
        seats = st.selectbox("Number of Seats", options=seats_opts, key=f"{prefix}_seats")
    with c5:
        asking_price = st.number_input("Seller's Asking Price (₹)", min_value=0, max_value=50_000_000, step=10_000, key=f"{prefix}_asking")

    specs = {
        "name": car_name, "year": int(year), "km_driven": float(km_driven),
        "fuel": fuel, "seller_type": seller_type, "transmission": transmission,
        "owner": owner, "mileage": float(mileage), "engine": float(engine),
        "max_power": float(max_power), "seats": float(seats),
    }
    return {"specs": specs, "asking_price": float(asking_price)}


def _run_full_analysis(specs: Dict, asking: float, model_bundle: Dict, price_thresh: float = 0.25) -> Dict[str, Any]:
    """Run prediction + risk + maintenance + explanations in one call."""
    is_valid, issues = validate_single_car_input(specs)
    if not is_valid:
        raise ValueError("Input validation failed:\n• " + "\n• ".join(issues))

    prediction = predict_fair_price(specs, model_bundle)
    risk_report = detect_red_flags(
        car_specs=specs, asking_price=asking,
        prediction_result=prediction,
        dataset_stats=model_bundle.get("dataset_stats"),
        price_threshold_pct=price_thresh,
    )
    maintenance = estimate_maintenance_costs(specs, rates_df=st.session_state.get("rates_df"))
    explanations = generate_explanations(specs, asking, prediction, risk_report, maintenance)
    return {
        "specs": specs, "asking_price": asking,
        "prediction": prediction, "risk_report": risk_report,
        "maintenance": maintenance, "explanations": explanations,
    }


# ═══════════════════════════════ PAGES ════════════════════════════════════════

def page_dashboard(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.markdown("""
    <div class="hero-card">
        <h1>USED-CAR REALITY CHECK</h1>
        <p>Know the car before you buy the car — AI-powered fair valuation, risk screening &amp; maintenance forecasting for first-time buyers in India.</p>
    </div>
    """, unsafe_allow_html=True)

    if model_bundle is None:
        st.info("No trained ML model loaded. Provide the CarDekho dataset below to train the model.")
        _render_setup_panel()
        return

    metrics = model_bundle["metrics"]
    cat_opts = model_bundle.get("category_options", {})

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset Records", f"{metrics['total_records']:,}")
    c2.metric("Model Status", "✅ Ready")
    c3.metric("Test MAE", _fmt_inr(metrics["mae"]))
    c4.metric("Test R² Score", f"{metrics['r2']:.4f}")

    st.markdown("---")

    left, right = st.columns([2, 1])
    with left:
        st.subheader("📊 Dataset Coverage")
        cat_rows = [
            {"Category": "🚗 Car Models", "Details": f"{len(model_bundle.get('known_models', [])):,} distinct models/variants"},
            {"Category": "⛽ Fuel Types", "Details": ", ".join(cat_opts.get("fuel", []))},
            {"Category": "⚙️ Transmissions", "Details": ", ".join(cat_opts.get("transmission", []))},
            {"Category": "🏪 Seller Types", "Details": ", ".join(cat_opts.get("seller_type", []))},
            {"Category": "👤 Ownership Tiers", "Details": ", ".join(cat_opts.get("owner", []))},
        ]
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)

    with right:
        st.subheader("⚡ Quick Actions")
        st.write("Evaluate a listing or compare two shortlisted vehicles.")
        if st.button("🔍 Analyse a Car", type="primary", use_container_width=True):
            st.session_state["nav_page"] = "🔍 Analyse a Car"
            st.rerun()
        if st.button("⚖️ Compare Two Cars", use_container_width=True):
            st.session_state["nav_page"] = "⚖️ Compare Cars"
            st.rerun()
        if st.button("🛠️ Estimate Maintenance", use_container_width=True):
            st.session_state["nav_page"] = "🛠️ Maintenance Estimator"
            st.rerun()

    with st.expander("🔧 Dataset & Model Retraining"):
        _render_setup_panel()


def page_analyse_car(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("🔍 Analyse a Car")
    st.caption("Enter vehicle specifications and the seller's asking price to get a comprehensive evaluation.")

    if model_bundle is None:
        st.warning("Please train the ML model on the Dashboard first.")
        _render_setup_panel()
        return

    with st.expander("⚙️ Screening Thresholds & Maintenance Rate Card"):
        price_thresh_pct = st.slider(
            "Price Divergence Threshold (%)", min_value=10, max_value=50, value=25, step=5,
            help="Asking prices deviating by more than this % from the ML estimate trigger a pricing flag.",
        ) / 100.0
        st.caption("Maintenance rates below are editable prototype assumptions:")
        edited_rates = st.data_editor(
            st.session_state["rates_df"], use_container_width=True, hide_index=True, key="rates_editor",
        )
        st.session_state["rates_df"] = edited_rates

    form_data = _car_input_form("single", model_bundle)

    if st.button("🚀 Analyse This Car", type="primary"):
        try:
            result = _run_full_analysis(form_data["specs"], form_data["asking_price"], model_bundle, price_thresh_pct)
            st.session_state["last_analysis"] = result
        except Exception as exc:
            st.error(f"❌ Could not analyse this vehicle: {exc}")
            return

    result = st.session_state.get("last_analysis")
    if not result:
        return

    specs, asking = result["specs"], result["asking_price"]
    prediction, risk_report = result["prediction"], result["risk_report"]
    maintenance, explanations = result["maintenance"], result["explanations"]

    st.markdown("---")

    # ── Valuation Summary Cards ──
    st.subheader("💰 Valuation & Risk Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated Fair Price", _fmt_inr(prediction["predicted_price"]))
    m2.metric("Seller's Asking Price", _fmt_inr(asking))
    m3.metric("Price Difference", _fmt_inr(risk_report["price_diff_amount"]),
              delta=f"{risk_report['price_diff_pct']:+.1f}%", delta_color="inverse")
    m4.metric("Annual Maintenance", f"{_fmt_inr(maintenance['annual_min'])} – {_fmt_inr(maintenance['annual_max'])}")

    b1, b2 = st.columns(2)
    with b1:
        st.markdown(f"**Price Verdict:** {_badge_html(risk_report['price_classification'])}", unsafe_allow_html=True)
    with b2:
        st.markdown(f"**Overall Risk:** {_badge_html(risk_report['overall_risk'])}", unsafe_allow_html=True)

    st.caption(
        f"Indicative range (based on test MAE): {_fmt_inr(prediction['indicative_low'])} – "
        f"{_fmt_inr(prediction['indicative_high'])} (guide, not guaranteed interval)."
    )

    # ── Charts ──
    ch1, ch2 = st.columns(2)
    with ch1:
        price_fig = go.Figure(data=[go.Bar(
            x=["Indicative Low", "ML Fair Estimate", "Indicative High", "Seller Asking"],
            y=[prediction["indicative_low"], prediction["predicted_price"],
               prediction["indicative_high"], asking],
            marker_color=["#93C5FD", "#1D4ED8", "#93C5FD", "#0F172A"],
        )])
        price_fig.update_layout(title="Price Comparison (₹)", yaxis_title="Price (₹)",
                                template="plotly_white", height=350)
        st.plotly_chart(price_fig, use_container_width=True)

    with ch2:
        bdf = pd.DataFrame(maintenance["breakdown"])
        maint_fig = px.bar(bdf, x="mid_cost", y="category", orientation="h",
                           title=f"Maintenance Breakdown ({maintenance['segment']})",
                           labels={"mid_cost": "Annual Cost (₹)", "category": ""},
                           color_discrete_sequence=["#1D4ED8"], template="plotly_white")
        maint_fig.update_layout(height=350, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(maint_fig, use_container_width=True)

    # ── Red Flags ──
    st.subheader("🚩 Risk Assessment")
    flags = risk_report["flags"]
    if not flags:
        st.success("✅ No automated red flags were triggered for this listing.")
    else:
        for flag in flags:
            sev = flag["severity"]
            st.markdown(f"""
            <div class="flag-box flag-{sev}">
                <strong>[{sev}] {flag['title']}</strong><br/>
                <span>{flag['reason']}</span><br/>
                <small><strong>Action:</strong> {flag['action']}</small>
            </div>
            """, unsafe_allow_html=True)

    # ── Maintenance Details ──
    with st.expander("📊 Detailed Maintenance Forecast"):
        st.write(f"**Monthly Reserve:** {_fmt_inr(maintenance['monthly_min'])} – {_fmt_inr(maintenance['monthly_max'])} / month")
        st.dataframe(
            pd.DataFrame(maintenance["breakdown"]).rename(columns={
                "category": "Category", "min_cost": "Min Annual (₹)",
                "mid_cost": "Mid Annual (₹)", "max_cost": "Max Annual (₹)",
            }), use_container_width=True, hide_index=True,
        )
        st.caption(maintenance["assumptions_note"])

    # ── Explanations ──
    st.subheader("📝 Plain-English Explanations")
    st.write(f"**Valuation:** {explanations['price_explanation']}")
    st.write(f"**Price Verdict:** {explanations['price_verdict_text']}")
    st.write(f"**Mileage Pattern:** {explanations['mileage_explanation']}")
    st.write(f"**Maintenance:** {explanations['maintenance_explanation']}")
    st.info(f"**🎯 Final Recommendation:** {explanations['final_recommendation']}")

    # ── PDF Download ──
    pdf_bytes = generate_evaluation_pdf(
        car_specs=specs, asking_price=asking, prediction=prediction,
        risk_report=risk_report, maintenance=maintenance,
        explanations=explanations,
        checklist_items=st.session_state.get("checklist"),
    )
    st.download_button(
        label="📥 Download Vehicle Evaluation Report (PDF)", data=pdf_bytes,
        file_name=f"car_reality_check_{specs['name'].replace(' ', '_')[:30]}.pdf",
        mime="application/pdf", type="primary",
    )


def page_compare_cars(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("⚖️ Compare Two Used Cars")
    st.caption("Enter two vehicles side by side to see which is the better buy overall.")

    if model_bundle is None:
        st.warning("Please train the ML model on the Dashboard first.")
        return

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("🅰️ Car A")
        car_a = _car_input_form("cmp_a", model_bundle, default_year=2018, default_km=42000, default_asking=450000)
    with col_b:
        st.subheader("🅱️ Car B")
        car_b = _car_input_form("cmp_b", model_bundle, default_year=2016, default_km=68000, default_asking=390000)

    if st.button("⚖️ Compare Vehicles", type="primary"):
        try:
            res_a = _run_full_analysis(car_a["specs"], car_a["asking_price"], model_bundle)
            res_b = _run_full_analysis(car_b["specs"], car_b["asking_price"], model_bundle)
        except Exception as exc:
            st.error(f"Comparison failed: {exc}")
            return

        pa, ra, ma = res_a["prediction"], res_a["risk_report"], res_a["maintenance"]
        pb, rb, mb = res_b["prediction"], res_b["risk_report"], res_b["maintenance"]

        st.markdown("---")
        st.subheader("📊 Side-by-Side Comparison")

        comp_df = pd.DataFrame([
            {"Metric": "🚗 Model", "Car A": car_a["specs"]["name"], "Car B": car_b["specs"]["name"]},
            {"Metric": "📅 Age (years)", "Car A": ra["vehicle_age"], "Car B": rb["vehicle_age"]},
            {"Metric": "🛣️ KM Driven", "Car A": f"{car_a['specs']['km_driven']:,.0f} km ({ra['km_per_year']:,.0f}/yr)", "Car B": f"{car_b['specs']['km_driven']:,.0f} km ({rb['km_per_year']:,.0f}/yr)"},
            {"Metric": "👤 Ownership", "Car A": car_a["specs"]["owner"], "Car B": car_b["specs"]["owner"]},
            {"Metric": "💰 Asking Price", "Car A": _fmt_inr(car_a["asking_price"]), "Car B": _fmt_inr(car_b["asking_price"])},
            {"Metric": "🎯 Predicted Fair Price", "Car A": _fmt_inr(pa["predicted_price"]), "Car B": _fmt_inr(pb["predicted_price"])},
            {"Metric": "📊 Price Verdict", "Car A": ra["price_classification"], "Car B": rb["price_classification"]},
            {"Metric": "🛠️ Annual Maintenance", "Car A": f"{_fmt_inr(ma['annual_min'])} – {_fmt_inr(ma['annual_max'])}", "Car B": f"{_fmt_inr(mb['annual_min'])} – {_fmt_inr(mb['annual_max'])}"},
            {"Metric": "⚠️ Risk & Flags", "Car A": f"{ra['overall_risk']} ({len(ra['flags'])} flags)", "Car B": f"{rb['overall_risk']} ({len(rb['flags'])} flags)"},
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        chart_df = pd.DataFrame({
            "Metric": ["Asking Price", "Predicted Fair Price", "Annual Maintenance (Mid)"] * 2,
            "Amount (₹)": [car_a["asking_price"], pa["predicted_price"], ma["annual_mid"],
                         car_b["asking_price"], pb["predicted_price"], mb["annual_mid"]],
            "Vehicle": ["Car A"] * 3 + ["Car B"] * 3,
        })
        fig = px.bar(chart_df, x="Metric", y="Amount (₹)", color="Vehicle", barmode="group",
                     title="Financial Comparison (₹)", color_discrete_sequence=["#1D4ED8", "#0F172A"],
                     template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("💡 Comparison Summary")
        summary = []
        if ra["overall_risk"] != rb["overall_risk"]:
            summary.append(f"Risk profile differs: Car A is **{ra['overall_risk']}**, Car B is **{rb['overall_risk']}**.")
        if ma["annual_mid"] != mb["annual_mid"]:
            lower = "Car A" if ma["annual_mid"] < mb["annual_mid"] else "Car B"
            summary.append(f"{lower} has lower estimated annual maintenance.")
        summary.append(f"Car A: {ra['vehicle_age']} yr old, {ra['km_per_year']:,.0f} km/yr | Car B: {rb['vehicle_age']} yr old, {rb['km_per_year']:,.0f} km/yr.")
        summary.append("💡 Don't choose solely on sticker price — weigh risk flags, remaining component life, and annual maintenance.")
        for pt in summary:
            st.write(f"- {pt}")


def page_risk_analysis(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("🚩 Risk Analysis")
    st.caption("Deep-dive into what risk screening checks the app applies and why each matters.")

    if model_bundle is None:
        st.warning("Train the ML model first to enable risk analysis.")
        return

    st.markdown("""
    <div class="section-card">
    <h4>How Risk Screening Works</h4>
    <p>Every car analysis runs through <strong>7 automated checks</strong>. Each triggered check produces a flag with
    a severity level (Low, Medium, High), an explanation of <em>what</em> was detected and <em>why it matters</em>,
    and a recommended verification action. An anomaly is <strong>not</strong> proof of fraud — it's a prompt to investigate further.</p>
    </div>
    """, unsafe_allow_html=True)

    checks = [
        ("💰 Price Too Low", "Medium/High", "Asking price is significantly below the ML estimate — could be a bargain OR hidden issues."),
        ("💸 Overpriced", "Medium/High", "Asking price exceeds the ML fair-value estimate — room to negotiate."),
        ("🛣️ High Annual KM", "Medium", "Annual usage exceeds typical patterns — increased wear on drivetrain components."),
        ("📉 Low Annual KM", "Medium", "Unusually low usage for vehicle age — check for age-related deterioration."),
        ("📅 Year Issues", "High", "Future manufacturing year or very old vehicle flagged."),
        ("👤 Multiple Owners", "Medium", "Third/fourth owner — harder to verify maintenance continuity."),
        ("🤖 ML Anomaly", "Low", "IsolationForest flags unusual spec combinations vs training data."),
    ]

    st.subheader("Risk Check Catalogue")
    for name, sev, desc in checks:
        st.markdown(f"**{name}** — Severity: `{sev}`")
        st.caption(desc)

    st.markdown("---")
    st.subheader("🔍 Quick Risk Check")
    st.write("Use the **Analyse a Car** page for a full evaluation, or enter a car below for a focused risk screen.")
    form_data = _car_input_form("risk", model_bundle)
    if st.button("🚩 Run Risk Screen", type="primary"):
        try:
            result = _run_full_analysis(form_data["specs"], form_data["asking_price"], model_bundle)
            risk = result["risk_report"]
            st.markdown(f"**Overall Risk:** {_badge_html(risk['overall_risk'])}", unsafe_allow_html=True)
            if not risk["flags"]:
                st.success("✅ No red flags triggered.")
            for flag in risk["flags"]:
                sev = flag["severity"]
                st.markdown(f"""<div class="flag-box flag-{sev}">
                    <strong>[{sev}] {flag['title']}</strong><br/>{flag['reason']}<br/>
                    <small><strong>Action:</strong> {flag['action']}</small></div>""", unsafe_allow_html=True)
        except Exception as exc:
            st.error(f"Risk screening failed: {exc}")


def page_maintenance_estimator(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("🛠️ Maintenance Cost Estimator")
    st.caption("Estimate annual and monthly maintenance reserves based on vehicle specs and configurable rate cards.")

    if model_bundle is None:
        st.warning("Train the ML model first to enable the maintenance estimator.")
        return

    st.info(
        "⚠️ These are **illustrative prototype estimates** based on configurable rate assumptions, "
        "NOT verified workshop quotations. Edit the rate card below to match your local garage or service-centre quotes."
    )

    with st.expander("📋 Editable Maintenance Rate Card"):
        edited_rates = st.data_editor(
            st.session_state["rates_df"], use_container_width=True, hide_index=True, key="maint_rates_editor",
        )
        st.session_state["rates_df"] = edited_rates

    form_data = _car_input_form("maint", model_bundle)
    if st.button("🛠️ Estimate Maintenance Costs", type="primary"):
        try:
            maint = estimate_maintenance_costs(form_data["specs"], rates_df=st.session_state["rates_df"])

            m1, m2, m3 = st.columns(3)
            m1.metric("Vehicle Segment", maint["segment"])
            m2.metric("Annual Estimate", f"{_fmt_inr(maint['annual_min'])} – {_fmt_inr(maint['annual_max'])}")
            m3.metric("Monthly Reserve", f"{_fmt_inr(maint['monthly_min'])} – {_fmt_inr(maint['monthly_max'])}")

            bdf = pd.DataFrame(maint["breakdown"])
            fig = px.bar(bdf, x="mid_cost", y="category", orientation="h",
                         title="Annual Maintenance Breakdown by Category",
                         labels={"mid_cost": "Est. Annual Cost (₹)", "category": ""},
                         color_discrete_sequence=["#1D4ED8"], template="plotly_white")
            fig.update_layout(height=380, yaxis={"categoryorder": "total ascending"})
            st.plotly_chart(fig, use_container_width=True)

            st.dataframe(
                bdf.rename(columns={"category": "Category", "min_cost": "Min (₹)", "mid_cost": "Mid (₹)", "max_cost": "Max (₹)"}),
                use_container_width=True, hide_index=True,
            )

            with st.expander("📊 Cost Contributors"):
                contrib = maint["cost_contributors"]
                st.write(f"- Vehicle Age: **{contrib['vehicle_age_years']} years**")
                st.write(f"- KM Driven: **{contrib['km_driven']:,.0f} km**")
                st.write(f"- Engine: **{contrib['engine_cc']:.0f} CC** ({contrib['fuel_type']})")
                st.write(f"- Fuel Multiplier: **{contrib['fuel_multiplier']:.2f}x** | Engine Multiplier: **{contrib['engine_multiplier']:.2f}x**")
                st.write(f"- Wear Factor: **{contrib['wear_factor']:.3f}x**")

            st.caption(maint["assumptions_note"])
        except Exception as exc:
            st.error(f"Maintenance estimation failed: {exc}")


def page_inspection_checklist() -> None:
    st.title("📋 Buyer Inspection Checklist")
    st.info(
        "These are **user-confirmed items** for your own tracking — they are NOT independently "
        "verified by this application. Statuses are included in your downloadable PDF report."
    )

    checklist = st.session_state["checklist"]
    total = len(checklist)

    for category, items in CHECKLIST_CATEGORIES.items():
        st.markdown(f'<div class="checklist-header"><strong>{category}</strong></div>', unsafe_allow_html=True)
        cols = st.columns([3, 1])
        for item in items:
            c1, c2 = st.columns([3, 1])
            with c1:
                st.write(item)
            with c2:
                current_idx = CHECKLIST_STATUS_OPTIONS.index(checklist.get(item, "Not Checked"))
                new_status = st.selectbox(
                    "Status", options=CHECKLIST_STATUS_OPTIONS,
                    index=current_idx, key=f"chk_{hash(item)}",
                    label_visibility="collapsed",
                )
                checklist[item] = new_status

    st.markdown("---")
    pass_count = sum(1 for v in checklist.values() if "Pass" in v)
    warn_count = sum(1 for v in checklist.values() if "Warning" in v)
    fail_count = sum(1 for v in checklist.values() if "Fail" in v)
    not_checked = sum(1 for v in checklist.values() if v == "Not Checked")
    checked = total - not_checked

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Items", total)
    c2.metric("✅ Pass", pass_count)
    c3.metric("⚠️ Warning", warn_count)
    c4.metric("❌ Fail", fail_count)
    c5.metric("Not Checked", not_checked)

    st.progress(checked / total if total else 0.0)
    st.write(f"**Progress:** {checked} of {total} items inspected.")


def page_model_insights(model_bundle: Optional[Dict[str, Any]]) -> None:
    st.title("📈 Model Insights & Evaluation")
    st.caption("All metrics are computed from the held-out test set during training — nothing is hardcoded.")

    if model_bundle is None:
        st.warning("No trained model found. Train the model from the Dashboard to see real evaluation metrics.")
        return

    m = model_bundle["metrics"]
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Train Samples", f"{m['train_size']:,}")
    c2.metric("Test Samples", f"{m['test_size']:,}")
    c3.metric("MAE", _fmt_inr(m["mae"]))
    c4.metric("RMSE", _fmt_inr(m["rmse"]))
    c5.metric("R² Score", f"{m['r2']:.4f}")

    st.caption(
        "**MAE** = average absolute prediction error. **RMSE** = root mean squared error (penalises large errors). "
        "**R²** = proportion of price variance explained by the model (1.0 = perfect, 0.0 = no better than the mean). "
        "R² is NOT accuracy — it measures variance explained."
    )

    # Feature importance
    fi_df = pd.DataFrame(model_bundle.get("feature_importances", []))
    if not fi_df.empty:
        st.subheader("🏗️ Feature Importance")
        fig_fi = px.bar(fi_df, x="importance_pct", y="feature", orientation="h",
                        title="Feature Contribution to RandomForest Valuation (%)",
                        labels={"importance_pct": "Importance (%)", "feature": "Feature"},
                        color_discrete_sequence=["#1D4ED8"], template="plotly_white")
        fig_fi.update_layout(yaxis={"categoryorder": "total ascending"}, height=400)
        st.plotly_chart(fig_fi, use_container_width=True)

    # Actual vs Predicted + Residuals
    eval_sample = model_bundle.get("eval_sample", {})
    if eval_sample and eval_sample.get("actual_price"):
        eval_df = pd.DataFrame(eval_sample)
        eval_df["residual"] = eval_df["actual_price"] - eval_df["predicted_price"]
        eval_df["abs_error"] = eval_df["residual"].abs()
        eval_df["pct_error"] = (eval_df["abs_error"] / eval_df["actual_price"].clip(lower=1)) * 100

        st.subheader("📊 Test Set Predictions")
        ch1, ch2 = st.columns(2)
        with ch1:
            fig_scatter = px.scatter(
                eval_df, x="actual_price", y="predicted_price",
                title=f"Actual vs Predicted Price ({len(eval_df):,} test samples)",
                labels={"actual_price": "Actual Price (₹)", "predicted_price": "Predicted Price (₹)"},
                opacity=0.5, color_discrete_sequence=["#1D4ED8"], template="plotly_white",
            )
            max_val = max(eval_df["actual_price"].max(), eval_df["predicted_price"].max())
            fig_scatter.add_trace(go.Scatter(
                x=[0, max_val], y=[0, max_val], mode="lines",
                name="Ideal (y=x)", line=dict(color="#0F172A", dash="dash"),
            ))
            fig_scatter.update_layout(height=420)
            st.plotly_chart(fig_scatter, use_container_width=True)

        with ch2:
            fig_res = px.histogram(
                eval_df, x="residual", nbins=40,
                title="Residual Distribution (Actual − Predicted)",
                labels={"residual": "Residual Error (₹)"},
                color_discrete_sequence=["#0F172A"], template="plotly_white",
            )
            fig_res.update_layout(height=420)
            st.plotly_chart(fig_res, use_container_width=True)

        # Error statistics
        st.subheader("📉 Error Analysis")
        p50_err = float(eval_df["abs_error"].median())
        p90_err = float(eval_df["abs_error"].quantile(0.90))
        p50_pct = float(eval_df["pct_error"].median())
        p90_pct = float(eval_df["pct_error"].quantile(0.90))

        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Median Abs Error", _fmt_inr(p50_err))
        e2.metric("90th Percentile Error", _fmt_inr(p90_err))
        e3.metric("Median % Error", f"{p50_pct:.1f}%")
        e4.metric("90th % Error", f"{p90_pct:.1f}%")

        st.caption(
            "These error statistics describe how the model performed on the held-out test set during training. "
            "Real-world errors may differ based on how representative the dataset is of the specific car being evaluated."
        )


def page_about() -> None:
    st.title("ℹ️ About USED-CAR REALITY CHECK")

    st.markdown("""
    <div class="hero-card" style="background: linear-gradient(135deg, #1E293B 0%, #334155 100%);">
        <h1 style="font-size: 1.5rem;">Know the car before you buy the car.</h1>
        <p>An AI/ML decision-support platform for first-time used-car buyers in India.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("🎯 Problem Statement")
    st.write(
        "First-time used-car buyers in India often cannot verify whether a vehicle's asking price is fair, "
        "whether its age and mileage pattern is suspicious, or how much maintenance it may require after purchase. "
        "This platform uses machine learning, rule-based risk screening, and configurable maintenance models to "
        "provide data-driven evaluation — not guesswork."
    )

    st.subheader("🏗️ Technology Stack")
    tech_data = [
        {"Component": "Frontend & Visualisation", "Technology": "Streamlit, Plotly"},
        {"Component": "Data Processing", "Technology": "Pandas, NumPy"},
        {"Component": "Machine Learning", "Technology": "Scikit-learn (RandomForestRegressor, IsolationForest)"},
        {"Component": "ML Pipeline", "Technology": "ColumnTransformer, SimpleImputer, OneHotEncoder, Pipeline"},
        {"Component": "PDF Reporting", "Technology": "ReportLab"},
        {"Component": "Testing", "Technology": "Pytest"},
    ]
    st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)

    st.subheader("🔬 How the ML Model Works")
    st.markdown("""
    1. **Data Cleaning:** Remove duplicates, extract numeric values from unit strings (kmpl, CC, bhp), filter invalid records.
    2. **Train/Test Split:** 80/20 split with `random_state=42` for reproducibility.
    3. **Preprocessing Pipeline:** `SimpleImputer(median)` for numeric features + `OneHotEncoder(handle_unknown='ignore')` for categorical features, combined via `ColumnTransformer`. Fitted **only on training data** to prevent leakage.
    4. **Model:** `RandomForestRegressor(n_estimators=200, min_samples_leaf=2)`.
    5. **Evaluation:** MAE, RMSE, and R² computed on the held-out test set. These are **never hardcoded**.
    6. **Anomaly Detection:** `IsolationForest` trained on numeric vehicle specs to flag unusual combinations.
    """)

    st.subheader("⚠️ Transparent Limitations")
    st.markdown("""
    - Price estimates reflect **historical CarDekho listing patterns** and may not capture recent regional market shifts, cosmetic condition, or rare variants.
    - Indicative ranges use test MAE as a guide — they are **not formal confidence intervals**.
    - Maintenance estimates use **configurable prototype assumptions**, not verified workshop quotations.
    - The app **does NOT** verify accident history, insurance claims, RTO records, service history, or odometer authenticity.
    - R² is **variance explained**, not accuracy — a model with R²=0.93 is not "93% accurate".
    """)

    st.subheader("🚀 Future Enhancements")
    st.markdown("""
    - Regional price adjustments based on city-level demand.
    - Service record parsing and OBD-II diagnostic import.
    - Depreciation curve visualisation.
    - Multi-language support for wider accessibility.
    """)


# ═══════════════════════════════ MAIN ═════════════════════════════════════════

def main() -> None:
    _init_session_state()
    model_bundle = _get_model_bundle()

    with st.sidebar:
        st.markdown("## 🚗 Reality Check")
        st.caption("Know the car before you buy the car.")
        st.markdown("---")

        pages = [
            "🏠 Dashboard",
            "🔍 Analyse a Car",
            "⚖️ Compare Cars",
            "🚩 Risk Analysis",
            "🛠️ Maintenance Estimator",
            "📋 Inspection Checklist",
            "📈 Model Insights",
            "ℹ️ About",
        ]
        current_idx = pages.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in pages else 0
        selected = st.radio("Navigation", pages, index=current_idx, label_visibility="collapsed")
        st.session_state["nav_page"] = selected

        st.markdown("---")
        if model_bundle is not None:
            st.success("✅ ML Model: Loaded")
            m = model_bundle["metrics"]
            st.caption(f"R² = {m['r2']:.4f} | MAE = {_fmt_inr(m['mae'])}")
        else:
            st.warning("⚠️ ML Model: Not Trained")

        st.markdown("---")
        st.caption(f"Built with ❤️ using Python & Streamlit")
        st.caption(f"© {datetime.now().year} Used-Car Reality Check")

    page = st.session_state["nav_page"]
    if page == "🏠 Dashboard":
        page_dashboard(model_bundle)
    elif page == "🔍 Analyse a Car":
        page_analyse_car(model_bundle)
    elif page == "⚖️ Compare Cars":
        page_compare_cars(model_bundle)
    elif page == "🚩 Risk Analysis":
        page_risk_analysis(model_bundle)
    elif page == "🛠️ Maintenance Estimator":
        page_maintenance_estimator(model_bundle)
    elif page == "📋 Inspection Checklist":
        page_inspection_checklist()
    elif page == "📈 Model Insights":
        page_model_insights(model_bundle)
    elif page == "ℹ️ About":
        page_about()


if __name__ == "__main__":
    main()

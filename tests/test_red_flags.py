"""Unit tests for red-flag detection, explanation generation, and PDF export."""

from datetime import datetime

from modules.explanation_generator import generate_explanations
from modules.maintenance_estimator import estimate_maintenance_costs
from modules.red_flag_detector import detect_red_flags
from modules.report_generator import generate_evaluation_pdf


def _base_car():
    return {
        "name": "Maruti Swift VXI",
        "year": datetime.now().year - 4,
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


def _base_prediction():
    return {
        "predicted_price": 500000.0,
        "indicative_low": 450000.0,
        "indicative_high": 550000.0,
        "is_known_model": True,
        "anomaly_detected": False,
        "top_price_factors": [{"feature": "year", "importance_pct": 40.0}],
    }


def test_normal_car_is_low_risk():
    report = detect_red_flags(_base_car(), asking_price=490000, prediction_result=_base_prediction())
    assert report["price_classification"] == "Fairly Priced"
    assert report["overall_risk"] == "Low Risk"
    assert len(report["flags"]) == 0


def test_suspiciously_low_price_and_future_year_flagged():
    car = _base_car()
    car["year"] = datetime.now().year + 2
    car["km_driven"] = -500
    car["owner"] = "Fourth & Above Owner"

    report = detect_red_flags(car, asking_price=200000, prediction_result=_base_prediction())
    titles = [f["title"] for f in report["flags"]]

    assert report["price_classification"] == "Suspiciously Low Price"
    assert report["overall_risk"] == "High Risk"
    assert "Asking Price Significantly Below Estimate" in titles
    assert "Future Manufacturing Year" in titles
    assert "Invalid Negative Odometer Reading" in titles
    assert "Multiple Previous Owners" in titles


def test_overpriced_and_high_mileage_flagged():
    car = _base_car()
    car["year"] = datetime.now().year - 2
    car["km_driven"] = 90000  # 45,000 km/yr

    report = detect_red_flags(car, asking_price=750000, prediction_result=_base_prediction())
    titles = [f["title"] for f in report["flags"]]
    assert report["price_classification"] == "Potentially Overpriced"
    assert "Unusually High Annual Usage" in titles


def test_explanations_and_pdf_generation():
    car = _base_car()
    pred = _base_prediction()
    risk = detect_red_flags(car, asking_price=490000, prediction_result=pred)
    maint = estimate_maintenance_costs(car)
    expl = generate_explanations(car, 490000, pred, risk, maint)

    assert "INR 500,000" in expl["price_explanation"]
    assert expl["final_recommendation"]

    checklist = {
        "Original Registration Certificate (RC) verified": "Pass ✅",
        "Brake pads/discs condition checked": "Warning ⚠️",
        "No fluid leaks under the vehicle": "Fail ❌",
        "Test drive completed on varied roads": "Not Checked",
    }
    pdf_bytes = generate_evaluation_pdf(car, 490000, pred, risk, maint, expl, checklist_items=checklist)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000

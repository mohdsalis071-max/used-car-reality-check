"""Deterministic plain-English explanation generator for predictions, risks, and maintenance."""

from __future__ import annotations

from typing import Any, Dict, List


def generate_explanations(
    car_specs: Dict[str, Any],
    asking_price: float,
    prediction: Dict[str, Any],
    risk_report: Dict[str, Any],
    maintenance: Dict[str, Any],
) -> Dict[str, Any]:
    """Generate transparent, deterministic plain-English explanations from actual model/rule outputs."""
    name = car_specs.get("name", "Selected vehicle")
    year = int(car_specs.get("year", 0))
    km_driven = float(car_specs.get("km_driven", 0.0))
    fuel = car_specs.get("fuel", "Unknown")
    transmission = car_specs.get("transmission", "Unknown")

    pred_price = float(prediction.get("predicted_price", 0.0))
    low_price = float(prediction.get("indicative_low", 0.0))
    high_price = float(prediction.get("indicative_high", 0.0))
    is_known = bool(prediction.get("is_known_model", True))

    top_factors = prediction.get("top_price_factors", [])
    factor_names = ", ".join(f["feature"] for f in top_factors[:3]) if top_factors else "year, kilometres driven, and engine specs"

    # 1. Price explanation
    price_class = risk_report.get("price_classification", "Fairly Priced")
    diff_pct = float(risk_report.get("price_diff_pct", 0.0))

    price_summary = (
        f"For a {year} {name} ({fuel}, {transmission}) with {km_driven:,.0f} km driven, the Random Forest model "
        f"estimates a fair market price of INR {pred_price:,.0f}, with an indicative range of "
        f"INR {low_price:,.0f} to INR {high_price:,.0f} based on historical test error (MAE). "
        f"Across the training dataset, the strongest drivers of valuation are {factor_names}."
    )
    if not is_known:
        price_summary += (
            " Note: This exact model name did not appear in the training dataset, so the estimate relies on "
            "general attributes and should be treated with extra caution."
        )

    if price_class == "Suspiciously Low Price":
        price_verdict_text = (
            f"The asking price (INR {asking_price:,.0f}) is {abs(diff_pct):.1f}% below the estimated value of vehicles "
            "with similar specifications. This may be a bargain, but it could also indicate hidden mechanical issues, "
            "accident damage, or incomplete documentation. Arrange an independent inspection before making a purchase."
        )
    elif price_class == "Potentially Overpriced":
        price_verdict_text = (
            f"The asking price (INR {asking_price:,.0f}) is {diff_pct:.1f}% higher than the estimated fair value. "
            "Unless the seller provides documented upgrades, extended warranty, or exceptionally well-maintained service "
            "records, there is room to negotiate closer to the indicative range."
        )
    else:
        price_verdict_text = (
            f"The asking price (INR {asking_price:,.0f}) sits within the expected range relative to the ML estimate "
            f"({diff_pct:+.1f}% difference), suggesting reasonable initial pricing."
        )

    # 2. Mileage explanation
    km_per_year = float(risk_report.get("km_per_year", 0.0))
    age = int(risk_report.get("vehicle_age", 1))
    mileage_explanation = (
        f"The vehicle averages {km_per_year:,.0f} km/year over {age} year(s) of age. "
    )
    if km_driven < 0:
        mileage_explanation += "The entered odometer value is negative and must be corrected."
    elif km_per_year > 22_000:
        mileage_explanation += (
            "This annual usage is higher than typical private-use patterns in the dataset, so wear-and-tear items "
            "such as clutch, suspension, and tyres deserve close inspection."
        )
    elif age >= 4 and km_per_year < 2_000:
        mileage_explanation += (
            "This annual usage is unusually low for the vehicle's age. Independently verify service history and "
            "check rubber hoses, seals, tyres, and battery for age-related wear."
        )
    else:
        mileage_explanation += "This annual usage falls within typical private-vehicle driving patterns."

    # 3. Maintenance explanation
    seg = maintenance.get("segment", "Hatchback")
    ann_min = float(maintenance.get("annual_min", 0.0))
    ann_max = float(maintenance.get("annual_max", 0.0))
    mon_min = float(maintenance.get("monthly_min", 0.0))
    mon_max = float(maintenance.get("monthly_max", 0.0))
    maintenance_explanation = (
        f"Classified as a {seg} ({fuel}), this car's illustrative annual maintenance reserve is estimated between "
        f"INR {ann_min:,.0f} and INR {ann_max:,.0f} per year (roughly INR {mon_min:,.0f} to INR {mon_max:,.0f} per month). "
        f"Age ({age} years) and cumulative distance ({km_driven:,.0f} km) increase allowances for wear-and-tear parts "
        "such as tyres, brakes, battery, and suspension."
    )

    # 4. Red flag explanations & verification steps
    flags = risk_report.get("flags", [])
    red_flag_explanations: List[str] = []
    verification_steps: List[str] = []

    if not flags:
        red_flag_explanations.append(
            "No major automated pricing, odometer, year, or ownership red flags were triggered based on the entered inputs."
        )
    else:
        for flag in flags:
            red_flag_explanations.append(f"[{flag['severity']}] {flag['title']}: {flag['reason']}")
            verification_steps.append(flag["action"])

    # Always include baseline first-time buyer checks
    baseline_checks = [
        "Verify original Registration Certificate (RC), chassis/VIN number, and active insurance policy.",
        "Take a thorough test drive on both smooth roads and uneven patches to check engine, gearbox, and suspension.",
    ]
    for chk in baseline_checks:
        if chk not in verification_steps:
            verification_steps.append(chk)

    # 5. Final recommendation
    overall_risk = risk_report.get("overall_risk", "Low Risk")
    if asking_price <= 0 or km_driven < 0 or year > 2100:
        recommendation = "Fix Invalid Inputs First — correct the highlighted specification errors before evaluating."
    elif overall_risk == "High Risk":
        recommendation = (
            "Proceed Only After Thorough Independent Inspection — High-severity pricing or specification risks were "
            "detected. Do not pay an advance until a trusted mechanic and document check clear the vehicle."
        )
    elif overall_risk == "Moderate Risk" or price_class != "Fairly Priced":
        recommendation = (
            "Negotiate & Inspect Carefully — Moderate warnings or price divergence detected. Verify all flagged items "
            "and factor upcoming maintenance reserves into your offer."
        )
    else:
        recommendation = (
            "Reasonable Candidate — Pricing and usage patterns appear consistent with market data. Complete the "
            "standard physical inspection and document verification checklist before finalizing."
        )

    return {
        "price_explanation": price_summary,
        "price_verdict_text": price_verdict_text,
        "mileage_explanation": mileage_explanation,
        "maintenance_explanation": maintenance_explanation,
        "red_flag_explanations": red_flag_explanations,
        "verification_steps": verification_steps,
        "final_recommendation": recommendation,
    }

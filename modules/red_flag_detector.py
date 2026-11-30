"""Vehicle risk screening and red-flag detection module."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional


@dataclass
class RedFlag:
    """Structured representation of a single vehicle risk warning."""

    title: str
    severity: str  # "Low", "Medium", "High"
    reason: str
    action: str

    def to_dict(self) -> Dict[str, str]:
        return asdict(self)


def classify_price_position(
    asking_price: float,
    predicted_price: float,
    price_threshold_pct: float = 0.25,
) -> Dict[str, Any]:
    """Compare seller asking price against ML fair-price estimate."""
    if predicted_price <= 0:
        return {
            "classification": "Unable to Classify",
            "diff_amount": 0.0,
            "diff_pct": 0.0,
        }

    diff_amount = asking_price - predicted_price
    diff_pct = diff_amount / predicted_price

    if diff_pct < -price_threshold_pct:
        label = "Suspiciously Low Price"
    elif diff_pct > price_threshold_pct:
        label = "Potentially Overpriced"
    else:
        label = "Fairly Priced"

    return {
        "classification": label,
        "diff_amount": round(diff_amount, 2),
        "diff_pct": round(diff_pct * 100.0, 2),
    }


def detect_red_flags(
    car_specs: Dict[str, Any],
    asking_price: float,
    prediction_result: Dict[str, Any],
    dataset_stats: Optional[Dict[str, Any]] = None,
    price_threshold_pct: float = 0.25,
    high_km_per_year_threshold: Optional[float] = None,
    low_km_per_year_threshold: Optional[float] = None,
) -> Dict[str, Any]:
    """Screen a used car listing for pricing, odometer, year, ownership, and ML anomaly risks."""
    flags: List[RedFlag] = []
    current_year = datetime.now().year
    stats = dataset_stats or {}

    year = int(car_specs.get("year", current_year))
    km_driven = float(car_specs.get("km_driven", 0.0))
    owner = str(car_specs.get("owner", "")).strip()
    predicted_price = float(prediction_result.get("predicted_price", 0.0))
    is_known_model = bool(prediction_result.get("is_known_model", True))
    anomaly_detected = bool(prediction_result.get("anomaly_detected", False))

    # A & B: Price comparison
    price_info = classify_price_position(
        asking_price=asking_price,
        predicted_price=predicted_price,
        price_threshold_pct=price_threshold_pct,
    )
    pct_diff = price_info["diff_pct"]

    if asking_price <= 0:
        flags.append(
            RedFlag(
                title="Invalid Asking Price",
                severity="High",
                reason="The entered asking price is zero or negative, which is not a valid market listing price.",
                action="Confirm the actual total asking price in writing with the seller.",
            )
        )
    elif price_info["classification"] == "Suspiciously Low Price":
        severity = "High" if pct_diff <= -40.0 else "Medium"
        flags.append(
            RedFlag(
                title="Asking Price Significantly Below Estimate",
                severity=severity,
                reason=(
                    f"The asking price (INR {asking_price:,.0f}) is {abs(pct_diff):.1f}% below the model's "
                    f"estimated fair value (INR {predicted_price:,.0f}). While this could be a motivated sale, "
                    "deeply discounted listings can sometimes coincide with hidden mechanical issues, accident repairs, "
                    "or pending documentation."
                ),
                action=(
                    "Arrange an independent mechanic inspection, verify original RC and insurance papers, "
                    "and check for flood or structural damage before paying any token amount."
                ),
            )
        )
    elif price_info["classification"] == "Potentially Overpriced":
        severity = "Medium" if pct_diff <= 40.0 else "High"
        flags.append(
            RedFlag(
                title="Asking Price Above Estimated Market Value",
                severity=severity,
                reason=(
                    f"The asking price (INR {asking_price:,.0f}) is {pct_diff:.1f}% above the model's "
                    f"estimated fair value (INR {predicted_price:,.0f}) for comparable specifications."
                ),
                action=(
                    "Use comparable listings and the indicative price range to negotiate, or ask the seller "
                    "to justify the premium (e.g., recently replaced tyres, extended warranty, or verified low usage)."
                ),
            )
        )

    # E: Manufacturing year inconsistency
    if year > current_year:
        flags.append(
            RedFlag(
                title="Future Manufacturing Year",
                severity="High",
                reason=(
                    f"The entered manufacturing year ({year}) is later than the current year ({current_year}). "
                    "This is invalid and distorts age-based valuation and maintenance estimates."
                ),
                action="Verify the manufacturing month/year on the Registration Certificate (RC) and VIN/chassis plate.",
            )
        )
    elif year < 1995:
        flags.append(
            RedFlag(
                title="Very Old Vehicle Manufacturing Year",
                severity="Medium",
                reason=(
                    f"A {year} vehicle is {current_year - year} years old. Older vehicles may face fitness "
                    "renewal requirements, emission norm restrictions (e.g., 15-year rules in certain regions), "
                    "and scarce spare parts."
                ),
                action="Check local RTO validity, RC renewal/green-tax status, and parts availability.",
            )
        )

    # D: Invalid odometer
    vehicle_age = max(1, current_year - year)
    if km_driven < 0:
        flags.append(
            RedFlag(
                title="Invalid Negative Odometer Reading",
                severity="High",
                reason="Kilometres driven cannot be negative.",
                action="Re-enter the exact odometer reading shown on the instrument cluster.",
            )
        )
    elif km_driven > 500_000:
        flags.append(
            RedFlag(
                title="Extremely High Odometer Reading",
                severity="High",
                reason=(
                    f"The entered reading of {km_driven:,.0f} km is unusually high for a private passenger vehicle "
                    "and indicates heavy cumulative wear."
                ),
                action="Verify whether the vehicle was used commercially and inspect engine compression and transmission wear.",
            )
        )

    # C: Unusual mileage per year
    km_per_year = max(0.0, km_driven) / vehicle_age
    high_thresh = high_km_per_year_threshold or max(22_000.0, float(stats.get("p95_km_per_year", 22_000.0)))
    low_thresh = low_km_per_year_threshold or min(2_000.0, max(1_000.0, float(stats.get("p05_km_per_year", 1_500.0))))

    if km_driven >= 0 and year <= current_year:
        if km_per_year > high_thresh:
            flags.append(
                RedFlag(
                    title="Unusually High Annual Usage",
                    severity="Medium",
                    reason=(
                        f"At {km_per_year:,.0f} km/year over {vehicle_age} year(s), annual usage exceeds typical "
                        f"dataset patterns (~{high_thresh:,.0f} km/year threshold). This combination is unusual and "
                        "should be independently verified."
                    ),
                    action=(
                        "Inspect wear-prone components (clutch, suspension, brake discs, steering rack) and "
                        "confirm whether the car was used for highway commuting or fleet duty."
                    ),
                )
            )
        elif vehicle_age >= 4 and km_per_year < low_thresh:
            flags.append(
                RedFlag(
                    title="Unusually Low Annual Usage for Vehicle Age",
                    severity="Medium",
                    reason=(
                        f"At {km_per_year:,.0f} km/year across {vehicle_age} years, the recorded mileage is unusually low "
                        f"(below {low_thresh:,.0f} km/year). This combination is unusual and should be independently verified; "
                        "even genuine low-use cars can suffer from aged rubber hoses, dry seals, and battery degradation."
                    ),
                    action=(
                        "Cross-check service invoices and PUC/insurance records for consistent odometer progression, "
                        "and inspect tyres, belts, and fluids for age-related deterioration."
                    ),
                )
            )

    # F: Ownership-related concerns
    lowered_owner = owner.lower()
    if "fourth" in lowered_owner or "third" in lowered_owner:
        flags.append(
            RedFlag(
                title="Multiple Previous Owners",
                severity="Medium",
                reason=(
                    f"The listing reports '{owner}'. Multiple ownership transfers can make complete maintenance "
                    "continuity harder to verify and may reduce future resale value."
                ),
                action=(
                    "Verify the owner serial number on the physical RC, check for any pending hypothecation/loan NOC, "
                    "and request past service bills."
                ),
            )
        )
    elif "test drive" in lowered_owner:
        flags.append(
            RedFlag(
                title="Former Test-Drive Vehicle",
                severity="Medium",
                reason=(
                    "Test-drive vehicles often experience varied driving styles and frequent short-trip usage "
                    "despite relatively low age."
                ),
                action="Inspect clutch, brakes, and suspension carefully and confirm warranty start date.",
            )
        )

    # G: IsolationForest anomaly detection
    if anomaly_detected:
        flags.append(
            RedFlag(
                title="Unusual Specification & Usage Combination (ML Anomaly)",
                severity="Low",
                reason=(
                    "The IsolationForest anomaly detector flagged this combination of vehicle age, odometer reading, "
                    "mileage, engine capacity, and power as statistically uncommon compared to the training dataset. "
                    "This combination is unusual and should be independently verified."
                ),
                action="Double-check that all entered specifications match the RC and manufacturer brochure.",
            )
        )

    # Unseen car model warning
    if not is_known_model:
        flags.append(
            RedFlag(
                title="Car Model Not Seen in Training Dataset",
                severity="Low",
                reason=(
                    f"'{car_specs.get('name')}' was not present in the training dataset. The ML model falls back "
                    "to general attributes (year, engine, power, fuel, transmission), so the price estimate may be less reliable."
                ),
                action="Cross-check local market listings for this exact variant before finalizing your offer.",
            )
        )

    # Overall risk score
    high_count = sum(1 for f in flags if f.severity == "High")
    med_count = sum(1 for f in flags if f.severity == "Medium")

    if high_count >= 1 or med_count >= 3:
        overall_risk = "High Risk"
    elif med_count >= 1 or len(flags) >= 2:
        overall_risk = "Moderate Risk"
    else:
        overall_risk = "Low Risk"

    return {
        "overall_risk": overall_risk,
        "price_classification": price_info["classification"],
        "price_diff_amount": price_info["diff_amount"],
        "price_diff_pct": price_info["diff_pct"],
        "km_per_year": round(km_per_year, 1),
        "vehicle_age": vehicle_age,
        "flags": [f.to_dict() for f in flags],
        "flag_counts": {
            "High": high_count,
            "Medium": med_count,
            "Low": sum(1 for f in flags if f.severity == "Low"),
        },
    }

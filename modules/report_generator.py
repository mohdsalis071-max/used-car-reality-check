"""ReportLab PDF buyer evaluation report generator."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any, Dict, List, Optional

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#0F2744")
BLUE = colors.HexColor("#1D4ED8")
SLATE = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F8FAFC")
BORDER = colors.HexColor("#CBD5E1")
GREEN = colors.HexColor("#15803D")
AMBER = colors.HexColor("#B45309")
RED = colors.HexColor("#B91C1C")


def _fmt_inr(value: float) -> str:
    return f"INR {value:,.0f}"


def _pdf_safe_text(text: Any) -> str:
    """Sanitize Unicode symbols unsupported by ReportLab's built-in Helvetica font."""
    s = str(text or "")
    for src, dst in [("₹", "INR "), ("✅", "Pass"), ("⚠️", "Warning"), ("⚠", "Warning"), ("❌", "Fail")]:
        s = s.replace(src, dst)
    return s.strip()


def generate_evaluation_pdf(
    car_specs: Dict[str, Any],
    asking_price: float,
    prediction: Dict[str, Any],
    risk_report: Dict[str, Any],
    maintenance: Dict[str, Any],
    explanations: Dict[str, Any],
    checklist_items: Optional[Dict[str, bool]] = None,
) -> bytes:
    """Build a structured, multi-section PDF vehicle evaluation report and return raw PDF bytes."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=16 * mm,
        leftMargin=16 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="USED-CAR REALITY CHECK - Vehicle Evaluation Report",
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AppTitle",
        parent=styles["Heading1"],
        fontSize=18,
        leading=22,
        textColor=NAVY,
        spaceAfter=2,
    )
    tagline_style = ParagraphStyle(
        "Tagline",
        parent=styles["Normal"],
        fontSize=10,
        textColor=BLUE,
        spaceAfter=10,
    )
    section_style = ParagraphStyle(
        "SectionHeader",
        parent=styles["Heading2"],
        fontSize=12,
        leading=15,
        textColor=NAVY,
        spaceBefore=10,
        spaceAfter=5,
    )
    body_style = ParagraphStyle(
        "Body",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13.5,
        textColor=colors.HexColor("#1E293B"),
        spaceAfter=4,
    )
    muted_style = ParagraphStyle(
        "Muted",
        parent=styles["Normal"],
        fontSize=8.5,
        leading=12,
        textColor=SLATE,
        spaceAfter=4,
    )

    story: List[Any] = []

    # Header
    story.append(Paragraph("USED-CAR REALITY CHECK", title_style))
    story.append(
        Paragraph(
            f"Know the car before you buy the car.  |  Generated: {datetime.now().strftime('%d %b %Y, %H:%M')}",
            tagline_style,
        )
    )

    # 1. Vehicle Specifications
    story.append(Paragraph("1. Vehicle Specifications", section_style))
    spec_rows = [
        ["Car Model", str(car_specs.get("name", "-")), "Manufacturing Year", str(car_specs.get("year", "-"))],
        ["Kilometres Driven", f"{float(car_specs.get('km_driven', 0)):,.0f} km", "Fuel Type", str(car_specs.get("fuel", "-"))],
        ["Transmission", str(car_specs.get("transmission", "-")), "Seller Type", str(car_specs.get("seller_type", "-"))],
        ["Ownership", str(car_specs.get("owner", "-")), "Seats", str(int(float(car_specs.get("seats", 5))))],
        ["Mileage", f"{float(car_specs.get('mileage', 0)):.1f} kmpl", "Engine / Power", f"{float(car_specs.get('engine', 0)):.0f} CC / {float(car_specs.get('max_power', 0)):.1f} bhp"],
    ]
    spec_table = Table(spec_rows, colWidths=[35 * mm, 55 * mm, 35 * mm, 53 * mm])
    spec_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), LIGHT_BG),
                ("BACKGROUND", (2, 0), (2, -1), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#1E293B")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(spec_table)

    # 2. Fair Price & Valuation Comparison
    story.append(Paragraph("2. Fair Price Valuation & Price Comparison", section_style))
    pred_price = float(prediction.get("predicted_price", 0.0))
    low_price = float(prediction.get("indicative_low", 0.0))
    high_price = float(prediction.get("indicative_high", 0.0))
    diff_amt = float(risk_report.get("price_diff_amount", 0.0))
    diff_pct = float(risk_report.get("price_diff_pct", 0.0))

    price_rows = [
        ["Metric", "Value"],
        ["Seller's Asking Price", _fmt_inr(asking_price)],
        ["ML Predicted Fair Price", _fmt_inr(pred_price)],
        ["Indicative Valuation Range (based on test MAE)", f"{_fmt_inr(low_price)}  to  {_fmt_inr(high_price)}"],
        ["Price Difference (Asking - Predicted)", f"{_fmt_inr(diff_amt)} ({diff_pct:+.1f}%)"],
        ["Price Classification", str(risk_report.get("price_classification", "-"))],
    ]
    price_table = Table(price_rows, colWidths=[85 * mm, 93 * mm])
    price_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(price_table)

    # 3. Risk Assessment & Detected Red Flags
    story.append(Paragraph("3. Risk Assessment & Detected Red Flags", section_style))
    overall_risk = str(risk_report.get("overall_risk", "Low Risk"))
    story.append(
        Paragraph(
            f"<b>Overall Risk Rating:</b> {overall_risk}  |  <b>Annual Usage:</b> {float(risk_report.get('km_per_year', 0)):,.0f} km/year",
            body_style,
        )
    )
    flags = risk_report.get("flags", [])
    if not flags:
        story.append(Paragraph("No automated pricing, odometer, year, or ownership red flags were triggered.", body_style))
    else:
        flag_rows = [["Severity", "Warning", "Reason & Verification Action"]]
        for f in flags:
            detail = f"{_pdf_safe_text(f['reason'])}<br/><i>Action: {_pdf_safe_text(f['action'])}</i>"
            flag_rows.append([f["severity"], Paragraph(_pdf_safe_text(f["title"]), body_style), Paragraph(detail, body_style)])
        flag_table = Table(flag_rows, colWidths=[22 * mm, 48 * mm, 108 * mm])
        flag_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                    ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("PADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(flag_table)

    # 4. Maintenance Cost Forecast
    story.append(Paragraph("4. Maintenance Cost Forecast (Illustrative Prototype Estimate)", section_style))
    story.append(
        Paragraph(
            f"<b>Vehicle Segment:</b> {maintenance.get('segment', '-')}  |  "
            f"<b>Annual Estimate:</b> {_fmt_inr(maintenance.get('annual_min', 0))} - {_fmt_inr(maintenance.get('annual_max', 0))}  |  "
            f"<b>Monthly Reserve:</b> {_fmt_inr(maintenance.get('monthly_min', 0))} - {_fmt_inr(maintenance.get('monthly_max', 0))}",
            body_style,
        )
    )
    maint_rows = [["Expense Category", "Estimated Min (Annual)", "Estimated Max (Annual)"]]
    for item in maintenance.get("breakdown", []):
        maint_rows.append(
            [
                item["category"],
                _fmt_inr(item["min_cost"]),
                _fmt_inr(item["max_cost"]),
            ]
        )
    maint_table = Table(maint_rows, colWidths=[78 * mm, 50 * mm, 50 * mm])
    maint_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("PADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(maint_table)
    story.append(Spacer(1, 3))
    story.append(Paragraph(_pdf_safe_text(maintenance.get("assumptions_note", "")), muted_style))

    # 5. Plain-English Explanations & Recommendation
    story.append(Paragraph("5. Plain-English Explanations & Final Recommendation", section_style))
    story.append(Paragraph(f"<b>Valuation Analysis:</b> {explanations.get('price_explanation', '')}", body_style))
    story.append(Paragraph(f"<b>Price Verdict:</b> {explanations.get('price_verdict_text', '')}", body_style))
    story.append(Paragraph(f"<b>Mileage Pattern:</b> {explanations.get('mileage_explanation', '')}", body_style))
    story.append(Paragraph(f"<b>Maintenance Outlook:</b> {explanations.get('maintenance_explanation', '')}", body_style))
    story.append(
        Paragraph(
            f"<b>Final Buyer Recommendation:</b> {explanations.get('final_recommendation', '')}",
            ParagraphStyle("Rec", parent=body_style, textColor=NAVY, spaceBefore=4),
        )
    )

    # 6. Buyer Inspection Checklist
    story.append(Paragraph("6. Buyer Inspection Checklist (User-Confirmed Items)", section_style))
    story.append(
        Paragraph(
            "Note: Checklist statuses reflect user-confirmed items only and are not independently verified records.",
            muted_style,
        )
    )
    default_checklist = checklist_items or {
        "Registration Certificate (RC) verified": False,
        "Insurance documents checked": False,
        "Service history checked": False,
        "Engine inspection completed": False,
        "Test drive completed": False,
        "Tyres inspected": False,
        "Odometer reading checked": False,
        "Accident damage inspection completed": False,
        "Independent mechanic inspection completed": False,
    }
    chk_rows = [["Checklist Item", "User Status"]]
    for item_label, status in default_checklist.items():
        if isinstance(status, bool):
            status_text = "Checked by User" if status else "Pending"
        else:
            status_text = _pdf_safe_text(status)
        chk_rows.append([_pdf_safe_text(item_label), status_text])
    chk_table = Table(chk_rows, colWidths=[125 * mm, 53 * mm])
    chk_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT_BG),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER),
                ("PADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(chk_table)

    # 7. Disclaimer
    story.append(Paragraph("7. Model Limitations & Disclaimer", section_style))
    story.append(
        Paragraph(
            "This report is generated by USED-CAR REALITY CHECK using a Random Forest Regressor trained on historical "
            "CarDekho listing data and configurable maintenance rate assumptions. It does NOT verify accident history, "
            "insurance claims, RTO/registration records, odometer authenticity, or physical mechanical condition. "
            "Indicative price ranges reflect historical test MAE and are not guaranteed market valuations. Always obtain "
            "an independent physical inspection and official document verification before purchasing a used vehicle.",
            muted_style,
        )
    )

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()

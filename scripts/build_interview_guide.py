"""Build the project + interview study guide as a PDF.

Every measured number in the document is read from the generated reports, so
the guide cannot drift away from what the pipeline actually produced.

    python scripts/build_interview_guide.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

REPORTS = ROOT / "reports"
ARTIFACTS = ROOT / "artifacts"
OUTPUT = ROOT / "Fraud_Engine_Project_and_Interview_Guide.pdf"

INK = colors.HexColor("#12161c")
MUTED = colors.HexColor("#5a6472")
ACCENT = colors.HexColor("#8a1c1c")
RULE = colors.HexColor("#c9cfd8")
BAND = colors.HexColor("#f2f4f7")
CODE_BG = colors.HexColor("#f7f8fa")


# ----------------------------------------------------------------- data load
def load_json(name: str) -> dict[str, Any]:
    path = REPORTS / name if (REPORTS / name).exists() else ARTIFACTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_csv(name: str) -> pd.DataFrame:
    path = REPORTS / name
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


TRAINING = load_json("training_report.json")
THRESHOLDS = load_json("thresholds.json")
SPLIT = load_json("split.json")
LATENCY = load_json("latency_in_process.json")
LATENCY_W8 = load_json("latency_in_process_w8.json")
DRIFT = load_json("drift_report.json")
BACKTEST = load_json("backtest_policy_v2.json")
CHAMPION = load_json("champion_challenger.json")
HYBRID = load_csv("hybrid_lift.csv")
RULES_TABLE = load_csv("rule_breakdown.csv")
TYPOLOGY = load_csv("breakdown_lgbm_v1_fraud_type.csv")
DECILE = load_csv("breakdown_lgbm_v1_amount_decile.csv")


def champ(key: str, default: float = 0.0) -> float:
    return float(TRAINING.get("models", {}).get("lgbm_v1", {}).get("test", {}).get(key, default))


def chal(key: str, default: float = 0.0) -> float:
    return float(TRAINING.get("models", {}).get("logreg_v1", {}).get("test", {}).get(key, default))


# ------------------------------------------------------------------- styles
BASE = getSampleStyleSheet()

S = {
    "title": ParagraphStyle(
        "title", parent=BASE["Title"], fontName="Helvetica-Bold", fontSize=27, leading=32,
        textColor=INK, spaceAfter=6,
    ),
    "subtitle": ParagraphStyle(
        "subtitle", parent=BASE["Normal"], fontName="Helvetica", fontSize=13, leading=18,
        textColor=MUTED, alignment=TA_LEFT,
    ),
    "h1": ParagraphStyle(
        "h1", parent=BASE["Heading1"], fontName="Helvetica-Bold", fontSize=19, leading=23,
        textColor=INK, spaceBefore=2, spaceAfter=10,
    ),
    "h2": ParagraphStyle(
        "h2", parent=BASE["Heading2"], fontName="Helvetica-Bold", fontSize=13.5, leading=17,
        textColor=INK, spaceBefore=14, spaceAfter=6,
    ),
    "h3": ParagraphStyle(
        "h3", parent=BASE["Heading3"], fontName="Helvetica-Bold", fontSize=11, leading=14,
        textColor=ACCENT, spaceBefore=10, spaceAfter=4,
    ),
    "body": ParagraphStyle(
        "body", parent=BASE["BodyText"], fontName="Helvetica", fontSize=9.6, leading=14.2,
        textColor=INK, alignment=TA_JUSTIFY, spaceAfter=7,
    ),
    "bullet": ParagraphStyle(
        "bullet", parent=BASE["BodyText"], fontName="Helvetica", fontSize=9.6, leading=13.6,
        textColor=INK, alignment=TA_LEFT, spaceAfter=3,
    ),
    "code": ParagraphStyle(
        "code", parent=BASE["Code"], fontName="Courier", fontSize=8.1, leading=10.6,
        textColor=INK, backColor=CODE_BG, borderPadding=6, leftIndent=2, spaceAfter=8,
    ),
    "caption": ParagraphStyle(
        "caption", parent=BASE["Normal"], fontName="Helvetica-Oblique", fontSize=8.4,
        leading=11.5, textColor=MUTED, spaceAfter=10,
    ),
    "q": ParagraphStyle(
        "q", parent=BASE["BodyText"], fontName="Helvetica-Bold", fontSize=10, leading=13.5,
        textColor=INK, spaceBefore=9, spaceAfter=3,
    ),
    "a": ParagraphStyle(
        "a", parent=BASE["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.6,
        textColor=INK, alignment=TA_JUSTIFY, spaceAfter=5, leftIndent=10,
    ),
}


# ------------------------------------------------------------------ helpers
def h1(text: str) -> list[Any]:
    return [PageBreak(), Paragraph(text, S["h1"]), _hr()]


def h2(text: str) -> Paragraph:
    return Paragraph(text, S["h2"])


def h3(text: str) -> Paragraph:
    return Paragraph(text, S["h3"])


def p(text: str) -> Paragraph:
    return Paragraph(text, S["body"])


def cap(text: str) -> Paragraph:
    return Paragraph(text, S["caption"])


def bullets(items: list[str]) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(item, S["bullet"]), leftIndent=12) for item in items],
        bulletType="bullet", bulletFontSize=6, bulletOffsetY=-1, leftIndent=14, spaceAfter=8,
    )


def code(text: str) -> Preformatted:
    return Preformatted(text.strip("\n"), S["code"])


def qa(question: str, answer: str) -> KeepTogether:
    return KeepTogether([Paragraph(question, S["q"]), Paragraph(answer, S["a"])])


def _hr() -> Table:
    line = Table([[""]], colWidths=[170 * mm], rowHeights=[1.2])
    line.setStyle(TableStyle([("LINEBELOW", (0, 0), (-1, -1), 0.9, RULE)]))
    return line


def table(rows: list[list[str]], widths: list[float], header: bool = True,
          align_right_from: int = 1, font_size: float = 8.3) -> Table:
    flowable = Table(rows, colWidths=widths, repeatRows=1 if header else 0, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), INK),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.35, RULE),
        ("ALIGN", (align_right_from, 0), (-1, -1), "RIGHT"),
    ]
    if header:
        style += [
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("BACKGROUND", (0, 0), (-1, 0), BAND),
            ("LINEBELOW", (0, 0), (-1, 0), 0.8, MUTED),
        ]
    flowable.setStyle(TableStyle(style))
    return flowable


def frame_table(rows: list[list[str]], widths: list[float]) -> Table:
    """Two-column explanatory table with wrapped paragraphs."""
    wrapped = [[Paragraph(f"<b>{r[0]}</b>", S["bullet"]), Paragraph(r[1], S["bullet"])] for r in rows]
    flowable = Table(wrapped, colWidths=widths, hAlign="LEFT")
    flowable.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("LINEBELOW", (0, 0), (-1, -2), 0.35, RULE),
        ("BACKGROUND", (0, 0), (0, -1), BAND),
    ]))
    return flowable


# --------------------------------------------------------------- page frame
def decorate(canvas: Any, doc: Any) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 12 * mm, "Real-Time Fraud Detection & Risk Decisioning Engine")
    canvas.drawRightString(A4[0] - 20 * mm, 12 * mm, f"{doc.page}")
    canvas.setStrokeColor(RULE)
    canvas.setLineWidth(0.5)
    canvas.line(20 * mm, 15 * mm, A4[0] - 20 * mm, 15 * mm)
    canvas.restoreState()


def build() -> Path:
    doc = BaseDocTemplate(
        str(OUTPUT), pagesize=A4,
        leftMargin=20 * mm, rightMargin=20 * mm, topMargin=18 * mm, bottomMargin=20 * mm,
        title="Real-Time Fraud Detection & Risk Decisioning Engine - Project and Interview Guide",
        author="Project documentation",
    )
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="body")
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=decorate)])
    doc.build(story())
    return OUTPUT


# ------------------------------------------------------------------ content
def story() -> list[Any]:
    from guide_content import build_story  # noqa: PLC0415

    return build_story(
        S=S, h1=h1, h2=h2, h3=h3, p=p, cap=cap, bullets=bullets, code=code, qa=qa,
        table=table, frame_table=frame_table, hr=_hr,
        data={
            "training": TRAINING, "thresholds": THRESHOLDS, "split": SPLIT,
            "latency": LATENCY, "latency_w8": LATENCY_W8, "drift": DRIFT,
            "backtest": BACKTEST, "champion": CHAMPION, "hybrid": HYBRID,
            "rules": RULES_TABLE, "typology": TYPOLOGY, "decile": DECILE,
            "champ": champ, "chal": chal,
        },
        flowables={
            "Spacer": Spacer, "Image": Image, "PageBreak": PageBreak,
            "Paragraph": Paragraph, "KeepTogether": KeepTogether,
        },
        reports_dir=REPORTS,
    )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    path = build()
    size_kb = path.stat().st_size / 1024
    print(f"wrote {path} ({size_kb:,.0f} KB)")

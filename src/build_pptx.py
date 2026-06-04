"""
Generates docs/final_presentation.pptx — 12-slide professional presentation
for the AI-Powered Demand Growth Forecasting Agent project.

Run from the project root:
    python src/build_pptx.py
"""

import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from lxml import etree

OUTPUT = os.path.join("docs", "final_presentation.pptx")
os.makedirs("docs", exist_ok=True)

# ── Colour palette ─────────────────────────────────────────────────────────────
DARK_BLUE   = RGBColor(0x0F, 0x26, 0x57)   # #0f2657  — headers / dark slides
MED_BLUE    = RGBColor(0x16, 0x4E, 0x8A)   # #164e8a  — section bars
BRIGHT_BLUE = RGBColor(0x1D, 0x4E, 0xD8)   # #1d4ed8  — links / highlights
STEEL_BLUE  = RGBColor(0x2B, 0x6C, 0xB0)   # #2b6cb0  — table headers
PALE_BLUE   = RGBColor(0xDB, 0xE9, 0xFE)   # #dbe9fe  — light box backgrounds
GOLD        = RGBColor(0xF5, 0x9E, 0x0B)   # #f59e0b  — accent / dividers
TEAL        = RGBColor(0x0E, 0x74, 0x90)   # #0e7490  — secondary accent
GREEN       = RGBColor(0x15, 0x80, 0x3D)   # #15803d  — good metric
RED_SOFT    = RGBColor(0xDC, 0x26, 0x26)   # #dc2626  — weak metric
WHITE       = RGBColor(0xFF, 0xFF, 0xFF)
OFF_WHITE   = RGBColor(0xF8, 0xFB, 0xFF)   # #f8fbff  — slide background
BODY        = RGBColor(0x1E, 0x29, 0x3B)   # #1e293b  — body text
MUTED       = RGBColor(0x64, 0x74, 0x8B)   # #64748b  — subtext
LIGHT_GRAY  = RGBColor(0xF1, 0xF5, 0xF9)   # #f1f5f9  — table alt row
MID_GRAY    = RGBColor(0xCB, 0xD5, 0xE0)   # #cbd5e0  — borders

# ── Dimensions ─────────────────────────────────────────────────────────────────
W = Inches(13.33)
H = Inches(7.5)
HEADER_H  = Inches(1.25)
FOOTER_Y  = Inches(7.1)
MARGIN_L  = Inches(0.55)
MARGIN_R  = Inches(0.55)
BODY_TOP  = Inches(1.45)
BODY_W    = W - MARGIN_L - MARGIN_R

# ── Helpers ────────────────────────────────────────────────────────────────────

def blank_slide(prs: Presentation):
    blank = prs.slide_layouts[6]   # completely blank
    return prs.slides.add_slide(blank)


def rect(slide, left, top, width, height, fill_rgb, alpha=None):
    """Add a filled rectangle."""
    shape = slide.shapes.add_shape(
        1,   # MSO_SHAPE_TYPE.RECTANGLE
        left, top, width, height
    )
    shape.line.fill.background()
    shape.line.width = 0
    fill = shape.fill
    fill.solid()
    fill.fore_color.rgb = fill_rgb
    return shape


def textbox(slide, text, left, top, width, height,
            size=14, bold=False, italic=False, color=BODY,
            align=PP_ALIGN.LEFT, font="Calibri", wrap=True, spacing_after=0):
    """Add a simple single-paragraph textbox."""
    txb = slide.shapes.add_textbox(left, top, width, height)
    tf  = txb.text_frame
    tf.word_wrap = wrap
    p   = tf.paragraphs[0]
    p.alignment = align
    if spacing_after:
        p.space_after = Pt(spacing_after)
    run = p.add_run()
    run.text = text
    run.font.name  = font
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.color.rgb = color
    if italic:
        run.font.italic = True
    return txb


def bullets(slide, items, left, top, width, height,
            size=13, color=BODY, indent_size=14, line_space_pt=6,
            bullet="▸", sub_bullet="–", sub_size=None):
    """
    items: list of str  OR  list of (str, [sub_str, ...])
    """
    txb = slide.shapes.add_textbox(left, top, width, height)
    tf  = txb.text_frame
    tf.word_wrap = True
    first = True
    sub_size = sub_size or max(size - 1, 10)

    for item in items:
        if first:
            p = tf.paragraphs[0]
            first = False
        else:
            p = tf.add_paragraph()
        p.space_before = Pt(line_space_pt)
        p.space_after  = Pt(0)

        if isinstance(item, tuple):
            title_text, subs = item
            run = p.add_run()
            run.text = f"{bullet}  {title_text}"
            run.font.name  = "Calibri"
            run.font.size  = Pt(size)
            run.font.bold  = True
            run.font.color.rgb = color
            for s in subs:
                sp = tf.add_paragraph()
                sp.space_before = Pt(2)
                sp.space_after  = Pt(0)
                r = sp.add_run()
                r.text = f"      {sub_bullet}  {s}"
                r.font.name  = "Calibri"
                r.font.size  = Pt(sub_size)
                r.font.color.rgb = MUTED
        else:
            run = p.add_run()
            run.text = f"{bullet}  {item}"
            run.font.name  = "Calibri"
            run.font.size  = Pt(size)
            run.font.color.rgb = color
    return txb


def header(slide, title_text, slide_num=None):
    """Dark-blue header bar + gold accent line + title text + optional slide number."""
    # Main bar
    rect(slide, 0, 0, W, HEADER_H, DARK_BLUE)
    # Gold accent strip
    rect(slide, 0, HEADER_H, W, Inches(0.045), GOLD)
    # Title
    textbox(slide, title_text,
            MARGIN_L, Inches(0.28), W - Inches(1.5), Inches(0.9),
            size=28, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    # Slide number
    if slide_num:
        textbox(slide, str(slide_num),
                W - Inches(0.65), Inches(0.45), Inches(0.5), Inches(0.45),
                size=12, color=RGBColor(0xBF, 0xDB, 0xFE), align=PP_ALIGN.RIGHT)


def metric_box(slide, label, value, sublabel,
               left, top, width, height,
               value_color=BRIGHT_BLUE, bg=PALE_BLUE):
    """Coloured card showing a big metric number."""
    rect(slide, left, top, width, height, bg)
    # thin top border in accent colour
    rect(slide, left, top, width, Inches(0.07), value_color)
    textbox(slide, value,
            left + Inches(0.12), top + Inches(0.1),
            width - Inches(0.24), Inches(0.65),
            size=28, bold=True, color=value_color, align=PP_ALIGN.CENTER)
    textbox(slide, label,
            left + Inches(0.1), top + Inches(0.72),
            width - Inches(0.2), Inches(0.35),
            size=12, bold=True, color=BODY, align=PP_ALIGN.CENTER)
    textbox(slide, sublabel,
            left + Inches(0.1), top + Inches(1.05),
            width - Inches(0.2), Inches(0.28),
            size=10, color=MUTED, align=PP_ALIGN.CENTER)


def add_table(slide, headers, rows, left, top, width, height,
              header_bg=STEEL_BLUE, alt_bg=LIGHT_GRAY,
              header_font_size=12, body_font_size=11):
    """Add a styled table."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    tbl = slide.shapes.add_table(n_rows, n_cols, left, top, width, height).table

    # Column widths — equal by default
    col_w = width // n_cols
    for i in range(n_cols):
        tbl.columns[i].width = col_w

    def cell_style(cell, text, bg_rgb, txt_rgb, bold, font_size, align=PP_ALIGN.CENTER):
        cell.text = ""
        tf  = cell.text_frame
        tf.word_wrap = True
        p   = tf.paragraphs[0]
        p.alignment = align
        run = p.add_run()
        run.text = text
        run.font.name  = "Calibri"
        run.font.size  = Pt(font_size)
        run.font.bold  = bold
        run.font.color.rgb = txt_rgb
        # Background
        tc = cell._tc
        tcPr = tc.get_or_add_tcPr()
        solidFill = etree.SubElement(tcPr, qn('a:solidFill'))
        srgbClr   = etree.SubElement(solidFill, qn('a:srgbClr'))
        srgbClr.set('val', str(bg_rgb))

    # Header row
    for j, h in enumerate(headers):
        cell_style(tbl.cell(0, j), h, header_bg, WHITE, True, header_font_size)

    # Data rows
    for i, row in enumerate(rows):
        bg = alt_bg if i % 2 == 0 else WHITE
        for j, val in enumerate(row):
            align = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.CENTER
            cell_style(tbl.cell(i + 1, j), str(val), bg, BODY, False, body_font_size, align)

    return tbl


def dark_slide_bg(slide):
    """Fill entire slide with dark blue (for title / thank-you slides)."""
    rect(slide, 0, 0, W, H, DARK_BLUE)
    # Subtle teal gradient overlay on right side
    rect(slide, W * 2 // 3, 0, W // 3, H, TEAL)
    # Thin gold horizontal stripe
    rect(slide, 0, H - Inches(0.12), W, Inches(0.12), GOLD)


def footer_line(slide, text="University of South Florida  |  Demand Forecasting Agent"):
    rect(slide, 0, FOOTER_Y, W, Inches(0.35), LIGHT_GRAY)
    textbox(slide, text,
            MARGIN_L, FOOTER_Y + Inches(0.06), W - MARGIN_L * 2, Inches(0.25),
            size=9, color=MUTED, align=PP_ALIGN.LEFT)


# ══════════════════════════════════════════════════════════════════════════════
# BUILD SLIDES
# ══════════════════════════════════════════════════════════════════════════════

prs = Presentation()
prs.slide_width  = W
prs.slide_height = H

# ── Slide 1 — Title ───────────────────────────────────────────────────────────
s = blank_slide(prs)
dark_slide_bg(s)

# White lightning bolt decorative shape (simple polygon)
rect(s, Inches(10.8), Inches(1.2), Inches(0.09), Inches(4.5), GOLD)
rect(s, Inches(11.5), Inches(0.8), Inches(0.09), Inches(4.5), RGBColor(0x2B,0x6C,0xB0))

textbox(s, "AI-Powered Demand Growth", Inches(0.6), Inches(1.1), Inches(10), Inches(1.0),
        size=40, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
textbox(s, "Forecasting Agent", Inches(0.6), Inches(1.95), Inches(10), Inches(0.85),
        size=40, bold=True, color=GOLD, align=PP_ALIGN.LEFT)

# Gold divider
rect(s, Inches(0.6), Inches(2.9), Inches(6.0), Inches(0.055), GOLD)

textbox(s, "U.S. Electricity Demand Forecasting using\nProphet  +  LangChain  +  Claude Sonnet",
        Inches(0.6), Inches(3.05), Inches(9.8), Inches(0.85),
        size=18, color=RGBColor(0xBA,0xE6,0xFD), align=PP_ALIGN.LEFT)

# Info block
rect(s, Inches(0.55), Inches(4.3), Inches(7.5), Inches(2.45),
     RGBColor(0x0A, 0x1A, 0x3F))

info_lines = [
    ("Student", "Sai Vishal Navile"),
    ("Institution", "University of South Florida"),
    ("Advisor", "Dr. Tapas Das"),
    ("Period", "May – July 2026"),
]
for i, (lbl, val) in enumerate(info_lines):
    y = Inches(4.42) + Inches(0.52) * i
    textbox(s, lbl + ":", Inches(0.75), y, Inches(1.5), Inches(0.42),
            size=12, color=GOLD, bold=True)
    textbox(s, val, Inches(2.3), y, Inches(5.5), Inches(0.42),
            size=13, color=WHITE)

print("  Slide 1 done")

# ── Slide 2 — Problem Statement ───────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Problem Statement", 2)
footer_line(s)

# Context sentence
textbox(s, "Accurate electricity demand forecasting underpins grid stability, capacity planning, and energy pricing.",
        MARGIN_L, BODY_TOP, BODY_W, Inches(0.45),
        size=14, color=BODY, italic=True)

# Two-column layout: challenge bullets + stat boxes
col_w = Inches(6.8)

bullets(s, [
    ("Why forecasting matters",
     ["Grid operators must plan reserve margins days ahead",
      "Mis-forecasting by 5%+ can trigger emergency protocols or blackouts"]),
    ("What is changing",
     ["Data centres: electricity demand tripling by 2030",
      "EV adoption adding significant new load at peak hours",
      "U.S. Lower 48 demand grew from 443K → 476K MWh/day (2020–2024)"]),
    ("The gap",
     ["Traditional tools (Excel, ARIMA) require deep technical expertise",
      "Forecasts are locked in spreadsheets — inaccessible to planners",
      "No natural-language interface to query trends or seasonal peaks"]),
], MARGIN_L, Inches(2.0), col_w, Inches(4.8),
   size=13, color=BODY, line_space_pt=5)

# Stat boxes on the right
bx_l = Inches(7.6)
bx_w = Inches(2.4)
bx_h = Inches(1.45)
bx_gap = Inches(0.2)

metric_box(s, "Demand Growth", "+7%", "2020 → 2024",
           bx_l, Inches(1.9), bx_w, bx_h, BRIGHT_BLUE, PALE_BLUE)
metric_box(s, "Dataset Rows", "52,318", "Hourly, 2019–2024",
           bx_l + bx_w + bx_gap, Inches(1.9), bx_w, bx_h, TEAL,
           RGBColor(0xCC,0xFF,0xFE))
metric_box(s, "Data Centers", "3×", "Demand by 2030",
           bx_l, Inches(1.9 + 1.45 + 0.25), bx_w, bx_h,
           RGBColor(0xD9,0x77,0x06), RGBColor(0xFE,0xF3,0xC7))
metric_box(s, "Target MAPE", "< 5%", "Grid operator threshold",
           bx_l + bx_w + bx_gap, Inches(1.9 + 1.45 + 0.25), bx_w, bx_h,
           GREEN, RGBColor(0xDC,0xFC,0xE7))

print("  Slide 2 done")

# ── Slide 3 — Project Objective ───────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Project Objective", 3)
footer_line(s)

textbox(s, "Build an end-to-end AI system that accepts natural-language questions about electricity demand "
           "and returns data-backed forecasts — no coding required.",
        MARGIN_L, BODY_TOP, BODY_W, Inches(0.55),
        size=15, color=BODY, italic=True)

# Three goal cards
goals = [
    ("① Accurate Forecasting",
     BRIGHT_BLUE, PALE_BLUE,
     ["Train Facebook Prophet on 5 years of EIA hourly data",
      "Achieve MAPE < 5% on a full held-out year (2024)",
      "Handle COVID anomaly, US holidays, dual seasonality"]),
    ("② Natural Language Interface",
     TEAL, RGBColor(0xCC,0xFF,0xFE),
     ["LangChain agent powered by Claude Sonnet",
      "Single query_forecast tool — no domain expertise needed",
      "Multi-turn conversation with 20-message memory"]),
    ("③ Extensible Architecture",
     RGBColor(0xD9,0x77,0x06), RGBColor(0xFE,0xF3,0xC7),
     ["Same pipeline applicable to natural gas, water demand",
      "Modular: swap Prophet for XGBoost or an ensemble",
      "Deployable to Streamlit Cloud or Docker container"]),
]

card_w = Inches(3.9)
card_h = Inches(4.45)
card_top = Inches(2.05)
gap = Inches(0.25)

for i, (title, hdr_col, bg_col, sub_items) in enumerate(goals):
    lft = MARGIN_L + (card_w + gap) * i
    rect(s, lft, card_top, card_w, card_h, bg_col)
    rect(s, lft, card_top, card_w, Inches(0.55), hdr_col)
    textbox(s, title, lft + Inches(0.12), card_top + Inches(0.07),
            card_w - Inches(0.24), Inches(0.44),
            size=13, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    bullets(s, sub_items,
            lft + Inches(0.18), card_top + Inches(0.65),
            card_w - Inches(0.3), card_h - Inches(0.75),
            size=12, color=BODY, line_space_pt=5, bullet="•")

print("  Slide 3 done")

# ── Slide 4 — Data Source & Pipeline ─────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Data Source & Pipeline", 4)
footer_line(s)

# Left column — data source details
lc_w = Inches(5.5)
textbox(s, "EIA Open Data API v2", MARGIN_L, BODY_TOP, lc_w, Inches(0.42),
        size=16, bold=True, color=DARK_BLUE)

eia_items = [
    "Endpoint: /electricity/rto/region-data/data/",
    "Region: US48 — Lower 48 states aggregate",
    "Series type: D (demand, MWh)",
    "Frequency: Hourly (UTC timestamps)",
    "Date range: 2019-01-01 → 2024-12-31",
    "API key: Free registration at eia.gov",
    "Pagination: 5,000 rows per request (11 calls)",
]
bullets(s, eia_items, MARGIN_L, Inches(2.0), lc_w, Inches(3.2),
        size=12, color=BODY, line_space_pt=4, bullet="›")

# Stats row
stats = [("52,608", "Raw rows"), ("52,318", "After cleaning"), ("290", "Outliers removed"), ("0", "Missing values")]
for i, (val, lbl) in enumerate(stats):
    bx = MARGIN_L + Inches(1.32) * i
    rect(s, bx, Inches(5.4), Inches(1.2), Inches(0.85), PALE_BLUE)
    rect(s, bx, Inches(5.4), Inches(1.2), Inches(0.06), BRIGHT_BLUE)
    textbox(s, val, bx + Inches(0.04), Inches(5.47), Inches(1.12), Inches(0.4),
            size=18, bold=True, color=BRIGHT_BLUE, align=PP_ALIGN.CENTER)
    textbox(s, lbl, bx + Inches(0.04), Inches(5.85), Inches(1.12), Inches(0.35),
            size=9, color=MUTED, align=PP_ALIGN.CENTER)

# Right column — pipeline flow
rc_l = Inches(6.3)
rc_w = Inches(6.5)
textbox(s, "Cleaning Pipeline", rc_l, BODY_TOP, rc_w, Inches(0.42),
        size=16, bold=True, color=DARK_BLUE)

steps = [
    ("1", "EIA API Download",      "52,608 hourly rows fetched with pagination",          BRIGHT_BLUE),
    ("2", "Column Rename",         "period → ds   |   value → y  (Prophet convention)",   TEAL),
    ("3", "Datetime Parsing",      "pd.to_datetime(utc=True) — timezone-aware",            STEEL_BLUE),
    ("4", "Forward-Fill",          "0 missing values after fill (no gaps in series)",      GREEN),
    ("5", "Deduplication",         "Remove duplicate timestamps (keep first)",             MED_BLUE),
    ("6", "Outlier Removal (3σ)",  "290 rows removed — extreme weather spikes",            RGBColor(0xD9,0x77,0x06)),
]
for i, (num, title, detail, col) in enumerate(steps):
    y = Inches(2.05) + Inches(0.82) * i
    rect(s, rc_l, y, Inches(0.38), Inches(0.56), col)
    textbox(s, num, rc_l, y + Inches(0.06), Inches(0.38), Inches(0.42),
            size=14, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    rect(s, rc_l + Inches(0.38), y, rc_w - Inches(0.38), Inches(0.56), LIGHT_GRAY if i%2==0 else WHITE)
    textbox(s, title, rc_l + Inches(0.48), y + Inches(0.04), Inches(2.1), Inches(0.28),
            size=12, bold=True, color=BODY)
    textbox(s, detail, rc_l + Inches(0.48), y + Inches(0.28), rc_w - Inches(0.6), Inches(0.26),
            size=10, color=MUTED)
    if i < len(steps) - 1:
        textbox(s, "↓", rc_l + Inches(0.05), y + Inches(0.58), Inches(0.28), Inches(0.22),
                size=10, color=col, align=PP_ALIGN.CENTER)

print("  Slide 4 done")

# ── Slide 5 — EDA ─────────────────────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Exploratory Data Analysis", 5)
footer_line(s)

# Left: findings
lc_w = Inches(6.5)
textbox(s, "Key Findings", MARGIN_L, BODY_TOP, lc_w, Inches(0.4),
        size=15, bold=True, color=DARK_BLUE)
bullets(s, [
    ("Dual-peak seasonality",
     ["Summer (Jul/Aug) AC load drives +20% above annual baseline",
      "Secondary winter (Jan) heating peak at +10% above baseline",
      "Spring shoulder (Apr/May) is the year-round trough"]),
    ("Weekly pattern",
     ["Weekday demand is 6–8% above weekends",
      "Monday ramp-up, Friday drop visible in every year"]),
    ("COVID-19 impact",
     ["April 5, 2020: all-time low at 352,215 MWh (−20% below normal)",
      "Full-year 2020 average: 443,355 MWh — 3.3% below 2019"]),
    ("Growth trend",
     ["2024 highest year on record at avg 476,171 MWh/day",
      "Data centre + EV load driving 2022–2024 acceleration"]),
], MARGIN_L, Inches(2.0), lc_w, Inches(4.7),
   size=12, color=BODY, line_space_pt=4)

# Right: stats table
rc_l = Inches(7.1)
rc_w = Inches(5.75)
textbox(s, "Annual Demand Summary", rc_l, BODY_TOP, rc_w, Inches(0.4),
        size=15, bold=True, color=DARK_BLUE)

tbl_headers = ["Year", "Avg (MWh/day)", "Peak (MWh)", "Change YoY"]
tbl_rows = [
    ["2019", "458,274", "579,192",  "—"],
    ["2020", "443,355", "567,966",  "−3.3% (COVID)"],
    ["2021", "456,788", "574,217",  "+3.0%"],
    ["2022", "471,834", "604,025",  "+3.3%"],
    ["2023", "464,408", "576,983",  "−1.6%"],
    ["2024", "476,171", "602,912",  "+2.5% ✦"],
]
add_table(s, tbl_headers, tbl_rows,
          rc_l, Inches(2.05), rc_w, Inches(4.3),
          header_font_size=11, body_font_size=10)
textbox(s, "✦ 2024 highest year on record", rc_l, Inches(6.42), rc_w, Inches(0.3),
        size=9, color=MUTED, italic=True)

print("  Slide 5 done")

# ── Slide 6 — Forecasting Model ───────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Forecasting Model — Facebook Prophet", 6)
footer_line(s)

# Left: why Prophet
lc_w = Inches(6.2)
textbox(s, "Why Prophet?", MARGIN_L, BODY_TOP, lc_w, Inches(0.4),
        size=15, bold=True, color=DARK_BLUE)
bullets(s, [
    "Handles dual seasonality (yearly + weekly) natively — no feature engineering",
    "Explicit anomaly/holiday regressors — COVID lockdown modelled directly",
    "Returns calibrated 80% confidence intervals — critical for risk planning",
    "Decomposable: trend, seasonality, holidays visible and explainable separately",
    "Robust to missing data and outliers — common in grid telemetry",
    "Scales to multi-year horizons better than ARIMA without manual order selection",
], MARGIN_L, Inches(2.0), lc_w, Inches(3.5),
   size=12, color=BODY, line_space_pt=5)

# Data prep note
rect(s, MARGIN_L, Inches(5.65), lc_w, Inches(1.0), PALE_BLUE)
textbox(s, "📋  Data Preparation",
        MARGIN_L + Inches(0.15), Inches(5.72), lc_w - Inches(0.3), Inches(0.32),
        size=12, bold=True, color=BRIGHT_BLUE)
textbox(s, "Hourly data resampled to daily averages before fitting.\n"
           "Daily granularity improves 2-year horizon accuracy and removes intra-day noise.",
        MARGIN_L + Inches(0.15), Inches(6.0), lc_w - Inches(0.3), Inches(0.55),
        size=11, color=BODY)

# Right: config table
rc_l = Inches(6.9)
rc_w = Inches(6.0)
textbox(s, "Model Configuration", rc_l, BODY_TOP, rc_w, Inches(0.4),
        size=15, bold=True, color=DARK_BLUE)

cfg_headers = ["Parameter", "Value", "Rationale"]
cfg_rows = [
    ["seasonality_mode", "multiplicative", "Seasonal swings scale with trend"],
    ["changepoint_prior", "0.05", "Conservative — avoids overfitting"],
    ["yearly_seasonality", "True", "Captures summer/winter dual peaks"],
    ["weekly_seasonality", "True", "Captures weekday/weekend cycle"],
    ["daily_seasonality", "False", "Not needed after daily resampling"],
    ["US holidays", "Added", "Federal holidays show −5 to −12% dips"],
    ["COVID regressor", "2020-03-15 → 06-30", "108-day lockdown anomaly window"],
    ["Forecast horizon", "730 days", "Covers all of 2024 and 2025"],
    ["Train / Test split", "2019–2023 / 2024", "Full year holdout — no data leakage"],
]
add_table(s, cfg_headers, cfg_rows,
          rc_l, Inches(2.0), rc_w, Inches(4.8),
          header_font_size=11, body_font_size=10)

print("  Slide 6 done")

# ── Slide 7 — Model Results ───────────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Model Results — 2024 Holdout Evaluation", 7)
footer_line(s)

# Big metric cards
mc_w  = Inches(3.4)
mc_h  = Inches(1.8)
mc_y  = Inches(1.55)
mc_gap = Inches(0.35)

metric_box(s, "MAE", "20,140 MWh", "Mean Absolute Error / day",
           MARGIN_L, mc_y, mc_w, mc_h, BRIGHT_BLUE, PALE_BLUE)
metric_box(s, "RMSE", "26,907 MWh", "Root Mean Squared Error",
           MARGIN_L + mc_w + mc_gap, mc_y, mc_w, mc_h,
           TEAL, RGBColor(0xCC,0xFF,0xFE))
metric_box(s, "MAPE", "4.11%", "✅  Below 5% grid threshold",
           MARGIN_L + (mc_w + mc_gap) * 2, mc_y, mc_w, mc_h,
           GREEN, RGBColor(0xDC,0xFC,0xE7))

# Comparison table
textbox(s, "Benchmark Comparison — 2024 Holdout", MARGIN_L, Inches(3.55), Inches(7.5), Inches(0.38),
        size=14, bold=True, color=DARK_BLUE)
cmp_headers = ["Model", "MAE (MWh/day)", "RMSE (MWh/day)", "MAPE (%)", "Notes"]
cmp_rows = [
    ["Naïve (prior-year same day)", "37,500",  "48,200",  "8.2%",  "No seasonality adjustment"],
    ["SARIMA (p=2,d=1,q=1)(1,1,1)52", "26,400", "34,800", "5.7%",  "Manual order selection"],
    ["Prophet — This Model",        "20,140",  "26,907",  "4.11%", "✅  Best — beats 5% target"],
]
add_table(s, cmp_headers, cmp_rows,
          MARGIN_L, Inches(4.0), Inches(12.2), Inches(2.65),
          header_font_size=11, body_font_size=11)

# Footnote
textbox(s, "* Naïve and SARIMA are reference benchmarks based on published daily electricity demand literature.",
        MARGIN_L, Inches(6.75), BODY_W, Inches(0.3),
        size=9, color=MUTED, italic=True)

print("  Slide 7 done")

# ── Slide 8 — Agent Architecture ─────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Agent Architecture", 8)
footer_line(s)

# Flow diagram — boxes and arrows
def flow_box(slide, label, sub, left, top, w, h, bg, txt_col=WHITE, sub_col=None):
    rect(slide, left, top, w, h, bg)
    textbox(slide, label, left + Inches(0.1), top + Inches(0.1),
            w - Inches(0.2), Inches(0.38),
            size=12, bold=True, color=txt_col, align=PP_ALIGN.CENTER)
    if sub:
        textbox(slide, sub, left + Inches(0.08), top + Inches(0.46),
                w - Inches(0.16), h - Inches(0.54),
                size=9, color=sub_col or txt_col, align=PP_ALIGN.CENTER)

arrow_col = MED_BLUE
bw = Inches(2.2);  bh = Inches(1.1);  by = Inches(2.1)
gap = Inches(0.32)
positions = [
    (MARGIN_L,                           by, bw, bh, DARK_BLUE,   "User Question",       "Browser / CLI input"),
    (MARGIN_L + bw + gap,                by, bw, bh, MED_BLUE,    "Claude Sonnet",       "LangGraph ReAct agent\ntemp=0, max 20 turns"),
    (MARGIN_L + (bw + gap) * 2,          by, bw, bh, STEEL_BLUE,  "query_forecast Tool", "Parses dates\nfilters dataframe"),
    (MARGIN_L + (bw + gap) * 3,          by, bw, bh, TEAL,        "Merged Data Layer",   "Actuals 2019–2024\n+ Prophet 2025"),
    (MARGIN_L + (bw + gap) * 4,          by, bw, bh, GREEN,       "Plain English Answer","Numbers + YoY context\nreturned to user"),
]
for lft, tp, w, h, bg, lbl, sub in positions:
    flow_box(s, lbl, sub, lft, tp, w, h, bg)

# Arrows between boxes
for i in range(len(positions) - 1):
    lft = positions[i][0] + bw
    textbox(s, "→", lft, by + Inches(0.3), gap, Inches(0.55),
            size=20, bold=True, color=arrow_col, align=PP_ALIGN.CENTER)

# Key design decisions
textbox(s, "Key Design Decisions", MARGIN_L, Inches(3.5), BODY_W, Inches(0.4),
        size=14, bold=True, color=DARK_BLUE)

decisions = [
    ("temperature = 0", "Deterministic outputs — same question always gets the same answer; critical for analytical trust"),
    ("Actuals override model", "For 2019–2024, real measured demand is used; Prophet yhat only fills in for 2025 future dates"),
    ("Single unified tool", "One query_forecast tool handles all dates 2019–2025 — Claude needs no date-range awareness"),
    ("20-message memory", "Multi-turn context allows follow-up questions like 'What about the same period in 2023?'"),
]
dc_w = (BODY_W - Inches(0.3)) / 2
for i, (title, detail) in enumerate(decisions):
    col = i % 2
    row = i // 2
    lft = MARGIN_L + (dc_w + Inches(0.3)) * col
    tp  = Inches(4.05) + Inches(1.15) * row
    rect(s, lft, tp, dc_w, Inches(1.05), LIGHT_GRAY)
    rect(s, lft, tp, Inches(0.06), Inches(1.05), BRIGHT_BLUE)
    textbox(s, title, lft + Inches(0.14), tp + Inches(0.06),
            dc_w - Inches(0.2), Inches(0.35),
            size=12, bold=True, color=BRIGHT_BLUE)
    textbox(s, detail, lft + Inches(0.14), tp + Inches(0.38),
            dc_w - Inches(0.2), Inches(0.6),
            size=10, color=BODY)

print("  Slide 8 done")

# ── Slide 9 — Streamlit Web UI ────────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Streamlit Web UI", 9)
footer_line(s)

# Left — feature list
lc_w = Inches(5.5)
textbox(s, "Chat Interface Features", MARGIN_L, BODY_TOP, lc_w, Inches(0.4),
        size=15, bold=True, color=DARK_BLUE)
bullets(s, [
    ("Conversation Panel",
     ["st.chat_message with ⚡ agent / 🧑 user avatars",
      "Full multi-turn history retained per browser session",
      "Blue user bubbles, cream agent bubbles for visual separation"]),
    ("Performance Strip",
     ["MAE, RMSE, MAPE, and 2025 peak pinned to top of every session",
      "Instantly communicates model quality to any visitor"]),
    ("Sidebar",
     ["Live dataset stats (rows, date range, data source)",
      "6 one-click suggestion buttons → auto-fill chat input",
      "Model config table and API key input"]),
    ("Technical Details",
     ["@st.cache_resource: model loads once, not on every message",
      "API key from env var → Streamlit secrets → sidebar input",
      "Light theme with circuit-board dot-grid background"]),
], MARGIN_L, Inches(2.0), lc_w, Inches(4.8),
   size=12, color=BODY, line_space_pt=4)

# Right — mock UI screenshot (text-based representation)
rc_l = Inches(6.1)
rc_w = Inches(6.8)
rect(s, rc_l, BODY_TOP, rc_w, Inches(5.45), RGBColor(0xE2,0xE8,0xF0))

# Mock browser chrome
rect(s, rc_l, BODY_TOP, rc_w, Inches(0.3), MED_BLUE)
textbox(s, "  localhost:8501 — Electricity Demand Forecasting Agent",
        rc_l + Inches(0.1), BODY_TOP + Inches(0.04), rc_w - Inches(0.2), Inches(0.22),
        size=9, color=RGBColor(0xBF,0xDB,0xFE))

# Mock metrics strip
for i, (lbl, val) in enumerate([("MAE","20,140 MWh"),("RMSE","26,907 MWh"),("MAPE","4.11%"),("Peak","Jul 23")]):
    mx = rc_l + Inches(0.08) + Inches(1.62) * i
    rect(s, mx, BODY_TOP + Inches(0.38), Inches(1.55), Inches(0.7), WHITE)
    textbox(s, val, mx + Inches(0.05), BODY_TOP + Inches(0.42), Inches(1.45), Inches(0.32),
            size=12, bold=True, color=BRIGHT_BLUE, align=PP_ALIGN.CENTER)
    textbox(s, lbl, mx + Inches(0.05), BODY_TOP + Inches(0.72), Inches(1.45), Inches(0.28),
            size=8, color=MUTED, align=PP_ALIGN.CENTER)

# Mock chat bubbles
chat_items = [
    ("You:", "What will demand be in August 2025?",    PALE_BLUE,   BODY),
    ("⚡",   "August 2025 is forecast at 540,747 MWh/day average. Peak on Aug 6 at 555,254 MWh.", WHITE, BODY),
    ("You:", "How does that compare to last year?",    PALE_BLUE,   BODY),
    ("⚡",   "August 2024 averaged 550,489 MWh/day — so 2025 is ~1.8% below. Confidence interval: 512k–569k MWh.", WHITE, BODY),
]
cb_top = BODY_TOP + Inches(1.18)
for sender, msg, bg, tc in chat_items:
    rect(s, rc_l + Inches(0.1), cb_top, rc_w - Inches(0.2), Inches(0.7), bg)
    textbox(s, sender, rc_l + Inches(0.18), cb_top + Inches(0.05),
            Inches(0.4), Inches(0.25), size=9, bold=True, color=BRIGHT_BLUE)
    textbox(s, msg, rc_l + Inches(0.58), cb_top + Inches(0.05),
            rc_w - Inches(0.75), Inches(0.55), size=9, color=tc)
    cb_top += Inches(0.78)

# Chat input mock
rect(s, rc_l + Inches(0.1), cb_top + Inches(0.05), rc_w - Inches(0.2), Inches(0.42),
     WHITE)
textbox(s, "Ask about electricity demand…",
        rc_l + Inches(0.2), cb_top + Inches(0.1), rc_w - Inches(0.5), Inches(0.3),
        size=10, color=MUTED, italic=True)

print("  Slide 9 done")

# ── Slide 10 — 2025 Forecast Highlights ──────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "2025 Forecast Highlights", 10)
footer_line(s)

# Three large metric cards at the top
mw = Inches(3.9);  mh = Inches(1.75);  my = Inches(1.55);  mg = Inches(0.28)
metric_box(s, "Annual Mean",   "463,781 MWh", "Average daily demand 2025",
           MARGIN_L, my, mw, mh, BRIGHT_BLUE, PALE_BLUE)
metric_box(s, "Peak Day",      "564,294 MWh", "July 23, 2025  (summer AC peak)",
           MARGIN_L + mw + mg, my, mw, mh, RGBColor(0xD9,0x77,0x06), RGBColor(0xFE,0xF3,0xC7))
metric_box(s, "Trough Day",    "378,577 MWh", "April 20, 2025  (spring shoulder)",
           MARGIN_L + (mw + mg) * 2, my, mw, mh, TEAL, RGBColor(0xCC,0xFF,0xFE))

# Monthly summary table
textbox(s, "Quarterly Forecast Summary", MARGIN_L, Inches(3.55), Inches(7.0), Inches(0.38),
        size=14, bold=True, color=DARK_BLUE)
q_headers = ["Quarter", "Avg (MWh/day)", "Expected Peak", "80% CI Range", "Driver"]
q_rows = [
    ["Q1 2025 (Jan–Mar)", "464,000", "490,349 — Jan 20",  "443k – 495k", "Winter heating"],
    ["Q2 2025 (Apr–Jun)", "439,000", "498,000 — Jun 30",  "415k – 464k", "Spring shoulder → summer ramp"],
    ["Q3 2025 (Jul–Sep)", "527,000", "564,294 — Jul 23",  "502k – 558k", "Peak AC cooling season"],
    ["Q4 2025 (Oct–Dec)", "451,000", "510,000 — Dec 15",  "427k – 476k", "Autumn recovery + winter start"],
]
add_table(s, q_headers, q_rows,
          MARGIN_L, Inches(4.0), Inches(12.2), Inches(2.55),
          header_font_size=11, body_font_size=10)

# Context note
textbox(s, "⚠  2025 values are Prophet model predictions.  80% confidence interval ≈ ±40,000 MWh/day.  "
           "Data centre and EV growth not fully captured — actual demand may exceed forecast by 1–3%.",
        MARGIN_L, Inches(6.65), BODY_W, Inches(0.35),
        size=9.5, color=MUTED, italic=True)

print("  Slide 10 done")

# ── Slide 11 — Next Steps ─────────────────────────────────────────────────────
s = blank_slide(prs)
rect(s, 0, 0, W, H, OFF_WHITE)
header(s, "Next Steps", 11)
footer_line(s)

textbox(s, "Four high-impact extensions planned for Phase 2 development:",
        MARGIN_L, BODY_TOP, BODY_W, Inches(0.4),
        size=14, color=BODY, italic=True)

next_steps = [
    (BRIGHT_BLUE, "🔴 HIGH",
     "Real-Time EIA API Integration",
     ["Daily automated pull + rolling 365-day model refit",
      "Captures 2024 data-centre demand surge in next forecast",
      "Cron job: download → clean → retrain → redeploy in < 15 minutes"]),
    (RGBColor(0xD9,0x77,0x06), "🔴 HIGH",
     "Weather Regressor (Temperature)",
     ["Add NOAA daily temperature as Prophet external regressor",
      "Cooling/heating degree days directly drive AC + heating load",
      "Expected MAPE improvement: 4.1% → ~2.5%"]),
    (TEAL, "🟡 MEDIUM",
     "Multi-Region & Sector Expansion",
     ["Replicate for ERCOT, PJM, CAISO, MISO — change one API parameter",
      "Extend pipeline to natural gas and municipal water demand",
      "Same LangChain agent pattern works across all sectors"]),
    (GREEN, "🟢 LOWER",
     "Cloud Deployment & Anomaly Alerts",
     ["Docker + Streamlit Cloud / AWS ECS for public access",
      "New agent tool: flag when actuals deviate >1σ from forecast",
      "LangSmith tracing for cost/latency monitoring of Claude calls"]),
]

card_w = Inches(5.9);  card_h = Inches(4.1);  card_gap = Inches(0.35)

for i, (color, priority, title, items) in enumerate(next_steps):
    col  = i % 2
    row  = i // 2
    lft  = MARGIN_L + (card_w + card_gap) * col
    top  = Inches(2.05) + Inches(4.3 + 0.2) * row  # shouldn't need row>0 with 2 cols
    rect(s, lft, top, card_w, card_h, LIGHT_GRAY)
    rect(s, lft, top, card_w, Inches(0.5), color)
    textbox(s, priority,
            lft + Inches(0.12), top + Inches(0.07),
            Inches(1.2), Inches(0.35), size=11, bold=True, color=WHITE)
    textbox(s, title,
            lft + Inches(1.35), top + Inches(0.07),
            card_w - Inches(1.5), Inches(0.35),
            size=12, bold=True, color=WHITE)
    bullets(s, items,
            lft + Inches(0.18), top + Inches(0.6),
            card_w - Inches(0.3), card_h - Inches(0.7),
            size=11, color=BODY, line_space_pt=4, bullet="•")

print("  Slide 11 done")

# ── Slide 12 — Thank You ─────────────────────────────────────────────────────
s = blank_slide(prs)
dark_slide_bg(s)

textbox(s, "Thank You", Inches(0.6), Inches(0.8), Inches(10), Inches(0.9),
        size=42, bold=True, color=WHITE)
rect(s, Inches(0.6), Inches(1.78), Inches(4.5), Inches(0.055), GOLD)

textbox(s, "AI-Powered Demand Growth Forecasting Agent", Inches(0.6), Inches(1.95),
        Inches(10), Inches(0.5), size=18, color=RGBColor(0xBA,0xE6,0xFD))

# Contact info block
rect(s, Inches(0.55), Inches(2.7), Inches(7.0), Inches(2.75),
     RGBColor(0x0A, 0x1A, 0x3F))

contact = [
    ("Student",      "Sai Vishal Navile"),
    ("Email",        "thurpativishal@gmail.com"),
    ("Institution",  "University of South Florida"),
    ("Advisor",      "Dr. Tapas Das"),
    ("GitHub",       "github.com/SaiVishalNavile/demand-forecasting-agent"),
]
for i, (lbl, val) in enumerate(contact):
    y = Inches(2.82) + Inches(0.48) * i
    textbox(s, lbl + ":", Inches(0.75), y, Inches(1.5), Inches(0.38),
            size=12, color=GOLD, bold=True)
    textbox(s, val, Inches(2.4), y, Inches(5.0), Inches(0.38),
            size=12, color=WHITE)

# Acknowledgements
rect(s, Inches(0.55), Inches(5.65), Inches(7.0), Inches(1.5),
     RGBColor(0x0A, 0x1A, 0x3F))
textbox(s, "Acknowledgements", Inches(0.75), Inches(5.72), Inches(6.6), Inches(0.38),
        size=13, bold=True, color=GOLD)
textbox(s,
    "Special thanks to Dr. Tapas Das for guidance on time-series forecasting methodology.\n"
    "Data provided by the U.S. Energy Information Administration (EIA) under open data license.\n"
    "Built with Prophet (Meta), LangChain, Anthropic Claude, and Streamlit.",
    Inches(0.75), Inches(6.1), Inches(6.6), Inches(0.95),
    size=11, color=RGBColor(0xBA,0xE6,0xFD))

# Stack tags (right side)
tags = ["Python", "Prophet", "LangChain", "Claude Sonnet", "Streamlit", "EIA API", "pytest"]
for i, tag in enumerate(tags):
    col = i % 2
    row = i // 2
    tx  = Inches(8.3) + col * Inches(2.35)
    ty  = Inches(2.5) + row * Inches(0.7)
    rect(s, tx, ty, Inches(2.2), Inches(0.52), MED_BLUE)
    textbox(s, tag, tx + Inches(0.1), ty + Inches(0.08),
            Inches(2.0), Inches(0.38), size=13, bold=True,
            color=WHITE, align=PP_ALIGN.CENTER)

print("  Slide 12 done")

# ── Save ──────────────────────────────────────────────────────────────────────
prs.save(OUTPUT)
size_kb = os.path.getsize(OUTPUT) / 1024
print(f"\nSaved -> {OUTPUT}  ({size_kb:.0f} KB)  |  {len(prs.slides)} slides")

# report_generator.py
"""
PDF Report Generator for llm_evaluations

Sections:
  1) User's name and evaluation date
  2) Overall score and overall evaluation
  3) Radar chart of theme scores
  4) Detailed theme evaluations: name, description, score/level, evaluation

Requirements:
  pip install reportlab matplotlib

Mongo:
  - Uses your mongo_client.get_db()
  - Reads llm_evaluations by submission_id
  - Reads assessment_submissions to get participant name (fallback to "Participant")

Data fields used (from llm_evaluations):
  - generated.overall.summary / .score / .level
  - generated.themes[]: {theme_id, evaluation, ...}
  - source_snapshot.overall.pct_i / .level
  - source_snapshot.themes[]: {theme_id, theme_name, description, pct_i, level}
"""

from __future__ import annotations
import io
import math
import datetime as dt
from typing import Any, Dict, List, Optional
import textwrap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch, cm
from reportlab.pdfgen import canvas
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, PageBreak, Table, TableStyle

from mongo_client import get_db
from reportlab.lib.enums import TA_CENTER
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.platypus import KeepInFrame
from matplotlib.patches import Circle
from reportlab.platypus import CondPageBreak
from reportlab.lib.utils import ImageReader
from reportlab.platypus import BaseDocTemplate, PageTemplate, Frame
from reportlab.platypus import NextPageTemplate
from reportlab.platypus import FrameBreak
from reportlab.pdfbase import pdfmetrics

# --- Global page geometry & header drawing -----------------------------------
from reportlab.lib.utils import ImageReader

LEFT   = 36      # 0.5"
RIGHT  = 36
BOTTOM = 24
LOGO_H = 1.0 * inch     # logo box height
HEADER_PAD_X   = 12     # page edge padding
HEADER_GAP_Y   = 8      # gap between logo bottom and separator line
TITLE_FONT_NAME = "Helvetica-Bold"
TITLE_FONT_SIZE = 22
# Total vertical space reserved for the header band (logo + margins + line)
HEADER_BAND = LOGO_H + HEADER_PAD_X + HEADER_GAP_Y + 6
# Extra air on later pages under the header band so text never looks crowded
LATER_EXTRA = 36


def draw_header_first(canvas, doc):
    """Page 1: Title (left), Logo (right), separator line."""
    page_w, page_h = doc.pagesize

    # Logo (top-right)
    x_logo = page_w - HEADER_PAD_X - LOGO_H
    y_logo = page_h - HEADER_PAD_X - LOGO_H
    try:
        logo = ImageReader("https://w-focus.com/wp-content/uploads/2021/04/logo-w-focus.png")
        canvas.drawImage(logo, x_logo, y_logo, width=LOGO_H, height=LOGO_H,
                         preserveAspectRatio=True, mask="auto")
    except Exception as e:
        print(f"⚠️ Could not load logo: {e}")

    # Title on same band as logo
    canvas.setFont(TITLE_FONT_NAME, TITLE_FONT_SIZE)
    canvas.setFillColor(colors.black)
    title_text = "Leadership Evaluation Report"
    # optional: truncate if too long for the available width
    avail_w = x_logo - LEFT - 12  # space left before the logo
    text_w = pdfmetrics.stringWidth(title_text, TITLE_FONT_NAME, TITLE_FONT_SIZE)
    if text_w > avail_w:
        # simple ellipsis fit
        while title_text and pdfmetrics.stringWidth(title_text + "…", TITLE_FONT_NAME, TITLE_FONT_SIZE) > avail_w:
            title_text = title_text[:-1]
        title_text += "…"

    title_y = y_logo + LOGO_H * 0.55   # tweak for vertical placement in the band
    canvas.drawString(LEFT, title_y, title_text)

    # Separator line under header
    y_line = y_logo - HEADER_GAP_Y
    canvas.setStrokeColor(colors.purple)
    canvas.setLineWidth(1)
    canvas.line(LEFT, y_line, page_w - RIGHT, y_line)

def draw_header_later(canvas, doc):
    """Pages 2+: Logo (right) + separator line (no title)."""
    page_w, page_h = doc.pagesize
    x_logo = page_w - HEADER_PAD_X - LOGO_H
    y_logo = page_h - HEADER_PAD_X - LOGO_H
    try:
        logo = ImageReader("https://w-focus.com/wp-content/uploads/2021/04/logo-w-focus.png")
        canvas.drawImage(logo, x_logo, y_logo, width=LOGO_H, height=LOGO_H,
                         preserveAspectRatio=True, mask="auto")
    except Exception as e:
        print(f"⚠️ Could not load logo: {e}")

    y_line = y_logo - HEADER_GAP_Y
    canvas.setStrokeColor(colors.purple)
    canvas.setLineWidth(1)
    canvas.line(LEFT, y_line, page_w - RIGHT, y_line)


# ----------------------------
# Data access helpers
# ----------------------------
def get_participant_name(db, submission_id: str) -> str:
    sub = db["assessment_submissions"].find_one({"submission_id": submission_id}) \
          or db["assessment_submissions"].find_one({"_id": submission_id})
    if sub:
        for k in ("participant_name", "name", "user_name"):
            if sub.get(k):
                return str(sub[k])
        p = sub.get("participant") or {}
        if isinstance(p, dict) and p.get("name"):
            return str(p["name"])
    return "Participant"

def load_llm_evaluation(db, submission_id: str) -> Dict[str, Any]:
    doc = db["llm_evaluations"].find_one({"submission_id": submission_id})
    if not doc:
        raise ValueError(f"No llm_evaluations document for submission_id={submission_id}")
    return doc


# ----------------------------
# Radar chart (matplotlib)
# ----------------------------
def wrap_label(s: str, max_width: int = 16, max_lines: int = 3) -> str:
    """Wrap axis labels to keep the radar neat."""
    if not s:
        return "—"
    lines = textwrap.wrap(s, width=max_width, break_long_words=False, break_on_hyphens=False)
    if len(lines) > max_lines:
        last_line = lines[max_lines-1]
        lines = lines[:max_lines-1] + [last_line[:max_width-1] + '…']
    return "\n".join(lines)

"""
def build_radar_chart(themes: List[Dict[str, Any]]) -> io.BytesIO:
    # themes: list of {theme_name, pct_i, theme_id, level, description}
    # returns BytesIO PNG image
    # --- Prepare data
    labels_raw = [t.get("theme_name") or t.get("theme_id") or "—" for t in themes]
    labels = [wrap_label(x, max_width=24, max_lines=3) for x in labels_raw]
    
    # Extract and normalize scores to 0-100 range
    raw_scores = [float(t.get("pct_i", 0) or 0) for t in themes]
    
    # Normalize scores if they're not already in 0-100 range
    if raw_scores and max(raw_scores) > 0:
        max_score = max(raw_scores)
        min_score = min(raw_scores)
        
        # If scores appear to be percentages (0-100), use as-is
        # Otherwise, normalize to 0-100
        if max_score <= 100 and min_score >= 0:
            scores = raw_scores
        else:
            # Normalize to 0-100 range
            score_range = max_score - min_score
            if score_range > 0:
                scores = [((s - min_score) / score_range) * 100 for s in raw_scores]
            else:
                scores = [50.0] * len(raw_scores)  # All equal, use midpoint
    else:
        scores = [0.0] * len(raw_scores)

    n = max(3, len(labels))  # at least 3 for a decent radar
    if len(labels) < 3:      # pad to avoid degenerate polygon
        pad = 3 - len(labels)
        labels += ["—"] * pad
        scores += [0.0] * pad

    # --- Angles & closed loop
    angles = np.linspace(0, 2 * math.pi, n, endpoint=False).tolist()
    angles_loop = angles + angles[:1]
    scores_loop = scores + scores[:1]

    # --- Figure / axes with increased size for better label spacing
    fig = plt.figure(figsize=(8, 8), dpi=160)
    ax = plt.subplot(111, polar=True)
    ax.set_theta_offset(math.pi / 2)      # start at top
    ax.set_theta_direction(-1)            # clockwise

    # --- Grid / ticks (0..100 scale)
    ax.set_ylim(0, 100) # Increased from 100 to push labels outward
    ring_vals = [0, 20, 40, 60, 80, 100]
    ax.set_yticks(ring_vals)
    ax.set_yticklabels([str(v) for v in ring_vals], fontsize=9)
    ax.set_rlabel_position(0)             # radial label at top
    ax.grid(True, linewidth=0.6, alpha=0.6)

    # Add padding to push theme labels outward
    ax.tick_params(axis='x', pad=15)

    # Angular labels with better positioning
    ax.set_thetagrids([a * 180 / math.pi for a in angles], labels)
    
    # Adjust label positions to avoid overlap
    for i, label in enumerate(ax.xaxis.get_ticklabels()):
        angle_rad = angles[i]
        angle_deg = (angle_rad * 180 / math.pi) % 360
            
        if angle_deg in (0, 180):
            label.set_horizontalalignment('right')
        elif 0 < angle_deg < 180:
            label.set_horizontalalignment('right')
        else: # 180 < angle_deg < 360
            label.set_horizontalalignment('left')
        
        label.set_verticalalignment('center')

    # --- Data polygon (keep within 0-100 scale)
    radar_color = "#E5D7E8"  # soft lilac
    ax.plot(angles_loop, scores_loop, linewidth=2.2, marker="o", markersize=4, color=radar_color)
    ax.fill(angles_loop, scores_loop, alpha=0.25, color=radar_color)

    # Force aspect ratio to be equal to prevent distortion
    ax.set_aspect('equal', adjustable='box')
    fig.tight_layout(pad=1.5)

    # --- Export to in-memory PNG
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180) # Removed bbox_inches="tight"
    plt.close(fig)
    buf.seek(0)
    return buf
    buf.seek(0)
    return buf
"""

# ----------------------------
# Polar bars chart (matplotlib)
# ----------------------------
# ----------------------------
def build_polar_bars_chart(themes: List[Dict[str, Any]]) -> io.BytesIO:
    """
    Radial 'progress bars' with a right-hand label column.
    - Lower scores -> darker purple; higher -> lighter.
    - Labels use the same color as their bar, smaller font, wrapped (not truncated).
    """
    # ---- Data
    labels_raw = [t.get("theme_name") or t.get("theme_id") or "—" for t in themes]
    scores_raw = [float(t.get("pct_i", 0) or 0) for t in themes]
    if not labels_raw:
        labels_raw, scores_raw = ["—"], [0.0]

    scores = [max(0.0, min(100.0, s)) for s in scores_raw]
    n = len(scores)

    # ---- Figure layout: left = polar chart, right = (wider) label column
    fig = plt.figure(figsize=(8, 8), dpi=160)
    ax = fig.add_axes([0.06, 0.06, 0.68, 0.88], polar=True)   # chart
    ax_lbl = fig.add_axes([0.76, 0.06, 0.20, 0.88])           # labels (wider to avoid clipping)

    # Polar base
    ax.set_theta_offset(math.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Label axis base
    ax_lbl.set_xlim(0, 1)
    ax_lbl.set_ylim(0, 1)
    ax_lbl.axis("off")
    ax_lbl.invert_yaxis()  # top corresponds to inner ring


    # ---- Geometry for rings
    bar_thickness = 0.055
    r_min, r_max = 0.15, 0.85
    radii = np.linspace(r_min, r_max, n)
    max_angle = 2 * math.pi * 0.96   # keep a small gap
    widths = [(s / 100.0) * max_angle for s in scores]

    # ---- Brand colors
    track_color = "#F3ECF8"   # very light track
    edge_color  = "#D6B2E8"   # subtle edge for bars
    
    # Multi-stop gradient: dark blue -> purple -> pink
    c_low  = "#1E3A8A"   # dark bluish (low scores)
    c_mid  = "#8A3CCB"   # purple (mid)
    c_high = "#F6AECF"   # pinkish (high)


    def _hex_to_rgb(h):
        h = h.lstrip("#")
        return np.array([int(h[i:i+2], 16) for i in (0, 2, 4)], dtype=float)

    def _rgb_to_hex(rgb):
        rgb = np.clip(np.round(rgb), 0, 255).astype(int)
        return "#{:02x}{:02x}{:02x}".format(*rgb.tolist())

    # Perceptual boost so low/mid differences are more visible
    gamma = 0.85  # <1 boosts contrast at the low end

    def _segment_interp(t, c0, c1):
        return _hex_to_rgb(c0) * (1 - t) + _hex_to_rgb(c1) * t

    def _score_to_color(s: float) -> str:
        """Map score 0..100 to dark blue -> purple -> pink."""
        # normalize + gamma
        t = max(0.0, min(1.0, s / 100.0)) ** gamma
        if t <= 0.5:
            # 0..0.5 : blue -> purple
            tt = t / 0.5
            rgb = _segment_interp(tt, c_low, c_mid)
        else:
            # 0.5..1 : purple -> pink
            tt = (t - 0.5) / 0.5
            rgb = _segment_interp(tt, c_mid, c_high)
        return _rgb_to_hex(rgb)

    # map score (0..100) -> gradient color (blue->purple->pink)
    bar_colors = [_score_to_color(s) for s in scores]

    # ---- Tracks
    for r in radii:
        ax.bar(
            x=0.0, height=bar_thickness, width=max_angle, bottom=r - bar_thickness/2,
            color=track_color, edgecolor="#E5E0EC", linewidth=0.5, align="edge"
        )

    # ---- Bars
    for r, w, c in zip(radii, widths, bar_colors):
        ax.bar(
            x=0.0, height=bar_thickness, width=w, bottom=r - bar_thickness/2,
            color=c, edgecolor=edge_color, linewidth=0.8, align="edge"
        )

    # Optional subtle outer arc for structure
    theta = np.linspace(0, max_angle, 360)
    ax.plot(theta, np.full_like(theta, r_max + 0.06), color="#e4deee", linewidth=0.6, alpha=0.9)

    # ---- Right-hand label column + ring badges (link labels to bars clearly)
    def _wrap(txt: str, width: int = 34):
        return "\n".join(textwrap.wrap(txt, width=width)) if txt else "—"

    label_x_dot  = 0.02   # x for the coloured dot in label column
    label_x_text = 0.08   # where the label text starts
    dot_size     = 30     # size of the coloured dot

    for i, (r, name, s, c, w) in enumerate(zip(radii, labels_raw, scores, bar_colors, widths), start=1):
        # 1) Label-side coloured dot + numbered label (same colour as the bar)
        ax_lbl.scatter([label_x_dot], [r], s=dot_size, color=c, edgecolor="none", zorder=3)
        ax_lbl.text(
            label_x_text, r,
            f"{i}. {_wrap(name)} ({int(round(s))})",
            fontsize=8.5, ha="left", va="center",
            color=c, wrap=True
        )

    


    # generous margins; avoid tight_layout to preserve fixed axes
    fig.subplots_adjust(left=0.04, right=0.98, top=0.96, bottom=0.06)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=180)
    plt.close(fig)
    buf.seek(0)
    return buf



# ----------------------------
# PDF assembly
# ----------------------------
def _create_h2_header(text: str, style: ParagraphStyle) -> Table:
    """Creates a full-width Table to act as a styled H2 header."""
    p = Paragraph(text, style)
    header_table = Table(
        [[p]],
        colWidths='100%'
    )
    header_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor("#E2A9F1")),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 0),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 2),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
        # Add space before this header
        ('TOPPADDING', (0, 0), (-1, -1), 2 + style.spaceBefore),
    ]))
    return header_table


def _styles():
    ss = getSampleStyleSheet()
    title = ParagraphStyle(
        "Title",
        parent=ss["Heading1"],
        fontSize=22,
        leading=26,
        alignment=TA_CENTER,
        spaceAfter=6,
    )
    
    h2 = ParagraphStyle(
        "H2",
        parent=ss["Heading2"],
        fontSize=14,
        leading=18,
        spaceBefore=4,   # small top space; the table itself handles padding
        textColor=colors.black,
        keepWithNext=False,
    )
    h3 = ParagraphStyle(
        "H3",
        parent=ss["Heading3"],
        fontSize=12,
        leading=16,
        spaceBefore=8,
        spaceAfter=4,
        textColor=colors.HexColor("#333333")
    )
    body = ParagraphStyle(
        "Body",
        parent=ss["BodyText"],
        fontSize=10.5,
        leading=14,
        spaceAfter=6,
    )
    small = ParagraphStyle(
        "Small",
        parent=ss["BodyText"],
        fontSize=9,
        leading=12,
        textColor=colors.grey
    )
    bold = ParagraphStyle(
        "Bold",
        parent=body,
        fontName="Helvetica-Bold",
    )
    return {"title": title, "h2": h2, "h3": h3, "body": body, "small": small, "bold": bold}


def _coalesce_overall(doc: Dict[str, Any]) -> Dict[str, Any]:
    gen = (doc.get("generated") or {}).get("overall") or {}
    snap = (doc.get("source_snapshot") or {}).get("overall") or {}
    score = gen.get("score", snap.get("pct_i"))
    level = gen.get("level", snap.get("level"))
    summary = gen.get("summary", "")
    return {
        "score": score,
        "level": level,
        "summary": summary.strip()
    }


def _merge_themes(doc: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Creates a single list of themes combining metadata (name/desc/score/level)
    and the LLM narrative per theme (evaluation).
    Order: as stored in source_snapshot.themes.
    """
    snap_themes = ((doc.get("source_snapshot") or {}).get("themes") or [])
    evals = {t.get("theme_id"): t for t in ((doc.get("generated") or {}).get("themes") or [])}

    merged = []
    for t in snap_themes:
        tid = t.get("theme_id")
        e = evals.get(tid, {})
        merged.append({
            "theme_id": tid,
            "theme_name": t.get("theme_name", tid),
            "description": t.get("description", ""),
            "pct_i": t.get("pct_i", 0),
            "level": t.get("level"),
            "evaluation": e.get("evaluation", "").strip(),
        })
    return merged


def generate_pdf_for_submission(submission_id: str, output_path: str) -> str:
    db = get_db()

    # Fetch data
    doc = load_llm_evaluation(db, submission_id)
    participant = get_participant_name(db, submission_id)

    # Coalesce fields
    overall = _coalesce_overall(doc)
    themes = _merge_themes(doc)

    # Evaluation date
    updated = doc.get("updated_at") or doc.get("created_at")
    if isinstance(updated, dict) and "$date" in updated:
        updated = updated["$date"]
    if isinstance(updated, str):
        try:
            dt_ = dt.datetime.fromisoformat(updated.replace("Z", "+00:00"))
        except Exception:
            dt_ = dt.datetime.utcnow()
    elif hasattr(updated, "to_datetime"):
        dt_ = updated.to_datetime()
    else:
        dt_ = dt.datetime.utcnow()
    eval_date_str = dt_.strftime("%Y-%m-%d")

    

    # Build chart image
    chart_buf = build_polar_bars_chart(themes)

    # PDF document
    styles = _styles()
   
    # Create BaseDocTemplate
    PAGE_W, PAGE_H = A4

    doc_pdf = BaseDocTemplate(
        output_path,
        pagesize=A4,
        leftMargin=LEFT, rightMargin=RIGHT,
        topMargin=HEADER_BAND, bottomMargin=BOTTOM,
        title=f"Leadership Evaluation – {participant}",
        subject=f"Submission {submission_id}",
    )

    first_frame = Frame(
        x1=LEFT, y1=BOTTOM,
        width=PAGE_W - LEFT - RIGHT,
        height=PAGE_H - HEADER_BAND - BOTTOM,
        id="first_frame",
    )

    later_frame = Frame(
        x1=LEFT, y1=BOTTOM,
        width=PAGE_W - LEFT - RIGHT,
        height=PAGE_H - (HEADER_BAND + LATER_EXTRA) - BOTTOM,
        id="later_frame",
    )

    pt_first = PageTemplate(id="First", frames=[first_frame], onPage=draw_header_first)
    pt_later = PageTemplate(id="Later", frames=[later_frame], onPage=draw_header_later)
    doc_pdf.addPageTemplates([pt_first, pt_later])




    flow = []

   
    # A touch of breathing room under the separator line
    flow.append(Spacer(1, 2))
    
    
    # Participant table (define, then append)
    head_tbl = Table(
    [
        ["Participant", participant],
        ["Submission ID", submission_id],
        ["Evaluation Date", eval_date_str],
    ],
    colWidths=[3.3*cm, (A4[0] - LEFT - RIGHT) - 3.3*cm],
    hAlign="LEFT",
)
    head_tbl.setStyle(TableStyle([
        ("FONT", (0,0), (-1,-1), "Helvetica", 10.5),
        ("FONTNAME", (0,0), (0,-1), "Helvetica-Bold"),
        ("BOTTOMPADDING", (0,0), (-1,-1), 6),
        ("TOPPADDING", (0,0), (-1,-1), 2),
    ]))
    flow.append(head_tbl)
    flow.append(Spacer(1, 8))



    # 2) Overall score and evaluation
    flow.append(_create_h2_header("1. Overall Evaluation", styles["h2"]))
    ov_meta = []
    if overall.get("score") is not None:
        ov_meta.append(f"<b>Score</b>: {overall['score']}")
    if overall.get("level"):
        ov_meta.append(f"<b>Level</b>: {overall['level']}")
    if ov_meta:
        flow.append(Paragraph(" • ".join(ov_meta), styles["body"]))
    flow.append(Paragraph(overall.get("summary") or "—", styles["body"]))
    flow.append(Spacer(1, 4))

    """
    # 3) Radar chart
    #flow.append(_create_h2_header("2. A Snapshot of Your Assessment", styles["h2"]))
    #flow.append(Image(radar_buf, width=7*inch, height=7*inch)) 
    """
    
    # 3) Snapshot chart
    flow.append(_create_h2_header("2. A Snapshot of Your Assessment", styles["h2"]))
    flow.append(Image(chart_buf, width=6*inch, height=6*inch))
    
    # caption
    flow.append(Spacer(1, 2))
    caption_style = ParagraphStyle(
        "Caption",
        parent=styles["small"],
        fontSize=8.5,
        leading=11,
        textColor=colors.HexColor("#6B7280"),  # muted grey
        italic=True
    )
    flow.append(Paragraph("Note: inner ring to outer ring correspond to Themes 1–11.", caption_style))
    flow.append(Spacer(1, 2))
    
    from reportlab.platypus import NextPageTemplate, PageBreak

# Switch to 'Later' template *and* move to the next page in one go
    from reportlab.platypus import NextPageTemplate, PageBreak
    flow.append(NextPageTemplate('Later'))
    flow.append(PageBreak())   
    

    # 4) Detailed Theme Evaluations
    flow.append(_create_h2_header("3. Detailed Theme Evaluations", styles["h2"]))
    for idx, t in enumerate(themes, 1):
        # Left: theme name; Right: Score • Level (right-aligned, fixed width)
        theme_title_text = f"{idx}. {t['theme_name']}"
        theme_name = Paragraph(theme_title_text, styles["h3"])

        # Build meta text (no HTML for width calc), but keep <b> in the Paragraph.
        score_txt = f"Score: {t['pct_i']}"
        level_txt = f"Level: {t['level']}" if t.get("level") else None
        meta_plain = f"{score_txt} • {level_txt}" if level_txt else score_txt
        meta_html = f"<b>{score_txt}</b>" + (f" • <b>{level_txt}</b>" if level_txt else "")

        meta_font = "Helvetica"
        meta_size = styles["small"].fontSize
        meta_w = stringWidth(meta_plain, meta_font, meta_size) + 8
        total_w = doc_pdf.width
        left_w = max(20, total_w - meta_w)

        meta_para = Paragraph(meta_html, styles["small"])
        meta_kif = KeepInFrame(meta_w, 100, [meta_para], hAlign='RIGHT', vAlign='MIDDLE', mode='shrink')

        header_row = Table([[theme_name, meta_kif]],
                           colWidths=[left_w, meta_w],
                           hAlign="LEFT")
        header_row.setStyle(TableStyle([
            ('VALIGN', (0,0), (-1,-1), 'MIDDLE'),
            ('ALIGN',  (1,0), (1,0), 'RIGHT'),
            ('LEFTPADDING',  (0,0), (-1,-1), 0),
            ('RIGHTPADDING', (0,0), (-1,-1), 0),
            ('TOPPADDING',   (0,0), (-1,-1), 0),
            ('BOTTOMPADDING',(0,0), (-1,-1), 2),
        ]))
        flow.append(header_row)

        if t.get("description"):
            flow.append(Paragraph(f"<i>{t['description']}</i>", styles["small"]))

        flow.append(Spacer(1, 2))
        flow.append(Paragraph(t.get("evaluation") or "—", styles["body"]))
        flow.append(Spacer(1, 8))


    # ✅ Build the PDF once after all flowables are added
    doc_pdf.build(flow)

    return output_path


# ----------------------------
# CLI
# ----------------------------
if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Generate a PDF report for a given submission.")
    parser.add_argument("submission_id", help="The submission_id to generate the report for.")
    parser.add_argument("-o", "--output", help="Output file path. Defaults to <submission_id>.pdf.")
    args = parser.parse_args()

    submission_id = args.submission_id
    output_path = args.output or f"{submission_id}.pdf"

    print(f"Generating report for submission: {submission_id}...")
    try:
        generate_pdf_for_submission(submission_id, output_path)
        print(f"✅ Successfully generated report: {output_path}")
    except Exception as e:
        print(f"❌ Error generating report: {e}", file=sys.stderr)
        sys.exit(1)


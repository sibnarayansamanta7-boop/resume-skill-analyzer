"""In-memory PDF analysis report builder using fpdf2."""

from __future__ import annotations

from datetime import datetime

from fpdf import FPDF

from src.analyzer import AnalysisResult
from src.recommender import RecommendationResult


def _safe_text(text: str) -> str:
    """Normalize non-Latin-1 characters so standard PDF core fonts never fail."""
    if not text:
        return ""
    replacements = {
        "\u2013": "-",
        "\u2014": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2192": "->",
        "\u00a0": " ",
    }
    out = text
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out.encode("latin-1", errors="replace").decode("latin-1")


class _ReportPDF(FPDF):
    """Custom FPDF subclass with a subtle header and page footer."""

    def footer(self) -> None:
        self.set_y(-13)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(120, 128, 138)
        self.cell(0, 8, f"Resume Skill Analyzer | Page {self.page_no()}", align="C")


def _section_heading(pdf: FPDF, title: str) -> None:
    pdf.ln(3)
    pdf.set_font("Helvetica", "B", 12)
    pdf.set_text_color(24, 54, 94)
    pdf.cell(0, 8, _safe_text(title), new_x="LMARGIN", new_y="NEXT")
    pdf.set_draw_color(210, 218, 228)
    pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin, pdf.get_y())
    pdf.ln(3)


def generate_pdf_report(
    filename: str,
    analysis: AnalysisResult,
    recommendation: RecommendationResult,
) -> bytes:
    """Render the skill analysis and gap report as an in-memory PDF byte buffer."""
    pdf = _ReportPDF()
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    # Title banner
    pdf.set_fill_color(24, 54, 94)
    pdf.rect(0, 0, pdf.w, 28, style="F")
    pdf.set_y(7)
    pdf.set_font("Helvetica", "B", 16)
    pdf.set_text_color(255, 255, 255)
    pdf.cell(0, 8, "Resume Skill Analysis Report", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.set_text_color(220, 230, 242)
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M")
    subtitle = (
        f"File: {filename}   |   Target Role: {recommendation.target_role}"
        f"   |   Generated: {generated_at}"
    )
    pdf.cell(0, 6, _safe_text(subtitle), new_x="LMARGIN", new_y="NEXT")
    pdf.set_y(34)

    # Summary metrics row
    _section_heading(pdf, "Executive Summary")
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_text_color(35, 40, 48)
    jd_str = (
        f"{recommendation.jd_match_score:.1f}%"
        if recommendation.jd_match_score is not None
        else "N/A (No JD provided)"
    )
    summary_items = [
        ("Role Match Score", f"{recommendation.role_match_score:.1f}%"),
        ("Overall Skill Score", f"{analysis.overall_score:.1f} / 100"),
        ("Unique Skills Found", str(analysis.total_unique_skills)),
        ("JD Match Score", jd_str),
    ]
    col_w = (pdf.w - pdf.l_margin - pdf.r_margin) / 2
    for idx, (label, value) in enumerate(summary_items):
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(95, 105, 118)
        pdf.cell(col_w * 0.52, 7, _safe_text(label + ":"))
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(24, 54, 94)
        newline = "NEXT" if idx % 2 == 1 else "TOP"
        margin_x = "LMARGIN" if idx % 2 == 1 else "RIGHT"
        pdf.cell(col_w * 0.48, 7, _safe_text(value), new_x=margin_x, new_y=newline)

    # Category strength breakdown with simple inline bars
    _section_heading(pdf, "Category Strength Scores")
    bar_x_offset = 62
    max_bar_w = 95
    for cat, score in analysis.category_strengths.items():
        y = pdf.get_y()
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(40, 45, 52)
        pdf.cell(bar_x_offset, 6, _safe_text(cat))

        # Background track + filled bar
        bar_x = pdf.l_margin + bar_x_offset
        pdf.set_fill_color(232, 236, 242)
        pdf.rect(bar_x, y + 1.5, max_bar_w, 3.5, style="F")
        fill_w = max(0.0, min(max_bar_w, (score / 100.0) * max_bar_w))
        pdf.set_fill_color(46, 117, 182)
        if fill_w > 0:
            pdf.rect(bar_x, y + 1.5, fill_w, 3.5, style="F")

        pdf.set_x(bar_x + max_bar_w + 4)
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(20, 6, f"{score:.1f}", new_x="LMARGIN", new_y="NEXT")

    # Detected skills grouped by category
    _section_heading(pdf, "Detected Skills by Category")
    for cat, cat_skills in analysis.skills_by_category.items():
        if not cat_skills:
            continue
        pdf.set_font("Helvetica", "B", 10)
        pdf.set_text_color(35, 70, 115)
        pdf.cell(0, 6, _safe_text(f"{cat} ({len(cat_skills)})"), new_x="LMARGIN", new_y="NEXT")

        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(45, 50, 56)
        for skill in cat_skills:
            yrs = f", {skill.years_experience:g} yrs" if skill.years_experience else ""
            line = (
                f"  - {skill.name}  [{skill.proficiency} | {skill.evidence_level}"
                f" | {skill.frequency}x{yrs}]"
            )
            pdf.multi_cell(0, 5, _safe_text(line), new_x="LMARGIN", new_y="NEXT")
        pdf.ln(1)

    # Missing skills table
    _section_heading(pdf, "Recommended Missing Skills")
    if not recommendation.missing_skills:
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(50, 120, 70)
        pdf.cell(
            0,
            6,
            "No major missing skills found for the selected role/JD.",
            new_x="LMARGIN",
            new_y="NEXT",
        )
    else:
        for gap in recommendation.missing_skills[:20]:
            pdf.set_font("Helvetica", "B", 9)
            pdf.set_text_color(30, 35, 42)
            header_line = f"[{gap.priority}] {gap.skill} ({gap.category}) - {gap.source}"
            pdf.multi_cell(0, 5, _safe_text(header_line), new_x="LMARGIN", new_y="NEXT")

            pdf.set_font("Helvetica", "", 8.5)
            pdf.set_text_color(80, 88, 98)
            detail_line = f"    Why: {gap.reason} | Learn: {gap.learning_resource}"
            pdf.multi_cell(0, 4.8, _safe_text(detail_line), new_x="LMARGIN", new_y="NEXT")
            pdf.ln(1)

    # Co-occurrence suggestions
    if recommendation.co_occurrences:
        _section_heading(pdf, "Related Skill Suggestions (Co-occurrence)")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(45, 50, 56)
        for item in recommendation.co_occurrences:
            pdf.multi_cell(
                0,
                5,
                _safe_text(f"- {item.suggested_skill}: {item.message}"),
                new_x="LMARGIN",
                new_y="NEXT",
            )

    # Improvement tips
    if recommendation.improvement_tips:
        _section_heading(pdf, "Actionable Improvement Tips")
        pdf.set_font("Helvetica", "", 9)
        pdf.set_text_color(45, 50, 56)
        for tip in recommendation.improvement_tips:
            pdf.multi_cell(0, 5, _safe_text(f"- {tip}"), new_x="LMARGIN", new_y="NEXT")

    raw_output = pdf.output()
    return bytes(raw_output)

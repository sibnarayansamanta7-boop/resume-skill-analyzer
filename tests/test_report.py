"""Unit tests for src/report.py."""

from __future__ import annotations

import pymupdf

from src.analyzer import analyze_skills
from src.extractor import SkillExtractor
from src.parser import parse_resume_text
from src.recommender import recommend_skills
from src.report import generate_pdf_report


def test_generate_pdf_report_returns_valid_pdf_bytes() -> None:
    resume_text = (
        "Skills:\nPython, SQL, Pandas – Docker\n\n"
        "Experience:\nBuilt data pipelines using Python (3 years) and SQL."
    )
    extractor = SkillExtractor()
    analysis = analyze_skills(
        extractor.extract(parse_resume_text(resume_text), use_fuzzy=False)
    )
    recommendation = recommend_skills(
        analysis=analysis,
        target_role="Data Scientist",
        extractor=extractor,
        job_description="Need Python, SQL, PyTorch, and MLflow.",
    )

    pdf_bytes = generate_pdf_report("candidate’s_resume–v1.pdf", analysis, recommendation)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 1000

    doc = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    try:
        extracted_text = "\n".join(page.get_text("text") for page in doc)
        assert "Resume Skill Analysis Report" in extracted_text
        assert "Data Scientist" in extracted_text
        assert "Python" in extracted_text
    finally:
        doc.close()

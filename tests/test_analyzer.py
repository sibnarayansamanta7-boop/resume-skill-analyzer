"""Unit tests for src/analyzer.py."""

from __future__ import annotations

from src.analyzer import analyze_skills
from src.extractor import CATEGORIES, SkillExtractor
from src.parser import parse_resume_text


def test_evidence_proficiency_and_years() -> None:
    text = (
        "Skills:\nDocker, Kubernetes\n\n"
        "Projects:\nBuilt APIs using Docker and FastAPI.\n\n"
        "Experience:\n"
        "Backend Engineer\n"
        "- Built distributed services with 3+ years of Python and PostgreSQL (2.5 yrs).\n"
        "- Deployed Python microservices."
    )
    extractor = SkillExtractor()
    extracted = extractor.extract(parse_resume_text(text), use_fuzzy=False)
    analysis = analyze_skills(extracted)

    by_name = {s.name: s for s in analysis.skills}
    assert by_name["Python"].evidence_level == "used in experience"
    assert by_name["Python"].years_experience == 3.0
    assert by_name["Python"].proficiency == "Advanced"

    assert by_name["PostgreSQL"].years_experience == 2.5
    assert by_name["PostgreSQL"].proficiency == "Advanced"

    assert by_name["Docker"].evidence_level == "used in project"
    assert by_name["Docker"].proficiency == "Intermediate"

    assert by_name["Kubernetes"].evidence_level == "listed only"
    assert by_name["Kubernetes"].proficiency == "Beginner"

    assert set(analysis.category_strengths.keys()) == set(CATEGORIES)
    assert 0.0 < analysis.overall_score <= 100.0


def test_empty_analysis_returns_zero_scores() -> None:
    analysis = analyze_skills({})
    assert analysis.total_unique_skills == 0
    assert analysis.total_mentions == 0
    assert analysis.overall_score == 0.0
    assert all(score == 0.0 for score in analysis.category_strengths.values())

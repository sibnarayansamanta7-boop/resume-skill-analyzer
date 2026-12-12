"""Unit tests for src/recommender.py."""

from __future__ import annotations

import pytest

from src.analyzer import analyze_skills
from src.extractor import SkillExtractor
from src.parser import parse_resume_text
from src.recommender import load_role_profiles, recommend_skills


def test_role_profiles_have_expected_roles_and_valid_weights() -> None:
    profiles = load_role_profiles()
    expected_roles = {
        "Data Analyst",
        "Data Scientist",
        "Full Stack Developer",
        "Backend Developer",
        "DevOps Engineer",
        "ML Engineer",
    }
    assert set(profiles.keys()) == expected_roles
    for role_cfg in profiles.values():
        for weight in role_cfg["skills"].values():
            assert 0.0 <= weight <= 1.0


def test_jd_diff_and_cooccurrence_recommendations() -> None:
    resume_text = (
        "Skills:\nPython, Pandas, SQL, Git\n\n"
        "Experience:\nAnalyzed product cohorts using Python, Pandas, and SQL."
    )
    jd_text = (
        "Looking for a Data Analyst with SQL, Python, Tableau, and Apache Airflow experience. "
        "Strong Tableau dashboard skills required."
    )

    extractor = SkillExtractor()
    extracted = extractor.extract(parse_resume_text(resume_text), use_fuzzy=False)
    analysis = analyze_skills(extracted)
    rec = recommend_skills(
        analysis=analysis,
        target_role="Data Analyst",
        extractor=extractor,
        job_description=jd_text,
    )

    assert 0.0 < rec.role_match_score < 100.0
    assert rec.jd_match_score is not None
    assert 0.0 < rec.jd_match_score < 100.0

    missing_names = {m.skill for m in rec.missing_skills}
    assert "Tableau" in missing_names
    assert "Apache Airflow" in missing_names
    assert "Python" not in missing_names
    assert "SQL" not in missing_names

    # Python + Pandas + SQL triggers Power BI suggestion when missing.
    co_names = {c.suggested_skill for c in rec.co_occurrences}
    assert "Power BI" in co_names


def test_unknown_role_raises_value_error() -> None:
    extractor = SkillExtractor()
    analysis = analyze_skills({})
    with pytest.raises(ValueError):
        recommend_skills(analysis, "Quantum Astronaut", extractor)

"""Unit tests for src/extractor.py."""

from __future__ import annotations

import pytest

from src.extractor import CATEGORIES, SkillExtractor, group_by_category
from src.parser import parse_resume_text


@pytest.fixture(scope="module")
def extractor() -> SkillExtractor:
    return SkillExtractor()


def test_skills_database_meets_minimum_size_and_categories(
    extractor: SkillExtractor,
) -> None:
    assert len(extractor.skills) >= 500
    found_categories = {s.category for s in extractor.skills}
    assert found_categories == set(CATEGORIES)


def test_alias_resolution(extractor: SkillExtractor) -> None:
    text = (
        "Skills:\n"
        "JS, ReactJS, K8s, Postgres, sklearn\n"
    )
    extracted = extractor.extract(parse_resume_text(text), use_fuzzy=False)

    assert "JavaScript" in extracted
    assert "React" in extracted
    assert "Kubernetes" in extracted
    assert "PostgreSQL" in extracted
    assert "Scikit-learn" in extracted


def test_ambiguous_english_words_not_matched_in_prose(
    extractor: SkillExtractor,
) -> None:
    text = (
        "Experience:\n"
        "Worked to go forward and express new ideas every spring to spark growth "
        "and make linear improvements."
    )
    extracted = extractor.extract(parse_resume_text(text), use_fuzzy=False)

    for noisy in ("Go", "Express.js", "Spring Framework", "Apache Spark", "Make", "Linear"):
        assert noisy not in extracted


def test_fuzzy_matching_catches_typos(extractor: SkillExtractor) -> None:
    text = "Skills:\nKuberntes, Tensorflw, Postgress"
    parsed = parse_resume_text(text)

    exact_only = extractor.extract(parsed, use_fuzzy=False)
    assert "Kubernetes" not in exact_only
    assert "TensorFlow" not in exact_only

    with_fuzzy = extractor.extract(parsed, use_fuzzy=True)
    assert "Kubernetes" in with_fuzzy
    assert "TensorFlow" in with_fuzzy
    assert "PostgreSQL" in with_fuzzy


def test_section_weighting_experience_outranks_skills_only(
    extractor: SkillExtractor,
) -> None:
    text = (
        "Skills:\nPython, Docker\n\n"
        "Experience:\nBuilt backend APIs with Python."
    )
    extracted = extractor.extract(parse_resume_text(text), use_fuzzy=False)

    assert extracted["Python"].weighted_score > extracted["Docker"].weighted_score
    assert extracted["Python"].sections.get("experience") == 1
    assert extracted["Python"].sections.get("skills") == 1


def test_group_by_category(extractor: SkillExtractor) -> None:
    text = "Skills:\nPython, React, PostgreSQL, Docker, Git, Communication"
    extracted = extractor.extract(parse_resume_text(text), use_fuzzy=False)
    grouped = group_by_category(extracted)

    assert set(grouped.keys()) == set(CATEGORIES)
    assert any(s.name == "Python" for s in grouped["Programming Languages"])
    assert any(s.name == "React" for s in grouped["Web/Frameworks"])
    assert any(s.name == "PostgreSQL" for s in grouped["Databases"])
    assert any(s.name == "Docker" for s in grouped["Cloud/DevOps"])
    assert any(s.name == "Git" for s in grouped["Tools"])
    assert any(s.name == "Communication" for s in grouped["Soft Skills"])

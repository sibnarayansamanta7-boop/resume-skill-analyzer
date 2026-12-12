"""Skill analysis: evidence level, years of experience, proficiency, and scores."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.extractor import CATEGORIES, ExtractedSkill


@dataclass
class AnalyzedSkill:
    """Enriched metrics for a single detected skill."""

    name: str
    category: str
    frequency: int
    sections: dict[str, int]
    weighted_score: float
    evidence_level: str
    years_experience: float | None
    proficiency: str
    match_types: list[str]
    resource: str


@dataclass
class AnalysisResult:
    """Full quantitative summary of all skills detected in a resume."""

    skills: list[AnalyzedSkill]
    skills_by_category: dict[str, list[AnalyzedSkill]]
    category_strengths: dict[str, float]
    overall_score: float
    total_unique_skills: int
    total_mentions: int


_CATEGORY_TARGET_BREADTH: dict[str, int] = {
    "Programming Languages": 5,
    "Web/Frameworks": 6,
    "Databases": 4,
    "Data Science/ML": 6,
    "Cloud/DevOps": 5,
    "Tools": 5,
    "Soft Skills": 5,
}


def _determine_evidence_level(sections: dict[str, int]) -> str:
    """Assign highest evidence tier observed across resume sections."""
    if sections.get("experience", 0) > 0:
        return "used in experience"
    if sections.get("projects", 0) > 0:
        return "used in project"
    return "listed only"


def _extract_years_for_skill(skill_name: str, contexts: list[str]) -> float | None:
    """Look for explicit years-of-experience mentions near a skill in context snippets."""
    if not contexts:
        return None

    escaped = re.escape(skill_name)
    patterns = [
        # e.g. "3+ years of Python", "2.5 yrs experience in Python"
        re.compile(
            rf"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+(?:of\s+)?(?:experience\s+(?:in|with)\s+)?{escaped}\b",
            re.IGNORECASE,
        ),
        # e.g. "Python (4 years)", "Python - 3+ yrs"
        re.compile(
            rf"\b{escaped}\b[^.\n]{{0,24}}?(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
            re.IGNORECASE,
        ),
    ]

    found_years: list[float] = []
    for snippet in contexts:
        for pattern in patterns:
            for match in pattern.finditer(snippet):
                try:
                    val = float(match.group(1))
                except ValueError:
                    continue
                if 0 < val <= 40:
                    found_years.append(val)

    return max(found_years) if found_years else None


def _compute_proficiency(
    evidence_level: str,
    frequency: int,
    weighted_score: float,
    years_experience: float | None,
) -> str:
    """Estimate Beginner / Intermediate / Advanced from evidence, usage weight, and years."""
    points = 0
    if evidence_level == "used in experience":
        points += 2
    elif evidence_level == "used in project":
        points += 1

    if years_experience is not None:
        if years_experience >= 3.0:
            points += 2
        elif years_experience >= 1.5:
            points += 1

    if weighted_score >= 4.0 or frequency >= 3:
        points += 1

    if points >= 3:
        return "Advanced"
    if points >= 1:
        return "Intermediate"
    return "Beginner"


def _compute_category_strength(category: str, cat_skills: list[AnalyzedSkill]) -> float:
    """Compute a 0-100 category strength combining breadth and section-weighted depth."""
    if not cat_skills:
        return 0.0

    target_count = _CATEGORY_TARGET_BREADTH.get(category, 5)
    breadth = min(1.0, len(cat_skills) / target_count) * 45.0
    total_weighted = sum(s.weighted_score for s in cat_skills)
    depth = min(1.0, total_weighted / 12.0) * 55.0
    return round(min(100.0, breadth + depth), 1)


def analyze_skills(extracted: dict[str, ExtractedSkill]) -> AnalysisResult:
    """Convert raw extracted skills into proficiency, category strength, and overall scores."""
    analyzed: list[AnalyzedSkill] = []
    for raw in extracted.values():
        evidence = _determine_evidence_level(raw.sections)
        years = _extract_years_for_skill(raw.name, raw.contexts)
        proficiency = _compute_proficiency(
            evidence, raw.frequency, raw.weighted_score, years
        )
        analyzed.append(
            AnalyzedSkill(
                name=raw.name,
                category=raw.category,
                frequency=raw.frequency,
                sections=dict(raw.sections),
                weighted_score=round(raw.weighted_score, 2),
                evidence_level=evidence,
                years_experience=years,
                proficiency=proficiency,
                match_types=sorted(raw.match_types),
                resource=raw.resource,
            )
        )

    analyzed.sort(key=lambda s: (-s.weighted_score, -s.frequency, s.name))

    by_category: dict[str, list[AnalyzedSkill]] = {cat: [] for cat in CATEGORIES}
    for skill in analyzed:
        by_category.setdefault(skill.category, []).append(skill)

    category_strengths: dict[str, float] = {
        cat: _compute_category_strength(cat, by_category.get(cat, []))
        for cat in CATEGORIES
    }

    if not analyzed:
        overall = 0.0
    else:
        # Weight top 4 categories higher so specialized candidates aren't penalized
        # for unrelated tracks (e.g. a Backend Engineer lacking Data Science/ML).
        top_cats = sorted(category_strengths.values(), reverse=True)[:4]
        cat_component = (sum(top_cats) / len(top_cats)) * 0.65

        evidenced_count = sum(
            1 for s in analyzed if s.evidence_level != "listed only"
        )
        evidence_ratio = evidenced_count / len(analyzed)
        breadth_factor = min(1.0, len(analyzed) / 18.0)
        depth_component = (0.6 * breadth_factor + 0.4 * evidence_ratio) * 35.0
        overall = round(min(100.0, cat_component + depth_component), 1)

    return AnalysisResult(
        skills=analyzed,
        skills_by_category=by_category,
        category_strengths=category_strengths,
        overall_score=overall,
        total_unique_skills=len(analyzed),
        total_mentions=sum(s.frequency for s in analyzed),
    )

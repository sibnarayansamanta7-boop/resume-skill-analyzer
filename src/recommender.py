"""Missing skill recommendation engine: role profiles, JD diff, and co-occurrence."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from src.analyzer import AnalysisResult
from src.extractor import ExtractedSkill, SkillExtractor

DEFAULT_ROLES_PATH = Path(__file__).resolve().parent.parent / "data" / "role_profiles.json"

_CATEGORY_DEFAULT_RESOURCES: dict[str, str] = {
    "Programming Languages": "Official language documentation & Exercism practice tracks",
    "Web/Frameworks": "MDN Web Docs & official framework quickstart guides",
    "Databases": "SQLBolt, Use The Index, Luke!, and vendor quickstarts",
    "Data Science/ML": "Kaggle Learn micro-courses & Scikit-learn / PyTorch tutorials",
    "Cloud/DevOps": "Cloud provider free tier labs & KodeKloud / official docs",
    "Tools": "Official tool documentation & hands-on GitHub workflows",
    "Soft Skills": "Atlassian Team Playbook & Google Engineering Practices",
}

# Realistic skill co-occurrence patterns across tech stacks.
CO_OCCURRENCE_RULES: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("Python", "Pandas", "SQL"),
        "Power BI",
        "People with Python + Pandas + SQL often also know Power BI for stakeholder dashboards.",
    ),
    (
        ("Python", "Pandas", "NumPy"),
        "Scikit-learn",
        "People with Python + Pandas + NumPy typically pair them with Scikit-learn for predictive modeling.",
    ),
    (
        ("Python", "Machine Learning", "Scikit-learn"),
        "MLflow",
        "Candidates building ML models in Python often add MLflow for experiment tracking.",
    ),
    (
        ("Python", "PyTorch"),
        "Hugging Face Transformers",
        "PyTorch practitioners commonly use Hugging Face Transformers for modern NLP and LLM workflows.",
    ),
    (
        ("JavaScript", "React"),
        "TypeScript",
        "React developers frequently adopt TypeScript for safer component props and API contracts.",
    ),
    (
        ("React", "Node.js"),
        "Next.js",
        "Full stack JS developers using React + Node.js often add Next.js for SSR and routing.",
    ),
    (
        ("Node.js", "Express.js"),
        "PostgreSQL",
        "Express backends commonly pair with PostgreSQL for relational persistence.",
    ),
    (
        ("Python", "FastAPI"),
        "Docker",
        "FastAPI services are routinely packaged with Docker for consistent deployment.",
    ),
    (
        ("Python", "Django"),
        "PostgreSQL",
        "Django applications standardly run on PostgreSQL in production.",
    ),
    (
        ("Docker", "Linux"),
        "Kubernetes",
        "Engineers comfortable with Docker + Linux typically progress to Kubernetes for orchestration.",
    ),
    (
        ("AWS", "Docker"),
        "Terraform",
        "Teams running containers on AWS often manage infrastructure with Terraform.",
    ),
    (
        ("GitHub", "Docker"),
        "GitHub Actions",
        "Repositories using Docker on GitHub commonly automate builds with GitHub Actions.",
    ),
    (
        ("Kubernetes", "Docker"),
        "Prometheus",
        "Kubernetes operators frequently pair clusters with Prometheus for metrics and alerting.",
    ),
    (
        ("SQL", "Tableau"),
        "Data Cleaning",
        "Analysts using SQL + Tableau emphasize structured Data Cleaning workflows before visualization.",
    ),
    (
        ("Java", "Spring Boot"),
        "Microservices",
        "Spring Boot engineers commonly build distributed Microservices architectures.",
    ),
]


@dataclass
class MissingSkill:
    """Single recommended skill gap with priority, reason, and resource."""

    skill: str
    category: str
    priority: str
    reason: str
    learning_resource: str
    source: str
    demand_weight: float = 0.0


@dataclass
class CoOccurrenceSuggestion:
    """Skill inferred from existing combinations on the candidate's resume."""

    trigger_skills: list[str]
    suggested_skill: str
    category: str
    message: str
    learning_resource: str


@dataclass
class RecommendationResult:
    """Complete gap analysis combining target role, optional JD, and co-occurrence."""

    target_role: str
    role_match_score: float
    jd_match_score: float | None
    matched_role_skills: list[str]
    matched_jd_skills: list[str]
    missing_skills: list[MissingSkill]
    co_occurrences: list[CoOccurrenceSuggestion]
    improvement_tips: list[str] = field(default_factory=list)


def load_role_profiles(roles_path: Path | str | None = None) -> dict[str, dict]:
    """Load target role profiles and skill demand weights from JSON."""
    path = Path(roles_path) if roles_path else DEFAULT_ROLES_PATH
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _priority_from_weight(weight: float) -> str:
    if weight >= 0.8:
        return "High"
    if weight >= 0.65:
        return "Medium"
    return "Low"


def _resource_for(skill_name: str, category: str, extractor: SkillExtractor) -> str:
    entry = extractor.skill_by_name.get(skill_name)
    if entry and entry.resource:
        return entry.resource
    return _CATEGORY_DEFAULT_RESOURCES.get(
        category, "Official documentation and hands-on project tutorials"
    )


def _build_improvement_tips(
    analysis: AnalysisResult,
    missing: list[MissingSkill],
    target_role: str,
    role_match_score: float,
    jd_match_score: float | None,
) -> list[str]:
    """Generate concrete, resume-specific recommendations."""
    tips: list[str] = []

    listed_only = [
        s.name
        for s in analysis.skills
        if s.evidence_level == "listed only" and s.category != "Soft Skills"
    ]
    if listed_only:
        sample = ", ".join(listed_only[:4])
        tips.append(
            f"Back up listed-only skills ({sample}) with bullet points in your Projects or Experience sections showing measurable outcomes."
        )

    high_missing = [m.skill for m in missing if m.priority == "High"]
    if high_missing:
        tips.append(
            f"Focus first on high-priority gaps for {target_role}: {', '.join(high_missing[:4])}."
        )

    if jd_match_score is not None and jd_match_score < 60.0:
        tips.append(
            f"Your resume matches {jd_match_score:.0f}% of the pasted job description skills—mirror exact terminology from the JD where you have genuine experience."
        )
    elif role_match_score < 60.0:
        tips.append(
            f"Your {target_role} profile match is {role_match_score:.0f}%. Adding 1-2 targeted portfolio projects covering core missing tools will noticeably lift readiness."
        )

    if not analysis.skills_by_category.get("Tools"):
        tips.append(
            "Consider mentioning everyday engineering tools (e.g. Git, Pytest, Postman, Linux) in project descriptions."
        )

    if not any(s.years_experience is not None for s in analysis.skills):
        tips.append(
            "Include duration or timeline context (e.g. '2+ years with Python' or project dates) so recruiters can gauge hands-on depth."
        )

    return tips


def recommend_skills(
    analysis: AnalysisResult,
    target_role: str,
    extractor: SkillExtractor,
    job_description: str = "",
    roles_path: Path | str | None = None,
) -> RecommendationResult:
    """Compute missing skills from target role and optional pasted JD, plus co-occurrences."""
    profiles = load_role_profiles(roles_path)
    if target_role not in profiles:
        available = ", ".join(profiles.keys())
        raise ValueError(f"Unknown role '{target_role}'. Choose from: {available}")

    resume_skill_names = {s.name for s in analysis.skills}
    role_weights: dict[str, float] = profiles[target_role]["skills"]

    total_role_weight = sum(role_weights.values()) or 1.0
    matched_role_skills = [
        skill for skill in role_weights if skill in resume_skill_names
    ]
    matched_weight = sum(role_weights[skill] for skill in matched_role_skills)
    role_match_score = round((matched_weight / total_role_weight) * 100.0, 1)

    jd_skills_map: dict[str, ExtractedSkill] = {}
    jd_match_score: float | None = None
    matched_jd_skills: list[str] = []

    if job_description and job_description.strip():
        jd_skills_map = extractor.extract_from_text(job_description, use_fuzzy=True)
        if jd_skills_map:
            jd_set = set(jd_skills_map.keys())
            matched_jd_skills = sorted(jd_set & resume_skill_names)
            jd_match_score = round(
                (len(matched_jd_skills) / len(jd_set)) * 100.0, 1
            )

    missing_map: dict[str, MissingSkill] = {}

    # 1. Missing skills from the target role profile.
    for skill_name, weight in role_weights.items():
        if skill_name in resume_skill_names:
            continue
        entry = extractor.skill_by_name.get(skill_name)
        category = entry.category if entry else "Tools"
        missing_map[skill_name] = MissingSkill(
            skill=skill_name,
            category=category,
            priority=_priority_from_weight(weight),
            reason=f"Core {target_role} skill (demand weight {weight:.2f})",
            learning_resource=_resource_for(skill_name, category, extractor),
            source="Role Profile",
            demand_weight=weight,
        )

    # 2. Missing skills computed via set difference against the pasted JD.
    if jd_skills_map:
        missing_jd_names = set(jd_skills_map.keys()) - resume_skill_names
        for skill_name in missing_jd_names:
            jd_rec = jd_skills_map[skill_name]
            role_weight = role_weights.get(skill_name, 0.0)
            is_repeated_in_jd = jd_rec.frequency >= 2

            if skill_name in missing_map:
                existing = missing_map[skill_name]
                existing.source = "Role + JD"
                existing.reason = (
                    f"Required in pasted JD and {target_role} profile (weight {role_weight:.2f})"
                )
                if is_repeated_in_jd or role_weight >= 0.75:
                    existing.priority = "High"
                existing.demand_weight = max(existing.demand_weight, 0.9)
            else:
                if is_repeated_in_jd or jd_rec.category in {
                    "Programming Languages",
                    "Web/Frameworks",
                    "Databases",
                    "Data Science/ML",
                    "Cloud/DevOps",
                }:
                    priority = "High" if is_repeated_in_jd else "Medium"
                else:
                    priority = "Low"
                missing_map[skill_name] = MissingSkill(
                    skill=skill_name,
                    category=jd_rec.category,
                    priority=priority,
                    reason=(
                        f"Explicitly requested in the job description "
                        f"({jd_rec.frequency}x mention{'s' if jd_rec.frequency > 1 else ''})"
                    ),
                    learning_resource=_resource_for(
                        skill_name, jd_rec.category, extractor
                    ),
                    source="Job Description",
                    demand_weight=0.85 if priority == "High" else 0.7,
                )

    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    missing_list = sorted(
        missing_map.values(),
        key=lambda m: (
            priority_rank.get(m.priority, 3),
            0 if "JD" in m.source else 1,
            -m.demand_weight,
            m.skill,
        ),
    )

    # 3. Co-occurrence recommendations triggered by existing skill combinations.
    co_occurrences: list[CoOccurrenceSuggestion] = []
    seen_suggested: set[str] = set()
    for triggers, target_skill, message in CO_OCCURRENCE_RULES:
        if target_skill in resume_skill_names or target_skill in seen_suggested:
            continue
        if all(req in resume_skill_names for req in triggers):
            seen_suggested.add(target_skill)
            entry = extractor.skill_by_name.get(target_skill)
            category = entry.category if entry else "Tools"
            co_occurrences.append(
                CoOccurrenceSuggestion(
                    trigger_skills=list(triggers),
                    suggested_skill=target_skill,
                    category=category,
                    message=message,
                    learning_resource=_resource_for(target_skill, category, extractor),
                )
            )

    tips = _build_improvement_tips(
        analysis=analysis,
        missing=missing_list,
        target_role=target_role,
        role_match_score=role_match_score,
        jd_match_score=jd_match_score,
    )

    return RecommendationResult(
        target_role=target_role,
        role_match_score=role_match_score,
        jd_match_score=jd_match_score,
        matched_role_skills=matched_role_skills,
        matched_jd_skills=matched_jd_skills,
        missing_skills=missing_list,
        co_occurrences=co_occurrences,
        improvement_tips=tips,
    )

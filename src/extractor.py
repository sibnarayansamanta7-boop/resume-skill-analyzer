"""Skill detection engine using spaCy PhraseMatcher and rapidfuzz.

Matches canonical skills and aliases from data/skills.json, applies
longest-span overlap resolution, guards short/ambiguous English tokens,
optionally adds fuzzy matching for typos/spacing variants, and weights
matches by resume section.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import spacy
from rapidfuzz import fuzz
from spacy.language import Language
from spacy.matcher import PhraseMatcher
from spacy.tokens import Doc, Span

from src.parser import ParsedResume, parse_resume_text

DEFAULT_SKILLS_PATH = Path(__file__).resolve().parent.parent / "data" / "skills.json"

CATEGORIES: tuple[str, ...] = (
    "Programming Languages",
    "Web/Frameworks",
    "Databases",
    "Data Science/ML",
    "Cloud/DevOps",
    "Tools",
    "Soft Skills",
)

SECTION_WEIGHTS: dict[str, float] = {
    "experience": 2.0,
    "projects": 1.5,
    "skills": 1.0,
    "education": 1.0,
    "other": 0.8,
}

# Lowercase English words or short abbreviations that cause false positives
# when matched blindly outside capitalized/skills contexts.
_CASE_GUARDED_TERMS: set[str] = {
    "c",
    "r",
    "go",
    "rust",
    "express",
    "spring",
    "chef",
    "puppet",
    "vault",
    "flux",
    "linear",
    "spark",
    "echo",
    "fiber",
    "rocket",
    "gin",
    "make",
    "ray",
    "actix",
    "uv",
    "ml",
    "dl",
    "cv",
    "rl",
    "rn",
    "eq",
    "bi",
    "py",
    "ts",
    "js",
}

_SINGLE_CHAR_TERMS: set[str] = {"c", "r"}

_FUZZY_STOPWORDS: set[str] = {
    "about",
    "above",
    "across",
    "after",
    "against",
    "along",
    "among",
    "around",
    "based",
    "because",
    "before",
    "being",
    "below",
    "between",
    "build",
    "built",
    "client",
    "cloud",
    "could",
    "create",
    "created",
    "daily",
    "design",
    "developed",
    "developer",
    "development",
    "different",
    "during",
    "engineer",
    "engineering",
    "ensure",
    "experience",
    "features",
    "first",
    "following",
    "framework",
    "frameworks",
    "frontend",
    "backend",
    "highly",
    "improve",
    "improved",
    "including",
    "internal",
    "issues",
    "large",
    "learn",
    "level",
    "local",
    "manage",
    "managed",
    "management",
    "models",
    "multiple",
    "other",
    "overall",
    "performance",
    "platform",
    "process",
    "product",
    "project",
    "projects",
    "quality",
    "report",
    "reports",
    "required",
    "results",
    "review",
    "scale",
    "science",
    "senior",
    "server",
    "service",
    "services",
    "several",
    "should",
    "skills",
    "software",
    "solution",
    "solutions",
    "stack",
    "strong",
    "student",
    "support",
    "system",
    "systems",
    "team",
    "teams",
    "technical",
    "technology",
    "technologies",
    "testing",
    "their",
    "there",
    "these",
    "those",
    "through",
    "tools",
    "under",
    "using",
    "various",
    "where",
    "which",
    "while",
    "within",
    "without",
    "worked",
    "working",
    "years",
}


@dataclass
class SkillEntry:
    """Single canonical skill record loaded from skills.json."""

    name: str
    category: str
    aliases: list[str] = field(default_factory=list)
    resource: str = ""


@dataclass
class ExtractedSkill:
    """Aggregated detection result for a single skill across a resume."""

    name: str
    category: str
    frequency: int = 0
    sections: dict[str, int] = field(default_factory=dict)
    weighted_score: float = 0.0
    match_types: set[str] = field(default_factory=set)
    matched_terms: set[str] = field(default_factory=set)
    contexts: list[str] = field(default_factory=list)
    resource: str = ""


def load_skills_db(skills_path: Path | str | None = None) -> list[SkillEntry]:
    """Load the skills taxonomy JSON into SkillEntry objects."""
    path = Path(skills_path) if skills_path else DEFAULT_SKILLS_PATH
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    entries: list[SkillEntry] = []
    for item in raw:
        entries.append(
            SkillEntry(
                name=item["name"],
                category=item["category"],
                aliases=item.get("aliases", []),
                resource=item.get("resource", ""),
            )
        )
    return entries


def _normalize_for_fuzzy(text: str) -> str:
    """Strip separators and lowercase for comparing spacing/typo variants."""
    return re.sub(r"[\s\.\-_]+", "", text.lower())


class SkillExtractor:
    """Detects skills from parsed resumes using PhraseMatcher and optional fuzzy matching."""

    def __init__(
        self,
        skills_path: Path | str | None = None,
        fuzzy_threshold: float = 89.0,
    ) -> None:
        self.skills: list[SkillEntry] = load_skills_db(skills_path)
        self.fuzzy_threshold = fuzzy_threshold
        self.nlp: Language = spacy.blank("en")
        self.matcher = PhraseMatcher(self.nlp.vocab, attr="LOWER")

        self.skill_by_name: dict[str, SkillEntry] = {
            entry.name: entry for entry in self.skills
        }
        # Map normalized fuzzy candidates (length >= 5) back to canonical skill name.
        self._fuzzy_candidates: list[tuple[str, str, str]] = []

        patterns_by_skill: dict[str, list[Doc]] = {}
        for entry in self.skills:
            terms = [entry.name, *entry.aliases]
            docs: list[Doc] = []
            seen_lower: set[str] = set()
            for term in terms:
                clean_term = term.strip()
                if not clean_term:
                    continue
                lower = clean_term.lower()
                if lower in seen_lower:
                    continue
                seen_lower.add(lower)
                docs.append(self.nlp.make_doc(clean_term))

                norm = _normalize_for_fuzzy(clean_term)
                # Avoid fuzzy-matching short or generic soft-skill words (e.g. "caching" -> "Coaching").
                if (
                    len(norm) >= 6
                    and entry.category != "Soft Skills"
                    and lower not in _CASE_GUARDED_TERMS
                ):
                    self._fuzzy_candidates.append((norm, clean_term, entry.name))

            if docs:
                patterns_by_skill[entry.name] = docs

        for skill_name, docs in patterns_by_skill.items():
            self.matcher.add(skill_name, docs)

    def _is_valid_exact_span(self, span: Span, section_name: str) -> bool:
        """Filter noisy matches on short or ambiguous English tokens."""
        lower = span.text.lower().strip()
        if lower not in _CASE_GUARDED_TERMS:
            return True

        doc_text = span.doc.text
        start_char = span.start_char
        end_char = span.end_char
        prev_char = doc_text[start_char - 1] if start_char > 0 else " "
        next_char = doc_text[end_char] if end_char < len(doc_text) else " "

        if lower in _SINGLE_CHAR_TERMS:
            # Must be uppercase ("C", "R") and not part of initials/grades/R&D.
            if not span.text.isupper():
                return False
            if prev_char in {".", "&", "-"} or next_char in {".", "&", ")"}:
                return False
            # Avoid matching "C++" or "C#" sub-tokens if somehow split weirdly.
            if lower == "c" and next_char in {"+", "#"}:
                return False
            return True

        # Multi-char ambiguous words (Go, Express, Spring, Spark, ML, etc.)
        if len(lower) <= 2:
            # Short abbreviations (ML, DL, CV, JS, TS, BI, QA, etc.): require uppercase
            # unless explicitly listed in the Skills section.
            return span.text.isupper() or section_name == "skills"

        return span.text[0].isupper() or section_name == "skills"

    @staticmethod
    def _extract_context(text: str, start_char: int, end_char: int, window: int = 85) -> str:
        """Grab a clean line/sentence snippet surrounding a match for downstream analysis."""
        line_start = text.rfind("\n", 0, start_char)
        line_start = 0 if line_start == -1 else line_start + 1
        line_end = text.find("\n", end_char)
        if line_end == -1:
            line_end = len(text)

        snippet = text[max(line_start, start_char - window) : min(line_end, end_char + window)]
        return snippet.strip()

    def _find_exact_matches(
        self, doc: Doc, section_name: str
    ) -> list[tuple[int, int, str, str]]:
        """Return non-overlapping exact matches as (start_tok, end_tok, skill_name, surface_text)."""
        raw_matches = self.matcher(doc)
        candidates: list[tuple[int, int, str, str]] = []
        for match_id, start, end in raw_matches:
            span = doc[start:end]
            if not self._is_valid_exact_span(span, section_name):
                continue
            skill_name = self.nlp.vocab.strings[match_id]
            candidates.append((start, end, skill_name, span.text))

        # Prefer longer spans first, then earlier occurrences.
        candidates.sort(key=lambda item: (-(item[1] - item[0]), item[0]))
        occupied: set[int] = set()
        accepted: list[tuple[int, int, str, str]] = []
        for start, end, skill_name, surface in candidates:
            tok_range = set(range(start, end))
            if tok_range & occupied:
                continue
            occupied.update(tok_range)
            accepted.append((start, end, skill_name, surface))

        accepted.sort(key=lambda item: item[0])
        return accepted

    def _find_fuzzy_matches(
        self, doc: Doc, occupied_tokens: set[int]
    ) -> list[tuple[int, int, str, str]]:
        """Run rapidfuzz matching over unmatched 1- to 3-token windows."""
        accepted: list[tuple[int, int, str, str]] = []
        local_occupied = set(occupied_tokens)
        n_tokens = len(doc)

        # Check longer n-grams first so multi-word skills take priority.
        for n in (3, 2, 1):
            for start in range(0, n_tokens - n + 1):
                end = start + n
                tok_range = set(range(start, end))
                if tok_range & local_occupied:
                    continue

                span = doc[start:end]
                if any(tok.is_space or tok.is_punct for tok in span):
                    # Allow hyphens/dots/slashes inside compound tokens only if outer tokens are word-like.
                    if span[0].is_punct or span[-1].is_punct or span[0].is_space or span[-1].is_space:
                        continue

                raw_surface = span.text.strip(" ,;:|()[]{}")
                norm_surface = _normalize_for_fuzzy(raw_surface)
                if len(norm_surface) < 6 or norm_surface.isdigit():
                    continue
                if raw_surface.lower() in _FUZZY_STOPWORDS:
                    continue
                if span[0].is_stop or span[-1].is_stop:
                    continue

                best_score = 0.0
                best_skill: str | None = None
                for cand_norm, _cand_raw, skill_name in self._fuzzy_candidates:
                    if abs(len(cand_norm) - len(norm_surface)) > 2:
                        continue
                    score = fuzz.ratio(norm_surface, cand_norm)
                    if score >= self.fuzzy_threshold and score > best_score:
                        best_score = score
                        best_skill = skill_name

                if best_skill is not None:
                    local_occupied.update(tok_range)
                    accepted.append((start, end, best_skill, raw_surface))

        return accepted

    def extract(
        self, parsed_resume: ParsedResume, use_fuzzy: bool = True
    ) -> dict[str, ExtractedSkill]:
        """Detect skills across all sections of a ParsedResume."""
        results: dict[str, ExtractedSkill] = {}

        for section_name, section_text in parsed_resume.sections.items():
            if not section_text.strip():
                continue

            weight = SECTION_WEIGHTS.get(section_name, 0.8)
            doc = self.nlp(section_text)

            exact_matches = self._find_exact_matches(doc, section_name)
            occupied: set[int] = set()
            for start, end, _skill, _surface in exact_matches:
                occupied.update(range(start, end))

            fuzzy_matches = (
                self._find_fuzzy_matches(doc, occupied) if use_fuzzy else []
            )

            combined: list[tuple[int, int, str, str, str]] = [
                (*m, "exact") for m in exact_matches
            ] + [(*m, "fuzzy") for m in fuzzy_matches]

            for start, end, skill_name, surface, match_type in combined:
                entry = self.skill_by_name[skill_name]
                if skill_name not in results:
                    results[skill_name] = ExtractedSkill(
                        name=entry.name,
                        category=entry.category,
                        resource=entry.resource,
                    )

                skill_rec = results[skill_name]
                skill_rec.frequency += 1
                skill_rec.sections[section_name] = (
                    skill_rec.sections.get(section_name, 0) + 1
                )
                skill_rec.weighted_score += weight
                skill_rec.match_types.add(match_type)
                skill_rec.matched_terms.add(surface)

                span = doc[start:end]
                ctx = self._extract_context(section_text, span.start_char, span.end_char)
                if ctx and ctx not in skill_rec.contexts:
                    skill_rec.contexts.append(ctx)

        return results

    def extract_from_text(
        self, text: str, use_fuzzy: bool = True
    ) -> dict[str, ExtractedSkill]:
        """Convenience helper to extract skills directly from raw text (e.g., a JD)."""
        parsed = parse_resume_text(text)
        return self.extract(parsed, use_fuzzy=use_fuzzy)


def group_by_category(
    extracted: dict[str, ExtractedSkill],
) -> dict[str, list[ExtractedSkill]]:
    """Group detected skills into the 7 standard categories sorted by weighted score."""
    grouped: dict[str, list[ExtractedSkill]] = {cat: [] for cat in CATEGORIES}
    for skill in extracted.values():
        grouped.setdefault(skill.category, []).append(skill)

    for cat in grouped:
        grouped[cat].sort(key=lambda s: (-s.weighted_score, -s.frequency, s.name))
    return grouped

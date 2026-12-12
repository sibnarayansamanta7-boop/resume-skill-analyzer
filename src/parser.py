"""Resume file parsing (PDF & DOCX) and section segmentation.

All parsing happens strictly in memory from bytes so uploaded resumes
are never persisted to disk.
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document
from docx.opc.exceptions import PackageNotFoundError


class ResumeParseError(Exception):
    """Base error raised when a resume cannot be parsed."""


class UnsupportedFormatError(ResumeParseError):
    """Raised for file extensions other than PDF or DOCX."""


class CorruptFileError(ResumeParseError):
    """Raised when the uploaded PDF or DOCX archive is damaged or unreadable."""


class EmptyResumeError(ResumeParseError):
    """Raised when no usable text can be extracted from a document."""


class ScannedPDFError(ResumeParseError):
    """Raised when a PDF appears to contain scanned images without selectable text."""


SECTION_NAMES = ("skills", "projects", "experience", "education", "other")

# Patterns are matched against trimmed, punctuation-stripped candidate header lines.
_SECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "skills",
        re.compile(
            r"^(technical\s+skills|skills\s*(?:&|and)\s*tools|core\s+skills|"
            r"core\s+competencies|skills|tech\s+stack|technologies|"
            r"tools\s*(?:&|and)\s*technologies|programming\s+languages)$",
            re.IGNORECASE,
        ),
    ),
    (
        "projects",
        re.compile(
            r"^(key\s+projects|personal\s+projects|academic\s+projects|"
            r"selected\s+projects|notable\s+projects|projects)$",
            re.IGNORECASE,
        ),
    ),
    (
        "experience",
        re.compile(
            r"^(work\s+experience|professional\s+experience|employment\s+history|"
            r"work\s+history|career\s+history|internships?|experience|employment)$",
            re.IGNORECASE,
        ),
    ),
    (
        "education",
        re.compile(
            r"^(education|academic\s+background|academic\s+qualifications|"
            r"educational\s+qualifications|qualifications|academics)$",
            re.IGNORECASE,
        ),
    ),
]

# Non-target sections that still end the previous section block so summary/cert lines
# don't bleed into Skills or Experience.
_OTHER_SECTION_RE = re.compile(
    r"^(summary|professional\s+summary|career\s+objective|objective|about\s+me|"
    r"profile|certifications?|licenses?\s*(?:&|and)\s*certifications?|"
    r"publications?|awards?|honors?|achievements?|volunteer(?:ing)?|"
    r"extracurriculars?|interests?|hobbies|languages|references)$",
    re.IGNORECASE,
)


@dataclass
class ParsedResume:
    """Structured output from parsing a resume file or raw text."""

    raw_text: str
    clean_text: str
    sections: dict[str, str]
    file_type: str
    page_count: int = 1


def clean_resume_text(text: str) -> str:
    """Normalize line endings, PDF ligatures, bullets, and extra whitespace."""
    if not text:
        return ""

    replacements = {
        "\r\n": "\n",
        "\r": "\n",
        "\u00a0": " ",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u2022": "- ",
        "\u25cf": "- ",
        "\u25aa": "- ",
        "\u25e6": "- ",
        "\uf0b7": "- ",
    }
    cleaned = text
    for old, new in replacements.items():
        cleaned = cleaned.replace(old, new)

    # Collapse horizontal runs of spaces/tabs per line while keeping line breaks.
    lines: list[str] = []
    for raw_line in cleaned.split("\n"):
        line = re.sub(r"[ \t]+", " ", raw_line).strip()
        lines.append(line)

    # Collapse 3+ consecutive blank lines down to 2.
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def _detect_section_header(line: str) -> str | None:
    """Return canonical section name if line looks like a section header."""
    candidate = re.sub(r"^[\-\*\#\=\s]+", "", line)
    candidate = re.sub(r"[:\|\-\=\s]+$", "", candidate).strip()
    if not candidate or len(candidate) > 45 or len(candidate.split()) > 5:
        return None
    if candidate.endswith("."):
        return None

    for section_name, pattern in _SECTION_PATTERNS:
        if pattern.match(candidate):
            return section_name

    if _OTHER_SECTION_RE.match(candidate):
        return "other"

    return None


def split_sections(text: str) -> dict[str, str]:
    """Segment cleaned resume text into Skills, Projects, Experience, Education, and Other."""
    buckets: dict[str, list[str]] = {name: [] for name in SECTION_NAMES}
    current_section = "other"

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            if buckets[current_section]:
                buckets[current_section].append("")
            continue

        detected = _detect_section_header(stripped)
        if detected is not None:
            current_section = detected
            continue

        buckets[current_section].append(stripped)

    return {
        name: re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
        for name, lines in buckets.items()
    }


def _extract_pdf_bytes(data: bytes) -> tuple[str, int]:
    """Extract text from PDF bytes using PyMuPDF and check for scanned PDFs."""
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:
        raise CorruptFileError(
            "Unable to open PDF file. The file appears to be corrupt or invalid."
        ) from exc

    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise CorruptFileError(
                "This PDF is password-protected. Please upload an unlocked PDF."
            )

        page_count = len(doc)
        if page_count == 0:
            raise EmptyResumeError("The uploaded PDF has no pages.")

        page_texts: list[str] = []
        image_count = 0
        for page in doc:
            page_texts.append(page.get_text("text") or "")
            image_count += len(page.get_images(full=False))

        raw_text = "\n".join(page_texts)
        non_ws = len(re.sub(r"\s+", "", raw_text))
        if non_ws < 30:
            if image_count > 0 or page_count > 0:
                raise ScannedPDFError(
                    "No selectable text was found in this PDF. It appears to be a scanned "
                    "or image-based PDF—please run OCR first or upload a text-based PDF/DOCX."
                )
            raise EmptyResumeError("The uploaded PDF does not contain readable text.")

        return raw_text, page_count
    finally:
        doc.close()


def _extract_docx_bytes(data: bytes) -> str:
    """Extract paragraphs and table cells from DOCX bytes using python-docx."""
    try:
        doc = Document(io.BytesIO(data))
    except (PackageNotFoundError, zipfile.BadZipFile, ValueError, KeyError) as exc:
        raise CorruptFileError(
            "Unable to open DOCX file. The file appears to be corrupt or not a valid Word document."
        ) from exc
    except Exception as exc:
        raise CorruptFileError(f"Failed to read DOCX file: {exc}") from exc

    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text)

    # Many resume templates arrange skills/experience in layout tables.
    seen_cells: set[str] = set()
    for table in doc.tables:
        for row in table.rows:
            row_cells: list[str] = []
            for cell in row.cells:
                cell_text = cell.text.strip()
                if cell_text and cell_text not in seen_cells:
                    seen_cells.add(cell_text)
                    row_cells.append(cell_text)
            if row_cells:
                parts.append(" | ".join(row_cells))

    raw_text = "\n".join(parts)
    if len(re.sub(r"\s+", "", raw_text)) < 20:
        raise EmptyResumeError("The uploaded DOCX file contains no readable text.")
    return raw_text


def parse_resume_bytes(data: bytes, filename: str) -> ParsedResume:
    """Parse an uploaded PDF or DOCX byte buffer completely in memory."""
    if not data:
        raise EmptyResumeError("The uploaded file is empty (0 bytes).")

    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        raw_text, page_count = _extract_pdf_bytes(data)
        file_type = "pdf"
    elif ext == ".docx":
        raw_text = _extract_docx_bytes(data)
        page_count = 1
        file_type = "docx"
    else:
        raise UnsupportedFormatError(
            f"Unsupported file format '{ext or 'unknown'}'. Please upload a PDF or DOCX file."
        )

    cleaned = clean_resume_text(raw_text)
    if len(re.sub(r"\s+", "", cleaned)) < 20:
        raise EmptyResumeError("No usable text remained after cleaning the resume.")

    return ParsedResume(
        raw_text=raw_text,
        clean_text=cleaned,
        sections=split_sections(cleaned),
        file_type=file_type,
        page_count=page_count,
    )


def parse_resume_text(text: str) -> ParsedResume:
    """Parse plain resume text (used for testing, job descriptions, and evaluation)."""
    if not text or len(re.sub(r"\s+", "", text)) < 10:
        raise EmptyResumeError("Input text is empty or too short to parse.")

    cleaned = clean_resume_text(text)
    return ParsedResume(
        raw_text=text,
        clean_text=cleaned,
        sections=split_sections(cleaned),
        file_type="text",
        page_count=1,
    )

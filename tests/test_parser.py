"""Unit tests for src/parser.py."""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
import pytest
from docx import Document

from src.parser import (
    CorruptFileError,
    EmptyResumeError,
    ScannedPDFError,
    UnsupportedFormatError,
    parse_resume_bytes,
    parse_resume_text,
)

SAMPLES_DIR = Path(__file__).resolve().parent.parent / "samples"


def test_parse_sample_pdf() -> None:
    pdf_bytes = (SAMPLES_DIR / "sample_resume.pdf").read_bytes()
    parsed = parse_resume_bytes(pdf_bytes, "sample_resume.pdf")

    assert parsed.file_type == "pdf"
    assert parsed.page_count >= 1
    assert "Python" in parsed.sections["skills"]
    assert "ShopMetrics" in parsed.sections["experience"]
    assert "Sentiment" in parsed.sections["projects"]
    assert "B.Tech" in parsed.sections["education"]


def test_parse_sample_docx() -> None:
    docx_bytes = (SAMPLES_DIR / "sample_resume.docx").read_bytes()
    parsed = parse_resume_bytes(docx_bytes, "sample_resume.docx")

    assert parsed.file_type == "docx"
    assert "Python" in parsed.sections["skills"]
    assert "ShopMetrics" in parsed.sections["experience"]
    assert "Sentiment" in parsed.sections["projects"]


def test_parse_docx_extracts_tables() -> None:
    doc = Document()
    doc.add_heading("Skills", level=2)
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Python, SQL"
    table.cell(0, 1).text = "Docker, FastAPI"
    buf = io.BytesIO()
    doc.save(buf)

    parsed = parse_resume_bytes(buf.getvalue(), "table_resume.docx")
    assert "Python, SQL" in parsed.sections["skills"]
    assert "Docker, FastAPI" in parsed.sections["skills"]


def test_unsupported_format_raises() -> None:
    with pytest.raises(UnsupportedFormatError):
        parse_resume_bytes(b"hello world resume text", "resume.txt")


def test_corrupt_files_raise() -> None:
    with pytest.raises(CorruptFileError):
        parse_resume_bytes(b"%PDF-1.4-corrupt-garbage", "broken.pdf")

    with pytest.raises(CorruptFileError):
        parse_resume_bytes(b"not a zip archive", "broken.docx")


def test_empty_file_raises() -> None:
    with pytest.raises(EmptyResumeError):
        parse_resume_bytes(b"", "empty.pdf")

    doc = Document()
    buf = io.BytesIO()
    doc.save(buf)
    with pytest.raises(EmptyResumeError):
        parse_resume_bytes(buf.getvalue(), "blank.docx")


def test_scanned_pdf_without_text_raises() -> None:
    doc = pymupdf.open()
    doc.new_page()
    pdf_bytes = doc.tobytes()
    doc.close()

    with pytest.raises(ScannedPDFError):
        parse_resume_bytes(pdf_bytes, "scanned.pdf")


def test_parse_resume_text_rejects_empty() -> None:
    with pytest.raises(EmptyResumeError):
        parse_resume_text("   \n  ")

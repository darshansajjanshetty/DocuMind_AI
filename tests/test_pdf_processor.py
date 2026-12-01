from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pypdf import PdfWriter

from pdf_processor import (
    PDFProcessingError,
    PageText,
    chunk_pages,
    extract_pages,
    validate_pdf_upload,
)


def make_blank_pdf() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    output = BytesIO()
    writer.write(output)
    return output.getvalue()


def test_extract_pages_preserves_page_numbers_and_text():
    pages = [
        SimpleNamespace(extract_text=lambda: "First page"),
        SimpleNamespace(extract_text=lambda: "Second page"),
    ]
    reader = type("Reader", (), {"is_encrypted": False, "pages": pages})()

    with patch("pdf_processor.PdfReader", return_value=reader):
        result = extract_pages(b"%PDF-test")

    assert result == [
        PageText(page_number=1, text="First page"),
        PageText(page_number=2, text="Second page"),
    ]


def test_scanned_or_blank_pdf_has_clear_ocr_message():
    with pytest.raises(PDFProcessingError, match="OCR is not supported"):
        extract_pages(make_blank_pdf())


def test_encrypted_pdf_has_unlock_message():
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.encrypt("secret")
    output = BytesIO()
    writer.write(output)

    with pytest.raises(PDFProcessingError, match="password-protected"):
        extract_pages(output.getvalue())


def test_invalid_pdf_has_actionable_error():
    with pytest.raises(PDFProcessingError, match="valid PDF"):
        extract_pages(b"not a pdf")


@pytest.mark.parametrize(
    ("filename", "size", "message"),
    [
        ("report.txt", 10, "PDF file"),
        ("report.pdf", 0, "empty"),
        ("report.pdf", 2 * 1024 * 1024, "1 MB"),
    ],
)
def test_upload_validation(filename, size, message):
    with pytest.raises(PDFProcessingError, match=message):
        validate_pdf_upload(filename, size, max_size_mb=1)


def test_chunking_keeps_page_and_source_metadata_and_overlap():
    pages = [PageText(page_number=3, text="alpha beta gamma delta epsilon zeta")]

    chunks = chunk_pages(pages, "notes.pdf", chunk_size=16, chunk_overlap=5)

    assert len(chunks) > 1
    assert all(chunk.page_number == 3 for chunk in chunks)
    assert all(chunk.source == "notes.pdf" for chunk in chunks)
    assert chunks[0].text.endswith(chunks[1].text.split()[0])


@pytest.mark.parametrize(
    ("chunk_size", "overlap"),
    [(0, 0), (10, -1), (10, 10)],
)
def test_chunking_rejects_invalid_settings(chunk_size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([PageText(page_number=1, text="text")], "doc.pdf", chunk_size, overlap)

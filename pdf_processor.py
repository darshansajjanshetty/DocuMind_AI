"""PDF validation, page-level text extraction, and character-based chunking."""

from dataclasses import dataclass
from io import BytesIO
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class PDFProcessingError(ValueError):
    """A PDF could not be read or contains no extractable text."""


@dataclass(frozen=True)
class PageText:
    """Extracted text for one 1-based PDF page."""

    page_number: int
    text: str


@dataclass(frozen=True)
class TextChunk:
    """A text chunk and its source metadata."""

    text: str
    source: str
    page_number: int


def validate_pdf_upload(filename: str, size_bytes: int, max_size_mb: int) -> None:
    """Validate a PDF's filename and size before parsing its content."""
    if not filename.lower().endswith(".pdf"):
        raise PDFProcessingError("Please upload a PDF file.")
    if size_bytes <= 0:
        raise PDFProcessingError("The uploaded file is empty.")
    if size_bytes > max_size_mb * 1024 * 1024:
        raise PDFProcessingError(
            f"The PDF is larger than the {max_size_mb} MB upload limit."
        )


def extract_pages(pdf_bytes: bytes) -> list[PageText]:
    """Extract text from each page, reporting when OCR would be required."""
    if not pdf_bytes:
        raise PDFProcessingError("The uploaded file is empty.")

    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=False)
        if reader.is_encrypted:
            raise PDFProcessingError(
                "This PDF is password-protected. Upload an unlocked PDF."
            )
        pages = [
            PageText(page_number=index, text=(page.extract_text() or "").strip())
            for index, page in enumerate(reader.pages, start=1)
        ]
    except PDFProcessingError:
        raise
    except (PdfReadError, OSError, ValueError) as exc:
        raise PDFProcessingError(
            "This file could not be read as a valid PDF. Try exporting it again."
        ) from exc

    if not pages:
        raise PDFProcessingError("This PDF has no pages.")
    if not any(page.text for page in pages):
        raise PDFProcessingError(
            "No selectable text was found. This appears to be a scanned or "
            "image-only PDF; OCR is not supported."
        )
    return pages


def chunk_pages(
    pages: list[PageText],
    source: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[TextChunk]:
    """Split each page into overlapping chunks while retaining page citations."""
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be between zero and chunk size - 1.")

    chunks: list[TextChunk] = []
    for page in pages:
        text = re.sub(r"\s+", " ", page.text).strip()
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start, end)
                if boundary > start + chunk_size // 2:
                    end = boundary

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    TextChunk(
                        text=chunk_text,
                        source=source,
                        page_number=page.page_number,
                    )
                )
            if end >= len(text):
                break
            start = max(start + 1, end - chunk_overlap)
    return chunks


def process_pdf(
    pdf_bytes: bytes,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[PageText], list[TextChunk]]:
    """Extract and chunk an uploaded PDF, preserving its original page numbers."""
    pages = extract_pages(pdf_bytes)
    chunks = chunk_pages(pages, filename, chunk_size, chunk_overlap)
    return pages, chunks

"""Application settings and environment configuration."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).with_name(".env"))

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
OPENAI_MODEL = os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL
CHUNK_SIZE = 1_000
CHUNK_OVERLAP = 150
RETRIEVAL_TOP_K = 4
MAX_UPLOAD_SIZE_MB = 20
MAX_QUESTION_LENGTH = 2_000


def get_openai_api_key() -> str | None:
    """Return a configured OpenAI API key without exposing it in application state."""
    value = os.getenv("OPENAI_API_KEY", "").strip()
    return value or None

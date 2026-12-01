"""Local sentence-transformer embeddings and an in-memory FAISS index."""

from dataclasses import dataclass
from typing import Any

from config import EMBEDDING_MODEL
from pdf_processor import TextChunk


class VectorStoreError(RuntimeError):
    """The local embedding model or vector index could not be initialized."""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved passage with source metadata and cosine similarity."""

    text: str
    source: str
    page_number: int
    score: float


class FaissVectorStore:
    """A document-scoped FAISS index backed by normalized local embeddings."""

    def __init__(self, chunks: list[TextChunk], model_name: str = EMBEDDING_MODEL):
        if not chunks:
            raise ValueError("At least one text chunk is required.")

        try:
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise VectorStoreError(
                "Vector search dependencies are missing. Install requirements.txt."
            ) from exc

        try:
            self._model: Any = SentenceTransformer(model_name)
            self._chunks = list(chunks)
            vectors = self._model.encode(
                [chunk.text for chunk in self._chunks],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vectors = np.asarray(vectors, dtype="float32")
            self._index = faiss.IndexFlatIP(vectors.shape[1])
            self._index.add(vectors)
        except (OSError, RuntimeError, ValueError) as exc:
            raise VectorStoreError(
                "The local embedding model could not be loaded or run. Check your "
                "internet connection for the first download, then try again."
            ) from exc

    def search(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Return the most similar chunks, highest similarity first."""
        if not question.strip():
            raise ValueError("Enter a question to search the document.")
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        try:
            import numpy as np

            query_vector = self._model.encode(
                [question],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            scores, indices = self._index.search(
                np.asarray(query_vector, dtype="float32"),
                min(top_k, len(self._chunks)),
            )
        except (OSError, RuntimeError, ValueError) as exc:
            raise VectorStoreError("The document search could not be completed.") from exc

        results: list[RetrievedChunk] = []
        for score, index in zip(scores[0], indices[0]):
            if index < 0:
                continue
            chunk = self._chunks[int(index)]
            results.append(
                RetrievedChunk(
                    text=chunk.text,
                    source=chunk.source,
                    page_number=chunk.page_number,
                    score=float(score),
                )
            )
        return results

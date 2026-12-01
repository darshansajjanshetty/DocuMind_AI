from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from rag_pipeline import (
    NOT_FOUND_ANSWER,
    RAGError,
    answer_question,
    build_context,
)
from vector_store import RetrievedChunk


@pytest.fixture
def source():
    return RetrievedChunk(
        text="The launch date is 14 June 2025.",
        source="plan.pdf",
        page_number=2,
        score=0.82,
    )


def make_store(source):
    store = MagicMock()
    store.search.return_value = [source]
    return store


def test_context_includes_page_and_filename(source):
    assert "[Source: plan.pdf, page 2]" in build_context([source])
    assert source.text in build_context([source])


def test_answer_uses_retrieved_context_and_adds_citation(source):
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="It launches on 14 June 2025."))]
    )
    client = MagicMock()
    client.chat.completions.create.return_value = completion
    store = make_store(source)

    with patch("rag_pipeline.OpenAI", return_value=client):
        response = answer_question("When is launch?", store, "test-key")

    assert response.answer.endswith("Sources: plan.pdf, p. 2")
    assert response.sources == [source]
    request = client.chat.completions.create.call_args.kwargs
    assert request["temperature"] == 0
    assert "using only the supplied PDF excerpts" in request["messages"][0]["content"]
    assert NOT_FOUND_ANSWER in request["messages"][0]["content"]
    assert source.text in request["messages"][1]["content"]


def test_empty_retrieval_returns_exact_fallback_without_calling_llm():
    store = MagicMock()
    store.search.return_value = []

    response = answer_question("Unknown detail?", store, "test-key")

    assert response.answer == NOT_FOUND_ANSWER
    assert response.sources == []


def test_missing_api_key_is_reported_before_network_call(source):
    with pytest.raises(RAGError, match="API key is missing"):
        answer_question("Question?", make_store(source), None)


def test_blank_question_is_rejected():
    with pytest.raises(ValueError, match="Enter a question"):
        answer_question("  ", MagicMock(), "test-key")


def test_rate_limit_has_helpful_message(source):
    from openai import RateLimitError

    client = MagicMock()
    client.chat.completions.create.side_effect = RateLimitError(
        message="limited",
        response=MagicMock(status_code=429, headers={}),
        body=None,
    )

    with patch("rag_pipeline.OpenAI", return_value=client):
        with pytest.raises(RAGError, match="rate limit or quota"):
            answer_question("Question?", make_store(source), "test-key")


def test_exact_not_found_response_has_no_citation(source):
    completion = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=NOT_FOUND_ANSWER))]
    )
    client = MagicMock()
    client.chat.completions.create.return_value = completion

    with patch("rag_pipeline.OpenAI", return_value=client):
        response = answer_question("Question?", make_store(source), "test-key")

    assert response.answer == NOT_FOUND_ANSWER

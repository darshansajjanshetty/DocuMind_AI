"""Streamlit user interface for DocuMind AI."""

import hashlib

import streamlit as st
from streamlit.errors import StreamlitSecretNotFoundError

from config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_QUESTION_LENGTH,
    MAX_UPLOAD_SIZE_MB,
    OPENAI_MODEL,
    RETRIEVAL_TOP_K,
    get_openai_api_key,
)
from pdf_processor import PDFProcessingError, process_pdf, validate_pdf_upload
from rag_pipeline import RAGError, RAGResponse, answer_question
from vector_store import FaissVectorStore, RetrievedChunk, VectorStoreError


st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: #f5f7fb; }
    [data-testid="stMain"] > div { max-width: 1240px; }
    [data-testid="stSidebar"] { background: #101a2c; }
    [data-testid="stSidebar"] * { color: #eef3ff; }
    .hero {
        padding: 2rem 2.2rem; border-radius: 20px; color: white;
        background: linear-gradient(120deg, #182945, #3858a5 72%, #5478d1);
        margin: .5rem 0 1.25rem 0; box-shadow: 0 12px 30px #18294522;
    }
    .hero h1 { letter-spacing: -.035em; }
    .hero p { color: #dce5ff; margin-bottom: 0; }
    .privacy-note {
        border-left: 4px solid #e8ad42; padding: .75rem 1rem;
        background: #fff8e9; border-radius: 8px; color: #59451d;
        line-height: 1.65;
    }
    [data-testid="stButton"] > button {
        border-radius: 10px; transition: transform .15s ease, box-shadow .15s ease;
    }
    [data-testid="stButton"] > button:hover {
        transform: translateY(-2px); box-shadow: 0 6px 16px #223a6b22;
        border-color: #5776c5; color: #29477f;
    }
    [data-testid="stChatInput"] {
        border-radius: 14px; box-shadow: 0 8px 24px #172b4910;
    }
    [data-testid="stExpander"] {
        border: 1px solid #e2e8f2; border-radius: 12px; background: white;
    }
    @media (max-width: 700px) {
        .hero { padding: 1.35rem; }
        .hero h1 { font-size: 1.8rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def initialize_state() -> None:
    """Create the document and chat state once for this browser session."""
    defaults = {
        "document_fingerprint": None,
        "document_error": None,
        "document_name": None,
        "document_pages": 0,
        "document_chunks": 0,
        "vector_store": None,
        "chat_history": [],
        "pending_question": "",
        "uploader_version": 0,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_document(increment_uploader: bool = False) -> None:
    """Discard document-scoped data and optionally reset the upload widget."""
    for key in (
        "document_fingerprint",
        "document_error",
        "document_name",
        "document_pages",
        "document_chunks",
        "vector_store",
    ):
        st.session_state[key] = None if key in (
            "document_fingerprint",
            "document_error",
            "document_name",
            "vector_store",
        ) else 0
    st.session_state.chat_history = []
    st.session_state.pending_question = ""
    if increment_uploader:
        st.session_state.uploader_version += 1


def render_sources(sources: list[RetrievedChunk]) -> None:
    """Render the passages used for an answer with their page citations."""
    if not sources:
        return
    with st.expander("View retrieved source passages", expanded=False):
        for index, source in enumerate(sources, start=1):
            st.markdown(
                f"**{source.source} · page {source.page_number}** "
                f"— similarity {source.score:.2f}"
            )
            st.write(source.text)
            if index < len(sources):
                st.divider()


def configured_api_key() -> str | None:
    """Resolve the server-configured key from environment or Streamlit secrets."""
    api_key = get_openai_api_key()
    if api_key:
        return api_key
    try:
        secret = st.secrets.get("OPENAI_API_KEY")
    except StreamlitSecretNotFoundError:
        return None
    return secret.strip() if isinstance(secret, str) and secret.strip() else None


def show_response(response: RAGResponse) -> None:
    """Render and persist one user/assistant exchange."""
    st.session_state.chat_history.extend(
        [
            {"role": "user", "content": st.session_state.pending_question},
            {
                "role": "assistant",
                "content": response.answer,
                "sources": response.sources,
            },
        ]
    )
    st.session_state.pending_question = ""


initialize_state()

with st.sidebar:
    st.markdown("## 🧠 DocuMind AI")
    st.caption("Your page-cited PDF study companion")
    if configured_api_key():
        st.success("AI answers are ready.")
    else:
        st.info("AI answers are not configured on this server yet.")
    uploaded_file = st.file_uploader(
        "Choose a PDF",
        type=["pdf"],
        max_upload_size=MAX_UPLOAD_SIZE_MB,
        key=f"pdf_uploader_{st.session_state.uploader_version}",
        help=f"PDF files up to {MAX_UPLOAD_SIZE_MB} MB. OCR is not supported.",
    )
    if st.button("＋  Start a new document", use_container_width=True):
        reset_document(increment_uploader=True)
        st.rerun()

    st.markdown("---")
    if st.session_state.document_name:
        st.success(f"Ready: {st.session_state.document_name}")
        st.caption(
            f"{st.session_state.document_pages} pages · "
            f"{st.session_state.document_chunks} chunks"
        )
    elif st.session_state.document_error:
        st.error(st.session_state.document_error)
    else:
        st.info("Upload a PDF to get started.")

    if st.button(
        "Clear chat",
        use_container_width=True,
        disabled=not st.session_state.chat_history,
    ):
        st.session_state.chat_history = []

st.markdown(
    """
    <div class="hero">
      <h1>Ask your documents better questions.</h1>
      <p>Grounded answers, useful citations, and your PDF's text stays out of
      embedding APIs.</p>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="privacy-note"><strong>Privacy:</strong> PDF text is embedded '
    'locally on your device. When you ask a question, the question and retrieved '
    'passages are sent to the configured OpenAI API to generate an answer.</div>',
    unsafe_allow_html=True,
)

if uploaded_file is None:
    if st.session_state.document_fingerprint is not None:
        reset_document()
        st.rerun()
elif uploaded_file is not None:
    pdf_bytes = uploaded_file.getvalue()
    fingerprint = hashlib.sha256(
        uploaded_file.name.encode("utf-8") + b"\0" + pdf_bytes
    ).hexdigest()
    if fingerprint != st.session_state.document_fingerprint:
        reset_document()
        st.session_state.document_fingerprint = fingerprint
        try:
            validate_pdf_upload(
                uploaded_file.name, len(pdf_bytes), MAX_UPLOAD_SIZE_MB
            )
            with st.spinner("Reading pages and building local search index…"):
                pages, chunks = process_pdf(
                    pdf_bytes,
                    uploaded_file.name,
                    CHUNK_SIZE,
                    CHUNK_OVERLAP,
                )
                vector_store = FaissVectorStore(chunks)
            st.session_state.document_name = uploaded_file.name
            st.session_state.document_pages = len(pages)
            st.session_state.document_chunks = len(chunks)
            st.session_state.vector_store = vector_store
            st.session_state.document_error = None
            st.success(
                f"Indexed {len(pages)} pages into {len(chunks)} searchable chunks."
            )
        except PDFProcessingError as exc:
            st.session_state.document_error = str(exc)
        except VectorStoreError as exc:
            st.session_state.document_error = str(exc)
        st.rerun()

if st.session_state.document_error:
    st.error(st.session_state.document_error)

if st.session_state.vector_store:
    st.markdown("### Example questions")
    examples = [
        "What is the main purpose of this document?",
        "Summarize the key points.",
        "What conclusions does the document reach?",
    ]
    example_columns = st.columns(len(examples))
    for column, example in zip(example_columns, examples):
        if column.button(example, use_container_width=True):
            st.session_state.pending_question = example

    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))

    typed_question = st.chat_input(
        f"Ask about {st.session_state.document_name}…",
        max_chars=MAX_QUESTION_LENGTH,
    )
    if typed_question:
        st.session_state.pending_question = typed_question.strip()

    question = st.session_state.get("pending_question", "").strip()
    if question and not configured_api_key():
        st.warning(
            "AI answers are not configured on this server yet. "
            "Please contact the app owner."
        )
        st.session_state.pending_question = ""
    elif question:
        if len(question) > MAX_QUESTION_LENGTH:
            st.error(f"Questions must be at most {MAX_QUESTION_LENGTH} characters.")
            st.session_state.pending_question = ""
        else:
            with st.spinner("Searching the PDF and drafting an answer…"):
                try:
                    response = answer_question(
                        question,
                        st.session_state.vector_store,
                        configured_api_key(),
                        model=OPENAI_MODEL,
                        top_k=RETRIEVAL_TOP_K,
                    )
                    show_response(response)
                    st.rerun()
                except RAGError as exc:
                    st.error(str(exc))
                    st.session_state.pending_question = ""
                except VectorStoreError as exc:
                    st.error(str(exc))
                    st.session_state.pending_question = ""

elif not st.session_state.document_error:
    st.markdown("### How it works")
    st.write(
        "Upload a text-based PDF, then ask a question. DocuMind finds relevant "
        "passages locally and uses them to ground a cited answer."
    )

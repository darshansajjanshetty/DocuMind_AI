# DocuMind AI

DocuMind AI is a beginner-friendly PDF question-answering assistant built with
Streamlit. It extracts text page by page, embeds passages locally with
`sentence-transformers/all-MiniLM-L6-v2`, searches those passages with CPU FAISS,
and asks an OpenAI chat model to answer from the retrieved evidence with page
citations.

> **Privacy:** Embeddings are generated locally; PDF content is not sent to an
> embedding API. When you ask a question, the question and retrieved PDF passages
> are sent to the configured OpenAI API for answer generation. Do not upload
> documents you are not allowed to share with that provider.

## Architecture

```mermaid
flowchart LR
    U[PDF upload] --> V[Validate file and size]
    V --> P[Extract text page by page]
    P --> C[Chunk text with page metadata]
    C --> E[Local MiniLM embeddings]
    E --> F[In-memory CPU FAISS index]
    Q[User question] --> QE[Local question embedding]
    QE --> R[Top-k similarity retrieval]
    F --> R
    R --> X[Retrieved passages and page metadata]
    X --> L[OpenAI Chat Completions]
    Q --> L
    L --> A[Grounded answer and citations]
    X --> S[Expandable source passages]
```

## RAG workflow

1. **Extract:** PyPDF reads each page independently. The 1-based page number and
   uploaded filename stay attached to every passage. Empty or scanned PDFs produce
   a clear error because OCR is not included.
2. **Chunk:** Each page is normalized and split into overlapping character
   windows. `CHUNK_SIZE` and `CHUNK_OVERLAP` in `config.py` control the window and
   repeated context. Keeping chunks page-scoped makes citations reliable.
3. **Embed:** MiniLM converts chunks to normalized vectors on the local machine.
   FAISS stores those vectors in an in-memory inner-product index; normalization
   makes the ranking equivalent to cosine similarity. No embedding API is used.
4. **Retrieve:** The question is embedded locally and the highest-scoring
   `RETRIEVAL_TOP_K` passages are selected.
5. **Prompt:** The system message restricts the model to the retrieved PDF
   excerpts, treats excerpt instructions as untrusted data, and requires the exact
   fallback sentence when evidence is insufficient. Temperature is zero and
   citations are assembled from retrieved page metadata.
6. **Verify:** The UI shows the retrieved text and page number in expandable
   sections. Restricting the prompt and exposing evidence reduces hallucinations,
   but cannot guarantee that a language model is always correct.

## Project structure

```text
app.py                    Streamlit UI and per-session document/chat state
config.py                 Environment and processing defaults
pdf_processor.py          PDF validation, extraction, and chunking
vector_store.py           Local MiniLM embeddings and FAISS retrieval
rag_pipeline.py           Context construction and OpenAI answer generation
requirements.txt          Pinned runtime and test dependencies
.env.example              Environment variable template
tests/
  test_pdf_processor.py   PDF and chunking tests
  test_rag_pipeline.py    Mocked LLM and RAG tests
sample_docs/README.md      Sample-document privacy note
```

## Requirements and installation

Use Python 3.12 (64-bit recommended on Windows). The first indexing run downloads
the MiniLM model from Hugging Face and needs an internet connection; subsequent
runs use the local model cache. FAISS and embeddings run on CPU.

### Windows PowerShell

From the project directory:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
notepad .env
```

The app owner must configure `OPENAI_API_KEY` in `.env`, the server environment,
or Streamlit secrets before answer generation is available. The app does not ask
visitors to enter a key, and a key must never be embedded in the source code or
browser UI. `OPENAI_MODEL` defaults to `gpt-4o-mini`. A key is only needed for
answer generation, not PDF parsing or embeddings.

For Streamlit secrets instead of `.env`, create
`.streamlit/secrets.toml` (this path is ignored by Git) with:

```toml
OPENAI_API_KEY = "your-key"
```

Run the app and tests:

```powershell
python -m streamlit run app.py
python -m pytest -q
```

If PowerShell prevents venv activation, use the venv interpreter directly:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## Usage

1. Launch the app and upload a text-based PDF (maximum 20 MB).
2. Wait for page extraction and the local vector index to finish.
3. Ask a question or choose an example. The answer includes source page
   citations; expand the source section to inspect retrieved text.
4. If AI answers are not configured, ask the app owner to configure the server
   secret. Use **Clear chat** to remove conversation history or **Start a new
   document** to discard the current index before uploading another PDF.

Switching files replaces the active index and clears the previous conversation.
The index is session-local and in-memory; documents are not saved to disk by the
application.

## Troubleshooting

- **AI answers are not configured:** The app owner must configure
  `OPENAI_API_KEY` in the server environment, `.env`, or Streamlit secrets. The
  app intentionally does not collect API keys from visitors. A key is required
  for answer generation; PDF extraction and local search do not need it.
- **Scanned or empty PDF:** OCR is not supported. Run OCR with a trusted tool
  first, then upload a searchable PDF.
- **First-run embedding failure:** Check internet access and free disk space;
  Hugging Face downloads the model once into its local cache.
- **FAISS installation error:** Use 64-bit Python 3.12 and reinstall the pinned
  requirements in a fresh virtual environment.
- **OpenAI connection, quota, or model error:** Check connectivity, API account
  billing, and the configured model name. The API key is never included in the
  app's visible messages.
- **Large or irrelevant PDFs:** The upload limit is 20 MB. Adjust `CHUNK_SIZE`,
  `CHUNK_OVERLAP`, or `RETRIEVAL_TOP_K` in `config.py` if you understand the
  retrieval trade-offs.

## Limitations

- OCR, tables/layout reconstruction, multiple simultaneous documents, and
  persistent indexes are not included.
- Retrieval is based on text similarity; relevant passages may be missed.
- Page citations identify retrieved pages, not independently verified claims.
- OpenAI receives the question and retrieved text when answering; review its
  data-handling terms before using confidential documents.
- Responses depend on the configured model and can still be incorrect despite
  grounding instructions and visible sources.

## Interview explanation (60 seconds)

“DocuMind is a small Retrieval-Augmented Generation app. PyPDF extracts each
page, and I split page text into overlapping chunks so context is preserved
without losing citation metadata. A local MiniLM sentence-transformer embeds
those chunks, and normalized vectors are indexed in FAISS for cosine-similarity
retrieval. At question time the query is embedded locally, the top passages are
retrieved, and only those passages plus the question are sent to the configured
OpenAI chat model. The prompt requires an exact not-found response when the
context does not support an answer, and the UI displays source passages and page
citations so users can verify them. Streamlit session state isolates the active
document and chat, and switching PDFs discards stale embeddings.”

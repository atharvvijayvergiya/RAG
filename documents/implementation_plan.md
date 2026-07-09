# Implementation Plan - Local, Privacy-First RAG Agent

This document outlines the design decisions, folder structure, API contract, and implementation details for building a production-ready, completely local Retrieval-Augmented Generation (RAG) assistant running on Ollama, ChromaDB, FastAPI, and Streamlit, with n8n workflow automations.

---

## Technical Stack & Design Decisions

### 1. Backend Framework
* **Choice**: FastAPI (Python 3.12)
* **Rationale**: Extremely fast execution, built-in async support (essential for streaming and batch processing), automatic OpenAPI documentation, and native integration with Pydantic for request/response validation.

### 2. LLM & Embeddings Orchestration
* **Choice**: LangChain (`langchain` and `langchain-community`)
* **Rationale**: Provides clean, standard modular wrappers for Ollama, ChromaDB, and document loaders. This avoids custom boilerplate and makes it easy to swap models, change prompt templates, and manage chat memory.
* **LLM**: Ollama (`qwen3:8b` or `llama3`) running locally.
* **Embeddings**: Local Ollama Embeddings (e.g. `nomic-embed-text`) or HuggingFace embeddings running locally via `sentence-transformers` (e.g. `bge-small-en-v1.5`). We will configure it to use Ollama's nomic embeddings by default.

### 3. Vector Database
* **Choice**: ChromaDB (Persistent local storage)
* **Rationale**: Lightweight, runs completely in-process (or as a separate local service), has built-in metadata filtering, support for Cosine/L2 distance, and excellent LangChain integration. We will store it in a local directory `chroma/`.

### 4. Document Processing
* **Loaders**:
  * PDF: `pypdf`
  * Word: `docx`
  * Text/Markdown/HTML/Code: Custom text extractor with type-specific parsing.
  * CSV/JSON: `pandas`/standard python json parser.
* **Text Splitting**: `RecursiveCharacterTextSplitter` from LangChain, with configurable chunk size and overlap.

### 5. Dependency & Workspace Management
* **Choice**: `uv` to manage python environments and run scripts fast.
* **Project Directory**: `C:/Users/ACER/.gemini/antigravity/scratch/local_rag_agent`
* **Recommendation**: Set `C:/Users/ACER/.gemini/antigravity/scratch/local_rag_agent` as the active workspace.

---

## Project Folder Structure

We will create the following layout:

```text
local_rag_agent/
├── .env.example
├── README.md
├── docker-compose.yml
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── database.py
│   │   ├── document_processor.py
│   │   ├── embeddings.py
│   │   ├── llm.py
│   │   ├── main.py
│   │   ├── routes.py
│   │   ├── schemas.py
│   │   └── utils.py
│   ├── docker/
│   │   └── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── app.py
│   ├── docker/
│   │   └── Dockerfile
│   └── requirements.txt
├── workflows/
│   ├── 1_document_ingestion.json
│   ├── 2_scheduled_reindex.json
│   ├── 3_webhook_upload.json
│   ├── 4_daily_backup.json
│   └── 5_chat_logging.json
├── chroma/ (ignored/persistent vector db)
├── uploads/ (local files cache)
├── logs/ (structured app logs)
├── tests/
│   ├── __init__.py
│   ├── test_endpoints.py
│   ├── test_document_processor.py
│   └── test_rag.py
└── scripts/
    └── backup_chroma.py
```

---

## API Endpoints (FastAPI)

1. **GET `/health`**: Check system status (FastAPI, Ollama, Chroma connectivity).
2. **GET `/models`**: List available models locally in Ollama.
3. **GET `/stats`**: Statistics on ingested documents, chunks, database size.
4. **POST `/upload`**: Upload one or more documents. Starts ingestion asynchronously.
5. **POST `/chat`**: Chat with history, document retrieval context, and streaming support.
6. **GET `/documents`**: Retrieve list of all uploaded/indexed documents with metadata.
7. **DELETE `/documents/{filename}`**: Delete a document and its chunks from Chroma DB.
8. **POST `/reindex`**: Re-read files in uploads folder and rebuild vector indices.
9. **POST `/embed`**: Low-level endpoint to generate embeddings for a raw text list.

---

## Step-by-Step Execution Plan

### Phase 1: Foundation and Folder Setup (Current Phase)
* Create folder structure inside the scratch directory.
* Set up configurations, environment variables (`.env`), and python dependency lists (`requirements.txt`).
* Write logging setup.

### Phase 2: Document Processing and Chunking Pipeline
* Implement `document_processor.py` supporting PDF, DOCX, TXT, Markdown, CSV, JSON, HTML, and code files (`.py`, `.js`, etc.).
* Implement text cleaning, chunking with metadata mapping (filename, type, chunk ID, created date).

### Phase 3: ChromaDB and Embedding Integration
* Implement embedding client wrapper supporting Ollama or local sentence-transformers.
* Set up persistent ChromaDB database client in `database.py`.
* Implement document ingestion, vector retrieval, and deletion routines.

### Phase 4: Ollama & LLM Integration
* Connect to Ollama endpoint with streaming support.
* Add RAG prompt templating and conversation memory management.

### Phase 5: FastAPI Routes & App Launch
* Implement schemas, route handlers, and link everything to `main.py`.
* Set up startup hooks to download or verify local embeddings.

### Phase 6: n8n Automation Workflows
* Build five exportable workflow JSON files to integrate backend uploads with n8n directory watchers, daily reindexing, backups, webhooks, and chat logs.

### Phase 7: Streamlit Frontend
* Develop clean, dark-mode Streamlit UI with file upload, document view, model selector, chat window with streaming, source highlights, and settings.

### Phase 8: Dockerization & CLI scripts
* Create Dockerfiles and a `docker-compose.yml` to bring up the FastAPI backend, Streamlit frontend, ChromaDB database, and local volumes.

### Phase 9: Testing & Verification
* Write pytest files verifying document loading, embedding generation, RAG retrieval, and FastAPI status.

---

## Verification Plan

### Automated Tests
Run testing suite inside backend env:
```bash
pytest tests/
```

### Manual Verification
1. Open Streamlit UI at `http://localhost:8501`.
2. Upload test TXT and PDF documents.
3. Switch models in UI.
4. Ask questions and check:
   * That response is generated locally.
   * That response streams in real-time.
   * That citation paths and snippet chunks are displayed.
5. Inspect `chroma/` folder to verify persistence.
6. Trigger the n8n workflows locally.

---

## Open Questions & Review Needed

1. **Embedding Model Preferences**: By default, I will configure the system to use Ollama's `nomic-embed-text`. Would you prefer using HuggingFace `sentence-transformers` (e.g. `bge-small-en-v1.5`) running purely in python instead?
2. **File Watcher in n8n**: The folder-watching workflow in n8n requires installing local folder trigger nodes or running in local mode. I will provide a standard file watcher setup that works out-of-the-box or via webhooks.

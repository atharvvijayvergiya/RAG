import pytest
import os
import sys
from typing import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

# Inject project root path into sys.path to resolve backend imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

# Mock environment variables before importing app
os.environ["OLLAMA_BASE_URL"] = "http://localhost:11434"
os.environ["LLM_MODEL"] = "mock-model"
os.environ["EMBEDDING_MODEL"] = "mock-embedding"
os.environ["CHROMA_PERSIST_DIR"] = "data/test_chroma"

from fastapi import FastAPI
from httpx import AsyncClient
from backend.app.main import app as fastapi_app
from backend.app.services.ollama_service import ollama_service
from backend.app.services.retrieval_service import retrieval_service

@pytest.fixture
def anyio_backend() -> str:
    """Configures anyio backend setting for async tests.

    Returns:
        str: Name of the async backend.
    """
    return "asyncio"

from httpx import AsyncClient, ASGITransport

@pytest.fixture
async def client() -> AsyncGenerator[AsyncClient, None]:
    """Generates an async httpx client wrapper pointing to the FastAPI app.

    Yields:
        AsyncClient: Test client instance.
    """
    transport = ASGITransport(app=fastapi_app)
    async with AsyncClient(transport=transport, base_url="http://test") as ac:
        yield ac

@pytest.fixture(autouse=True)
def mock_ollama_and_chroma():
    """Automatically mocks external service hooks in Ollama and ChromaDB.

    This ensures that unit tests run fast and stay completely offline,
    independent of Ollama or ChromaDB server connections.
    """
    # 1. Mock Ollama service connection and generation
    ollama_service.check_connection = AsyncMock(return_value=True)
    ollama_service.get_downloaded_models = AsyncMock(return_value=["mock-model", "qwen2.5:7b"])
    ollama_service.verify_model_loaded = AsyncMock(return_value=True)
    ollama_service.switch_model = AsyncMock(return_value=True)
    
    ollama_service.generate_response = AsyncMock(return_value="This is a mock RAG answer.")
    
    async def mock_stream(messages):
        yield "This "
        yield "is "
        yield "a "
        yield "mock "
        yield "stream "
        yield "answer."
    
    ollama_service.generate_response_stream = mock_stream

    # 2. Mock Retrieval service to return mock document matching arrays
    from langchain_core.documents import Document
    mock_doc = Document(
        page_content="This is a mock segment extracted from an indexed file.",
        metadata={"source_filename": "sample_policy.pdf", "chunk_index": 4, "similarity_score": 0.12}
    )
    
    retrieval_service.retrieve_similar_documents = AsyncMock(return_value=[mock_doc])
    retrieval_service.retrieve_formatted_context = AsyncMock(
        return_value="[Source: sample_policy.pdf (Chunk 4)] This is a mock segment extracted from an indexed file."
    )
    
    yield

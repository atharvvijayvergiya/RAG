import pytest
from unittest.mock import AsyncMock, MagicMock, patch
from httpx import AsyncClient

@pytest.mark.anyio
async def test_list_documents(client: AsyncClient):
    """Validates the GET /documents route.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    response = await client.get("/api/v1/documents")
    assert response.status_code == 200
    assert "documents" in response.json()

@pytest.mark.anyio
async def test_upload_and_delete_document(client: AsyncClient):
    """Validates the document upload and deletion lifecycle endpoints.

    Mocks physical disk and database persistence handlers to isolate testing.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    from backend.app.services.ingestion_service import ingestion_service
    from backend.app.services.chroma_service import chroma_service

    # Mock the ingestion process and database purge process
    ingestion_service.ingest_file = AsyncMock(return_value={"status": "success", "chunks_inserted": 5})
    chroma_service.delete_document_by_filename = AsyncMock(return_value=True)

    # 1. Simulating multipart form file upload
    file_payload = {"file": ("test_policy.pdf", b"Dummy PDF file content bytes", "application/pdf")}
    
    # We patch open() to avoid actually writing files to disk during unit tests
    with patch("builtins.open", MagicMock()):
        with patch("os.remove", MagicMock()):
            with patch("os.path.exists", return_value=True):
                # Submit upload request
                upload_res = await client.post("/api/v1/documents/upload", files=file_payload)
                assert upload_res.status_code == 201
                assert "test_policy.pdf" in upload_res.json().get("message")
                assert upload_res.json().get("chunks_inserted") == 5

                # Submit deletion request
                delete_res = await client.delete("/api/v1/documents/test_policy.pdf")
                assert delete_res.status_code == 200
                assert "test_policy.pdf" in delete_res.json().get("message")

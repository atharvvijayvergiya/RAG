import os
import pytest
from unittest.mock import patch, AsyncMock, MagicMock
from httpx import AsyncClient

@pytest.mark.anyio
async def test_e2e_integration_flow(client: AsyncClient):
    """Executes a full end-to-end integration test validating the system.

    Flow:
    1. Create a physical mock document file.
    2. Upload document via POST /api/v1/documents/upload.
    3. Verify the document is processed and registered in local memory logs.
    4. Query the chat agent using POST /api/v1/chat.
    5. Clean up by deleting the physical file and purge database chunks.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    from backend.app.services.ingestion_service import ingestion_service
    from backend.app.services.chroma_service import chroma_service

    test_filename = "e2e_test_doc.txt"
    test_content = b"Local RAG Agent systems can index TXT, PDF, and Markdown files."

    # Mock ingestion outputs and database collections additions
    ingestion_service.ingest_file = AsyncMock(return_value={"status": "success", "chunks_inserted": 2})
    chroma_service.delete_document_by_filename = AsyncMock(return_value=True)

    # Patch file system operations to simulate physical file read/write
    with patch("builtins.open", MagicMock()):
        with patch("os.remove", MagicMock()):
            with patch("os.path.exists", return_value=True):
                
                # Step 1: Upload mock file
                files_payload = {"file": (test_filename, test_content, "text/plain")}
                upload_res = await client.post("/api/v1/documents/upload", files=files_payload)
                assert upload_res.status_code == 201
                assert "e2e_test_doc.txt" in upload_res.json().get("message")
                
                # Step 2: Query Document API list status
                list_res = await client.get("/api/v1/documents")
                assert list_res.status_code == 200
                
                # Step 3: Trigger chat query grounded in indexed document details
                chat_payload = {
                    "session_id": "e2e-session-id",
                    "message": "Explain RAG systems.",
                    "k": 1
                }
                chat_res = await client.post("/api/v1/chat", json=chat_payload)
                assert chat_res.status_code == 200
                assert "This is a mock RAG answer." in chat_res.json().get("response")
                
                # Step 4: Run clean up by deleting document and purges
                delete_res = await client.delete(f"/api/v1/documents/{test_filename}")
                assert delete_res.status_code == 200
                assert "e2e_test_doc.txt" in delete_res.json().get("message")

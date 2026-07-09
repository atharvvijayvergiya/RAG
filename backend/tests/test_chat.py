import pytest
import json
from httpx import AsyncClient

@pytest.mark.anyio
async def test_standard_chat_endpoint(client: AsyncClient):
    """Validates the standard synchronous POST /chat RAG endpoint.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    payload = {
        "session_id": "test-session-123",
        "message": "Verify the company expense policies.",
        "k": 3
    }
    response = await client.post("/api/v1/chat", json=payload)
    assert response.status_code == 200
    
    data = response.json()
    assert data["session_id"] == "test-session-123"
    assert "This is a mock RAG answer." in data["response"]
    assert len(data["citations"]) > 0
    assert data["citations"][0]["source_filename"] == "sample_policy.pdf"

@pytest.mark.anyio
async def test_streaming_chat_endpoint(client: AsyncClient):
    """Validates the streaming POST /chat/stream RAG endpoint.

    Asserts that the first event yields citation schema and subsequent
    events stream token content updates.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    payload = {
        "session_id": "test-session-456",
        "message": "What is the policy limit?",
        "k": 3
    }
    
    async with client.stream("POST", "/api/v1/chat/stream", json=payload) as response:
        assert response.status_code == 200
        assert "text/event-stream" in response.headers.get("content-type", "")
        
        events = []
        async for line in response.aiter_lines():
            if line:
                events.append(json.loads(line))
        
        # Verify event stream sequencing
        assert len(events) > 0
        assert events[0]["type"] == "citations"
        assert len(events[0]["citations"]) > 0
        assert events[0]["citations"][0]["source_filename"] == "sample_policy.pdf"
        
        # Verify content chunks were streamed
        content_tokens = [e["content"] for e in events if e.get("type") == "content"]
        assert len(content_tokens) > 0
        full_reconstructed = "".join(content_tokens)
        assert "mock stream answer." in full_reconstructed

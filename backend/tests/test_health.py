import pytest
from httpx import AsyncClient

@pytest.mark.anyio
async def test_api_health_status(client: AsyncClient):
    """Validates the standard API health check ping endpoint response.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    response = await client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json().get("status") == "healthy"

@pytest.mark.anyio
async def test_api_config_diagnostics(client: AsyncClient):
    """Validates retrieval of system configurations matching env variables.

    Args:
        client (AsyncClient): Authenticated async HTTP client.
    """
    response = await client.get("/api/v1/health/config")
    assert response.status_code == 200
    data = response.json()
    assert "llm_model" in data
    assert "embedding_model" in data
    assert data["llm_model"] == "mock-model"

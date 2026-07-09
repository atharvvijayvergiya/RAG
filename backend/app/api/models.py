import logging
from fastapi import APIRouter, status, HTTPException
from backend.app.services.ollama_service import ollama_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/models", tags=["Models"])

@router.get(
    "",
    status_code=status.HTTP_200_OK,
    summary="Get List of Locally Pulled Ollama Models",
)
async def list_available_models() -> list:
    """Queries Ollama for all models downloaded on the local machine.

    Args:
        None

    Returns:
        list: List of model names.

    Raises:
        HTTPException: If Ollama is unreachable.
    """
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama instance is unreachable. Make sure the Ollama application is running.",
        )
    
    try:
        models = await ollama_service.get_downloaded_models()
        return models
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to query downloaded models: {exc}"
        )

@router.post(
    "/switch",
    status_code=status.HTTP_200_OK,
    summary="Switch Active LLM Generation Model",
)
async def switch_llm_model(model_name: str) -> dict:
    """Switches the active LLM generation model inside OllamaService.

    Swaps the model parameter of the LangChain ChatOllama wrapper.

    Args:
        model_name (str): The name of the model to swap to (e.g. 'qwen2.5:7b').

    Returns:
        dict: Confirmation message showing completion status.

    Raises:
        HTTPException: If model is not pulled locally or swap fails.
    """
    try:
        success = await ollama_service.switch_model(model_name)
        if not success:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Model '{model_name}' is not pulled locally. Pull it in Ollama first."
            )
        return {
            "status": "success",
            "message": f"Successfully switched active LLM generation model to '{model_name}'."
        }
    except HTTPException as http_exc:
        raise http_exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to switch generation model: {exc}"
        )

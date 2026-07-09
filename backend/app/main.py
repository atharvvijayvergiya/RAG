from contextlib import asynccontextmanager
import logging
import time
from fastapi import FastAPI, Request
from fastapi.responses import RedirectResponse, JSONResponse
from backend.app.core.config import settings
from backend.app.core.logging import setup_logging
from backend.app.api.health import router as health_router
from backend.app.api.chat import router as chat_router
from backend.app.api.documents import router as documents_router
from backend.app.api.models import router as models_router

# Setup application-wide logging configuration
setup_logging()
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI) -> asynccontextmanager:
    """Manages the startup and shutdown lifecycle events of the FastAPI application.

    This context manager handles the initialization and cleanup tasks, ensuring 
    that dependencies like database connections or model clients are safely started 
    and stopped.

    Args:
        app (FastAPI): The instance of the FastAPI application.

    Yields:
        None: Yields control back to the FastAPI framework after initialization.
    """
    logger.info("Initializing local RAG Agent application...")
    logger.info(f"Loaded Configuration: LLM={settings.LLM_MODEL}, Embedding={settings.EMBEDDING_MODEL}")
    yield
    logger.info("Shutting down local RAG Agent application...")

# Initialize FastAPI application with lifespan management and metadata
app = FastAPI(
    title="Local RAG Agent API",
    description="Production-ready local RAG agent API powered by FastAPI, LangChain, ChromaDB, and Ollama.",
    version="1.0.0",
    lifespan=lifespan,
)

@app.middleware("http")
async def log_request_time(request: Request, call_next):
    """Middleware to measure and log request execution times for diagnostics."""
    start_time = time.time()
    response = await call_next(request)
    process_time = (time.time() - start_time) * 1000
    logger.info(
        f"Request: {request.method} {request.url.path} | "
        f"Status: {response.status_code} | "
        f"Execution Time: {process_time:.2f}ms"
    )
    return response

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Catches and handles unhandled system and HTTP server exceptions globally."""
    logger.error(f"Unhandled exception occurred at {request.url.path}: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal server error occurred. Please contact the administrator."},
    )

# Register API routers with global versioned prefix
app.include_router(health_router, prefix="/api/v1")
app.include_router(chat_router, prefix="/api/v1")
app.include_router(documents_router, prefix="/api/v1")
app.include_router(models_router, prefix="/api/v1")

@app.get("/", include_in_schema=False)
async def root_redirect() -> RedirectResponse:
    """Redirects incoming requests from the root endpoint to the interactive API docs.

    This helps users quickly access the Swagger UI documentation when visiting the 
    root address in a browser.

    Args:
        None

    Returns:
        RedirectResponse: A redirect response pointing to the /docs endpoint.
    """
    return RedirectResponse(url="/docs")

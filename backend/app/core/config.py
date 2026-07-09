import os
from typing import Literal
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    """
    Application settings and environment configuration management using Pydantic.
    Loads variables from the environment or a local .env file.
    """
    # API Server Settings
    HOST: str = Field(default="0.0.0.0", description="IP address to bind the API server")
    PORT: int = Field(default=8000, description="Port to bind the API server")
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(
        default="INFO", description="Log output verbosity level"
    )

    # Ollama Settings
    OLLAMA_BASE_URL: str = Field(
        default="http://localhost:11434",
        description="Local Ollama instance base URL",
    )
    LLM_MODEL: str = Field(
        default="qwen2.5:7b",
        description="Ollama local LLM model name to run",
    )
    EMBEDDING_MODEL: str = Field(
        default="nomic-embed-text",
        description="Ollama local embedding model name to run",
    )

    # Vector Database Settings
    CHROMA_PERSIST_DIRECTORY: str = Field(
        default="data/chroma",
        description="Directory path to persist Chroma vector stores",
    )

    # Configuration for Pydantic Settings
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",  # Ignore extra environment variables
    )

# Instantiate a global settings object to be shared across the codebase
settings = Settings()

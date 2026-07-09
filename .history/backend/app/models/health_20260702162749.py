python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000from pydantic import BaseModel, Field
from typing import List

class HealthStatusResponse(BaseModel):
    """Pydantic model representing the API health status.

    Attributes:
        status (str): The operational status of the service (e.g., "healthy").
        version (str): The current release version of the API.
    """
    status: str = Field(default="healthy", description="Operational status of the service")
    version: str = Field(default="1.0.0", description="Application version")

class SystemConfigResponse(BaseModel):
    """Pydantic model representing the loaded system configuration parameters.

    Attributes:
        llm_model (str): The name of the loaded local language model.
        embedding_model (str): The name of the loaded text embedding model.
        chroma_directory (str): The persistent directory path for ChromaDB.
    """
    llm_model: str = Field(..., description="Currently configured LLM model name")
    embedding_model: str = Field(..., description="Currently configured text embedding model name")
    chroma_directory: str = Field(..., description="Persisted ChromaDB folder path")

class OllamaStatusResponse(BaseModel):
    """Pydantic model representing the Ollama connection status.

    Attributes:
        connected (bool): True if the API can reach the local Ollama instance.
        llm_model_available (bool): True if the configured LLM model is downloaded.
        embedding_model_available (bool): True if the configured embedding model is downloaded.
        available_models (List[str]): List of all downloaded model tags.
    """
    connected: bool = Field(..., description="Connection status with local Ollama server")
    llm_model_available: bool = Field(..., description="Availability of the configured LLM model")
    embedding_model_available: bool = Field(..., description="Availability of the configured embedding model")
    available_models: List[str] = Field(..., description="List of locally pulled Ollama models")

class EmbeddingTestResponse(BaseModel):
    """Pydantic model representing the embedding generation test response.

    Attributes:
        text (str): The input text that was embedded.
        dimensions (int): The number of dimensions of the generated embedding vector.
        vector_sample (List[float]): A small slice of the generated vector (e.g., first 5 elements).
    """
    text: str = Field(..., description="The input text that was embedded")
    dimensions: int = Field(..., description="Number of dimensions in the generated vector")
    vector_sample: List[float] = Field(..., description="Sample slice of the generated vector elements")

class ChromaStatusResponse(BaseModel):
    """Pydantic model representing the ChromaDB status.

    Attributes:
        persist_directory (str): The persistent directory path for ChromaDB.
        collection_name (str): The active collection name.
        chunk_count (int): Total number of document chunks currently indexed.
    """
    persist_directory: str = Field(..., description="Persistent folder path on disk")
    collection_name: str = Field(..., description="Active vector collection name")
    chunk_count: int = Field(..., description="Number of text chunks stored in the database")

class ChromaTestIntegrationResponse(BaseModel):
    """Pydantic model representing the ChromaDB integration test response.

    Attributes:
        query (str): The search query used.
        matched_content (str): The page content of the closest matching document.
        matched_source (str): The source metadata of the matched document.
        relevance_score (float): The similarity score of the match.
    """
    query: str = Field(..., description="The search query submitted")
    matched_content: str = Field(..., description="Content of the retrieved document chunk")
    matched_source: str = Field(..., description="Source metadata parameter of the matched document")
    relevance_score: float = Field(..., description="Calculated similarity relevance score")

class LoadedFileStats(BaseModel):
    """Pydantic model representing stats of a loaded document file.

    Attributes:
        filename (str): The name of the file.
        pages (int): The number of pages/parts loaded.
        file_size_bytes (int): Size of the file in bytes.
    """
    filename: str = Field(..., description="Name of the file")
    pages: int = Field(..., description="Number of successfully parsed segments")
    file_size_bytes: int = Field(..., description="File size in bytes")

class DocumentLoaderStatusResponse(BaseModel):
    """Pydantic model representing the document loader status response.

    Attributes:
        documents_directory (str): The directory scanned.
        total_files_found (int): Number of matching files found.
        loaded_files (List[LoadedFileStats]): Stats for each loaded file.
    """
    documents_directory: str = Field(..., description="Scanned documents folder path")
    total_files_found: int = Field(..., description="Count of compatible documents found")
    loaded_files: List[LoadedFileStats] = Field(..., description="Stats of loaded documents")

class ChunkMetadataSample(BaseModel):
    """Pydantic model representing chunk metadata.

    Attributes:
        source_filename (str): The filename.
        chunk_index (int): Position index.
        total_chunks (int): Total count.
    """
    source_filename: str = Field(..., description="Source file name")
    chunk_index: int = Field(..., description="Index of this chunk")
    total_chunks: int = Field(..., description="Total chunks for this source")

class TextSplitterStatusResponse(BaseModel):
    """Pydantic model representing the text splitter status response.

    Attributes:
        total_source_documents (int): Number of source documents loaded.
        total_chunks_created (int): Total text chunks generated.
        average_chunk_size_chars (float): Average characters count per chunk.
        sample_chunk_content (str): Text snippet of the first chunk.
        sample_chunk_metadata (ChunkMetadataSample): Metadata mapping sample.
    """
    total_source_documents: int = Field(..., description="Count of loaded source files")
    total_chunks_created: int = Field(..., description="Count of generated chunks")
    average_chunk_size_chars: float = Field(..., description="Average length of chunks in characters")
    sample_chunk_content: str = Field(..., description="First chunk character preview")
    sample_chunk_metadata: ChunkMetadataSample = Field(..., description="First chunk metadata sample")

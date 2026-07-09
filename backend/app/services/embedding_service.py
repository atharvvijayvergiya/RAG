import logging
from typing import List
from langchain_ollama import OllamaEmbeddings
from backend.app.core.config import settings

logger = logging.getLogger(__name__)

class EmbeddingService:
    """Service to handle text vectorization using local Ollama embeddings.

    This service wraps LangChain's OllamaEmbeddings to convert queries and document
    chunks into high-dimensional numerical vectors (embeddings) for semantic search.
    """

    def __init__(self) -> None:
        """Initializes the Embedding Service with configured model and server parameters.

        Args:
            None
        """
        self.model_name = settings.EMBEDDING_MODEL
        self.base_url = settings.OLLAMA_BASE_URL
        
        # Initialize the LangChain OllamaEmbeddings client wrapper
        self.embeddings_client = OllamaEmbeddings(
            base_url=self.base_url,
            model=self.model_name,
        )
        logger.info(f"Embedding service initialized with model: {self.model_name}")

    def get_embeddings_client(self) -> OllamaEmbeddings:
        """Retrieves the underlying LangChain embeddings client instance.

        This client instance is required when initializing or querying the vector database.

        Args:
            None

        Returns:
            OllamaEmbeddings: The active LangChain embeddings client object.
        """
        return self.embeddings_client

    async def embed_query(self, text: str) -> List[float]:
        """Converts a single string query into a 768-dimensional float vector.

        This is used to vectorize user search queries at retrieval time.

        Args:
            text (str): The search query string.

        Returns:
            List[float]: A list of floats representing the query's vector embedding.

        Raises:
            Exception: If communication with Ollama fails during vectorization.
        """
        try:
            logger.debug(f"Generating embedding vector for query: '{text[:30]}...'")
            # aembed_query is the async version of embed_query in LangChain
            vector = await self.embeddings_client.aembed_query(text)
            logger.debug(f"Generated query vector of length {len(vector)}")
            return vector
        except Exception as exc:
            logger.error(f"Error generating embedding for query: {exc}")
            raise exc

    async def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Converts a list of text strings into a list of 768-dimensional float vectors.

        This is used to vectorize parsed document chunks during the ingestion pipeline phase.

        Args:
            texts (List[str]): A list of document chunks to vectorize.

        Returns:
            List[List[float]]: A list of float vectors corresponding to each input text.

        Raises:
            Exception: If communication with Ollama fails during batch vectorization.
        """
        try:
            logger.info(f"Generating batch embeddings for {len(texts)} document chunks...")
            # aembed_documents is the async version of embed_documents in LangChain
            vectors = await self.embeddings_client.aembed_documents(texts)
            logger.info(f"Generated {len(vectors)} vectors successfully.")
            return vectors
        except Exception as exc:
            logger.error(f"Error generating batch embeddings: {exc}")
            raise exc

# Global service instance to import across the application codebase
embedding_service = EmbeddingService()

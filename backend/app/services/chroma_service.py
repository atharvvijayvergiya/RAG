import os
import logging
import chromadb
from langchain_community.vectorstores import Chroma
from backend.app.core.config import settings
from backend.app.services.embedding_service import embedding_service

logger = logging.getLogger(__name__)

class ChromaService:
    """Service to manage local persistent ChromaDB vector store operations.

    This service initializes the ChromaDB client, manages collections, and provides
    the LangChain vector store interface for ingestion and semantic query retrieval.
    """

    def __init__(self) -> None:
        """Initializes the ChromaDB persistent client and vector store instance.

        Args:
            None
        """
        self.persist_directory = settings.CHROMA_PERSIST_DIRECTORY
        self.collection_name = "local_rag_documents"

        # Ensure the persistence directory path exists on disk
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize the native persistent ChromaDB client
        self.chroma_client = chromadb.PersistentClient(
            path=self.persist_directory
        )
        logger.info(f"Initialized ChromaDB persistent client at path: '{self.persist_directory}'")

        # Initialize the LangChain Chroma vector store wrapper
        self.vector_store = Chroma(
            client=self.chroma_client,
            collection_name=self.collection_name,
            embedding_function=embedding_service.get_embeddings_client(),
        )
        logger.info(f"LangChain Chroma vector store collection '{self.collection_name}' initialized.")

    def get_vector_store(self) -> Chroma:
        """Retrieves the active LangChain Chroma vector store wrapper instance.

        Args:
            None

        Returns:
            Chroma: The active vector store object used for embedding operations.
        """
        return self.vector_store

    def get_client(self) -> chromadb.PersistentClient:
        """Retrieves the native persistent ChromaDB client instance.

        This client allows running raw database operations like getting collection statistics.

        Args:
            None

        Returns:
            PersistentClient: The native Chroma database client instance.
        """
        return self.chroma_client

    async def get_collection_stats(self) -> dict:
        """Queries database statistics for the document collection.

        Counts the number of embedded text chunks stored inside the collection.

        Args:
            None

        Returns:
            dict: A dictionary containing database stats (e.g., {"chunk_count": 42}).
        """
        try:
            # Query collection documents count
            collection = self.chroma_client.get_collection(self.collection_name)
            count = collection.count()
            return {"chunk_count": count}
        except ValueError:
            # Collection does not exist yet (will be initialized on first write)
            logger.info(f"Collection '{self.collection_name}' is currently empty or unwritten.")
            return {"chunk_count": 0}
        except Exception as exc:
            logger.error(f"Error querying ChromaDB collection statistics: {exc}")
            return {"chunk_count": 0}

    async def clear_collection(self) -> bool:
        """Deletes all items and deletes the collection from the vector database.

        This is useful for resetting the system context or clearing uploaded document indexes.

        Args:
            None

        Returns:
            bool: True if the collection was successfully cleared, False otherwise.
        """
        try:
            logger.warning(f"Resetting ChromaDB collection: '{self.collection_name}'")
            self.chroma_client.delete_collection(self.collection_name)
            # Recreate the LangChain wrapper to re-initialize the cleared collection
            self.vector_store = Chroma(
                client=self.chroma_client,
                collection_name=self.collection_name,
                embedding_function=embedding_service.get_embeddings_client(),
            )
            logger.info(f"ChromaDB collection '{self.collection_name}' cleared and re-initialized.")
            return True
        except ValueError:
            logger.info(f"Collection '{self.collection_name}' did not exist; nothing to clear.")
            return True
        except Exception as exc:
            logger.error(f"Error resetting ChromaDB collection: {exc}")
            return False

    async def delete_document_by_filename(self, filename: str) -> bool:
        """Deletes all vector chunks associated with a specific source filename.

        Uses metadata filtering to purge all matching nodes from ChromaDB.

        Args:
            filename (str): The filename of the document to purge (e.g. "manual.pdf").

        Returns:
            bool: True if deletion succeeds or nothing was found, False otherwise.
        """
        try:
            logger.info(f"Purging vector chunks for file '{filename}' from collection '{self.collection_name}'...")
            collection = self.chroma_client.get_collection(self.collection_name)
            
            # Delete entries matching source_filename metadata filter
            collection.delete(where={"source_filename": filename})
            logger.info(f"Successfully deleted vector chunks for file '{filename}' from ChromaDB.")
            return True
        except ValueError:
            logger.info(f"Collection '{self.collection_name}' does not exist; skipping vector purge.")
            return True
        except Exception as exc:
            logger.error(f"Error purging vector chunks for file '{filename}': {exc}")
            return False

# Global service instance to import across the API routes
chroma_service = ChromaService()

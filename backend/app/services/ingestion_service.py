import logging
from typing import List, Dict, Any
from backend.app.services.document_loader import document_loader_service
from backend.app.services.text_splitter import text_splitter_service
from backend.app.services.chroma_service import chroma_service

logger = logging.getLogger(__name__)

class IngestionService:
    """Service to coordinate the document ingestion pipeline.

    Links document loading, text normalization, chunk splitting, and vector database
    indexing into a single execution workflow.
    """

    def __init__(self) -> None:
        """Initializes the Ingestion Service.

        Args:
            None
        """
        self.loader = document_loader_service
        self.splitter = text_splitter_service
        self.chroma = chroma_service

    async def ingest_directory(self, clear_existing: bool = False) -> Dict[str, Any]:
        """Ingests all supported documents from the default directory into the vector database.

        Loads files from disk, splits them into semantic chunks, and stores their
        vector embeddings in ChromaDB.

        Args:
            clear_existing (bool): If True, clears the vector collection before indexing.

        Returns:
            Dict[str, Any]: Ingestion stats showing status, chunk count, and file names.

        Raises:
            Exception: If any pipeline stage fails.
        """
        try:
            # Step 1: Optional database collection flush
            if clear_existing:
                logger.info("Clearing existing database collection before ingestion...")
                await self.chroma.clear_collection()

            # Step 2: Load raw files from the document folder
            raw_docs = self.loader.load_directory()
            if not raw_docs:
                logger.info("No documents found in the scan directory. Ingestion skipped.")
                return {
                    "status": "skipped",
                    "message": "No files found to ingest.",
                    "files_processed": [],
                    "chunks_inserted": 0,
                }

            # Extract unique list of file names processed
            filenames = list({doc.metadata.get("source_filename") for doc in raw_docs})
            logger.info(f"Loaded files to ingest: {filenames}")

            # Step 3: Split document files recursively into chunk nodes
            chunks = self.splitter.split_documents(raw_docs)
            if not chunks:
                logger.warning("Splitter returned zero chunks. Ingestion aborted.")
                return {
                    "status": "aborted",
                    "message": "Documents were parsed, but generated no text chunks.",
                    "files_processed": filenames,
                    "chunks_inserted": 0,
                }

            # Step 4: Write chunks and generate embeddings in ChromaDB in batches
            batch_size = 50
            logger.info(f"Writing {len(chunks)} text chunks to ChromaDB in batches of {batch_size}...")
            vector_store = self.chroma.get_vector_store()
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                logger.info(f"Indexing batch {i // batch_size + 1}/{(len(chunks) - 1) // batch_size + 1} ({len(batch)} chunks)...")
                vector_store.add_documents(batch)
            logger.info("Ingestion pipeline successfully completed.")

            return {
                "status": "success",
                "message": f"Successfully ingested {len(filenames)} files.",
                "files_processed": filenames,
                "chunks_inserted": len(chunks),
            }

        except Exception as exc:
            logger.error(f"Ingestion pipeline failed: {exc}")
            raise exc

    async def ingest_file(self, file_path: str) -> Dict[str, Any]:
        """Ingests a single document file into the vector database.

        Loads the file, splits it into semantic chunks, and stores its
        vector embeddings in ChromaDB.

        Args:
            file_path (str): The physical path of the file to ingest.

        Returns:
            Dict[str, Any]: Ingestion stats showing status and chunk counts.
        """
        try:
            logger.info(f"Ingesting single file: '{file_path}'")
            # Step 1: Load and clean the file
            raw_docs = self.loader.load_file(file_path)
            if not raw_docs:
                return {
                    "status": "skipped",
                    "message": "File was loaded, but returned no text page content.",
                    "chunks_inserted": 0,
                }

            # Step 2: Split the file contents
            chunks = self.splitter.split_documents(raw_docs)
            if not chunks:
                return {
                    "status": "skipped",
                    "message": "File was split, but yielded zero chunks.",
                    "chunks_inserted": 0,
                }

            # Step 3: Write chunks to database in batches
            batch_size = 50
            logger.info(f"Writing {len(chunks)} text chunks for single file to ChromaDB in batches of {batch_size}...")
            vector_store = self.chroma.get_vector_store()
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                vector_store.add_documents(batch)
            logger.info(f"Successfully ingested file '{file_path}' into vector DB.")

            return {
                "status": "success",
                "chunks_inserted": len(chunks),
            }
        except Exception as exc:
            logger.error(f"Failed to ingest file '{file_path}': {exc}")
            raise exc

# Global service instance to import across the API routes
ingestion_service = IngestionService()

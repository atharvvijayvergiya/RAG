import logging
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

class TextSplitterService:
    """Service to divide parsed documents into semantically coherent text chunks.

    Uses LangChain's RecursiveCharacterTextSplitter to split documents by paragraphs,
    sentences, and words while preserving context boundaries.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200) -> None:
        """Initializes the Text Splitter Service with size and overlap parameters.

        Args:
            chunk_size (int): Maximum character size of each text chunk.
            chunk_overlap (int): Number of characters to overlap between adjacent chunks.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Initialize the LangChain recursive text splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],  # Recursively split in this order
        )
        logger.info(f"Text splitter initialized with chunk_size={self.chunk_size}, chunk_overlap={self.chunk_overlap}")

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Splits a list of Documents into smaller chunks and enriches them with chunk metadata.

        Maintains parent metadata properties and injects custom index markers:
        - 'chunk_index': The position of the chunk in the document.
        - 'total_chunks': The total chunks generated for the document.

        Args:
            documents (List[Document]): The list of raw parsed Documents.

        Returns:
            List[Document]: A flat list of chunked Document structures.
        """
        if not documents:
            logger.warning("Empty list of documents passed to text splitter.")
            return []

        logger.info(f"Splitting {len(documents)} source document pages/files...")
        
        # Split documents using LangChain's splitter
        raw_chunks = self.splitter.split_documents(documents)
        
        # Dictionary to track the count of chunks generated per source file
        source_counts = {}
        for chunk in raw_chunks:
            source = chunk.metadata.get("source_filename", "unknown")
            source_counts[source] = source_counts.get(source, 0) + 1

        enriched_chunks: List[Document] = []
        # Track the current chunk index per source file
        source_indices = {}

        for chunk in raw_chunks:
            source = chunk.metadata.get("source_filename", "unknown")
            source_indices[source] = source_indices.get(source, 0) + 1
            
            # Enrich metadata with positional indices for citation and tracing
            chunk.metadata["chunk_index"] = source_indices[source]
            chunk.metadata["total_chunks"] = source_counts[source]
            
            enriched_chunks.append(chunk)

        logger.info(f"Successfully split source files into {len(enriched_chunks)} text chunks.")
        return enriched_chunks

# Global service instance with standard production defaults
text_splitter_service = TextSplitterService()

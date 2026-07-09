import logging
from typing import List, Tuple, Optional
from langchain_core.documents import Document
from backend.app.services.chroma_service import chroma_service

logger = logging.getLogger(__name__)

class RetrievalService:
    """Service to handle semantic retrieval queries from ChromaDB.

    Uses vector similarity search to find the most relevant document chunks
    to feed as context to the LLM during RAG execution.
    """

    def __init__(self) -> None:
        """Initializes the Retrieval Service.

        Args:
            None
        """
        self.chroma = chroma_service

    async def retrieve_similar_documents(
        self, 
        query: str, 
        k: int = 4, 
        distance_threshold: Optional[float] = None
    ) -> List[Document]:
        """Queries ChromaDB for document chunks matching the semantic meaning of the query.

        Performs vector similarity search. Filters results based on optional maximum L2 distance.

        Args:
            query (str): The search query phrase or user question.
            k (int): Number of top matching document chunks to retrieve (default: 4).
            distance_threshold (float, optional): Maximum L2 distance score allowed (smaller is closer).
                If set, matches with a distance score higher than this value are discarded.

        Returns:
            List[Document]: A list of retrieved and filtered LangChain Document objects.
        """
        logger.info(f"Querying vector database for: '{query[:40]}...' (k={k})")
        vector_store = self.chroma.get_vector_store()

        try:
            # Query similarity with score (returns List[Tuple[Document, float]])
            # score is L2 Euclidean distance (lower is closer/more relevant)
            results: List[Tuple[Document, float]] = vector_store.similarity_search_with_score(
                query, k=k
            )

            filtered_docs: List[Document] = []
            for doc, score in results:
                logger.debug(f"Retrieved chunk from '{doc.metadata.get('source_filename')}' with distance score: {score:.4f}")
                
                # Apply distance filter if configured
                if distance_threshold is not None and score > distance_threshold:
                    logger.debug(f"Skipping chunk due to score {score:.4f} exceeding threshold {distance_threshold}")
                    continue
                
                # Append raw score to document metadata so it can be exposed to API/UI citation systems
                doc.metadata["similarity_score"] = float(score)
                filtered_docs.append(doc)

            logger.info(f"Retrieved {len(filtered_docs)} relevant context chunks (after threshold filtering).")
            return filtered_docs

        except Exception as exc:
            logger.error(f"Failed to retrieve documents from ChromaDB: {exc}")
            return []

    async def retrieve_formatted_context(
        self, 
        query: str, 
        k: int = 4, 
        distance_threshold: Optional[float] = None
    ) -> str:
        """Retrieves matching chunks and structures them into a clean, combined context string.

        Divides retrieved documents with clear header blocks showing the source files,
        preparing them to be injected directly into LLM prompts.

        Args:
            query (str): The search query phrase or user question.
            k (int): Number of top matching document chunks to retrieve.
            distance_threshold (float, optional): Maximum L2 distance score allowed.

        Returns:
            str: A formatted context string containing all retrieved document information.
        """
        docs = await self.retrieve_similar_documents(
            query=query, k=k, distance_threshold=distance_threshold
        )
        if not docs:
            logger.warning("No matching documents returned. Returning empty context string.")
            return "No relevant context found in documents."

        formatted_parts: List[str] = []
        for i, doc in enumerate(docs, 1):
            filename = doc.metadata.get("source_filename", "Unknown Source")
            chunk_idx = doc.metadata.get("chunk_index", "N/A")
            
            # Format block wrapper for prompt injection
            part = (
                f"--- Document Source [{i}]: {filename} (Chunk {chunk_idx}) ---\n"
                f"{doc.page_content}\n"
            )
            formatted_parts.append(part)

        return "\n".join(formatted_parts)

# Global service instance to import across the RAG chat modules
retrieval_service = RetrievalService()

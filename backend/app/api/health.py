import os
from fastapi import APIRouter, status, HTTPException
from langchain_core.documents import Document
from backend.app.core.config import settings
from backend.app.models.health import (
    HealthStatusResponse, 
    SystemConfigResponse, 
    OllamaStatusResponse,
    EmbeddingTestResponse,
    ChromaStatusResponse,
    ChromaTestIntegrationResponse,
    DocumentLoaderStatusResponse,
    LoadedFileStats,
    TextSplitterStatusResponse,
    ChunkMetadataSample
)
from backend.app.services.ollama_service import ollama_service
from backend.app.services.embedding_service import embedding_service
from backend.app.services.chroma_service import chroma_service
from backend.app.services.document_loader import document_loader_service
from backend.app.services.text_splitter import text_splitter_service
from backend.app.services.ingestion_service import ingestion_service
from backend.app.services.retrieval_service import retrieval_service
from backend.app.services.prompt_service import prompt_service
from backend.app.services.memory_service import memory_service

# Instantiate a router to group health and diagnostic endpoints
router = APIRouter(prefix="/health", tags=["Diagnostics"])

@router.get(
    "",
    response_model=HealthStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Service Health Status",
)
async def check_health() -> HealthStatusResponse:
    """Performs a basic liveness probe on the application server.

    This endpoint verifies that the FastAPI web server is running and can respond
    to HTTP traffic.

    Args:
        None

    Returns:
        HealthStatusResponse: An object indicating that the server is operational.
    """
    return HealthStatusResponse(status="healthy", version="1.0.0")

@router.get(
    "/config",
    response_model=SystemConfigResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Configured System Parameters",
)
async def get_config() -> SystemConfigResponse:
    """Retrieves the active, public configuration parameters of the RAG system.

    Provides downstream services and UI layers with information about the currently
    active LLM model, the text embedding model, and the local ChromaDB database directory.

    Args:
        None

    Returns:
        SystemConfigResponse: A validated object showing loaded system environment paths.
    """
    return SystemConfigResponse(
        llm_model=settings.LLM_MODEL,
        embedding_model=settings.EMBEDDING_MODEL,
        chroma_directory=settings.CHROMA_PERSIST_DIRECTORY,
    )

@router.get(
    "/ollama",
    response_model=OllamaStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Ollama Connection and Model Status",
)
async def check_ollama_status() -> OllamaStatusResponse:
    """Queries the local Ollama instance to verify service connection and model pulls.

    Checks connectivity to the Ollama server, lists all local models, and verifies
    whether the configured LLM model and Embedding model are pulled and ready.

    Args:
        None

    Returns:
        OllamaStatusResponse: Connectivity flags and lists of active model versions.
    """
    connected = await ollama_service.check_connection()
    if not connected:
        return OllamaStatusResponse(
            connected=False,
            llm_model_available=False,
            embedding_model_available=False,
            available_models=[],
        )

    downloaded = await ollama_service.get_downloaded_models()
    llm_available = await ollama_service.verify_model_loaded(settings.LLM_MODEL)
    embedding_available = await ollama_service.verify_model_loaded(settings.EMBEDDING_MODEL)

    return OllamaStatusResponse(
        connected=True,
        llm_model_available=llm_available,
        embedding_model_available=embedding_available,
        available_models=downloaded,
    )

@router.post(
    "/ollama/test-generation",
    status_code=status.HTTP_200_OK,
    summary="Test LLM Text Generation",
)
async def test_llm_generation(prompt: str = "Say 'Hello RAG Agent!'") -> dict:
    """Performs a test text generation query with the configured local LLM.

    Submits a short prompt directly to the local model to verify that local model inference
    and connection paths are fully operational.

    Args:
        prompt (str): The prompt string to feed to the language model.

    Returns:
        dict: A dictionary containing the prompt and generated response text.

    Raises:
        HTTPException: If the server cannot communicate with Ollama or generation fails.
    """
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama instance is unreachable. Make sure it is running locally.",
        )

    try:
        response = await ollama_service.test_generation(prompt)
        return {"prompt": prompt, "response": response}
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate text from Ollama: {exc}",
        )

@router.post(
    "/ollama/test-embeddings",
    response_model=EmbeddingTestResponse,
    status_code=status.HTTP_200_OK,
    summary="Test Text Embeddings Generation",
)
async def test_embeddings_generation(text: str = "Hello RAG Agent!") -> EmbeddingTestResponse:
    """Vectorizes a test text query using the active local embedding model.

    Generates a high-dimensional vector for a short input string and returns the vector's
    dimensionality and a small segment containing its first few dimensions.

    Args:
        text (str): The input text string to tokenize and embed.

    Returns:
        EmbeddingTestResponse: Vector statistics and sample vector slice.

    Raises:
        HTTPException: If the server cannot communicate with Ollama or embedding fails.
    """
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama instance is unreachable. Make sure it is running locally.",
        )

    try:
        vector = await embedding_service.embed_query(text)
        return EmbeddingTestResponse(
            text=text,
            dimensions=len(vector),
            vector_sample=vector[:5],  # Return first 5 dimensions as a sample
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate embeddings from Ollama: {exc}",
        )

@router.get(
    "/chromadb",
    response_model=ChromaStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get ChromaDB Status and Count",
)
async def check_chromadb_status() -> ChromaStatusResponse:
    """Queries the local ChromaDB database state and returns item statistics.

    Checks the persistence directory path, the collection name, and retrieves
    the total number of document chunks currently loaded inside the database.

    Args:
        None

    Returns:
        ChromaStatusResponse: Statistics about the local vector store.
    """
    stats = await chroma_service.get_collection_stats()
    return ChromaStatusResponse(
        persist_directory=chroma_service.persist_directory,
        collection_name=chroma_service.collection_name,
        chunk_count=stats["chunk_count"],
    )

@router.post(
    "/chromadb/reset",
    status_code=status.HTTP_200_OK,
    summary="Reset and Empty ChromaDB Collection",
)
async def reset_chromadb_collection() -> dict:
    """Deletes and rebuilds the active database collection, clearing all indexes.

    This wipes out all stored document chunk vectors inside the vector store.

    Args:
        None

    Returns:
        dict: A dictionary confirming that the collection was successfully cleared.

    Raises:
        HTTPException: If clearing operation fails in the database.
    """
    success = await chroma_service.clear_collection()
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to clear ChromaDB collection.",
        )
    return {"message": f"Successfully cleared collection '{chroma_service.collection_name}'."}

@router.post(
    "/chromadb/test-integration",
    response_model=ChromaTestIntegrationResponse,
    status_code=status.HTTP_200_OK,
    summary="Test ChromaDB Write and Semantic Search",
)
async def test_chromadb_integration(
    query: str = "How do I run models locally?"
) -> ChromaTestIntegrationResponse:
    """Verifies end-to-end vector writing, embedding generation, and semantic retrieval.

    This test:
    1. Writes three semantically distinct documents into ChromaDB.
    2. Performs a similarity search using the query parameter.
    3. Identifies the closest match and reports its relevance score.
    4. Automatically deletes the test documents to leave the database clean.

    Args:
        query (str): The semantic search phrase (e.g., 'How do I run models locally?').

    Returns:
        ChromaTestIntegrationResponse: Detailed match parameters and search relevance.

    Raises:
        HTTPException: If database writing or retrieval operations fail.
    """
    # Define test documents with clear semantic distinctions
    test_docs = [
        Document(
            page_content="FastAPI is a modern, high-performance web framework for building APIs with Python.",
            metadata={"source": "fastapi_manual"}
        ),
        Document(
            page_content="ChromaDB is a developer-focused, local, open-source vector database designed for AI agents.",
            metadata={"source": "chromadb_docs"}
        ),
        Document(
            page_content="Ollama allows you to run large language models locally, including Llama 3 and Qwen 2.5.",
            metadata={"source": "ollama_instructions"}
        )
    ]
    test_ids = ["test_id_fastapi", "test_id_chromadb", "test_id_ollama"]

    vector_store = chroma_service.get_vector_store()

    try:
        # Step 1: Write test documents to database (this triggers embedding generation internally)
        vector_store.add_documents(test_docs, ids=test_ids)
        
        # Step 2: Query the vector store for semantic matches
        # similarity_search_with_score returns List[Tuple[Document, float]]
        # A lower score indicates a higher similarity for default L2 Euclidean metric.
        results = vector_store.similarity_search_with_score(query, k=1)
        
        if not results:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No matching documents returned from search query."
            )
            
        matched_doc, distance_score = results[0]
        
        # Step 3: Package response
        response = ChromaTestIntegrationResponse(
            query=query,
            matched_content=matched_doc.page_content,
            matched_source=matched_doc.metadata.get("source", "unknown"),
            relevance_score=distance_score
        )
        
        return response
        
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"ChromaDB integration test failed: {exc}"
        )
    finally:
        # Step 4: Clean up test documents so we leave the collection in its original state
        try:
            vector_store.delete(ids=test_ids)
        except Exception as cleanup_exc:
            # Log cleanup failures, but do not override the original response/error
            import logging
            logging.getLogger(__name__).error(f"Failed to clean up test documents: {cleanup_exc}")

@router.get(
    "/document-loader",
    response_model=DocumentLoaderStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Get Scanned Documents Stats",
)
async def check_document_loader_status() -> DocumentLoaderStatusResponse:
    """Scans the default documents directory, reporting loaded page counts for each file.

    Lists file sizes and total parsed segment/page counts for supported PDF, txt,
    and markdown documents found on disk.

    Args:
        None

    Returns:
        DocumentLoaderStatusResponse: Scanned directory statistics.
    """
    doc_dir = document_loader_service.default_dir
    if not os.path.exists(doc_dir):
        return DocumentLoaderStatusResponse(
            documents_directory=doc_dir,
            total_files_found=0,
            loaded_files=[]
        )

    supported_extensions = [".pdf", ".txt", ".md"]
    loaded_files_stats: List[LoadedFileStats] = []

    for filename in os.listdir(doc_dir):
        file_path = os.path.join(doc_dir, filename)
        if os.path.isdir(file_path):
            continue

        ext = os.path.splitext(filename)[1].lower()
        if ext in supported_extensions:
            file_size = os.path.getsize(file_path)
            try:
                # Load the document to get the count of returned page chunks
                docs = document_loader_service.load_file(file_path)
                loaded_files_stats.append(
                    LoadedFileStats(
                        filename=filename,
                        pages=len(docs),
                        file_size_bytes=file_size
                    )
                )
            except Exception as exc:
                # Log reading failures but continue checking other files
                logging.getLogger(__name__).warning(f"Error loading file '{filename}' during stats check: {exc}")

    return DocumentLoaderStatusResponse(
        documents_directory=os.path.abspath(doc_dir),
        total_files_found=len(loaded_files_stats),
        loaded_files=loaded_files_stats
    )

@router.get(
    "/text-splitter",
    response_model=TextSplitterStatusResponse,
    status_code=status.HTTP_200_OK,
    summary="Preview Document Splitting and Statistics",
)
async def check_text_splitter_status() -> TextSplitterStatusResponse:
    """Simulates loading files from disk, splits them, and reports chunk metrics.

    Provides a diagnostics view of chunk counts, average sizes, and retrieves a text
    preview of the first split chunk along with its metadata structure.

    Args:
        None

    Returns:
        TextSplitterStatusResponse: Statistics and sample snippet of chunking outputs.

    Raises:
        HTTPException: If document loading or splitting fails.
    """
    try:
        # Load all documents from the directory
        raw_docs = document_loader_service.load_directory()
        if not raw_docs:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="No documents found in documents folder. Place some files there first."
            )

        # Split documents into chunks
        chunks = text_splitter_service.split_documents(raw_docs)
        if not chunks:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="Splitter returned zero chunks."
            )

        # Calculate average chunk size
        total_chars = sum(len(c.page_content) for c in chunks)
        avg_size = total_chars / len(chunks)

        # Extract sample
        sample_chunk = chunks[0]
        metadata_sample = ChunkMetadataSample(
            source_filename=sample_chunk.metadata.get("source_filename", "unknown"),
            chunk_index=sample_chunk.metadata.get("chunk_index", 0),
            total_chunks=sample_chunk.metadata.get("total_chunks", 0)
        )

        return TextSplitterStatusResponse(
            total_source_documents=len(raw_docs),
            total_chunks_created=len(chunks),
            average_chunk_size_chars=avg_size,
            sample_chunk_content=sample_chunk.page_content[:300] + "...",  # Preview sample
            sample_chunk_metadata=metadata_sample
        )

    except HTTPException as http_exc:
        raise http_exc
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to verify text splitter: {exc}"
        )

@router.post(
    "/chromadb/ingest",
    status_code=status.HTTP_200_OK,
    summary="Ingest Documents from Folder into ChromaDB",
)
async def run_document_ingestion(clear_existing: bool = False) -> dict:
    """Trigger the document ingestion pipeline to load and index documents in ChromaDB.

    Optionally flushes the collection first, loads all files from the documents
    folder, creates semantic chunks, generates vectors, and stores them in database.

    Args:
        clear_existing (bool): If True, drops the existing database entries before ingestion.

    Returns:
        dict: Execution report containing ingestion counts and files processed.

    Raises:
        HTTPException: If any step of the ingestion process fails.
    """
    # Verify Ollama is running first since ingestion requires generating embeddings
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama is unreachable. Ensure the Ollama app is open to run embeddings.",
        )

    try:
        report = await ingestion_service.ingest_directory(clear_existing=clear_existing)
        return report
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Document ingestion failed: {exc}",
        )

@router.get(
    "/chromadb/retrieve",
    status_code=status.HTTP_200_OK,
    summary="Retrieve Similar Documents (Semantic Search)",
)
async def run_semantic_retrieval(
    query: str, 
    k: int = 4, 
    distance_threshold: float = None
) -> list:
    """Queries ChromaDB for semantic matches and returns text segments with score metadata.

    Takes a text question, embeds it, queries ChromaDB HNSW indexes, and outputs matching
    content, source file tags, and similarity scores.

    Args:
        query (str): The search question or semantic phrase.
        k (int): Number of top matches to retrieve (default: 4).
        distance_threshold (float, optional): Maximum L2 distance score allowed.

    Returns:
        list: List of matching document dictionaries.

    Raises:
        HTTPException: If retrieval process fails.
    """
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama is unreachable. Ensure the Ollama app is open to run query embeddings.",
        )

    try:
        docs = await retrieval_service.retrieve_similar_documents(
            query=query, k=k, distance_threshold=distance_threshold
        )
        # Convert Document objects into dictionaries to return via JSON API
        output = []
        for doc in docs:
            output.append({
                "page_content": doc.page_content,
                "metadata": doc.metadata
            })
        return output
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to query vector database: {exc}",
        )

@router.post(
    "/prompt/preview",
    status_code=status.HTTP_200_OK,
    summary="Preview Formatted RAG Prompt Structure",
)
async def preview_formatted_prompt(context: str, question: str) -> list:
    """Formats retrieved context and human queries directly into active prompt messages.

    Allows inspecting what variables are injected into the system instruction templates.

    Args:
        context (str): The retrieved formatted context block.
        question (str): The user query string.

    Returns:
        list: List of formatted system and human messages showing finalized prompts.
    """
    messages = prompt_service.format_messages(context=context, question=question)
    output = []
    for msg in messages:
        output.append({
            "role": "system" if msg.type == "system" else "user",
            "content": msg.content
        })
    return output

@router.post(
    "/memory/add",
    status_code=status.HTTP_200_OK,
    summary="Add Message to Chat Session Memory",
)
async def add_session_message(session_id: str, role: str, content: str) -> dict:
    """Saves a user or assistant chat message into conversation memory histories.

    Args:
        session_id (str): The conversation identifier session.
        role (str): The sender's role ('user' or 'assistant').
        content (str): The message text block.

    Returns:
        dict: Success status report.
    """
    if role.lower() == "user":
        memory_service.add_user_message(session_id, content)
    elif role.lower() in ["assistant", "ai"]:
        memory_service.add_ai_message(session_id, content)
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Role parameter must be 'user' or 'assistant'."
        )
    return {"message": f"Successfully added {role} message to session '{session_id}'."}

@router.get(
    "/memory/get",
    status_code=status.HTTP_200_OK,
    summary="Get Chat Session Memory History",
)
async def get_session_history(session_id: str, limit: int = 10) -> list:
    """Retrieves conversation logs for a session, filtered by a sliding window limit.

    Args:
        session_id (str): The conversation identifier session.
        limit (int): The maximum message counts to fetch.

    Returns:
        list: List of formatted messages in sequence.
    """
    messages = memory_service.get_messages(session_id, limit=limit)
    output = []
    for msg in messages:
        output.append({
            "role": "user" if msg.type == "human" else "assistant",
            "content": msg.content
        })
    return output

@router.post(
    "/memory/clear",
    status_code=status.HTTP_200_OK,
    summary="Clear Chat Session Memory History",
)
async def clear_session_history(session_id: str) -> dict:
    """Wipes out all stored history logs for a specific session ID.

    Args:
        session_id (str): The conversation identifier session.

    Returns:
        dict: Success message.
    """
    memory_service.clear_session(session_id)
    return {"message": f"Session memory cleared successfully for session '{session_id}'."}

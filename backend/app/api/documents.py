import os
import logging
from fastapi import APIRouter, status, HTTPException, UploadFile, File
from backend.app.models.documents import DocumentListResponse, DocumentInfo
from backend.app.services.chroma_service import chroma_service
from backend.app.services.ingestion_service import ingestion_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["Documents"])

# The default documents directory
DOCUMENTS_DIR = "documents"

@router.get(
    "",
    response_model=DocumentListResponse,
    status_code=status.HTTP_200_OK,
    summary="List Uploaded Documents with Database Sync Status",
)
async def list_documents() -> DocumentListResponse:
    """Scans the physical documents folder and matches files against ChromaDB chunk records.

    Provides a comprehensive synchronization list detailing physical file properties
    and active database embedding status.

    Args:
        None

    Returns:
        DocumentListResponse: Scanned list of document details.
    """
    if not os.path.exists(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    # Dictionary to aggregate chunk count per source file
    db_counts = {}
    try:
        # Fetch all metadatas from ChromaDB in a single query
        collection = chroma_service.get_client().get_collection(chroma_service.collection_name)
        data = collection.get(include=["metadatas"])
        metadatas = data.get("metadatas", [])
        
        # Accumulate counts
        for meta in metadatas:
            if meta:
                source = meta.get("source_filename")
                if source:
                    db_counts[source] = db_counts.get(source, 0) + 1
    except ValueError:
        # Collection does not exist yet (Chroma collection created on first write)
        logger.info("Chroma collection does not exist yet. DB counts default to 0.")
    except Exception as exc:
        logger.error(f"Failed to query ChromaDB for document list aggregation: {exc}")

    documents_list = []
    supported_extensions = [".pdf", ".txt", ".md"]

    try:
        for filename in os.listdir(DOCUMENTS_DIR):
            file_path = os.path.join(DOCUMENTS_DIR, filename)
            # Skip directories
            if os.path.isdir(file_path):
                continue

            ext = os.path.splitext(filename)[1].lower()
            if ext in supported_extensions:
                file_size = os.path.getsize(file_path)
                chunk_count = db_counts.get(filename, 0)
                
                documents_list.append(
                    DocumentInfo(
                        filename=filename,
                        file_size_bytes=file_size,
                        chunk_count=chunk_count,
                        ingested=chunk_count > 0
                    )
                )

        return DocumentListResponse(documents=documents_list)

    except Exception as exc:
        logger.error(f"Failed to compile uploaded documents list: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while compiling documents list: {exc}"
        )

@router.delete(
    "/{filename}",
    status_code=status.HTTP_200_OK,
    summary="Delete Uploaded Document and Purge Vector Indexes",
)
async def delete_document(filename: str) -> dict:
    """Removes a physical document from disk and purges all its vector chunks from ChromaDB.

    This ensures that physical file resources on disk and embedding data in the vector
    store remain fully synchronized.

    Args:
        filename (str): Name of the file to delete (e.g. 'manual.pdf').

    Returns:
        dict: Confirmation message showing completion status.

    Raises:
        HTTPException: If file deletion fails or is unauthorized.
    """
    file_path = os.path.join(DOCUMENTS_DIR, filename)
    
    # Security check: prevent directory traversal attacks (e.g., passing '../../main.py')
    normalized_path = os.path.abspath(file_path)
    normalized_dir = os.path.abspath(DOCUMENTS_DIR)
    if not normalized_path.startswith(normalized_dir):
        logger.warning(f"Directory traversal attack detected for filename: '{filename}'")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename supplied."
        )

    # 1. Delete matching vector chunks from ChromaDB
    db_purge_success = await chroma_service.delete_document_by_filename(filename)
    if not db_purge_success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to purge vector database chunks for file '{filename}'."
        )

    # 2. Delete physical file from disk
    if os.path.exists(file_path):
        try:
            os.remove(file_path)
            logger.info(f"Successfully deleted physical file: '{file_path}'")
        except Exception as exc:
            logger.error(f"Failed to delete physical file '{file_path}': {exc}")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed to delete physical file '{filename}' from server disk: {exc}"
            )
    else:
        logger.warning(f"Physical file '{filename}' was not found on disk during deletion request.")

    return {
        "status": "success",
        "message": f"Successfully deleted file '{filename}' and purged vector indexes from ChromaDB."
    }

@router.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
    summary="Upload Document and Auto-Ingest",
)
async def upload_document(file: UploadFile = File(...)) -> dict:
    """Receives a document file upload, writes it to disk, and runs ingestion.

    Supported extensions: .pdf, .txt, .md.

    Args:
        file (UploadFile): The multi-part form data file.

    Returns:
        dict: Ingestion statistics report.

    Raises:
        HTTPException: If file writing or ingestion fails.
    """
    if not os.path.exists(DOCUMENTS_DIR):
        os.makedirs(DOCUMENTS_DIR, exist_ok=True)

    filename = file.filename
    # Security check: prevent directory traversal attacks
    normalized_path = os.path.abspath(os.path.join(DOCUMENTS_DIR, filename))
    normalized_dir = os.path.abspath(DOCUMENTS_DIR)
    if not normalized_path.startswith(normalized_dir):
        logger.warning(f"Directory traversal attack detected in file upload: '{filename}'")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid filename supplied."
        )

    # Validate file extension
    ext = os.path.splitext(filename)[1].lower()
    if ext not in [".pdf", ".txt", ".md"]:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported file type '{ext}'. Supported: .pdf, .txt, .md"
        )

    file_path = os.path.join(DOCUMENTS_DIR, filename)

    # Save physical file to server disk
    try:
        with open(file_path, "wb") as f:
            f.write(await file.read())
        logger.info(f"Successfully uploaded and saved file to disk: '{file_path}'")
    except Exception as exc:
        logger.error(f"Failed to write uploaded file '{filename}' to disk: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to save uploaded file '{filename}' to disk: {exc}"
        )

    # Trigger single-document ingestion pipeline
    try:
        report = await ingestion_service.ingest_file(file_path)
        return {
            "status": "success",
            "message": f"Successfully uploaded and ingested file '{filename}'.",
            "chunks_inserted": report.get("chunks_inserted", 0)
        }
    except Exception as exc:
        # Cleanup file if ingestion fails to keep disk clean
        if os.path.exists(file_path):
            os.remove(file_path)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to ingest file '{filename}' into database: {exc}"
        )

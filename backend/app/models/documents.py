from pydantic import BaseModel, Field
from typing import List

class DocumentInfo(BaseModel):
    """Pydantic model representing physical document metrics and database status.

    Attributes:
        filename (str): Name of the file on disk.
        file_size_bytes (int): Size of the file in bytes.
        chunk_count (int): Number of indexed chunks in the vector store.
        ingested (bool): True if vector chunks exist in ChromaDB.
    """
    filename: str = Field(..., description="Name of the physical file")
    file_size_bytes: int = Field(..., description="File size on disk in bytes")
    chunk_count: int = Field(..., description="Number of vector chunks stored in ChromaDB")
    ingested: bool = Field(..., description="True if the document is indexed in ChromaDB")

class DocumentListResponse(BaseModel):
    """Pydantic model representing the documents listing response.

    Attributes:
        documents (List[DocumentInfo]): List of documents with their status.
    """
    documents: List[DocumentInfo] = Field(..., description="List of physical files with database status")

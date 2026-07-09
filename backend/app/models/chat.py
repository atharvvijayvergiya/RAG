from pydantic import BaseModel, Field
from typing import List, Optional

class ChatRequest(BaseModel):
    """Pydantic model representing the client's chat request payload.

    Attributes:
        session_id (str): Unique conversation identifier.
        message (str): The text message or query sent by the user.
        k (int): Number of context document chunks to retrieve (default: 4).
        distance_threshold (float, optional): Maximum L2 distance allowed for similarity.
    """
    session_id: str = Field(..., description="Unique conversation session identifier")
    message: str = Field(..., description="The user's query or instruction text")
    k: int = Field(default=4, description="Number of context document chunks to retrieve")
    distance_threshold: Optional[float] = Field(default=None, description="Similarity score threshold (smaller is closer)")

class SourceCitation(BaseModel):
    """Pydantic model representing a document citation.

    Attributes:
        source_filename (str): Name of the source file.
        chunk_index (int): Index position of the retrieved chunk.
        similarity_score (float): Calculated similarity metric (L2 distance).
        page_content (str): Text content of the retrieved document chunk.
    """
    source_filename: str = Field(..., description="Source file name")
    chunk_index: int = Field(..., description="Positional index of the text chunk")
    similarity_score: float = Field(..., description="Similarity distance score")
    page_content: str = Field(..., description="The matching text content snippet")

class ChatResponse(BaseModel):
    """Pydantic model representing the server's chat response payload.

    Attributes:
        session_id (str): Unique conversation identifier.
        response (str): The generated response text from the LLM.
        citations (List[SourceCitation]): List of document citations used as context.
    """
    session_id: str = Field(..., description="Unique conversation session identifier")
    response: str = Field(..., description="The generated response text from the LLM")
    citations: List[SourceCitation] = Field(..., description="Source citations used to generate the answer")

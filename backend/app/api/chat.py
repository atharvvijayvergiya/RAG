import logging
import json
from fastapi import APIRouter, status, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.messages import SystemMessage, HumanMessage
from backend.app.models.chat import ChatRequest, ChatResponse, SourceCitation
from backend.app.services.ollama_service import ollama_service
from backend.app.services.retrieval_service import retrieval_service
from backend.app.services.prompt_service import prompt_service
from backend.app.services.memory_service import memory_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post(
    "",
    response_model=ChatResponse,
    status_code=status.HTTP_200_OK,
    summary="Submit Chat Message (Conversational RAG)",
)
async def chat_interaction(payload: ChatRequest) -> ChatResponse:
    """Ties together semantic retrieval, prompt formatting, conversation memory, and LLM generation.

    Execution Flow:
    1. Verify Ollama connectivity.
    2. Retrieve semantically matching document chunks from ChromaDB.
    3. Construct source citations list.
    4. Compile system instructions, injecting context string.
    5. Load recent conversation history.
    6. Assemble full chat messages payload (System + History + User query).
    7. Generate response text from local LLM.
    8. Store User message and LLM response back in memory.
    9. Return generated answer and citation list.

    Args:
        payload (ChatRequest): Request body containing query and session configuration.

    Returns:
        ChatResponse: LLM text answer and source document citations.

    Raises:
        HTTPException: If communication with the local LLM fails or fails internally.
    """
    session_id = payload.session_id
    user_query = payload.message
    k = payload.k
    distance_threshold = payload.distance_threshold

    # Step 1: Health check local LLM
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama instance is unreachable. Make sure the Ollama application is running.",
        )

    try:
        # Step 2: Retrieve similar documents
        retrieved_docs = await retrieval_service.retrieve_similar_documents(
            query=user_query, k=k, distance_threshold=distance_threshold
        )

        # Step 3: Extract source citations
        citations = []
        for doc in retrieved_docs:
            citations.append(
                SourceCitation(
                    source_filename=doc.metadata.get("source_filename", "unknown"),
                    chunk_index=doc.metadata.get("chunk_index", 0),
                    similarity_score=doc.metadata.get("similarity_score", 0.0),
                    page_content=doc.page_content,
                )
            )

        # Step 4: Construct formatted context block for prompts
        if retrieved_docs:
            # Re-use retrieval service context helper
            context_block = await retrieval_service.retrieve_formatted_context(
                query=user_query, k=k, distance_threshold=distance_threshold
            )
        else:
            context_block = "No document context matching the query was found in database."

        # Step 5: Format the strict system message incorporating context
        system_content = prompt_service.system_instruction.format(context=context_block)
        messages = [SystemMessage(content=system_content)]

        # Step 6: Fetch sliding window memory messages (limit to last 6 messages to protect token limits)
        chat_history = memory_service.get_messages(session_id, limit=6)
        messages.extend(chat_history)

        # Step 7: Append current user query
        messages.append(HumanMessage(content=user_query))

        # Step 8: Invoke local LLM text generation
        ai_response = await ollama_service.generate_response(messages)

        # Step 9: Save user message and AI assistant response to memory thread
        memory_service.add_user_message(session_id, user_query)
        memory_service.add_ai_message(session_id, ai_response)

        # Step 10: Package response
        return ChatResponse(
            session_id=session_id,
            response=ai_response,
            citations=citations,
        )

    except Exception as exc:
        logger.error(f"Error occurred during RAG chat execution: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while generating RAG response: {exc}",
        )

@router.post(
    "/stream",
    summary="Submit Chat Message with Token Streaming",
)
async def chat_interaction_stream(payload: ChatRequest):
    """Streams the conversational RAG response tokens chunk-by-chunk.

    First yields a JSON chunk containing retrieved source citations,
    then streams the text response characters as they generate,
    and finally saves the exchange to conversation memory.

    Args:
        payload (ChatRequest): Request body containing query and session configuration.

    Returns:
        StreamingResponse: Text/event-stream yielding serialized JSON updates.

    Raises:
        HTTPException: If communication with local LLM fails.
    """
    session_id = payload.session_id
    user_query = payload.message
    k = payload.k
    distance_threshold = payload.distance_threshold

    # Step 1: Health check local LLM
    connected = await ollama_service.check_connection()
    if not connected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ollama instance is unreachable. Make sure the Ollama application is running.",
        )

    try:
        # Step 2: Retrieve similar documents
        retrieved_docs = await retrieval_service.retrieve_similar_documents(
            query=user_query, k=k, distance_threshold=distance_threshold
        )

        # Step 3: Extract source citations
        citations = []
        for doc in retrieved_docs:
            citations.append({
                "source_filename": doc.metadata.get("source_filename", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "similarity_score": doc.metadata.get("similarity_score", 0.0),
                "page_content": doc.page_content,
            })

        # Step 4: Construct formatted context block for prompts
        if retrieved_docs:
            context_block = await retrieval_service.retrieve_formatted_context(
                query=user_query, k=k, distance_threshold=distance_threshold
            )
        else:
            context_block = "No document context matching the query was found in database."

        # Step 5: Format the system message
        system_content = prompt_service.system_instruction.format(context=context_block)
        messages = [SystemMessage(content=system_content)]

        # Step 6: Fetch sliding window memory messages (limit to 6)
        chat_history = memory_service.get_messages(session_id, limit=6)
        messages.extend(chat_history)

        # Step 7: Append current user query
        messages.append(HumanMessage(content=user_query))

        async def stream_generator():
            # Yield citation information first so frontends can render links immediately
            yield json.dumps({"type": "citations", "citations": citations}) + "\n"

            full_response_text = ""
            
            # Retrieve text tokens stream from Ollama
            async for token in ollama_service.generate_response_stream(messages):
                full_response_text += token
                # Yield text tokens chunk
                yield json.dumps({"type": "content", "content": token}) + "\n"

            # Save full conversation history logs upon stream completion
            memory_service.add_user_message(session_id, user_query)
            memory_service.add_ai_message(session_id, full_response_text)
            
            yield json.dumps({"type": "done"}) + "\n"

        return StreamingResponse(
            stream_generator(),
            media_type="text/event-stream"
        )

    except Exception as exc:
        logger.error(f"Error occurred during streaming RAG chat execution: {exc}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while streaming RAG response: {exc}",
        )

import logging
from typing import List, Dict, Any
from langchain_core.prompts import ChatPromptTemplate

logger = logging.getLogger(__name__)

class PromptService:
    """Service to manage prompt templates and formatting for RAG generation.

    Defines strict system instructions to guide the LLM's behavior, prevent
    hallucinations, and format responses with clear citations.
    """

    def __init__(self) -> None:
        """Initializes the Prompt Service and builds the RAG ChatPromptTemplate.

        Args:
            None
        """
        # Strict system instructions defining LLM boundaries
        self.system_instruction = (
            "You are a helpful, professional, and precise AI assistant. Your task is to answer "
            "the user's question using ONLY the provided document context below.\n\n"
            "CRITICAL RULES:\n"
            "1. Base your answer solely on the information provided in the 'Context' block. "
            "Do not assume, extrapolate, or use outside training knowledge to answer.\n"
            "2. If the context does not contain the answer, reply exactly: "
            "'I cannot answer this question based on the provided document context.' "
            "Do not attempt to make up or hallucinate an explanation.\n"
            "3. Format your response cleanly using Markdown.\n"
            "4. Cite your sources. Whenever you refer to facts from a document, mention the source "
            "document filename and chunk index in brackets, for example: [source: filename.txt (Chunk 1)].\n\n"
            "Context:\n"
            "{context}"
        )

        # Build the LangChain ChatPromptTemplate instance
        self.rag_prompt = ChatPromptTemplate.from_messages([
            ("system", self.system_instruction),
            ("human", "{question}"),
        ])
        logger.info("RAG ChatPromptTemplate constructed successfully.")

    def get_prompt_template(self) -> ChatPromptTemplate:
        """Retrieves the active ChatPromptTemplate instance.

        Args:
            None

        Returns:
            ChatPromptTemplate: The active prompt template structure.
        """
        return self.rag_prompt

    def format_messages(self, context: str, question: str) -> List[Any]:
        """Formats context and query inputs into a list of prompt messages.

        This passes the variables to the ChatPromptTemplate placeholder keys.

        Args:
            context (str): The retrieved formatted context block.
            question (str): The user query string.

        Returns:
            List[Any]: List of formatted message objects (SystemMessage, HumanMessage)
                ready to be processed by ChatOllama.
        """
        logger.debug("Formatting inputs into RAG prompt template...")
        formatted = self.rag_prompt.format_messages(context=context, question=question)
        return formatted

# Global service instance to import across the LLM chain modules
prompt_service = PromptService()

import os
import re
import logging
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, TextLoader

logger = logging.getLogger(__name__)

class DocumentLoaderService:
    """Service to load physical documents from disk, clean their contents, and parse them.

    Supports loading individual PDF, text, and markdown files, scanning directories,
    and preprocessing text to optimize it for chunking and vector search indexing.
    """

    def __init__(self, default_dir: str = "documents") -> None:
        """Initializes the document loader service.

        Args:
            default_dir (str): The default root directory path for document scanning.
        """
        self.default_dir = default_dir
        # Ensure the directory exists
        os.makedirs(self.default_dir, exist_ok=True)
        logger.info(f"Document loader service initialized targeting directory: '{self.default_dir}'")

    def clean_text(self, text: str) -> str:
        """Normalizes and cleans raw text content to remove layout noise and redundant whitespace.

        Replaces duplicate spaces/tabs with single spaces, merges multiple newlines,
        removes carriage returns, and strips outer whitespace. This prevents storing empty
        space tokens in the vector store database.

        Args:
            text (str): The raw text extracted from the document file.

        Returns:
            str: The cleaned, normalized string.
        """
        if not text:
            return ""

        # Normalize line endings (convert Windows style CRLF to standard LF)
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Replace tabs and multiple horizontal spaces with a single space
        text = re.sub(r"[ \t]+", " ", text)

        # Replace three or more consecutive newlines with a double newline
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Clean up lines that only contain whitespace (convert to actual empty lines)
        text = re.sub(r"\n\s+\n", "\n\n", text)

        return text.strip()

    def load_file(self, file_path: str) -> List[Document]:
        """Loads and parses a single file, applying text cleaning to its page content.

        Supports PDF (.pdf), plain text (.txt), and Markdown (.md).

        Args:
            file_path (str): The absolute or relative path to the file.

        Returns:
            List[Document]: A list of parsed and preprocessed LangChain Document objects.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file extension is unsupported.
            Exception: If file reading or parsing fails.
        """
        if not os.path.exists(file_path):
            error_msg = f"File not found: '{file_path}'"
            logger.error(error_msg)
            raise FileNotFoundError(error_msg)

        ext = os.path.splitext(file_path)[1].lower()
        try:
            if ext == ".pdf":
                logger.info(f"Parsing PDF file: '{file_path}'")
                loader = PyPDFLoader(file_path)
                documents = loader.load()
            elif ext in [".txt", ".md"]:
                logger.info(f"Parsing text/markdown file: '{file_path}'")
                loader = TextLoader(file_path, encoding="utf-8")
                documents = loader.load()
            else:
                error_msg = f"Unsupported file extension '{ext}' for file: '{file_path}'"
                logger.error(error_msg)
                raise ValueError(error_msg)

            cleaned_documents: List[Document] = []
            
            # Preprocess text and add metadata to each loaded segment
            for doc in documents:
                cleaned_content = self.clean_text(doc.page_content)
                
                # Filter out empty pages (e.g. image-only pages in PDFs containing no extracted text)
                if not cleaned_content:
                    logger.debug(f"Skipping empty text page in file: '{file_path}'")
                    continue
                
                doc.page_content = cleaned_content
                doc.metadata["source_filename"] = os.path.basename(file_path)
                doc.metadata["file_path"] = os.path.abspath(file_path)
                cleaned_documents.append(doc)

            logger.info(f"Successfully loaded and cleaned {len(cleaned_documents)} pages from '{file_path}'")
            return cleaned_documents

        except Exception as exc:
            logger.error(f"Error parsing file '{file_path}': {exc}")
            raise exc

    def load_directory(self, dir_path: str = None) -> List[Document]:
        """Scans a directory and parses/cleans all supported PDF, text, and markdown files.

        Iterates through the directory, filtering files by extension, and loading them.

        Args:
            dir_path (str, optional): Custom directory path to scan. Defaults to the initialization directory.

        Returns:
            List[Document]: Combined list of all parsed and preprocessed documents.
        """
        scan_dir = dir_path or self.default_dir
        if not os.path.exists(scan_dir):
            logger.warning(f"Scan directory '{scan_dir}' does not exist.")
            return []

        all_documents: List[Document] = []
        supported_extensions = [".pdf", ".txt", ".md"]

        logger.info(f"Scanning directory '{scan_dir}' for documents...")
        for filename in os.listdir(scan_dir):
            file_path = os.path.join(scan_dir, filename)
            
            # Skip subdirectories
            if os.path.isdir(file_path):
                continue
                
            ext = os.path.splitext(filename)[1].lower()
            if ext in supported_extensions:
                try:
                    docs = self.load_file(file_path)
                    all_documents.extend(docs)
                except Exception as exc:
                    logger.warning(f"Skipping failed file parse '{filename}': {exc}")
            else:
                logger.debug(f"Skipping unsupported file format '{filename}'")

        logger.info(f"Directory scan complete. Loaded and cleaned total of {len(all_documents)} document parts.")
        return all_documents

# Global service instance targeting the default documents directory
document_loader_service = DocumentLoaderService()

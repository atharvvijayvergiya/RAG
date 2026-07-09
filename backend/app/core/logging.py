import logging
import sys
from backend.app.core.config import settings

def setup_logging() -> None:
    """Configures application-wide logging using a clean, readable format.

    Ensures that logs are directed to stdout and structured with level, time, and module info.
    It reads the logging level from global settings, formats logs, and suppresses debug
    messages from noisy external libraries like urllib3, chromadb, and httpx.

    Args:
        None

    Returns:
        None
    """
    # Define logging level based on the configuration settings
    log_level = getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO)

    # Standard production log format
    log_format = (
        "[%(asctime)s] %(levelname)-8s in %(module)-15s: %(message)s"
    )
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format=log_format,
        handlers=[
            logging.StreamHandler(sys.stdout)
        ]
    )

    # Minimize verbose output from noisy external libraries
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Initialize a test log to verify config
    logger = logging.getLogger(__name__)
    logger.info(f"Logging setup successfully with level: {settings.LOG_LEVEL}")

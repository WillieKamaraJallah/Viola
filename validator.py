from typing import Dict, Any
from .schemas import PipelineConfig
import logging

logger = logging.getLogger(__name__)

def validate_config(config: Dict[str, Any]):
    """
    Validate configuration against schema
    Args:
        config: Configuration dictionary to validate
    Raises:
        ValueError: If configuration is invalid
    """
    try:
        PipelineConfig(**config)
        logger.debug("Configuration validated successfully")
    except Exception as e:
        logger.error("Invalid configuration: %s", str(e))
        raise ValueError(f"Configuration validation failed: {str(e)}") from e
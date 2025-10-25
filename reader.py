from pathlib import Path
import yaml
import json
from typing import Dict, Any
from .schemas import BaseConfig
import logging


logger = logging.getLogger(__name__)

def read_config(config_path: str | Path, validate: bool = True) -> Dict[str, Any]:
    """
    Read configuration from YAML/JSON file
    Args:
        config_path: Path to config file
        validate: Whether to validate against schema
    Returns:
        Dictionary with configuration
    """
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    
    with open(path) as f:
        if path.suffix.lower() in ('.yaml', '.yml'):
            config = yaml.safe_load(f)
        elif path.suffix.lower() == '.json':
            config = json.load(f)
        else:
            raise ValueError(f"Unsupported config format: {path.suffix}")
    
    if validate:
        from .validator import validate_config  # Local import to prevent circles
        validate_config(config)

    logger.info(f"Loaded config from {path}")
    return config

def write_config(config: Dict[str, Any], output_path: str | Path):
    """Save configuration to file"""
    path = Path(output_path)
    with open(path, 'w') as f:
        if path.suffix.lower() in ('.yaml', '.yml'):
            yaml.safe_dump(config, f)
        elif path.suffix.lower() == '.json':
            json.dump(config, f, indent=2)
        else:
            raise ValueError(f"Unsupported output format: {path.suffix}")
    logger.info(f"Saved config to {path}")
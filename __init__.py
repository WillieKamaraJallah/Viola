"""Configuration handling package"""
from .reader import read_config, write_config
from .validator import validate_config
from .schemas import BaseConfig

# from pydantic import BaseModel, ConfigDict

# class User(BaseModel):
#     model_config = ConfigDict(extra='ignore')

__all__ = ['read_config', 'write_config', 'validate_config', 'BaseConfig']
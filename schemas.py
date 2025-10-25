from pydantic import BaseModel, Field, ConfigDict
from typing import Dict, Any, List, ClassVar

class User(BaseModel):
    model_config = ConfigDict(extra='ignore')

class BaseConfig(BaseModel):
    """Base configuration schema"""
    model_config = ConfigDict(extra='allow')

class DataConfig(BaseConfig):
    """Data-related configuration"""
    target_column: str
    features: List[str] = Field(default_factory=list)
    n_samples: int = 1000

class PathsConfig(BaseConfig):
    """Path configuration"""
    raw_data: str
    processed_data: str
    models_dir: str = 'models'
    reports_dir: str = 'reports'

class PipelineConfig(BaseModel):
    """Main pipeline configuration"""
    paths: PathsConfig
    data: DataConfig
    model: BaseConfig
    required_columns: List[str] = Field(
        default=["house",],
        description="List of required emotion columns" #Add the classes to the default list The list should contain things you want to detect in the image.
    )
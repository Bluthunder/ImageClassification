import yaml
from pathlib import Path
from typing import Type, TypeVar
from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)

def load_config(config_path: str, schema: Type[T]) -> T:
    """Load YAML config into a Pydantic model."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(path, "r") as file:
        data = yaml.safe_load(file)
    return schema(**data)

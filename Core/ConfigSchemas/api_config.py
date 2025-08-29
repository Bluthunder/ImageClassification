from pydantic import BaseModel
from typing import List

class APISettings(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = True

class LoggingSettings(BaseModel):
    level: str = "info"
    log_file: str = "logs/api.log"

class InferenceSettings(BaseModel):
    model_checkpoint: str = "Models/checkpoints/best_model.pth"
    image_size: List[int] = [64, 64]
    class_labels: List[str] = ["cat", "fish"]

class APIConfig(BaseModel):
    api: APISettings
    logging: LoggingSettings
    inference: InferenceSettings

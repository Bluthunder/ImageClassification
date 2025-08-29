from pydantic import BaseModel, Field
from typing import List

class DataConfig(BaseModel):
    train_path: str
    val_path: str
    test_path: str
    batch_size: int = 64
    num_workers: int = 4
    image_size: List[int] = Field(default_factory=lambda: [64, 64])

class TrainingConfig(BaseModel):
    epochs: int = 20
    learning_rate: float = 0.001
    checkpoint_dir: str = "Models/checkpoints"
    device: str = "cuda"

class ModelConfig(BaseModel):
    name: str = "SimpleNN"
    num_classes: int = 2

class MLConfig(BaseModel):
    data: DataConfig
    training: TrainingConfig
    model: ModelConfig

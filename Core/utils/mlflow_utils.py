import os
import json
import tempfile
import torch
import mlflow
import mlflow.pytorch

def init_mlflow(experiment_name: str = "imageclassification"):
    """
    Initializes MLflow experiment. Uses MLFLOW_TRACKING_URI if set,
    else defaults to local ./mlruns.
    """
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "mlruns"))
    mlflow.set_experiment(experiment_name)

def log_run_params(params: dict):
    """Logs a flat dict of parameters (e.g., config)."""
    for k, v in params.items():
        mlflow.log_param(k, v)

def log_config_artifact(config_path: str):
    """Logs your YAML config file as an artifact for reproducibility."""
    if os.path.exists(config_path):
        mlflow.log_artifact(config_path, artifact_path="config")

def log_class_map(class_map: dict | list):
    """Logs class mapping as an artifact."""
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "class_map.json")
        with open(p, "w") as f:
            json.dump(class_map, f, indent=2)
        mlflow.log_artifact(p, artifact_path="metadata")

def log_checkpoint_state_dict(model, optimizer, epoch: int):
    """
    Saves a resumable training checkpoint (state_dict + optimizer + epoch)
    and uploads it as an MLflow artifact under `checkpoints/`.
    """
    with tempfile.TemporaryDirectory() as td:
        ckpt_path = os.path.join(td, f"epoch_{epoch}.pt")
        torch.save(
            {
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
            },
            ckpt_path,
        )
        mlflow.log_artifact(ckpt_path, artifact_path="checkpoints")
    print(f"Logged checkpoint for epoch {epoch} to MLflow.")

def log_final_model(model, artifact_path: str = "models/final"):
    """
    Logs a fully loadable PyTorch model to MLflow (pickled model).
    This enables `mlflow.pytorch.load_model(URI)` for inference.
    """

    # Change artifact_path to name 
    mlflow.pytorch.log_model(model, artifact_path=artifact_path)
    print(f"Logged final model to MLflow at artifact path '{artifact_path}'.")

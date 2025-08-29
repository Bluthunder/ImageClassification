from Core.utils.model import save_model
from Core.utils.mlflow_utils import (
    init_mlflow, log_run_params, log_config_artifact,
    log_checkpoint_state_dict, log_final_model
)
import mlflow
import torch

def train(model, optimizer, loss_fn, train_loader, val_loader, epochs, device,
          mlflow_enable=True, experiment_name="imageclassification",
          config_path="Config/config_ml.yaml",
          params: dict | None = None,
          ckpt_every: int = 5,
          save_local_final_path: str = "Models/model_final.pth"):
    """
    Trains the model and integrates with MLflow for checkpoints & final model.

    Args:
        model, optimizer, loss_fn, train_loader, val_loader, epochs, device: standard.
        mlflow_enable (bool): If True, logs to MLflow.
        experiment_name (str): MLflow experiment name.
        config_path (str): Path to YAML to log as artifact.
        params (dict): Extra params (e.g., from config) to log in MLflow.
        ckpt_every (int): Log a checkpoint to MLflow every N epochs.
        save_local_final_path (str): Local path to store final lightweight weights.
    """
    history = {"train_loss": [], "val_loss": []}

    if mlflow_enable:
        init_mlflow(experiment_name)
        mlflow.start_run()
        if params:
            log_run_params(params)
        log_config_artifact(config_path)

    try:
        for epoch in range(epochs):
            model.train()
            train_loss = 0.0
            for x, y in train_loader:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad()
                preds = model(x)
                loss = loss_fn(preds, y)
                loss.backward()
                optimizer.step()
                train_loss += loss.item()
            train_loss /= max(1, len(train_loader))

            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for x, y in val_loader:
                    x, y = x.to(device), y.to(device)
                    preds = model(x)
                    loss = loss_fn(preds, y)
                    val_loss += loss.item()
            val_loss /= max(1, len(val_loader))

            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)

            print(f"Epoch {epoch+1}/{epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

            if mlflow_enable:
                mlflow.log_metrics({"train_loss": train_loss, "val_loss": val_loss}, step=epoch+1)
                if (epoch + 1) % ckpt_every == 0:
                    log_checkpoint_state_dict(model, optimizer, epoch=epoch+1)

        # end of training
        save_model(model, path=save_local_final_path)
        if mlflow_enable:
            log_final_model(model, artifact_path="final_model")

    finally:
        if mlflow_enable:
            mlflow.end_run()

    return history

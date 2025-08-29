import torch
import os

def save_model(model, path="Models/model_final.pth"):
    """
    Saves only the model weights (state_dict) to a local path.
    Intended for lightweight deployment.

    Args:
        model (torch.nn.Module): The PyTorch model to save.
        path (str): Destination file path.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save({"model_state": model.state_dict()}, path)
    print(f"Saved local weights at {path}")


def load_weights_into(model, path="Models/model_final.pth", device="cpu"):
    """
    Loads model weights (state_dict) saved via `save_model`.

    Args:
        model (torch.nn.Module): Instantiated model to load weights into.
        path (str): Path to weights file.
        device (str): 'cpu' or 'cuda'.

    Returns:
        torch.nn.Module: The model with loaded weights.
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    print(f"Loaded weights from {path}")
    return model

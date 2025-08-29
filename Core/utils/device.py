import torch

def get_device():
    """
    Detect the best available device (MPS, CUDA, or CPU).

    Returns:
        torch.device: The device object to be used for training/inference.
    """
    if torch.backends.mps.is_available():
        return torch.device("mps")   # Apple Silicon (M1/M2/M3/M4 etc.)
    elif torch.cuda.is_available():
        return torch.device("cuda")  # NVIDIA GPU
    else:
        return torch.device("cpu")   # fallback

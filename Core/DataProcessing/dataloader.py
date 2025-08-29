import torch
from Core.utils.transforms import get_default_transforms
from .dataset import SafeImageFolder
from Core.ConfigSchemas.ml_config import DataConfig 

def get_dataloaders(data_config: DataConfig):
    """
    Create train, validation, and test dataloaders using values from DataConfig.
    """
    transform = get_default_transforms(tuple(data_config.image_size))

    train_dataset = SafeImageFolder(data_config.train_path, transform=transform)
    val_dataset = SafeImageFolder(data_config.val_path, transform=transform)
    test_dataset = SafeImageFolder(data_config.test_path, transform=transform)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=data_config.batch_size,
        shuffle=True,
        num_workers=data_config.num_workers,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
    )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=data_config.batch_size,
        shuffle=False,
        num_workers=data_config.num_workers,
    )

    return train_loader, val_loader, test_loader

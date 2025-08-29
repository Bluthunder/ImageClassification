from torchvision import transforms as T

def get_default_transforms(image_size=(64, 64)):
    """Returns default transforms for training/validation/test."""
    return T.Compose([
        T.Resize(image_size),
        T.ToTensor(),
        T.Normalize(
            mean=[0.485, 0.456, 0.406], 
            std=[0.229, 0.224, 0.225]
        )
    ])
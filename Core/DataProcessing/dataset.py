import warnings
from torchvision.datasets import ImageFolder
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = True

class SafeImageFolder(ImageFolder):
    """A robust ImageFolder that skips corrupted or partially loaded images."""
    def __getitem__(self, index):
        try:
            return super().__getitem__(index)
        except (OSError, IOError, Image.DecompressionBombError, Image.UnidentifiedImageError) as e:
            file_path = self.imgs[index][0]
            warnings.warn(f"Skipping corrupted file: {file_path} ({e})")

            # Skip to next index
            new_index = (index + 1) % len(self.imgs)
            return self.__getitem__(new_index)



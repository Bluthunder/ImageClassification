
import os
import sys
from PIL import Image, UnidentifiedImageError
import shutil

def clean_dataset(root_dir, bad_dir="corrupted"):
    bad_path = os.path.join(root_dir, bad_dir)
    os.makedirs(bad_path, exist_ok=True)

    total_files, corrupted_count = 0, 0

    for subdir, _, files in os.walk(root_dir):
        for file in files:
            if file.lower().endswith((".jpg", ".jpeg", ".png")):
                file_path = os.path.join(subdir, file)
                total_files += 1
                try:
                    with Image.open(file_path) as img:
                        img.verify()  # check integrity
                except (OSError, IOError, UnidentifiedImageError):
                    corrupted_count += 1
                    print(f"❌ Corrupted: {file_path}")
                    shutil.move(file_path, os.path.join(bad_path, file))

    print(f"✅ Done. {corrupted_count}/{total_files} corrupted images moved to {bad_path}")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: clean_dataset.py <dataset_dir>")
        sys.exit(1)
    clean_dataset(sys.argv[1])
